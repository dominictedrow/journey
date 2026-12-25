"""Tests for Grand Order Gen Graphormer (~79-node topology, asymmetric mask, IQN & OrderTicket)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import torch

from dt.common.config import load_settings
from dt.common.schemas import (
    SPECIALIST_ORDER,
    BookSnapshotContract,
    OrderMode,
    PortfolioFeedbackState,
    SpecialistOutput,
)
from dt.models.graphormer import (
    ACTIVE_CANDLE_IDX,
    ASK_WALL_SLICE,
    BID_WALL_SLICE,
    PORTFOLIO_NODE_IDX,
    SPECIALIST_SLICE,
    TOTAL_NODES,
    GrandOrderGenGraphormer,
    GraphBatch,
    GraphBuilder,
    build_graph_topology,
)


def _make_dummy_book(ts: datetime, seed: int = 0) -> BookSnapshotContract:
    rng = np.random.default_rng(seed)
    return BookSnapshotContract(
        tier="free_live_l1_vp",
        as_of_utc=ts,
        mid_price=5800.0,
        micro_price=5800.05,
        spread_ticks=1.0,
        event_types=np.zeros(128, dtype=np.int64),
        event_cont=np.zeros((128, 5), dtype=np.float32),
        slow_stats=np.zeros(12, dtype=np.float32),
        lob_seq=np.zeros((128, 40), dtype=np.float32),
        bid_walls=rng.normal(size=(5, 8)).astype(np.float32),
        ask_walls=rng.normal(size=(5, 8)).astype(np.float32),
    )


def _make_dummy_specialists(ts: datetime, seed: int = 1) -> dict[str, SpecialistOutput]:
    rng = np.random.default_rng(seed)
    return {
        name: SpecialistOutput(
            specialist_name=name,
            decision_ts_utc=ts,
            scalars={"score": 0.1},
            scalar_vec=rng.normal(size=(12,)).astype(np.float32),
            latent=rng.normal(size=(32,)).astype(np.float32),
        )
        for name in SPECIALIST_ORDER
    }


def _make_dummy_portfolio() -> PortfolioFeedbackState:
    return PortfolioFeedbackState(
        norm_position=0.2,
        raw_contracts=1,
        unrealized_pnl_bps=3.5,
        working_order_flag=0.0,
        working_order_age_bars=0.0,
        daily_drawdown_pct=0.005,
        time_to_1555_flat_norm=0.6,
        spread_to_vol_ratio=0.25,
    )


def test_79_node_topology_edges_and_asymmetric_mask() -> None:
    settings = load_settings()
    topo = build_graph_topology(settings.models.graphormer)

    assert topo.num_nodes == TOTAL_NODES == 79
    assert topo.active_candle_idx == ACTIVE_CANDLE_IDX == 60
    assert topo.bid_wall_start == BID_WALL_SLICE.start == 61
    assert topo.ask_wall_start == ASK_WALL_SLICE.start == 66
    assert topo.specialist_start == SPECIALIST_SLICE.start == 71
    assert topo.portfolio_idx == PORTFOLIO_NODE_IDX == 78

    # Causal chain & skip edges: strictly forward in time (src < dst), NEVER backward!
    candle_adj = topo.adjacency[:61, :61]
    assert int(torch.tril(candle_adj).sum().item()) == 0  # no self or backward edges
    assert int(candle_adj[59, 60].item()) == 1  # C_{t-1} -> C_t
    assert int(candle_adj[55, 60].item()) == 1  # skip stride 5
    assert int(candle_adj[45, 60].item()) == 1  # skip stride 15

    # Live walls (61..70) and specialist/portfolio nodes (71..78) ONLY wire into C_t (node 60)
    for src in range(61, 79):
        dsts = torch.nonzero(topo.adjacency[src], as_tuple=False).flatten().tolist()
        assert dsts == [60], f"Node {src} must wire ONLY into active node 60, got {dsts}"

    # Asymmetric attention mask:
    # Historical candles 0..59 can ONLY attend causally to 0..k
    for k in range(60):
        allowed = torch.nonzero(topo.attention_mask[k], as_tuple=False).flatten().tolist()
        assert allowed == list(range(k + 1))

    # Active decision candle C_t (node 60) attends to ALL 79 nodes
    assert bool(topo.attention_mask[60, :].all().item()) is True


def test_asymmetric_mask_prevents_wall_and_specialist_leakage_into_historical_candles() -> None:
    """Directly prove mutating live walls (61..70) or specialists (71..78) leaves historical
    candle embeddings (0..59) bit-for-bit invariant across ALL Graphormer layers, while
    changing active decision candle C_t (node 60) and downstream policy logits."""
    settings = load_settings()
    torch.manual_seed(31)
    model = GrandOrderGenGraphormer(
        cfg=settings.models.graphormer,
        bracket_grid_ticks=settings.models.sundial_flow.bracket_grid_ticks,
    )
    model.eval()

    builder = GraphBuilder(settings.models.graphormer)
    ts = datetime(2026, 3, 10, 14, 30, tzinfo=UTC)
    rng = np.random.default_rng(9)
    candles = rng.normal(size=(61, 48)).astype(np.float32)

    batch_clean = builder.build_single(
        candle_feats=candles,
        book_snapshot=_make_dummy_book(ts, seed=1),
        specialist_outputs=_make_dummy_specialists(ts, seed=2),
        portfolio_state=_make_dummy_portfolio(),
    )

    # Mutate live wall nodes 61..70 and specialist/portfolio nodes 71..78 massively
    batch_mutated = GraphBatch(
        candle_feats=batch_clean.candle_feats.clone(),
        bid_walls=batch_clean.bid_walls + 25.0,
        ask_walls=batch_clean.ask_walls - 25.0,
        specialist_slots=batch_clean.specialist_slots + 15.0,
        portfolio_vec=batch_clean.portfolio_vec * -10.0,
    )

    with torch.no_grad():
        out_clean = model(batch_clean, return_node_embeddings=True)
        out_mut = model(batch_mutated, return_node_embeddings=True)

    assert out_clean.node_embeddings is not None
    assert out_mut.node_embeddings is not None
    assert out_clean.node_embeddings.shape == (1, 79, settings.models.graphormer.d_model)

    # Historical candle representations 0..59 MUST be completely invariant (0.0 diff)!
    hist_diff = (
        (out_clean.node_embeddings[:, :60, :] - out_mut.node_embeddings[:, :60, :]).abs().max()
    )
    assert float(hist_diff.item()) < 1e-6

    # Strict candle-to-candle causality: mutating candle 40..60 does not change candles 0..39
    candles_future_pert = batch_clean.candle_feats.clone()
    candles_future_pert[:, 40:, :] += 50.0
    batch_future_pert = GraphBatch(
        candle_feats=candles_future_pert,
        bid_walls=batch_clean.bid_walls.clone(),
        ask_walls=batch_clean.ask_walls.clone(),
        specialist_slots=batch_clean.specialist_slots.clone(),
        portfolio_vec=batch_clean.portfolio_vec.clone(),
    )
    with torch.no_grad():
        out_fp = model(batch_future_pert, return_node_embeddings=True)
    assert out_fp.node_embeddings is not None
    early_diff = (
        (out_clean.node_embeddings[:, :40, :] - out_fp.node_embeddings[:, :40, :]).abs().max()
    )
    assert float(early_diff.item()) < 1e-6

    # Active decision candle C_t (node 60) and policy logits MUST react to wall/specialist mutations
    active_diff = (out_clean.active_embedding - out_mut.active_embedding).abs().max()
    logits_diff = (out_clean.mode_logits - out_mut.mode_logits).abs().max()
    assert float(active_diff.item()) > 1e-3
    assert float(logits_diff.item()) > 1e-3


def test_graphormer_order_ticket_and_iqn_quantiles() -> None:
    settings = load_settings()
    torch.manual_seed(42)
    model = GrandOrderGenGraphormer(
        cfg=settings.models.graphormer,
        bracket_grid_ticks=settings.models.sundial_flow.bracket_grid_ticks,
    )
    builder = GraphBuilder(settings.models.graphormer)
    ts = datetime(2026, 3, 10, 14, 30, tzinfo=UTC)
    candles = np.random.default_rng(3).normal(size=(61, 48)).astype(np.float32)

    batch = builder.build_single(
        candle_feats=candles,
        book_snapshot=_make_dummy_book(ts, seed=4),
        specialist_outputs=_make_dummy_specialists(ts, seed=5),
        portfolio_state=_make_dummy_portfolio(),
    )

    out = model(batch, num_quantiles=32)
    assert out.mode_logits.shape == (1, 6)
    assert out.contracts_logits.shape == (1, settings.models.graphormer.max_contracts)
    assert out.offset_logits.shape == (1, settings.models.graphormer.max_limit_offset_ticks + 1)
    assert out.bracket_logits.shape == (1, settings.models.graphormer.num_brackets)
    assert out.quantile_values.shape == (1, 32)
    assert out.quantiles.shape == (1, 32)

    ticket, stats = model.act(batch, decision_ts_utc=ts, symbol="MES", deterministic=True)
    assert ticket.symbol == "MES"
    assert isinstance(ticket.mode, OrderMode)
    assert 0 <= ticket.contracts <= settings.models.graphormer.max_contracts
    assert 0 <= ticket.limit_offset_ticks <= settings.models.graphormer.max_limit_offset_ticks
    assert 0 <= ticket.bracket_idx < settings.models.graphormer.num_brackets
    expected_bracket = settings.models.sundial_flow.bracket_grid_ticks[ticket.bracket_idx]
    assert (ticket.stop_ticks, ticket.target_ticks) == expected_bracket
    assert stats.quantile_values.shape == (32,)
    assert torch.isfinite(stats.log_prob)
    assert torch.isfinite(stats.cvar_95_value)
