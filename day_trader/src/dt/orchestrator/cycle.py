"""End-to-end 1-minute candle-close orchestrator connecting Track 1 and Track 2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dt.common.config import DtSettings, load_settings
from dt.common.device import default_dtype, select_device
from dt.common.schemas import (
    SPECIALIST_ORDER,
    BookSnapshotContract,
    OrderTicket,
    PortfolioFeedbackState,
    SpecialistOutput,
)
from dt.execution.executor import ExecutionAuditRecord, PaperOrderExecutor
from dt.execution.scod_gate import FeedHealth
from dt.features.pipeline import FeatureBundle, FeaturePipeline
from dt.models.cgcma.model import Cgcma
from dt.models.deltalag.model import DeltaLagModel
from dt.models.fredformer.model import FredFormer
from dt.models.graphormer.graph_builder import GraphBatch, GraphBuilder
from dt.models.graphormer.model import ActionStats, GrandOrderGenGraphormer
from dt.models.macro_regime.model import MacroRegimeHft
from dt.models.mbo_fusion.model import MBOFusionModel
from dt.models.sundial_flow.model import SundialFlow
from dt.models.tlob.model import TLOBModel


@dataclass(frozen=True)
class CycleDecisionResult:
    """Complete audit snapshot of one synced 1-minute candle-close pass."""

    bundle: FeatureBundle
    specialist_outputs: dict[str, SpecialistOutput]
    graph_batch: GraphBatch
    raw_ticket: OrderTicket
    action_stats: ActionStats
    execution_record: ExecutionAuditRecord
    next_feedback: PortfolioFeedbackState


def pack_cgcma_news_events(
    events: Sequence[dict[str, Any]] | None,
    *,
    max_events: int,
    news_emb_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack PIT ``pm_bridge.fetch_news_digests_pit`` events into CGCMA tensors."""
    embs = np.zeros((max_events, news_emb_dim), dtype=np.float32)
    lags = np.zeros(max_events, dtype=np.float32)
    mask = np.zeros(max_events, dtype=bool)

    if events:
        for idx, ev in enumerate(events[:max_events]):
            emb_arr = np.asarray(ev["embedding"], dtype=np.float32).reshape(-1)
            use_d = min(news_emb_dim, emb_arr.size)
            embs[idx, :use_d] = emb_arr[:use_d]
            lags[idx] = float(ev.get("dt_sec", 0.0))
            mask[idx] = True

    return (
        torch.as_tensor(embs, dtype=dtype, device=device),
        torch.as_tensor(lags, dtype=dtype, device=device),
        torch.as_tensor(mask, dtype=torch.bool, device=device),
    )


def inject_inventory_into_macro_state(
    macro_state: np.ndarray,
    feedback: PortfolioFeedbackState,
) -> np.ndarray:
    """Wire live portfolio inventory & drawdown context back into MacroHFT regime state."""
    arr = np.asarray(macro_state, dtype=np.float32).copy()
    if arr.size >= 2:
        # Blend normalized inventory and intraday drawdown into the trailing context coordinates
        arr[-2] = float(arr[-2]) + 0.5 * float(feedback.norm_position)
        arr[-1] = float(arr[-1]) + float(feedback.daily_drawdown_pct)
    return arr


class DayTraderEnsemble:
    """Full 7-Specialist + 79-Node Graphormer + CBF-QP Paper Executor pipeline."""

    def __init__(
        self,
        settings: DtSettings | None = None,
        *,
        device: torch.device | str | None = None,
        connect_alpaca: bool = False,
        checkpoint_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.device = (
            torch.device(device)
            if isinstance(device, str)
            else (device or select_device())
        )
        self.dtype = default_dtype(self.device)

        mcfg = self.settings.models
        self.feature_pipeline = FeaturePipeline(self.settings)

        # 7 Upstream Specialists synced at 1-minute candle close
        self.mbo_fusion = MBOFusionModel(mcfg.mbo_fusion).to(self.device, dtype=self.dtype)
        self.tlob = TLOBModel(mcfg.tlob).to(self.device, dtype=self.dtype)
        self.deltalag = DeltaLagModel(mcfg.deltalag).to(self.device, dtype=self.dtype)
        self.fredformer = FredFormer(mcfg.fredformer).to(self.device, dtype=self.dtype)
        self.sundial_flow = SundialFlow(mcfg.sundial_flow).to(self.device, dtype=self.dtype)
        self.cgcma = Cgcma(mcfg.cgcma).to(self.device, dtype=self.dtype)
        self.macro_regime = (
            MacroRegimeHft(mcfg.macro_regime)
            .to(self.device, dtype=self.dtype)
            .freeze_for_upstream()
        )

        # 79-Node Grand Order Gen Graphormer Helm
        self.graph_builder = GraphBuilder(mcfg.graphormer)
        self.graphormer = GrandOrderGenGraphormer(
            cfg=mcfg.graphormer,
            bracket_grid_ticks=mcfg.sundial_flow.bracket_grid_ticks,
        ).to(self.device, dtype=self.dtype)

        # White-Box SCOD + CBF-QP + Paper-Locked Order Executor
        self.executor = PaperOrderExecutor.from_settings(
            self.settings, connect_alpaca=connect_alpaca
        )
        self.feedback = self.initial_feedback()
        if checkpoint_dir is not None:
            self.load_checkpoint_bundle(Path(checkpoint_dir))

    def save_checkpoint_bundle(self, bundle_dir: Path) -> Path:
        """Save all 7 specialists, 79-node Graphormer, and fitted SCOD gate to ``bundle_dir``."""
        bdir = Path(bundle_dir)
        sp_dir = bdir / "specialists"
        sp_dir.mkdir(parents=True, exist_ok=True)
        for name, mod in (
            ("mbo_fusion", self.mbo_fusion),
            ("tlob", self.tlob),
            ("deltalag", self.deltalag),
            ("fredformer", self.fredformer),
            ("sundial_flow", self.sundial_flow),
            ("cgcma", self.cgcma),
            ("macro_regime", self.macro_regime),
        ):
            torch.save(mod.state_dict(), sp_dir / f"{name}_full_dev.pt")

        torch.save(self.graphormer.state_dict(), bdir / "graphormer.pt")
        gate = self.executor.scod_gate
        if gate.is_fitted and gate._mean is not None and gate._precision is not None:
            np.savez(
                bdir / "scod_gate.npz",
                mean=gate._mean,
                precision=gate._precision,
            )
        return bdir

    def load_checkpoint_bundle(self, bundle_dir: Path) -> DayTraderEnsemble:
        """Load trained specialist, Graphormer, and SCOD gate weights from ``bundle_dir``."""
        bdir = Path(bundle_dir)
        sp_dir = bdir / "specialists"
        for name, mod in (
            ("mbo_fusion", self.mbo_fusion),
            ("tlob", self.tlob),
            ("deltalag", self.deltalag),
            ("fredformer", self.fredformer),
            ("sundial_flow", self.sundial_flow),
            ("cgcma", self.cgcma),
            ("macro_regime", self.macro_regime),
        ):
            ckpt_p = sp_dir / f"{name}_full_dev.pt"
            if ckpt_p.exists():
                state = torch.load(ckpt_p, map_location=self.device, weights_only=True)
                mod.load_state_dict(state)
                mod.eval()
        self.macro_regime.freeze_for_upstream()

        g_p = bdir / "graphormer.pt"
        if g_p.exists():
            g_state = torch.load(g_p, map_location=self.device, weights_only=True)
            self.graphormer.load_state_dict(g_state)
            self.graphormer.eval()

        scod_p = bdir / "scod_gate.npz"
        if scod_p.exists():
            npz = np.load(scod_p)
            self.executor.scod_gate._mean = np.asarray(npz["mean"], dtype=np.float64)
            self.executor.scod_gate._precision = np.asarray(npz["precision"], dtype=np.float64)
            self.executor.scod_gate._is_fitted = True
        return self

    def initial_feedback(self) -> PortfolioFeedbackState:
        return PortfolioFeedbackState(
            norm_position=0.0,
            raw_contracts=0,
            unrealized_pnl_bps=0.0,
            working_order_flag=0.0,
            working_order_age_bars=0.0,
            daily_drawdown_pct=0.0,
            time_to_1555_flat_norm=1.0,
            spread_to_vol_ratio=0.25,
        )

    def run_specialists(
        self,
        bundle: FeatureBundle,
        book_snapshot: BookSnapshotContract,
        *,
        news_events: Sequence[dict[str, Any]] | None = None,
        is_oof: bool = False,
    ) -> dict[str, SpecialistOutput]:
        """Run all 7 upstream specialists at the synced 1-minute candle close."""
        ts = bundle.decision_ts_utc

        out_mbo = self.mbo_fusion.predict_output(
            book_snapshot, is_oof=is_oof, device=self.device
        )
        out_tlob = self.tlob.predict_output(
            book_snapshot, is_oof=is_oof, device=self.device
        )
        out_delta = self.deltalag.predict_output(
            bundle.deltalag_panel, ts, is_oof=is_oof, device=self.device
        )
        out_fred = self.fredformer.predict_output(
            torch.as_tensor(bundle.fredformer_input, dtype=self.dtype, device=self.device),
            ts,
            is_oof=is_oof,
        )
        out_sun = self.sundial_flow.predict_output(
            torch.as_tensor(bundle.sundial_input, dtype=self.dtype, device=self.device),
            ts,
            is_oof=is_oof,
        )

        news_embs, dt_sec, valid_mask = pack_cgcma_news_events(
            news_events,
            max_events=self.settings.models.cgcma.max_events,
            news_emb_dim=self.settings.models.cgcma.news_emb_dim,
            device=self.device,
            dtype=self.dtype,
        )
        out_cgcma = self.cgcma.predict_output(
            torch.as_tensor(bundle.cgcma_bars, dtype=self.dtype, device=self.device),
            news_embs,
            dt_sec,
            valid_mask,
            ts,
            is_oof=is_oof,
        )

        macro_in = inject_inventory_into_macro_state(bundle.macro_regime_state, self.feedback)
        out_macro = self.macro_regime.predict_output(
            torch.as_tensor(macro_in, dtype=self.dtype, device=self.device),
            ts,
            is_oof=is_oof,
        )

        outputs = {
            "mbo_fusion": out_mbo,
            "tlob": out_tlob,
            "deltalag": out_delta,
            "fredformer": out_fred,
            "sundial_flow": out_sun,
            "cgcma": out_cgcma,
            "macro_regime": out_macro,
        }
        assert tuple(outputs.keys()) == SPECIALIST_ORDER
        return outputs

    def step_1m_candle_close(
        self,
        es_bars: pd.DataFrame,
        bar_idx: int,
        book_snapshot: BookSnapshotContract,
        feed_health: FeedHealth,
        *,
        spy_close: np.ndarray | None = None,
        zn_close: np.ndarray | None = None,
        jpy_close: np.ndarray | None = None,
        vix: np.ndarray | None = None,
        vix1d: np.ndarray | None = None,
        vix9d: np.ndarray | None = None,
        sector_returns: np.ndarray | None = None,
        stock_panel_raw: np.ndarray | None = None,
        pm_regime: dict[str, Any] | None = None,
        pm_priors: Sequence[dict[str, Any]] | None = None,
        polymarket: dict[str, dict[str, float]] | None = None,
        news_events: Sequence[dict[str, Any]] | None = None,
        execution_market_price: float | None = None,
        execution_spread_ticks: float | None = None,
        deterministic: bool = True,
    ) -> CycleDecisionResult:
        """Execute one full synced 1-minute candle-close pass with portfolio feedback loop."""
        bundle = self.feature_pipeline.assemble_at(
            es_bars,
            bar_idx,
            spy_close=spy_close,
            zn_close=zn_close,
            jpy_close=jpy_close,
            vix=vix,
            vix1d=vix1d,
            vix9d=vix9d,
            sector_returns=sector_returns,
            stock_panel_raw=stock_panel_raw,
            pm_regime=pm_regime,
            pm_priors=pm_priors,
            polymarket=polymarket,
        )
        spec_outputs = self.run_specialists(
            bundle,
            book_snapshot,
            news_events=news_events,
            is_oof=False,
        )
        graph_batch = self.graph_builder.build_single(
            candle_feats=bundle.graphormer_candles,
            book_snapshot=book_snapshot,
            specialist_outputs=spec_outputs,
            portfolio_state=self.feedback,
            device=self.device,
        )

        symbol = self.settings.risk_exec.paper_lock.default_contract
        raw_ticket, stats = self.graphormer.act(
            graph_batch,
            decision_ts_utc=bundle.decision_ts_utc,
            symbol=symbol,
            deterministic=deterministic,
            num_quantiles=self.settings.rl_train.iqn_cvar_ppo.num_quantiles,
            cvar_alpha=self.settings.rl_train.iqn_cvar_ppo.cvar_alpha,
        )

        eff_health = feed_health
        gate = self.executor.scod_gate
        if (
            eff_health.feature_vector is None
            and gate.is_fitted
            and gate._mean is not None
            and bundle.graphormer_candles.ndim == 2
            and gate._mean.shape == (bundle.graphormer_candles.shape[1],)
        ):
            eff_health = FeedHealth(
                quote_age_s=eff_health.quote_age_s,
                bar_age_s=eff_health.bar_age_s,
                feature_vector=bundle.graphormer_candles[-1],
                critical_feed_missing=eff_health.critical_feed_missing,
            )

        mkt_px = (
            float(execution_market_price)
            if execution_market_price is not None
            else float(book_snapshot.mid_price)
        )
        spr_ticks = (
            float(execution_spread_ticks)
            if execution_spread_ticks is not None
            else float(book_snapshot.spread_ticks)
        )
        record, next_fb = self.executor.process_ticket(
            ticket=raw_ticket,
            feed_health=eff_health,
            market_price=mkt_px,
            spread_ticks=spr_ticks,
        )
        self.feedback = next_fb
        return CycleDecisionResult(
            bundle=bundle,
            specialist_outputs=spec_outputs,
            graph_batch=graph_batch,
            raw_ticket=raw_ticket,
            action_stats=stats,
            execution_record=record,
            next_feedback=next_fb,
        )
