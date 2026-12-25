"""Exact 79-node directed Graphormer topology & asymmetric attention mask builder."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch

from dt.common.config import GraphormerCfg
from dt.common.schemas import (
    SPECIALIST_ORDER,
    BookSnapshotContract,
    PortfolioFeedbackState,
    SpecialistOutput,
)

NUM_PAST_CANDLES: int = 60
ACTIVE_CANDLE_IDX: int = 60
BID_WALL_SLICE: slice = slice(61, 66)
ASK_WALL_SLICE: slice = slice(66, 71)
SPECIALIST_SLICE: slice = slice(71, 78)
PORTFOLIO_NODE_IDX: int = 78
TOTAL_NODES: int = 79
DEFAULT_SPECIALIST_SLOT_DIM: int = 128


class EdgeType(IntEnum):
    """Typed directed edges in the 79-node Graphormer Helm."""

    NONE = 0
    CANDLE_CHAIN = 1
    CANDLE_SKIP_5 = 2
    CANDLE_SKIP_15 = 3
    BID_WALL_TO_ACTIVE = 4
    ASK_WALL_TO_ACTIVE = 5
    SPECIALIST_TO_ACTIVE = 6
    PORTFOLIO_TO_ACTIVE = 7
    SELF = 8


class NodeType(IntEnum):
    """Distinct typed node categories for the 79-node Graphormer Helm."""

    HIST_CANDLE = 0
    ACTIVE_CANDLE = 1
    BID_WALL = 2
    ASK_WALL = 3
    SP_MBO_FUSION = 4
    SP_TLOB = 5
    SP_DELTALAG = 6
    SP_FREDFORMER = 7
    SP_SUNDIAL_FLOW = 8
    SP_CGCMA = 9
    SP_MACRO_REGIME = 10
    PORTFOLIO_FEEDBACK = 11


@dataclass(frozen=True)
class GraphTopology:
    """Static structural tensors for the 79-node directed Graphormer."""

    num_nodes: int
    active_candle_idx: int
    bid_wall_start: int
    ask_wall_start: int
    specialist_start: int
    portfolio_idx: int
    adjacency: torch.Tensor  # (N, N) int64 adj[src, dst] = 1 iff directed edge src -> dst
    edge_type_matrix: torch.Tensor  # (N, N) int64 edge_type[dst, src] (query=dst, key=src)
    shortest_path_dist: torch.Tensor  # (N, N) int64 dist[dst, src], unreach=max_spatial_dist+1
    in_degree: torch.Tensor  # (N,) int64
    out_degree: torch.Tensor  # (N,) int64
    node_types: torch.Tensor  # (N,) int64
    attention_mask: torch.Tensor  # (N, N) bool True = ALLOWED to attend, False = MASKED (-inf)


@dataclass(frozen=True)
class GraphBatch:
    """Batched typed inputs for ``GrandOrderGenGraphormer``."""

    candle_feats: torch.Tensor  # (B, past_candles + 1, candle_feat_dim)
    bid_walls: torch.Tensor  # (B, wall_nodes_per_side, wall_feat_dim)
    ask_walls: torch.Tensor  # (B, wall_nodes_per_side, wall_feat_dim)
    specialist_slots: torch.Tensor  # (B, 7, specialist_slot_dim)
    portfolio_vec: torch.Tensor  # (B, portfolio_feat_dim)

    def to(self, device: torch.device | str) -> GraphBatch:
        return GraphBatch(
            candle_feats=self.candle_feats.to(device),
            bid_walls=self.bid_walls.to(device),
            ask_walls=self.ask_walls.to(device),
            specialist_slots=self.specialist_slots.to(device),
            portfolio_vec=self.portfolio_vec.to(device),
        )

    def slice_indices(self, idx: torch.Tensor) -> GraphBatch:
        return GraphBatch(
            candle_feats=self.candle_feats[idx],
            bid_walls=self.bid_walls[idx],
            ask_walls=self.ask_walls[idx],
            specialist_slots=self.specialist_slots[idx],
            portfolio_vec=self.portfolio_vec[idx],
        )

    @property
    def batch_size(self) -> int:
        return int(self.candle_feats.shape[0])

    @staticmethod
    def concat(batches: Sequence[GraphBatch]) -> GraphBatch:
        return GraphBatch(
            candle_feats=torch.cat([b.candle_feats for b in batches], dim=0),
            bid_walls=torch.cat([b.bid_walls for b in batches], dim=0),
            ask_walls=torch.cat([b.ask_walls for b in batches], dim=0),
            specialist_slots=torch.cat([b.specialist_slots for b in batches], dim=0),
            portfolio_vec=torch.cat([b.portfolio_vec for b in batches], dim=0),
        )


def pack_specialist_output(
    out: SpecialistOutput | None,
    slot_dim: int = DEFAULT_SPECIALIST_SLOT_DIM,
) -> np.ndarray:
    """Pack a specialist's ``[scalar_vec || latent]`` into a fixed-size float32 slot."""
    buf = np.zeros(slot_dim, dtype=np.float32)
    if out is None:
        return buf
    parts = [
        np.asarray(out.scalar_vec, dtype=np.float32).reshape(-1),
        np.asarray(out.latent, dtype=np.float32).reshape(-1),
    ]
    vec = np.concatenate(parts) if any(p.size > 0 for p in parts) else np.zeros(0, dtype=np.float32)
    n = min(vec.size, slot_dim)
    if n > 0:
        buf[:n] = np.nan_to_num(vec[:n], nan=0.0, posinf=0.0, neginf=0.0)
    return buf


def build_graph_topology(cfg: GraphormerCfg) -> GraphTopology:
    """Construct the exact 79-node directed causal + live-edge Graphormer topology."""
    n_candles = cfg.past_candles + 1  # 61 (0..60)
    active_idx = cfg.past_candles  # 60
    bid_start = n_candles  # 61
    ask_start = bid_start + cfg.wall_nodes_per_side  # 66
    sp_start = ask_start + cfg.wall_nodes_per_side  # 71
    n_specialists = cfg.specialist_nodes - 1  # 7 specialists + 1 portfolio feedback = 8
    portfolio_idx = sp_start + n_specialists  # 78
    num_nodes = portfolio_idx + 1  # 79

    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.long)
    edge_type = torch.zeros((num_nodes, num_nodes), dtype=torch.long)

    # Self-loops in edge_type (not counted in adjacency degree)
    for i in range(num_nodes):
        edge_type[i, i] = int(EdgeType.SELF)

    # 1. Causal candle chain C_{k-1} -> C_k (never backward!)
    for k in range(1, n_candles):
        adj[k - 1, k] = 1
        edge_type[k, k - 1] = int(EdgeType.CANDLE_CHAIN)

    # 2. Multi-scale causal skip edges C_{k-s} -> C_k (skip_strides = [5, 15])
    for stride in cfg.skip_strides:
        etype = (
            EdgeType.CANDLE_SKIP_5
            if stride == 5
            else EdgeType.CANDLE_SKIP_15
        )
        for k in range(stride, n_candles):
            adj[k - stride, k] = 1
            edge_type[k, k - stride] = int(etype)

    # 3. Live Bid wall nodes -> active decision candle C_t ONLY
    for w in range(bid_start, ask_start):
        adj[w, active_idx] = 1
        edge_type[active_idx, w] = int(EdgeType.BID_WALL_TO_ACTIVE)

    # 4. Live Ask wall nodes -> active decision candle C_t ONLY
    for w in range(ask_start, sp_start):
        adj[w, active_idx] = 1
        edge_type[active_idx, w] = int(EdgeType.ASK_WALL_TO_ACTIVE)

    # 5. Specialist nodes -> active decision candle C_t ONLY
    for sp in range(sp_start, portfolio_idx):
        adj[sp, active_idx] = 1
        edge_type[active_idx, sp] = int(EdgeType.SPECIALIST_TO_ACTIVE)

    # 6. Portfolio feedback node -> active decision candle C_t ONLY
    adj[portfolio_idx, active_idx] = 1
    edge_type[active_idx, portfolio_idx] = int(EdgeType.PORTFOLIO_TO_ACTIVE)

    # In-degree / out-degree centrality
    out_degree = adj.sum(dim=1)
    in_degree = adj.sum(dim=0)

    # Shortest-path directed distance dist[dst, src] via BFS from each src
    unreachable = cfg.max_spatial_dist + 1
    spd = torch.full((num_nodes, num_nodes), unreachable, dtype=torch.long)
    adj_list: list[list[int]] = [
        [dst for dst in range(num_nodes) if int(adj[src, dst].item()) == 1]
        for src in range(num_nodes)
    ]
    for src in range(num_nodes):
        spd[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            du = int(spd[u, src].item())
            if du >= cfg.max_spatial_dist:
                continue
            for v in adj_list[u]:
                if int(spd[v, src].item()) == unreachable:
                    spd[v, src] = du + 1
                    q.append(v)

    # Node type assignments
    node_types = torch.zeros(num_nodes, dtype=torch.long)
    node_types[:active_idx] = int(NodeType.HIST_CANDLE)
    node_types[active_idx] = int(NodeType.ACTIVE_CANDLE)
    node_types[bid_start:ask_start] = int(NodeType.BID_WALL)
    node_types[ask_start:sp_start] = int(NodeType.ASK_WALL)
    for idx in range(n_specialists):
        sp_type = min(int(NodeType.SP_MBO_FUSION) + idx, int(NodeType.SP_MACRO_REGIME))
        node_types[sp_start + idx] = sp_type
    node_types[portfolio_idx] = int(NodeType.PORTFOLIO_FEEDBACK)

    # CRITICAL ASYMMETRIC ATTENTION MASK:
    # - Historical candles 0..59: ONLY attend causally to candles 0..k (strictly masked against
    #   future candles, live wall nodes 61..70, and specialist/portfolio nodes 71..78).
    # - Active decision candle C_t (node 60): attends to ALL nodes 0..78.
    # - Leaf live wall & specialist/portfolio nodes (61..78): self-attention only so they never
    #   leak across historical context.
    attn_mask = torch.zeros((num_nodes, num_nodes), dtype=torch.bool)
    for k in range(active_idx):
        attn_mask[k, : k + 1] = True
    attn_mask[active_idx, :] = True
    for leaf in range(bid_start, num_nodes):
        attn_mask[leaf, leaf] = True

    return GraphTopology(
        num_nodes=num_nodes,
        active_candle_idx=active_idx,
        bid_wall_start=bid_start,
        ask_wall_start=ask_start,
        specialist_start=sp_start,
        portfolio_idx=portfolio_idx,
        adjacency=adj,
        edge_type_matrix=edge_type,
        shortest_path_dist=spd,
        in_degree=in_degree,
        out_degree=out_degree,
        node_types=node_types,
        attention_mask=attn_mask,
    )


class GraphBuilder:
    """Assemble ``GraphBatch`` from candles, book snapshot, specialists, and portfolio state."""

    def __init__(
        self,
        cfg: GraphormerCfg | None = None,
        specialist_slot_dim: int = DEFAULT_SPECIALIST_SLOT_DIM,
    ) -> None:
        self.cfg = cfg or GraphormerCfg(
            past_candles=60,
            wall_nodes_per_side=5,
            specialist_nodes=8,
            candle_feat_dim=48,
            wall_feat_dim=8,
            portfolio_feat_dim=7,
            d_model=128,
            n_heads=8,
            n_layers=4,
            max_spatial_dist=16,
            skip_strides=[5, 15],
            num_modes=6,
            max_contracts=5,
            max_limit_offset_ticks=4,
            num_brackets=4,
            dropout=0.1,
        )
        self.specialist_slot_dim = specialist_slot_dim
        self.topology = build_graph_topology(self.cfg)

    def build_single(
        self,
        candle_feats: np.ndarray,
        book_snapshot: BookSnapshotContract,
        specialist_outputs: Mapping[str, SpecialistOutput],
        portfolio_state: PortfolioFeedbackState,
        device: torch.device | str = "cpu",
    ) -> GraphBatch:
        """Build a batch-size-1 ``GraphBatch`` from live or replayed structured contracts."""
        expected_candles = self.cfg.past_candles + 1
        c_arr = np.asarray(candle_feats, dtype=np.float32)
        if c_arr.shape != (expected_candles, self.cfg.candle_feat_dim):
            raise ValueError(
                f"Expected candle_feats shape ({expected_candles}, {self.cfg.candle_feat_dim}), "
                f"got {c_arr.shape}"
            )

        bid_w = np.asarray(book_snapshot.bid_walls, dtype=np.float32)
        ask_w = np.asarray(book_snapshot.ask_walls, dtype=np.float32)
        expected_wall = (self.cfg.wall_nodes_per_side, self.cfg.wall_feat_dim)
        if bid_w.shape != expected_wall or ask_w.shape != expected_wall:
            raise ValueError(
                f"Expected wall shapes {expected_wall}, got bid={bid_w.shape}, ask={ask_w.shape}"
            )

        sp_slots = np.stack(
            [
                pack_specialist_output(specialist_outputs.get(name), self.specialist_slot_dim)
                for name in SPECIALIST_ORDER
            ],
            axis=0,
        )  # (7, specialist_slot_dim)

        p_vec = np.asarray(portfolio_state.to_vector(), dtype=np.float32)
        if p_vec.shape != (self.cfg.portfolio_feat_dim,):
            raise ValueError(
                f"Expected portfolio_vec shape ({self.cfg.portfolio_feat_dim},), got {p_vec.shape}"
            )

        return GraphBatch(
            candle_feats=torch.from_numpy(c_arr).unsqueeze(0).to(device),
            bid_walls=torch.from_numpy(bid_w).unsqueeze(0).to(device),
            ask_walls=torch.from_numpy(ask_w).unsqueeze(0).to(device),
            specialist_slots=torch.from_numpy(sp_slots).unsqueeze(0).to(device),
            portfolio_vec=torch.from_numpy(p_vec).unsqueeze(0).to(device),
        )
