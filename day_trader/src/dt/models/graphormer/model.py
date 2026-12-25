"""Grand Order Gen Graphormer (~79-Node Helm) with Full Order Ticket Policy & IQN Critic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from dt.common.config import GraphormerCfg
from dt.common.schemas import SPECIALIST_ORDER, OrderMode, OrderTicket
from dt.models.graphormer.graph_builder import (
    DEFAULT_SPECIALIST_SLOT_DIM,
    EdgeType,
    GraphBatch,
    NodeType,
    build_graph_topology,
)

DEFAULT_BRACKET_GRID_TICKS: tuple[tuple[int, int], ...] = (
    (4, 6),
    (6, 10),
    (8, 14),
    (12, 20),
)


@dataclass(frozen=True)
class GraphormerOutput:
    """Policy logits, IQN distributional critic outputs, and active/node embeddings."""

    mode_logits: torch.Tensor  # (B, 6)
    contracts_logits: torch.Tensor  # (B, max_contracts)
    offset_logits: torch.Tensor  # (B, max_limit_offset_ticks + 1)
    bracket_logits: torch.Tensor  # (B, num_brackets)
    expected_edge_usd: torch.Tensor  # (B,)
    quantiles: torch.Tensor  # (B, K) sampled tau in (0, 1)
    quantile_values: torch.Tensor  # (B, K) distributional return estimates Z_tau(s_t)
    active_embedding: torch.Tensor  # (B, d_model) active decision candle C_t representation
    node_embeddings: torch.Tensor | None = None  # (B, 79, d_model) when requested


@dataclass(frozen=True)
class ActionStats:
    """Factorized action indices, log-prob, entropy, and distributional value statistics."""

    mode_idx: int
    contracts_idx: int  # 0-based index -> contracts = contracts_idx + 1
    offset_idx: int
    bracket_idx: int
    log_prob: torch.Tensor  # scalar tensor
    entropy: torch.Tensor  # scalar tensor
    mean_value: torch.Tensor  # scalar tensor
    cvar_95_value: torch.Tensor  # scalar tensor
    quantile_values: torch.Tensor  # (K,)


class GraphormerLayer(nn.Module):
    """Pre-LN Multi-Head Attention layer with Graphormer spatial/edge biases & asymmetric mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_spatial_dist: int,
        num_edge_types: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Graphormer structural attention biases
        self.spatial_pos_bias = nn.Embedding(max_spatial_dist + 2, n_heads)
        self.edge_type_bias = nn.Embedding(num_edge_types, n_heads)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        shortest_path_dist: torch.Tensor,
        edge_type_matrix: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply masked Graphormer attention + FFN to ``x`` of shape ``(B, N, d_model)``."""
        bsz, num_nodes, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, num_nodes, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, H, N, N)

        # Add shortest-path distance bias b_{phi(i, j)} and typed edge bias e_{type(i, j)}
        sp_bias = self.spatial_pos_bias(shortest_path_dist).permute(2, 0, 1).unsqueeze(0)
        ed_bias = self.edge_type_bias(edge_type_matrix).permute(2, 0, 1).unsqueeze(0)
        logits = logits + sp_bias + ed_bias

        # Enforce strict asymmetric attention mask
        logits = logits.masked_fill(~attention_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = self.attn_drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, num_nodes, self.d_model)
        x = x + self.resid_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class IQNCriticHead(nn.Module):
    """Implicit Quantile Network (Dabney et al., 2018) distributional critic head."""

    def __init__(self, d_model: int, n_cos: int = 64) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_cos = n_cos
        self.register_buffer(
            "pis",
            torch.arange(1, n_cos + 1, dtype=torch.float32) * math.pi,
        )
        self.cos_proj = nn.Linear(n_cos, d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, state_emb: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
        """Evaluate distributional return quantiles ``Z_tau(s)`` of shape ``(B, K)``.

        Args:
            state_emb: ``(B, d_model)`` active candle embedding.
            quantiles: ``(B, K)`` quantile fractions in ``(0, 1)``.
        """
        # cos(pi * i * tau): (B, K, n_cos)
        cos_feats = torch.cos(quantiles.unsqueeze(-1) * self.pis.to(state_emb.dtype))
        phi_tau = F.relu(self.cos_proj(cos_feats))  # (B, K, d_model)
        fused = state_emb.unsqueeze(1) * phi_tau  # Hadamard interaction
        return self.head(fused).squeeze(-1)  # (B, K)


class GrandOrderGenGraphormer(nn.Module):
    """79-node Graphormer Helm emitting Full Order Tickets + IQN distributional CVaR values."""

    def __init__(
        self,
        cfg: GraphormerCfg | None = None,
        bracket_grid_ticks: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
        specialist_slot_dim: int = DEFAULT_SPECIALIST_SLOT_DIM,
    ) -> None:
        super().__init__()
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
        self.bracket_grid_ticks = tuple(bracket_grid_ticks or DEFAULT_BRACKET_GRID_TICKS)
        if len(self.bracket_grid_ticks) != self.cfg.num_brackets:
            raise ValueError(
                f"bracket_grid_ticks length ({len(self.bracket_grid_ticks)}) != "
                f"cfg.num_brackets ({self.cfg.num_brackets})"
            )
        self.specialist_slot_dim = specialist_slot_dim

        topo = build_graph_topology(self.cfg)
        self.num_nodes = topo.num_nodes
        self.active_candle_idx = topo.active_candle_idx
        self.register_buffer("shortest_path_dist", topo.shortest_path_dist)
        self.register_buffer("edge_type_matrix", topo.edge_type_matrix)
        self.register_buffer("in_degree", topo.in_degree)
        self.register_buffer("out_degree", topo.out_degree)
        self.register_buffer("node_types", topo.node_types)
        self.register_buffer("attention_mask", topo.attention_mask)

        # Typed node input projectors
        self.candle_proj = nn.Linear(self.cfg.candle_feat_dim, self.cfg.d_model)
        self.bid_wall_proj = nn.Linear(self.cfg.wall_feat_dim, self.cfg.d_model)
        self.ask_wall_proj = nn.Linear(self.cfg.wall_feat_dim, self.cfg.d_model)
        self.specialist_projs = nn.ModuleList(
            [
                nn.Linear(specialist_slot_dim, self.cfg.d_model)
                for _ in range(len(SPECIALIST_ORDER))
            ]
        )
        self.portfolio_proj = nn.Linear(self.cfg.portfolio_feat_dim, self.cfg.d_model)

        # Graphormer node-type + centrality (in-degree / out-degree) embeddings
        max_deg = int(max(topo.in_degree.max().item(), topo.out_degree.max().item())) + 2
        self.node_type_emb = nn.Embedding(len(NodeType), self.cfg.d_model)
        self.in_degree_emb = nn.Embedding(max_deg, self.cfg.d_model)
        self.out_degree_emb = nn.Embedding(max_deg, self.cfg.d_model)
        self.candle_pos_emb = nn.Parameter(
            torch.randn(1, self.cfg.past_candles + 1, self.cfg.d_model) * 0.02
        )

        self.layers = nn.ModuleList(
            [
                GraphormerLayer(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    max_spatial_dist=self.cfg.max_spatial_dist,
                    num_edge_types=len(EdgeType),
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.cfg.d_model)

        # Policy heads pooled from active decision candle C_t (node 60)
        self.mode_head = nn.Linear(self.cfg.d_model, self.cfg.num_modes)
        self.contracts_head = nn.Linear(self.cfg.d_model, self.cfg.max_contracts)
        self.offset_head = nn.Linear(self.cfg.d_model, self.cfg.max_limit_offset_ticks + 1)
        self.bracket_head = nn.Linear(self.cfg.d_model, self.cfg.num_brackets)
        self.expected_edge_head = nn.Linear(self.cfg.d_model, 1)

        # Distributional IQN critic head
        self.iqn_critic = IQNCriticHead(d_model=self.cfg.d_model, n_cos=64)

    def _embed_nodes(self, batch: GraphBatch) -> torch.Tensor:
        """Project all 79 typed nodes into ``(B, 79, d_model)`` + centrality/type encodings."""
        h_candles = self.candle_proj(batch.candle_feats) + self.candle_pos_emb
        h_bid = self.bid_wall_proj(batch.bid_walls)
        h_ask = self.ask_wall_proj(batch.ask_walls)

        sp_embs = [
            proj(batch.specialist_slots[:, idx, :])
            for idx, proj in enumerate(self.specialist_projs)
        ]
        h_specialists = torch.stack(sp_embs, dim=1)  # (B, 7, d_model)
        h_portfolio = self.portfolio_proj(batch.portfolio_vec).unsqueeze(1)  # (B, 1, d_model)

        nodes = torch.cat((h_candles, h_bid, h_ask, h_specialists, h_portfolio), dim=1)
        structural = (
            self.node_type_emb(self.node_types)
            + self.in_degree_emb(self.in_degree)
            + self.out_degree_emb(self.out_degree)
        ).unsqueeze(0)
        return nodes + structural

    def forward(
        self,
        batch: GraphBatch,
        quantiles: torch.Tensor | None = None,
        num_quantiles: int = 32,
        return_node_embeddings: bool = False,
    ) -> GraphormerOutput:
        """Run Graphormer layers with asymmetric mask and emit policy + IQN quantile outputs."""
        x = self._embed_nodes(batch)
        for layer in self.layers:
            x = layer(
                x,
                shortest_path_dist=self.shortest_path_dist,
                edge_type_matrix=self.edge_type_matrix,
                attention_mask=self.attention_mask,
            )
        x = self.final_norm(x)
        active = x[:, self.active_candle_idx, :]  # (B, d_model)

        mode_logits = self.mode_head(active)
        contracts_logits = self.contracts_head(active)
        offset_logits = self.offset_head(active)
        bracket_logits = self.bracket_head(active)
        expected_edge = self.expected_edge_head(active).squeeze(-1)

        bsz = active.shape[0]
        if quantiles is None:
            # Uniform stratified quantiles in (0, 1) during eval, random uniform during train
            if self.training:
                quantiles = torch.rand(
                    (bsz, num_quantiles), device=active.device, dtype=active.dtype
                ).clamp(1e-4, 1.0 - 1e-4)
            else:
                grid = (
                    torch.arange(num_quantiles, device=active.device, dtype=active.dtype) + 0.5
                ) / float(num_quantiles)
                quantiles = grid.unsqueeze(0).expand(bsz, -1)

        q_vals = self.iqn_critic(active, quantiles)
        return GraphormerOutput(
            mode_logits=mode_logits,
            contracts_logits=contracts_logits,
            offset_logits=offset_logits,
            bracket_logits=bracket_logits,
            expected_edge_usd=expected_edge,
            quantiles=quantiles,
            quantile_values=q_vals,
            active_embedding=active,
            node_embeddings=x if return_node_embeddings else None,
        )

    def evaluate_actions(
        self,
        batch: GraphBatch,
        mode_actions: torch.Tensor,
        contracts_actions: torch.Tensor,
        offset_actions: torch.Tensor,
        bracket_actions: torch.Tensor,
        quantiles: torch.Tensor | None = None,
        num_quantiles: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, GraphormerOutput]:
        """Evaluate factorized log-prob, entropy, and IQN quantiles for PPO updates."""
        out = self.forward(batch, quantiles=quantiles, num_quantiles=num_quantiles)
        d_mode = Categorical(logits=out.mode_logits)
        d_contracts = Categorical(logits=out.contracts_logits)
        d_offset = Categorical(logits=out.offset_logits)
        d_bracket = Categorical(logits=out.bracket_logits)

        log_prob = (
            d_mode.log_prob(mode_actions)
            + d_contracts.log_prob(contracts_actions)
            + d_offset.log_prob(offset_actions)
            + d_bracket.log_prob(bracket_actions)
        )
        entropy = (
            d_mode.entropy()
            + d_contracts.entropy()
            + d_offset.entropy()
            + d_bracket.entropy()
        )
        return log_prob, entropy, out.quantile_values, out.quantiles, out

    @torch.no_grad()
    def act(
        self,
        batch: GraphBatch,
        decision_ts_utc: datetime,
        symbol: str = "MES",
        deterministic: bool = False,
        num_quantiles: int = 32,
        cvar_alpha: float = 0.05,
    ) -> tuple[OrderTicket, ActionStats]:
        """Sample or take argmax Full Order Ticket + distributional IQN CVaR stats."""
        if batch.batch_size != 1:
            raise ValueError(f"act() expects batch_size=1, got {batch.batch_size}")
        was_training = self.training
        self.eval()
        try:
            out = self.forward(batch, num_quantiles=num_quantiles)
            d_mode = Categorical(logits=out.mode_logits[0])
            d_contracts = Categorical(logits=out.contracts_logits[0])
            d_offset = Categorical(logits=out.offset_logits[0])
            d_bracket = Categorical(logits=out.bracket_logits[0])

            if deterministic:
                m_act = out.mode_logits[0].argmax()
                c_act = out.contracts_logits[0].argmax()
                o_act = out.offset_logits[0].argmax()
                b_act = out.bracket_logits[0].argmax()
            else:
                m_act = d_mode.sample()
                c_act = d_contracts.sample()
                o_act = d_offset.sample()
                b_act = d_bracket.sample()

            log_prob = (
                d_mode.log_prob(m_act)
                + d_contracts.log_prob(c_act)
                + d_offset.log_prob(o_act)
                + d_bracket.log_prob(b_act)
            )
            entropy = (
                d_mode.entropy()
                + d_contracts.entropy()
                + d_offset.entropy()
                + d_bracket.entropy()
            )

            q_vals = out.quantile_values[0]
            mean_val = q_vals.mean()
            k_tail = max(1, int(math.ceil(cvar_alpha * q_vals.shape[0])))
            cvar_val = torch.topk(q_vals, k=k_tail, largest=False).values.mean()

            mode = OrderMode(int(m_act.item()))
            contracts_idx = int(c_act.item())
            offset_ticks = int(o_act.item())
            bracket_idx = int(b_act.item())
            stop_ticks, target_ticks = self.bracket_grid_ticks[bracket_idx]
            contracts = 0 if mode in (OrderMode.HOLD, OrderMode.FLATTEN) else contracts_idx + 1

            ticket = OrderTicket(
                decision_ts_utc=decision_ts_utc,
                symbol=symbol,
                mode=mode,
                contracts=contracts,
                limit_offset_ticks=offset_ticks,
                bracket_idx=bracket_idx,
                stop_ticks=stop_ticks,
                target_ticks=target_ticks,
                expected_edge_usd=float(out.expected_edge_usd[0].item()),
                cvar_95_usd=float(cvar_val.item()),
                reason="graphormer_policy",
            )
            stats = ActionStats(
                mode_idx=int(m_act.item()),
                contracts_idx=contracts_idx,
                offset_idx=offset_ticks,
                bracket_idx=bracket_idx,
                log_prob=log_prob,
                entropy=entropy,
                mean_value=mean_val,
                cvar_95_value=cvar_val,
                quantile_values=q_vals,
            )
            return ticket, stats
        finally:
            if was_training:
                self.train()
