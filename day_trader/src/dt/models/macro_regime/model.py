"""#10 MacroHFT: 6 FiLM-Modulated Regime Critics + 10k Episodic Flash-Crash Memory."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import MacroRegimeCfg
from dt.common.schemas import SpecialistOutput

REGIME_NAMES: tuple[str, ...] = (
    "low_vol_trend",
    "low_vol_mean_revert",
    "med_vol_trend",
    "med_vol_mean_revert",
    "high_vol_trend",
    "high_vol_mean_revert",
)


@dataclass(frozen=True)
class MacroRegimeForward:
    """Outputs of a MacroRegimeHft forward pass."""

    q_values: torch.Tensor  # (B, n_actions) regime-mixed + crash-memory blended Q-values
    regime_weights: torch.Tensor  # (B, num_regimes) softmax gating weights
    subagent_q_values: torch.Tensor  # (B, num_regimes, n_actions) per-regime critic outputs
    crash_memory_similarity: torch.Tensor  # (B,) cosine similarity in [0, 1]
    memory_q_values: torch.Tensor  # (B, n_actions) k-NN tail-risk Q estimate
    latent: torch.Tensor  # (B, latent_dim)
    memory_key: torch.Tensor  # (B, memory_key_dim) L2-normalized key


class EpisodicCrashMemory(nn.Module):
    """Fixed-capacity L2-normalized episodic key-value buffer for flash-crash recall."""

    def __init__(
        self,
        capacity: int = 10000,
        key_dim: int = 32,
        n_actions: int = 3,
        top_k: int = 16,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        self.key_dim = key_dim
        self.n_actions = n_actions
        self.top_k = top_k

        self.register_buffer("keys", torch.zeros(capacity, key_dim, dtype=torch.float32))
        self.register_buffer("values", torch.zeros(capacity, n_actions, dtype=torch.float32))
        self.register_buffer("severities", torch.zeros(capacity, dtype=torch.float32))
        self.register_buffer("_size", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_ptr", torch.tensor(0, dtype=torch.long))

    @property
    def size(self) -> int:
        return int(self._size.item())

    @torch.no_grad()
    def add(
        self,
        keys: torch.Tensor,
        q_values: torch.Tensor,
        tail_severity: torch.Tensor | None = None,
    ) -> None:
        """Insert normalized key-value pairs into the FIFO episodic memory."""
        if keys.ndim == 1:
            keys = keys.unsqueeze(0)
            q_values = q_values.unsqueeze(0)
            if tail_severity is not None and tail_severity.ndim == 0:
                tail_severity = tail_severity.unsqueeze(0)
        n = keys.shape[0]
        if n == 0:
            return
        k_norm = F.normalize(keys.detach().to(self.keys.device, dtype=torch.float32), dim=-1)
        vals = q_values.detach().to(self.values.device, dtype=torch.float32)
        if tail_severity is None:
            sev = torch.zeros(n, device=self.severities.device, dtype=torch.float32)
        else:
            sev = tail_severity.detach().to(self.severities.device, dtype=torch.float32)

        ptr = int(self._ptr.item())
        if n >= self.capacity:
            self.keys.copy_(k_norm[-self.capacity :])
            self.values.copy_(vals[-self.capacity :])
            self.severities.copy_(sev[-self.capacity :])
            self._ptr.fill_(0)
            self._size.fill_(self.capacity)
            return

        end = ptr + n
        if end <= self.capacity:
            self.keys[ptr:end] = k_norm
            self.values[ptr:end] = vals
            self.severities[ptr:end] = sev
        else:
            first = self.capacity - ptr
            rem = n - first
            self.keys[ptr:] = k_norm[:first]
            self.values[ptr:] = vals[:first]
            self.severities[ptr:] = sev[:first]
            self.keys[:rem] = k_norm[first:]
            self.values[:rem] = vals[first:]
            self.severities[:rem] = sev[first:]

        self._ptr.fill_(end % self.capacity)
        self._size.fill_(min(self.capacity, int(self._size.item()) + n))

    def query(
        self, query_keys: torch.Tensor, top_k: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query top-k nearest historical episodes by L2-normalized cosine similarity.

        Returns:
            ``(similarity (B,) in [0, 1], knn_q (B, n_actions), knn_severity (B,))``.
        """
        bsz = query_keys.shape[0]
        device = query_keys.device
        dtype = query_keys.dtype
        cur_size = self.size
        if cur_size == 0:
            return (
                torch.zeros(bsz, device=device, dtype=dtype),
                torch.zeros((bsz, self.n_actions), device=device, dtype=dtype),
                torch.zeros(bsz, device=device, dtype=dtype),
            )

        q_norm = F.normalize(query_keys, p=2, dim=-1, eps=1e-8)
        mem_k = self.keys[:cur_size].to(device=device, dtype=dtype)
        mem_v = self.values[:cur_size].to(device=device, dtype=dtype)
        mem_s = self.severities[:cur_size].to(device=device, dtype=dtype)

        # Cosine similarity in [-1, 1]: (B, cur_size)
        cos_sim = torch.matmul(q_norm, mem_k.T)
        k = min(top_k or self.top_k, cur_size)
        top_sim, top_idx = torch.topk(cos_sim, k=k, dim=-1, largest=True)

        # Softmax weights over top-k similarities (temperature 0.1 sharpens near-exact matches)
        weights = F.softmax(top_sim * 10.0, dim=-1)  # (B, k)
        gathered_v = mem_v[top_idx]  # (B, k, n_actions)
        gathered_s = mem_s[top_idx]  # (B, k)

        knn_q = (weights.unsqueeze(-1) * gathered_v).sum(dim=1)
        knn_sev = (weights * gathered_s).sum(dim=1)
        # Map peak cosine similarity to [0, 1] (0 for orthogonal/opposite, 1 for exact match)
        crash_similarity = top_sim[:, 0].clamp(0.0, 1.0)
        return crash_similarity, knn_q, knn_sev


class FiLMSubAgentCritic(nn.Module):
    """Single regime-specialized critic modulated via Feature-wise Linear Modulation (FiLM)."""

    def __init__(self, state_dim: int, hidden_dim: int, n_actions: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.q_head = nn.Linear(hidden_dim, n_actions)

    def forward(
        self,
        state: torch.Tensor,
        film_gamma: torch.Tensor,
        film_beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run FiLM-modulated forward pass returning ``(q_values, hidden_feat)``."""
        h = F.silu(self.norm1(self.fc1(state)))
        h = (1.0 + film_gamma) * h + film_beta
        h = F.silu(self.norm2(self.fc2(h)))
        return self.q_head(h), h


class MacroRegimeHft(nn.Module):
    """#10 MacroHFT upstream frozen regime router & flash-crash episodic memory."""

    def __init__(self, cfg: MacroRegimeCfg | None = None, n_actions: int = 3) -> None:
        super().__init__()
        self.cfg = cfg or MacroRegimeCfg(
            num_regimes=6,
            state_dim=24,
            hidden_dim=64,
            memory_capacity=10000,
            memory_key_dim=32,
            top_k_neighbors=16,
            latent_dim=32,
        )
        self.n_actions = n_actions
        self.is_frozen: bool = False

        # Hypernetwork router: maps state -> regime logits + FiLM (gamma, beta) per regime
        self.router_trunk = nn.Sequential(
            nn.Linear(self.cfg.state_dim, self.cfg.hidden_dim),
            nn.LayerNorm(self.cfg.hidden_dim),
            nn.SiLU(),
        )
        self.regime_gate = nn.Linear(self.cfg.hidden_dim, self.cfg.num_regimes)
        self.film_hypernet = nn.Linear(
            self.cfg.hidden_dim,
            self.cfg.num_regimes * 2 * self.cfg.hidden_dim,
        )

        # 6 regime-specialized FiLM sub-agent critics
        self.subagents = nn.ModuleList(
            [
                FiLMSubAgentCritic(
                    state_dim=self.cfg.state_dim,
                    hidden_dim=self.cfg.hidden_dim,
                    n_actions=self.n_actions,
                )
                for _ in range(self.cfg.num_regimes)
            ]
        )

        # Key encoder + 10k episodic crash memory
        self.key_encoder = nn.Sequential(
            nn.Linear(self.cfg.state_dim, self.cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden_dim, self.cfg.memory_key_dim),
        )
        self.crash_memory = EpisodicCrashMemory(
            capacity=self.cfg.memory_capacity,
            key_dim=self.cfg.memory_key_dim,
            n_actions=self.n_actions,
            top_k=self.cfg.top_k_neighbors,
        )
        self.memory_blend_logit = nn.Parameter(torch.tensor(0.0))

        self.latent_head = nn.Sequential(
            nn.Linear(
                self.cfg.hidden_dim + self.cfg.num_regimes + self.n_actions + 1,
                self.cfg.latent_dim,
            ),
            nn.GELU(),
            nn.LayerNorm(self.cfg.latent_dim),
        )

    def forward(self, state: torch.Tensor) -> MacroRegimeForward:
        """Compute 6-regime FiLM mixed Q-values and episodic flash-crash recall."""
        if state.ndim != 2 or state.shape[-1] != self.cfg.state_dim:
            raise ValueError(
                f"Expected state shape (B, {self.cfg.state_dim}), got {tuple(state.shape)}"
            )
        bsz = state.shape[0]
        r_hidden = self.router_trunk(state)
        regime_logits = self.regime_gate(r_hidden)
        regime_weights = F.softmax(regime_logits, dim=-1)  # (B, R)

        film_params = self.film_hypernet(r_hidden).reshape(
            bsz, self.cfg.num_regimes, 2, self.cfg.hidden_dim
        )
        sub_qs: list[torch.Tensor] = []
        sub_hs: list[torch.Tensor] = []
        for idx, subagent in enumerate(self.subagents):
            gamma = film_params[:, idx, 0, :]
            beta = film_params[:, idx, 1, :]
            q_r, h_r = subagent(state, gamma, beta)
            sub_qs.append(q_r)
            sub_hs.append(h_r)

        subagent_q = torch.stack(sub_qs, dim=1)  # (B, R, n_actions)
        subagent_h = torch.stack(sub_hs, dim=1)  # (B, R, hidden_dim)

        q_mixed = (regime_weights.unsqueeze(-1) * subagent_q).sum(dim=1)  # (B, n_actions)
        h_mixed = (regime_weights.unsqueeze(-1) * subagent_h).sum(dim=1)  # (B, hidden_dim)

        mem_key = F.normalize(self.key_encoder(state), p=2, dim=-1, eps=1e-8)
        crash_sim, memory_q, _ = self.crash_memory.query(mem_key)

        blend = torch.sigmoid(self.memory_blend_logit) * crash_sim.unsqueeze(-1)
        q_final = (1.0 - blend) * q_mixed + blend * memory_q

        latent_in = torch.cat(
            (h_mixed, regime_weights, q_final, crash_sim.unsqueeze(-1)),
            dim=-1,
        )
        latent = self.latent_head(latent_in)

        return MacroRegimeForward(
            q_values=q_final,
            regime_weights=regime_weights,
            subagent_q_values=subagent_q,
            crash_memory_similarity=crash_sim,
            memory_q_values=memory_q,
            latent=latent,
            memory_key=mem_key,
        )

    def offline_train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        td_targets: torch.Tensor,
        regime_labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        router_loss_weight: float = 0.25,
    ) -> dict[str, float]:
        """Run one offline training step over labeled regime transitions."""
        if self.is_frozen:
            raise RuntimeError("MacroRegimeHft is frozen for upstream inference; cannot train")
        self.train()
        optimizer.zero_grad(set_to_none=True)

        out = self.forward(states)
        act_idx = actions.long().unsqueeze(-1)  # (B, 1)

        # Mixed Q regression loss
        q_taken = out.q_values.gather(1, act_idx).squeeze(-1)
        q_loss = F.smooth_l1_loss(q_taken, td_targets)

        # Per-regime specialist critic loss on its assigned regime label
        reg_idx = regime_labels.long()
        batch_arange = torch.arange(states.shape[0], device=states.device)
        spec_q_taken = out.subagent_q_values[batch_arange, reg_idx, actions.long()]
        spec_loss = F.smooth_l1_loss(spec_q_taken, td_targets)

        # Router regime classification loss
        r_hidden = self.router_trunk(states)
        router_logits = self.regime_gate(r_hidden)
        router_loss = F.cross_entropy(router_logits, reg_idx)

        total_loss = q_loss + spec_loss + router_loss_weight * router_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()

        return {
            "total_loss": float(total_loss.detach().cpu().item()),
            "q_loss": float(q_loss.detach().cpu().item()),
            "spec_loss": float(spec_loss.detach().cpu().item()),
            "router_loss": float(router_loss.detach().cpu().item()),
        }

    def freeze_for_upstream(self) -> MacroRegimeHft:
        """Freeze all weights and switch to eval mode for upstream Graphormer feeding."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.is_frozen = True
        return self

    @torch.no_grad()
    def predict_output(
        self,
        state: torch.Tensor,
        decision_ts_utc: datetime,
        is_oof: bool = True,
    ) -> SpecialistOutput:
        """Emit standardized ``SpecialistOutput`` for a single state ``(24,)`` or ``(1, 24)``."""
        was_training = self.training
        self.eval()
        try:
            inp = state.unsqueeze(0) if state.ndim == 1 else state
            if inp.shape[0] != 1:
                raise ValueError("predict_output expects batch size 1")
            out = self.forward(inp)
            q_np = out.q_values[0].detach().cpu().numpy().astype(np.float32)
            rw_np = out.regime_weights[0].detach().cpu().numpy().astype(np.float32)
            sim = float(out.crash_memory_similarity[0].detach().cpu().item())
            lat = out.latent[0].detach().cpu().numpy().astype(np.float32)

            scalars: dict[str, float] = {
                "q_short": float(q_np[0]),
                "q_flat": float(q_np[1]) if len(q_np) > 1 else 0.0,
                "q_long": float(q_np[2]) if len(q_np) > 2 else 0.0,
                "crash_memory_similarity": sim,
                "dominant_regime_idx": float(int(np.argmax(rw_np))),
            }
            for idx, val in enumerate(rw_np):
                name = REGIME_NAMES[idx] if idx < len(REGIME_NAMES) else f"regime_{idx}"
                scalars[f"w_{name}"] = float(val)

            scalar_vec = np.concatenate(
                [q_np, rw_np, np.asarray([sim], dtype=np.float32)]
            ).astype(np.float32)
            return SpecialistOutput(
                specialist_name="macro_regime",
                decision_ts_utc=decision_ts_utc,
                scalars=scalars,
                scalar_vec=scalar_vec,
                latent=lat,
                is_oof=is_oof,
            )
        finally:
            if was_training and not self.is_frozen:
                self.train()
