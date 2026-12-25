"""Stage 1 Offline Implicit Q-Learning (IQL) warm-start for GrandOrderGenGraphormer."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import IqlCfg
from dt.models.graphormer.graph_builder import GraphBatch
from dt.models.graphormer.model import GrandOrderGenGraphormer


@dataclass(frozen=True)
class OfflineTransitionBatch:
    """Batch of offline transitions for Stage 1 IQL warm-starting."""

    obs: GraphBatch
    next_obs: GraphBatch
    mode_actions: torch.Tensor  # (B,) int64
    contracts_actions: torch.Tensor  # (B,) int64 (0..max_contracts-1)
    offset_actions: torch.Tensor  # (B,) int64 (0..max_limit_offset_ticks)
    bracket_actions: torch.Tensor  # (B,) int64 (0..num_brackets-1)
    rewards: torch.Tensor  # (B,) float32
    dones: torch.Tensor  # (B,) float32 in {0.0, 1.0}


def expectile_loss(diff: torch.Tensor, tau: float = 0.70) -> torch.Tensor:
    """Asymmetric expectile regression loss ``|tau - 1(diff < 0)| * diff^2``."""
    weight = torch.where(diff < 0.0, 1.0 - tau, tau)
    return (weight * diff.square()).mean()


class ActionValueCritic(nn.Module):
    """Q(s, a) critic taking Graphormer active candle embedding + 4 factorized ticket actions."""

    def __init__(
        self,
        d_model: int,
        num_modes: int = 6,
        max_contracts: int = 5,
        num_offsets: int = 5,
        num_brackets: int = 4,
        act_emb_dim: int = 16,
    ) -> None:
        super().__init__()
        self.mode_emb = nn.Embedding(num_modes, act_emb_dim)
        self.contracts_emb = nn.Embedding(max_contracts, act_emb_dim)
        self.offset_emb = nn.Embedding(num_offsets, act_emb_dim)
        self.bracket_emb = nn.Embedding(num_brackets, act_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(d_model + 4 * act_emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        state_emb: torch.Tensor,
        mode_actions: torch.Tensor,
        contracts_actions: torch.Tensor,
        offset_actions: torch.Tensor,
        bracket_actions: torch.Tensor,
    ) -> torch.Tensor:
        a_emb = torch.cat(
            (
                self.mode_emb(mode_actions),
                self.contracts_emb(contracts_actions),
                self.offset_emb(offset_actions),
                self.bracket_emb(bracket_actions),
            ),
            dim=-1,
        )
        return self.net(torch.cat((state_emb, a_emb), dim=-1)).squeeze(-1)


class IqlWarmstartTrainer:
    """Stage 1 Offline IQL expectile regression + advantage-weighted BC warm-starter."""

    def __init__(
        self,
        policy: GrandOrderGenGraphormer,
        cfg: IqlCfg | None = None,
        polyak_tau: float = 0.005,
        max_adv_weight: float = 100.0,
    ) -> None:
        self.policy = policy
        self.cfg = cfg or IqlCfg(
            expectile_tau=0.70,
            beta_advantage=3.0,
            discount_gamma=0.99,
            lr=3e-4,
            batch_size=64,
            epochs=10,
        )
        self.polyak_tau = polyak_tau
        self.max_adv_weight = max_adv_weight

        device = next(policy.parameters()).device
        self.q_net = ActionValueCritic(
            d_model=policy.cfg.d_model,
            num_modes=policy.cfg.num_modes,
            max_contracts=policy.cfg.max_contracts,
            num_offsets=policy.cfg.max_limit_offset_ticks + 1,
            num_brackets=policy.cfg.num_brackets,
        ).to(device)
        self.target_q_net = copy.deepcopy(self.q_net).to(device)
        for p in self.target_q_net.parameters():
            p.requires_grad_(False)

        self.v_head = nn.Sequential(
            nn.Linear(policy.cfg.d_model, policy.cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(policy.cfg.d_model // 2, 1),
        ).to(device)

        self.policy_optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.cfg.lr)
        self.critic_optimizer = torch.optim.AdamW(
            list(self.q_net.parameters()) + list(self.v_head.parameters()),
            lr=self.cfg.lr,
        )

    @torch.no_grad()
    def _soft_update_target(self) -> None:
        for p, tp in zip(self.q_net.parameters(), self.target_q_net.parameters(), strict=True):
            tp.data.mul_(1.0 - self.polyak_tau).add_(p.data, alpha=self.polyak_tau)

    def train_step(self, batch: OfflineTransitionBatch) -> dict[str, float]:
        """Run one IQL expectile V + TD Q + advantage-weighted BC policy update."""
        self.policy.train()
        self.q_net.train()
        self.v_head.train()

        # 1. Encode observations and evaluate factorized policy log-probs
        log_prob, _, q_dist, _, out = self.policy.evaluate_actions(
            batch.obs,
            batch.mode_actions,
            batch.contracts_actions,
            batch.offset_actions,
            batch.bracket_actions,
        )
        state_emb_detached = out.active_embedding.detach()

        with torch.no_grad():
            next_out = self.policy.forward(batch.next_obs)
            next_v = self.v_head(next_out.active_embedding).squeeze(-1)
            target_q = self.target_q_net(
                state_emb_detached,
                batch.mode_actions,
                batch.contracts_actions,
                batch.offset_actions,
                batch.bracket_actions,
            )

        # 2. Critic update: Expectile V regression (tau=0.70) + TD Q regression
        v_pred = self.v_head(state_emb_detached).squeeze(-1)
        v_loss = expectile_loss(target_q - v_pred, tau=self.cfg.expectile_tau)

        q_pred = self.q_net(
            state_emb_detached,
            batch.mode_actions,
            batch.contracts_actions,
            batch.offset_actions,
            batch.bracket_actions,
        )
        td_target = batch.rewards + self.cfg.discount_gamma * (1.0 - batch.dones) * next_v
        q_loss = F.mse_loss(q_pred, td_target)

        critic_loss = v_loss + q_loss
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.q_net.parameters()) + list(self.v_head.parameters()), max_norm=1.0
        )
        self.critic_optimizer.step()
        self._soft_update_target()

        # 3. Policy + IQN warm-start: Advantage-Weighted Behavioral Cloning exp(beta * A)
        with torch.no_grad():
            advantage = target_q - v_pred.detach()
            weights = torch.exp(
                (self.cfg.beta_advantage * advantage).clamp(max=20.0)
            ).clamp(max=self.max_adv_weight)
            # Normalize weights so gradient scale stays stable
            weights = weights / weights.mean().clamp_min(1e-6)

        bc_loss = -(weights * log_prob).mean()
        # Also anchor IQN critic mean to IQL V targets during warm-start
        iqn_anchor_loss = F.smooth_l1_loss(q_dist.mean(dim=-1), td_target.detach())
        policy_total_loss = bc_loss + 0.25 * iqn_anchor_loss

        self.policy_optimizer.zero_grad(set_to_none=True)
        policy_total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.policy_optimizer.step()

        return {
            "v_loss": float(v_loss.detach().cpu().item()),
            "q_loss": float(q_loss.detach().cpu().item()),
            "bc_loss": float(bc_loss.detach().cpu().item()),
            "iqn_anchor_loss": float(iqn_anchor_loss.detach().cpu().item()),
            "mean_advantage": float(advantage.mean().detach().cpu().item()),
        }
