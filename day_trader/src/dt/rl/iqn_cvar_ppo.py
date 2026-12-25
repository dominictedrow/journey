"""Stage 2 IQN-CVaR-PPO trainer with Quantile Huber loss & EVT-GPD left-tail risk penalty."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dt.common.config import IqnCvarPpoCfg
from dt.models.graphormer.graph_builder import GraphBatch
from dt.models.graphormer.model import GrandOrderGenGraphormer
from dt.rl.evt_gpd import estimate_evt_gpd_cvar, torch_cvar_from_quantiles


@dataclass(frozen=True)
class RolloutBatch:
    """On-policy rollout trajectories for Stage 2 IQN-CVaR-PPO updates."""

    obs: GraphBatch
    mode_actions: torch.Tensor  # (T,) int64
    contracts_actions: torch.Tensor  # (T,) int64
    offset_actions: torch.Tensor  # (T,) int64
    bracket_actions: torch.Tensor  # (T,) int64
    old_log_probs: torch.Tensor  # (T,) float32
    rewards: torch.Tensor  # (T,) float32
    dones: torch.Tensor  # (T,) float32 in {0.0, 1.0}
    old_values: torch.Tensor  # (T,) float32 (mean IQN value at collection time)
    last_value: float = 0.0


def quantile_huber_loss(
    pred_quantiles: torch.Tensor,
    target_quantiles: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Pairwise asymmetric Quantile Huber loss (Dabney et al., 2018).

    Args:
        pred_quantiles: ``(B, K)`` predicted quantiles ``Z_tau(s)``.
        target_quantiles: ``(B, K')`` target quantiles ``r + gamma*(1-d)*Z_{tau'}(s')``.
        taus: ``(B, K)`` quantile fractions in ``(0, 1)``.
        kappa: Huber threshold (default ``1.0``).
    """
    # Pairwise TD error u_{i,j} = target_j - pred_i -> (B, K, K')
    td_err = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)
    abs_err = td_err.abs()
    huber = torch.where(
        abs_err <= kappa,
        0.5 * td_err.square(),
        kappa * (abs_err - 0.5 * kappa),
    )
    weight = (taus.unsqueeze(2) - (td_err.detach() < 0.0).to(td_err.dtype)).abs()
    return (weight * huber).mean(dim=2).sum(dim=1).mean()


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    last_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and bootstrapped returns."""
    t_len = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.tensor(0.0, device=rewards.device, dtype=rewards.dtype)
    next_val = torch.tensor(last_value, device=rewards.device, dtype=rewards.dtype)

    for t in reversed(range(t_len)):
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[t] = gae
        next_val = values[t]

    returns = advantages + values
    return advantages, returns


class IqnCvarPpoTrainer:
    """Stage 2 IQN-CVaR-PPO trainer optimizing E[R] - lambda_cvar * |CVaR_95|."""

    def __init__(
        self,
        policy: GrandOrderGenGraphormer,
        cfg: IqnCvarPpoCfg | None = None,
    ) -> None:
        self.policy = policy
        self.cfg = cfg or IqnCvarPpoCfg(
            num_quantiles=32,
            cvar_alpha=0.05,
            lambda_cvar=0.50,
            evt_threshold_quantile=0.10,
            evt_min_exceedances=16,
            clip_eps=0.20,
            gae_lambda=0.95,
            discount_gamma=0.99,
            entropy_coef=0.01,
            value_coef=0.50,
            lr=1e-4,
            ppo_epochs=4,
            max_grad_norm=1.0,
        )
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.cfg.lr)

    def update(self, rollout: RolloutBatch, minibatch_size: int | None = None) -> dict[str, float]:
        """Run ``ppo_epochs`` of clipped PPO + Quantile Huber + EVT-GPD CVaR tail penalty."""
        self.policy.train()
        device = next(self.policy.parameters()).device
        obs = rollout.obs.to(device)
        mode_a = rollout.mode_actions.to(device)
        contracts_a = rollout.contracts_actions.to(device)
        offset_a = rollout.offset_actions.to(device)
        bracket_a = rollout.bracket_actions.to(device)
        old_lp = rollout.old_log_probs.to(device)
        rewards = rollout.rewards.to(device)
        dones = rollout.dones.to(device)
        old_vals = rollout.old_values.to(device)

        advantages, returns = compute_gae(
            rewards=rewards,
            values=old_vals,
            dones=dones,
            gamma=self.cfg.discount_gamma,
            gae_lambda=self.cfg.gae_lambda,
            last_value=rollout.last_value,
        )

        # Estimate EVT-GPD left-tail CVaR_95 on rollout returns to shape tail-risk advantages
        evt_est = estimate_evt_gpd_cvar(
            returns,
            alpha=self.cfg.cvar_alpha,
            threshold_quantile=self.cfg.evt_threshold_quantile,
            min_exceedances=self.cfg.evt_min_exceedances,
        )
        evt_var_thresh = torch.tensor(evt_est.var_alpha, device=device, dtype=returns.dtype)
        # Tail-excess penalty for trajectories breaching EVT left-tail VaR
        tail_excess = F.relu(evt_var_thresh - returns)
        risk_adjusted_adv = advantages - self.cfg.lambda_cvar * tail_excess
        adv_norm = (risk_adjusted_adv - risk_adjusted_adv.mean()) / (
            risk_adjusted_adv.std(unbiased=False).clamp_min(1e-6)
        )

        # Target quantile distribution built from empirical returns + small jitter around return
        t_len = rewards.shape[0]
        target_q = returns.unsqueeze(-1).expand(t_len, self.cfg.num_quantiles)
        mb_size = min(t_len, minibatch_size or t_len)

        metrics_acc = {
            "total_loss": 0.0,
            "policy_loss": 0.0,
            "iqn_loss": 0.0,
            "cvar_penalty": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
        }
        n_updates = 0

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(t_len, device=device)
            for start in range(0, t_len, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = obs.slice_indices(idx)
                new_lp, entropy, pred_q, taus, _ = self.policy.evaluate_actions(
                    mb_obs,
                    mode_a[idx],
                    contracts_a[idx],
                    offset_a[idx],
                    bracket_a[idx],
                    num_quantiles=self.cfg.num_quantiles,
                )

                log_ratio = new_lp - old_lp[idx]
                ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
                mb_adv = adv_norm[idx]

                surr1 = ratio * mb_adv
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                iqn_loss = quantile_huber_loss(pred_q, target_q[idx], taus, kappa=1.0)

                # Differentiable lower-tail IQN CVaR_95 penalty encouraging tail-safe state values
                iqn_cvar = torch_cvar_from_quantiles(pred_q, alpha=self.cfg.cvar_alpha)
                # Penalize negative tail CVaR magnitude: lambda_cvar * E[max(0, -CVaR_95)]
                cvar_penalty = F.relu(-iqn_cvar).mean()

                ent_mean = entropy.mean()
                total_loss = (
                    policy_loss
                    + self.cfg.value_coef * iqn_loss
                    + self.cfg.lambda_cvar * cvar_penalty
                    - self.cfg.entropy_coef * ent_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().abs()

                metrics_acc["total_loss"] += float(total_loss.detach().cpu().item())
                metrics_acc["policy_loss"] += float(policy_loss.detach().cpu().item())
                metrics_acc["iqn_loss"] += float(iqn_loss.detach().cpu().item())
                metrics_acc["cvar_penalty"] += float(cvar_penalty.detach().cpu().item())
                metrics_acc["entropy"] += float(ent_mean.detach().cpu().item())
                metrics_acc["approx_kl"] += float(approx_kl.detach().cpu().item())
                n_updates += 1

        denom = max(1, n_updates)
        out = {k: v / denom for k, v in metrics_acc.items()}
        out["evt_cvar_95"] = float(evt_est.cvar_alpha)
        out["evt_used_gpd"] = float(1.0 if evt_est.used_gpd else 0.0)
        return out
