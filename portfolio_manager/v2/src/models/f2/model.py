"""Model F2: Investment amount — pure PyTorch SAC (primary) and PPO (backup).

License notes:
  - PyTorch is distributed under the BSD-3-Clause License.
  - Pure in-house implementations of:
      * Soft Actor-Critic (Haarnoja et al., 2018, "Soft Actor-Critic Algorithms and Applications")
      * Proximal Policy Optimization (Schulman et al., 2017, "Proximal Policy Optimization Algorithms")
  - Zero external RL library dependencies (no stable-baselines3, gym, or GPL/AGPL code).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from contracts.calendar import count_xnys_sessions_between, subtract_xnys_sessions
from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.f2.env import (
    F2PortfolioEnv,
    compute_obs_dim,
    encode_f2_observation,
    load_assets_config,
    load_f2_config,
    load_rules_config,
    project_allocations,
)

_SQUASH_EPS = 1e-6
_ATANH_CLIP = 1.0 - 1e-5


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int | None = None,
    *,
    use_layer_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(in_dim)
    for h in hidden_dims:
        lin = nn.Linear(prev, int(h))
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if use_layer_norm:
            layers.append(nn.LayerNorm(int(h)))
        layers.append(nn.SiLU())
        prev = int(h)
    if out_dim is not None:
        head = nn.Linear(prev, int(out_dim))
        nn.init.uniform_(head.weight, -3e-3, 3e-3)
        nn.init.zeros_(head.bias)
        layers.append(head)
    return nn.Sequential(*layers)


def _atanh_safe(x: torch.Tensor) -> torch.Tensor:
    clipped = torch.clamp(x, -_ATANH_CLIP, _ATANH_CLIP)
    return 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))


def build_equal_size_anchor_action(
    act_dim: int,
    *,
    slot_value: float = 0.25,
    cash_slot_value: float = -0.85,
) -> np.ndarray:
    """Construct equal-size allocation anchor action vector `a_base = [0.25, ..., 0.25, -0.85]`."""
    dim = int(act_dim)
    if dim < 1:
        raise ValueError(f"act_dim must be >= 1, got {act_dim}")
    base = np.full((dim,), float(slot_value), dtype=np.float32)
    if dim >= 2:
        base[-1] = float(cash_slot_value)
    return np.clip(base, -_ATANH_CLIP, _ATANH_CLIP).astype(np.float32)


class ReplayBuffer:
    """Pre-allocated circular replay buffer for off-policy SAC training."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, *, seed: int = 42) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.obs[self._ptr] = np.asarray(obs, dtype=np.float32)
        self.actions[self._ptr] = np.asarray(action, dtype=np.float32)
        self.rewards[self._ptr, 0] = float(reward)
        self.next_obs[self._ptr] = np.asarray(next_obs, dtype=np.float32)
        self.dones[self._ptr, 0] = 1.0 if done else 0.0
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def extend(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        n = int(obs.shape[0])
        for i in range(n):
            self.add(obs[i], actions[i], float(rewards[i]), next_obs[i], bool(dones[i]))

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        if self._size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        bs = min(int(batch_size), self._size)
        replace = bs > self._size
        idx = self._rng.choice(self._size, size=bs, replace=replace)
        return {
            "obs": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions[idx], dtype=torch.float32, device=device),
            "rewards": torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        }


class RolloutBuffer:
    """On-policy rollout buffer with Generalized Advantage Estimation (GAE) for PPO."""

    def __init__(self) -> None:
        self.obs: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[float] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.dones: list[bool] = []

    def __len__(self) -> int:
        return len(self.obs)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32).copy())
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))

    def compute_gae(
        self,
        last_value: float,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_val = float(last_value) if t == n - 1 else self.values[t + 1]
            non_terminal = 0.0 if self.dones[t] else 1.0
            delta = self.rewards[t] + gamma * next_val * non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + np.asarray(self.values, dtype=np.float32)
        return advantages, returns


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed diagonal Gaussian policy mapping obs -> bounded actions in (-1, 1).

    Supports optional residual anchoring around an equal-size allocation vector `a_base`:
      mean = atanh(a_base) + residual_scale * mean_head(trunk(obs))
      deterministic(obs) = tanh(mean)
    so neutral policy outputs deploy diversified equal-weight exposure instead of hoarding cash.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        *,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        anchor_action: np.ndarray | None = None,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.use_anchor = anchor_action is not None
        self.residual_scale = float(residual_scale) if self.use_anchor else 1.0
        self.trunk = _build_mlp(obs_dim, hidden_dims, out_dim=None, use_layer_norm=True)
        last_h = int(hidden_dims[-1]) if hidden_dims else int(obs_dim)
        self.mean_head = nn.Linear(last_h, self.act_dim)
        self.log_std_head = nn.Linear(last_h, self.act_dim)
        nn.init.uniform_(self.mean_head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.uniform_(self.log_std_head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.log_std_head.bias)
        if anchor_action is not None:
            a_t = torch.as_tensor(anchor_action, dtype=torch.float32).view(1, self.act_dim)
            u_base = _atanh_safe(a_t)
        else:
            u_base = torch.zeros((1, self.act_dim), dtype=torch.float32)
        self.register_buffer("_anchor_atanh", u_base, persistent=False)

    def _compute_mean(self, h: torch.Tensor) -> torch.Tensor:
        raw_mean = self.mean_head(h)
        if self.use_anchor:
            return self._anchor_atanh.to(dtype=raw_mean.dtype, device=raw_mean.device) + (
                self.residual_scale * raw_mean
            )
        return raw_mean

    def distribution(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        mean = self._compute_mean(h)
        log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return Normal(mean, std), mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist, _, _ = self.distribution(obs)
        u = dist.rsample()
        action = torch.tanh(u)
        log_prob = dist.log_prob(u) - torch.log(torch.clamp(1.0 - action * action, min=_SQUASH_EPS))
        return action, log_prob.sum(dim=-1, keepdim=True)

    def log_prob_action(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Jacobian-corrected log-probability and Gaussian entropy proxy for PPO."""
        dist, _, _ = self.distribution(obs)
        act_c = torch.clamp(action, -_ATANH_CLIP, _ATANH_CLIP)
        u = _atanh_safe(act_c)
        log_prob = dist.log_prob(u) - torch.log(torch.clamp(1.0 - act_c * act_c, min=_SQUASH_EPS))
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob.sum(dim=-1, keepdim=True), entropy

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs)
        return torch.tanh(self._compute_mean(h))


class TwinQCritic(nn.Module):
    """Clipped double Q-network (Q1, Q2) for Soft Actor-Critic."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
    ) -> None:
        super().__init__()
        in_dim = int(obs_dim) + int(act_dim)
        self.q1 = _build_mlp(in_dim, hidden_dims, out_dim=1, use_layer_norm=True)
        self.q2 = _build_mlp(in_dim, hidden_dims, out_dim=1, use_layer_norm=True)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)


class ValueNetwork(nn.Module):
    """State-value network V(s) for PPO."""

    def __init__(self, obs_dim: int, hidden_dims: Sequence[int] = (256, 256)) -> None:
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden_dims, out_dim=1, use_layer_norm=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class SACAgent:
    """Pure PyTorch Soft Actor-Critic with twin Q-critics, target networks, and auto-entropy alpha."""

    algorithm = "sac"

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: Mapping[str, Any],
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        hidden_dims = [int(h) for h in cfg.get("hidden_dims", [256, 256])]
        log_std_min = float(cfg.get("log_std_min", -5.0))
        log_std_max = float(cfg.get("log_std_max", 2.0))

        self.gamma = float(cfg.get("gamma", 0.99))
        self.tau = float(cfg.get("tau", 0.005))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 5.0))
        self.auto_alpha = bool(cfg.get("auto_alpha", True))
        init_alpha = max(float(cfg.get("init_alpha", 0.2)), 1e-6)
        self.target_entropy = -float(cfg.get("target_entropy_scale", 1.0)) * float(self.act_dim)

        self.actor = SquashedGaussianActor(
            self.obs_dim,
            self.act_dim,
            hidden_dims,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            anchor_action=(
                build_equal_size_anchor_action(
                    self.act_dim,
                    slot_value=float(cfg.get("anchor_slot_value", 0.25)),
                    cash_slot_value=float(cfg.get("anchor_cash_slot_value", -0.85)),
                )
                if bool(cfg.get("anchor_equal_size", False))
                else None
            ),
            residual_scale=float(cfg.get("residual_scale", 0.45)),
        ).to(self.device)
        self.critic = TwinQCritic(self.obs_dim, self.act_dim, hidden_dims).to(self.device)
        self.target_critic = TwinQCritic(self.obs_dim, self.act_dim, hidden_dims).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.tensor(math.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(cfg.get("actor_lr", 3e-4)))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(cfg.get("critic_lr", 3e-4)))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(cfg.get("alpha_lr", 3e-4)))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha).clamp(min=1e-6, max=10.0)

    def eval(self) -> None:
        self.actor.eval()
        self.critic.eval()
        self.target_critic.eval()

    def train(self) -> None:
        self.actor.train()
        self.critic.train()
        self.target_critic.eval()

    @torch.no_grad()
    def act(self, obs: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        squeeze = obs_t.ndim == 1
        if squeeze:
            obs_t = obs_t.unsqueeze(0)
        if deterministic:
            a = self.actor.deterministic(obs_t)
        else:
            a, _ = self.actor.sample(obs_t)
        out = a.cpu().numpy().astype(np.float32)
        return out[0] if squeeze else out

    @torch.no_grad()
    def q_values(self, obs: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if o_t.ndim == 1:
            o_t = o_t.unsqueeze(0)
        if a_t.ndim == 1:
            a_t = a_t.unsqueeze(0)
        q1, q2 = self.critic(o_t, a_t)
        return q1.cpu().numpy(), q2.cpu().numpy()

    def update(self, batch: Mapping[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        with torch.no_grad():
            next_act, next_log_pi = self.actor.sample(next_obs)
            tq1, tq2 = self.target_critic(next_obs, next_act)
            target_q_next = torch.min(tq1, tq2) - self.alpha.detach() * next_log_pi
            target_q = rewards + self.gamma * (1.0 - dones) * target_q_next

        q1, q2 = self.critic(obs, actions)
        mse1 = F.mse_loss(q1, target_q)
        mse2 = F.mse_loss(q2, target_q)
        critic_loss = mse1 + mse2

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        # Freeze critic weights during actor step
        for p in self.critic.parameters():
            p.requires_grad_(False)
        pi_act, log_pi = self.actor.sample(obs)
        pq1, pq2 = self.critic(obs, pi_act)
        min_q = torch.min(pq1, pq2)
        actor_loss = (self.alpha.detach() * log_pi - min_q).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_opt.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        alpha_loss_val = 0.0
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(math.log(1e-6), math.log(10.0))
            alpha_loss_val = float(alpha_loss.item())

        # Polyak target network update
        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

        return {
            "critic_loss": float(0.5 * (mse1.item() + mse2.item())),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": alpha_loss_val,
            "alpha": float(self.alpha.item()),
            "q_mean": float(min_q.mean().item()),
        }

    def count_parameters(self) -> int:
        total = sum(p.numel() for p in self.actor.parameters())
        total += sum(p.numel() for p in self.critic.parameters())
        total += 1  # log_alpha scalar
        return int(total)

    def weights_dict(self) -> dict[str, Any]:
        return {
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "target_critic": {k: v.detach().cpu() for k, v in self.target_critic.state_dict().items()},
            "log_alpha": self.log_alpha.detach().cpu(),
        }

    def load_weights_dict(self, data: Mapping[str, Any]) -> None:
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.target_critic.load_state_dict(data["target_critic"])
        with torch.no_grad():
            self.log_alpha.copy_(torch.as_tensor(data["log_alpha"], dtype=torch.float32, device=self.device))
        self.eval()


class PPOAgent:
    """Pure PyTorch Proximal Policy Optimization backup agent with tanh-squashed Gaussian actor."""

    algorithm = "ppo"

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: Mapping[str, Any],
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        hidden_dims = [int(h) for h in cfg.get("hidden_dims", [256, 256])]
        log_std_min = float(cfg.get("log_std_min", -5.0))
        log_std_max = float(cfg.get("log_std_max", 2.0))

        self.gamma = float(cfg.get("gamma", 0.99))
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))
        self.clip_ratio = float(cfg.get("clip_ratio", 0.2))
        self.value_coef = float(cfg.get("value_coef", 0.5))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.01))
        self.ppo_epochs = int(cfg.get("ppo_epochs", 10))
        self.batch_size = int(cfg.get("batch_size", 64))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 0.5))

        self.actor = SquashedGaussianActor(
            self.obs_dim,
            self.act_dim,
            hidden_dims,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            anchor_action=(
                build_equal_size_anchor_action(
                    self.act_dim,
                    slot_value=float(cfg.get("anchor_slot_value", 0.25)),
                    cash_slot_value=float(cfg.get("anchor_cash_slot_value", -0.85)),
                )
                if bool(cfg.get("anchor_equal_size", False))
                else None
            ),
            residual_scale=float(cfg.get("residual_scale", 0.45)),
        ).to(self.device)
        self.critic = ValueNetwork(self.obs_dim, hidden_dims).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(cfg.get("actor_lr", 3e-4)))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(cfg.get("critic_lr", 1e-3)))

    def eval(self) -> None:
        self.actor.eval()
        self.critic.eval()

    def train(self) -> None:
        self.actor.train()
        self.critic.train()

    @torch.no_grad()
    def act(self, obs: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        squeeze = obs_t.ndim == 1
        if squeeze:
            obs_t = obs_t.unsqueeze(0)
        if deterministic:
            a = self.actor.deterministic(obs_t)
        else:
            a, _ = self.actor.sample(obs_t)
        out = a.cpu().numpy().astype(np.float32)
        return out[0] if squeeze else out

    @torch.no_grad()
    def act_with_value(self, obs: np.ndarray) -> tuple[np.ndarray, float, float]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob = self.actor.sample(obs_t)
        value = self.critic(obs_t)
        return (
            action[0].cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        return float(self.critic(obs_t).mean().item())

    def update(
        self,
        obs_arr: np.ndarray,
        act_arr: np.ndarray,
        old_log_probs_arr: np.ndarray,
        advantages_arr: np.ndarray,
        returns_arr: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        n = int(obs_arr.shape[0])
        adv = advantages_arr.astype(np.float32).copy()
        if adv.size > 1:
            adv_std = float(np.std(adv))
            if adv_std > 1e-8:
                adv = (adv - float(np.mean(adv))) / adv_std

        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_arr, dtype=torch.float32, device=self.device)
        old_lp_t = torch.as_tensor(old_log_probs_arr, dtype=torch.float32, device=self.device).view(-1, 1)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device).view(-1, 1)
        ret_t = torch.as_tensor(returns_arr, dtype=torch.float32, device=self.device).view(-1, 1)

        bs = min(max(1, self.batch_size), n)
        actor_losses: list[float] = []
        critic_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []

        for _ in range(max(1, self.ppo_epochs)):
            perm = rng.permutation(n)
            for start in range(0, n, bs):
                idx = torch.as_tensor(perm[start : start + bs], dtype=torch.long, device=self.device)
                b_obs = obs_t[idx]
                b_act = act_t[idx]
                b_old_lp = old_lp_t[idx]
                b_adv = adv_t[idx]
                b_ret = ret_t[idx]

                new_lp, entropy = self.actor.log_prob_action(b_obs, b_act)
                log_ratio = torch.clamp(new_lp - b_old_lp, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_adv
                actor_loss = -(torch.min(surr1, surr2)).mean() - self.entropy_coef * entropy.mean()

                self.actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                v_pred = self.critic(b_obs)
                critic_loss = F.mse_loss(v_pred, b_ret)
                self.critic_opt.zero_grad()
                (self.value_coef * critic_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(entropy.mean().item()))
                kls.append(float((b_old_lp - new_lp).mean().item()))

        return {
            "critic_loss": float(np.mean(critic_losses)),
            "actor_loss": float(np.mean(actor_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
        }

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.actor.parameters()) + sum(p.numel() for p in self.critic.parameters()))

    def weights_dict(self) -> dict[str, Any]:
        return {
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
        }

    def load_weights_dict(self, data: Mapping[str, Any]) -> None:
        self.actor.load_state_dict(data["actor"])
        self.critic.load_state_dict(data["critic"])
        self.eval()


def _evaluate_policy_on_env(
    env: F2PortfolioEnv,
    agent: SACAgent | PPOAgent | None,
    *,
    rng: np.random.Generator | None = None,
    episodes: int = 1,
) -> float:
    totals: list[float] = []
    for ep in range(max(1, episodes)):
        obs, _ = env.reset(seed=ep)
        done = False
        ep_rew = 0.0
        while not done:
            if agent is None:
                assert rng is not None
                act = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
            else:
                act = agent.act(obs, deterministic=True)
            obs, rew, terminated, truncated, _ = env.step(act)
            ep_rew += rew
            done = terminated or truncated
        totals.append(ep_rew)
    return float(np.mean(totals))


def _evaluate_policy_sharpe_on_env(
    env: F2PortfolioEnv,
    model: "F2InvestmentAmountModel",
    *,
    blend_alpha: float = 1.0,
) -> tuple[float, float]:
    """Roll out deterministic (optionally anchor-blended) policy on `env` and return `(net_sharpe, net_return)`."""
    obs, _ = env.reset()
    done = False
    prev_nav = float(env.env_config.initial_equity)
    step_rets: list[float] = []
    while not done:
        act = model.act_deterministic(obs, blend_alpha_override=blend_alpha)
        obs, _, terminated, truncated, info = env.step(act)
        done = bool(terminated or truncated)
        cur_nav = float(info.get("equity_after", env.equity))
        step_rets.append((cur_nav / max(prev_nav, 1.0)) - 1.0)
        prev_nav = cur_nav
    if not step_rets:
        return 0.0, 0.0
    rets = np.asarray(step_rets, dtype=np.float64)
    net_ret = float(np.prod(1.0 + rets) - 1.0)
    sd = float(np.std(rets, ddof=1)) if rets.size >= 2 else 0.0
    sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else float(np.mean(rets) * 100.0)
    return sharpe, net_ret


def split_purged_inner_f2_snapshots(
    snapshots: Sequence[Any],
    *,
    val_frac: float = 0.20,
    min_snaps: int = 220,
    purge_sessions: int = 14,
) -> tuple[list[Any], list[Any], pd.Timestamp | None]:
    """Split `snapshots` chronologically into `(inner_train, inner_val, inner_train_cutoff)` with XNYS purge gap."""
    ordered = sorted(snapshots, key=lambda s: s.run_time)
    n_tot = len(ordered)
    if n_tot < int(min_snaps):
        return list(ordered), [], None
    n_val = max(20, int(round(float(val_frac) * n_tot)))
    if n_val >= n_tot - 20:
        return list(ordered), [], None
    val_snaps = list(ordered[-n_val:])
    val_start = val_snaps[0].run_time
    cutoff = subtract_xnys_sessions(val_start, int(purge_sessions))
    tr_snaps = [s for s in ordered[:-n_val] if s.run_time <= cutoff]
    if len(tr_snaps) < 30:
        return list(ordered), [], None
    if count_xnys_sessions_between(tr_snaps[-1].run_time, val_start) < int(purge_sessions):
        return list(ordered), [], None
    return tr_snaps, val_snaps, cutoff


class F2InvestmentAmountModel(BaseV2Model):
    """Model F2 (Investment amount): SAC (primary) or PPO (backup) portfolio sizing policy."""

    model_id = "F2"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config if config is not None else load_f2_config())
        algo = str(self.config.get("algorithm", "sac")).strip().lower()
        if algo not in ("sac", "ppo"):
            raise ValueError(f"Unsupported F2 algorithm '{algo}'; expected 'sac' or 'ppo'.")
        self.algorithm: str = algo
        self.max_picks: int = int(self.config.get("max_picks", 10))
        self.obs_dim: int = compute_obs_dim(self.max_picks)
        self.act_dim: int = self.max_picks
        self.agent: SACAgent | PPOAgent | None = None
        self.trained_through: pd.Timestamp | None = None
        self.x1_unlock_threshold: float | None = None
        sac_cfg = self.config.get("sac", {})
        self.use_equal_size_anchor: bool = (
            self.algorithm == "sac" and bool(sac_cfg.get("anchor_equal_size", False))
        )
        self.blend_alpha: float = 1.0
        self._assets_cfg: dict[str, Any] = load_assets_config()
        self._rules_cfg: dict[str, Any] = load_rules_config()

    def _anchor_action_np(self) -> np.ndarray:
        sac_cfg = self.config.get("sac", {})
        return build_equal_size_anchor_action(
            self.act_dim,
            slot_value=float(sac_cfg.get("anchor_slot_value", 0.25)),
            cash_slot_value=float(sac_cfg.get("anchor_cash_slot_value", -0.85)),
        )

    def act_deterministic(
        self,
        obs: np.ndarray,
        *,
        blend_alpha_override: float | None = None,
    ) -> np.ndarray:
        """Return deterministic policy action, optionally convex-blended with `a_base`."""
        if self.agent is None:
            raise RuntimeError("F2 model must be fitted or loaded before acting.")
        sac_act = self.agent.act(obs, deterministic=True)
        alpha = float(self.blend_alpha if blend_alpha_override is None else blend_alpha_override)
        if not self.use_equal_size_anchor or alpha >= 1.0 - 1e-9:
            return sac_act
        a_base = self._anchor_action_np()
        if sac_act.ndim == 2:
            blended = alpha * sac_act + (1.0 - alpha) * a_base[None, :]
        else:
            blended = alpha * sac_act + (1.0 - alpha) * a_base
        return np.clip(blended, -1.0, 1.0).astype(np.float32)

    def _build_agent(
        self,
        obs_dim: int,
        act_dim: int,
        device: str,
        *,
        use_anchor: bool | None = None,
    ) -> SACAgent | PPOAgent:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        algo_cfg = dict(self.config.get(self.algorithm, {}))
        if use_anchor is not None:
            algo_cfg["anchor_equal_size"] = bool(use_anchor)
            self.use_equal_size_anchor = (self.algorithm == "sac" and bool(use_anchor))
        seed = int(algo_cfg.get("seed", 42))
        torch.manual_seed(seed)
        if self.algorithm == "sac":
            return SACAgent(self.obs_dim, self.act_dim, algo_cfg, device=device)
        return PPOAgent(self.obs_dim, self.act_dim, algo_cfg, device=device)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        algo_cfg = dict(self.config.get(self.algorithm, {}))
        if smoke:
            algo_cfg["anchor_equal_size"] = False
            self.use_equal_size_anchor = False
            self.blend_alpha = 1.0
        else:
            self.use_equal_size_anchor = (
                self.algorithm == "sac" and bool(algo_cfg.get("anchor_equal_size", True))
            )
            self.blend_alpha = 1.0
        seed = int(algo_cfg.get("seed", 42))
        np_rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])
        if dataset.get("x1_unlock_threshold") is not None:
            self.x1_unlock_threshold = float(dataset["x1_unlock_threshold"])

        if "transitions" in dataset:
            return self._fit_from_transitions(
                dataset["transitions"],
                resolved_device,
                algo_cfg,
                np_rng,
                use_anchor=self.use_equal_size_anchor,
            )
        if "env" in dataset:
            env: F2PortfolioEnv = dataset["env"]
            val_env: F2PortfolioEnv | None = dataset.get("val_env")
            n_total_snaps = int(dataset.get("n_total_train_snaps", len(env.snapshots)))
            return self._fit_on_env(
                env,
                resolved_device,
                algo_cfg,
                np_rng,
                smoke=smoke,
                val_env=val_env,
                n_total_train_snaps=n_total_snaps,
            )
        raise ValueError("F2 dataset must contain either 'env' (F2PortfolioEnv) or 'transitions' dict.")

    def _fit_from_transitions(
        self,
        transitions: Mapping[str, Any],
        device: str,
        algo_cfg: dict[str, Any],
        rng: np.random.Generator,
        *,
        use_anchor: bool = False,
    ) -> dict[str, float]:
        obs = np.asarray(transitions["obs"], dtype=np.float32)
        actions = np.asarray(transitions["actions"], dtype=np.float32)
        rewards = np.asarray(transitions["rewards"], dtype=np.float32).reshape(-1)
        next_obs = np.asarray(transitions["next_obs"], dtype=np.float32)
        dones = np.asarray(transitions["dones"], dtype=np.float32).reshape(-1)
        if obs.ndim != 2 or actions.ndim != 2 or next_obs.shape != obs.shape:
            raise ValueError("Invalid transition array shapes; expected obs/next_obs:(N,D), actions:(N,A).")

        self.agent = self._build_agent(obs.shape[1], actions.shape[1], device, use_anchor=use_anchor)
        self.agent.train()
        n_samples = int(obs.shape[0])
        n_updates = int(algo_cfg.get("total_env_steps", 256))

        if isinstance(self.agent, SACAgent):
            buf_cap = max(int(algo_cfg.get("buffer_size", 4096)), n_samples)
            batch_size = min(int(algo_cfg.get("batch_size", 32)), n_samples)
            buf = ReplayBuffer(buf_cap, self.obs_dim, self.act_dim, seed=int(algo_cfg.get("seed", 42)))
            buf.extend(obs, actions, rewards, next_obs, dones)

            critic_losses: list[float] = []
            actor_losses: list[float] = []
            for _ in range(n_updates):
                batch = buf.sample(batch_size, self.agent.device)
                stats = self.agent.update(batch)
                critic_losses.append(stats["critic_loss"])
                actor_losses.append(stats["actor_loss"])

            self.agent.eval()
            return {
                "algorithm": 0.0,  # 0.0 = sac
                "init_critic_loss": float(critic_losses[0]),
                "final_critic_loss": float(critic_losses[-1]),
                "init_actor_loss": float(actor_losses[0]),
                "final_actor_loss": float(actor_losses[-1]),
                "n_transitions": float(n_samples),
                "n_updates": float(n_updates),
                "n_params": float(self.count_parameters()),
            }

        # PPO offline transition memorization path
        assert isinstance(self.agent, PPOAgent)
        with torch.no_grad():
            o_t = torch.as_tensor(obs, dtype=torch.float32, device=self.agent.device)
            a_t = torch.as_tensor(actions, dtype=torch.float32, device=self.agent.device)
            no_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.agent.device)
            old_lp = self.agent.actor.log_prob_action(o_t, a_t)[0].cpu().numpy().reshape(-1)
            v_now = self.agent.critic(o_t).cpu().numpy().reshape(-1)
            v_next = self.agent.critic(no_t).cpu().numpy().reshape(-1)

        targets = rewards + self.agent.gamma * (1.0 - dones) * v_next
        adv = targets - v_now
        n_outer = max(1, int(algo_cfg.get("n_offline_rounds", max(1, n_updates // max(1, self.agent.ppo_epochs)))))

        critic_losses = []
        actor_losses = []
        for _ in range(n_outer):
            stats = self.agent.update(obs, actions, old_lp, adv, targets, rng=rng)
            critic_losses.append(stats["critic_loss"])
            actor_losses.append(stats["actor_loss"])

        self.agent.eval()
        return {
            "algorithm": 1.0,  # 1.0 = ppo
            "init_critic_loss": float(critic_losses[0]),
            "final_critic_loss": float(critic_losses[-1]),
            "init_actor_loss": float(actor_losses[0]),
            "final_actor_loss": float(actor_losses[-1]),
            "n_transitions": float(n_samples),
            "n_updates": float(n_outer),
            "n_params": float(self.count_parameters()),
        }

    def _fit_on_env(
        self,
        env: F2PortfolioEnv,
        device: str,
        algo_cfg: dict[str, Any],
        rng: np.random.Generator,
        *,
        smoke: bool = False,
        val_env: F2PortfolioEnv | None = None,
        n_total_train_snaps: int | None = None,
    ) -> dict[str, float]:
        self.max_picks = env.max_picks
        # Auto-build purged inner-tail validation env if caller did not pre-split one (when not smoke)
        train_env = env
        inner_val_env = val_env
        n_ref_snaps = int(n_total_train_snaps if n_total_train_snaps is not None else len(env.snapshots))
        if (not smoke) and inner_val_env is None:
            tr_sub, va_sub, tr_cut = split_purged_inner_f2_snapshots(
                env.snapshots,
                val_frac=float(algo_cfg.get("inner_val_frac", 0.20)),
                min_snaps=int(algo_cfg.get("inner_val_min_snaps", 220)),
                purge_sessions=int(algo_cfg.get("inner_val_purge_sessions", 14)),
            )
            if va_sub and tr_cut is not None:
                tr_bars_cut = env.bars_df.loc[
                    pd.to_datetime(env.bars_df["timestamp"], utc=True) <= tr_cut
                ].copy()
                if not tr_bars_cut.empty:
                    train_env = F2PortfolioEnv(
                        tr_sub,
                        tr_bars_cut,
                        env_config=env.env_config,
                        f2_config=env.f2_config,
                        rules_cfg=env.rules_cfg,
                        assets_cfg=env.assets_cfg,
                    )
                    inner_val_env = F2PortfolioEnv(
                        va_sub,
                        env.bars_df.copy(),
                        env_config=env.env_config,
                        f2_config=env.f2_config,
                        rules_cfg=env.rules_cfg,
                        assets_cfg=env.assets_cfg,
                    )

        self.agent = self._build_agent(
            train_env.obs_dim,
            train_env.act_dim,
            device,
            use_anchor=self.use_equal_size_anchor,
        )
        self.agent.eval()

        rand_rew = _evaluate_policy_on_env(
            train_env,
            None,
            rng=np.random.default_rng(int(algo_cfg.get("seed", 42)) + 999),
        )
        init_rew = _evaluate_policy_on_env(train_env, self.agent)

        self.agent.train()
        cfg_total_steps = int(algo_cfg.get("total_env_steps", 256))
        if not smoke and self.algorithm == "sac":
            min_scaled = int(algo_cfg.get("min_scaled_env_steps", 6_000))
            per_snap = int(algo_cfg.get("env_steps_per_train_snap", 28))
            total_steps = min(cfg_total_steps, max(min_scaled, per_snap * max(1, n_ref_snaps)))
        else:
            total_steps = cfg_total_steps

        ckpt_fracs = [float(f) for f in algo_cfg.get("checkpoint_fracs", [0.25, 0.50, 0.75, 1.0])]
        ckpt_step_targets = (
            {max(1, min(total_steps, int(round(f * total_steps)))): f for f in ckpt_fracs}
            if (not smoke and inner_val_env is not None and self.algorithm == "sac")
            else {}
        )
        saved_ckpts: list[tuple[int, float, dict[str, Any]]] = []

        critic_losses: list[float] = []
        actor_losses: list[float] = []
        n_updates = 0

        if isinstance(self.agent, SACAgent):
            buf_size = int(algo_cfg.get("buffer_size", 100_000))
            batch_size = int(algo_cfg.get("batch_size", 128))
            warmup_steps = int(algo_cfg.get("warmup_steps", 32))
            updates_per_step = int(algo_cfg.get("updates_per_step", 1))
            buf = ReplayBuffer(buf_size, self.obs_dim, self.act_dim, seed=int(algo_cfg.get("seed", 42)))

            obs, _ = train_env.reset()
            for step in range(total_steps):
                if step < warmup_steps:
                    if self.use_equal_size_anchor and not smoke:
                        a_base = self._anchor_action_np()
                        jitter = rng.normal(0.0, 0.30, size=self.act_dim).astype(np.float32)
                        act = np.clip(a_base + jitter, -1.0, 1.0).astype(np.float32)
                    else:
                        act = rng.uniform(-1.0, 1.0, size=self.act_dim).astype(np.float32)
                else:
                    act = self.agent.act(obs, deterministic=False)
                next_obs, rew, terminated, truncated, _ = train_env.step(act)
                done = terminated or truncated
                buf.add(obs, act, rew, next_obs, done)
                obs = train_env.reset()[0] if done else next_obs

                if len(buf) >= min(batch_size, max(1, warmup_steps)) and step + 1 >= warmup_steps:
                    for _ in range(updates_per_step):
                        batch = buf.sample(batch_size, self.agent.device)
                        stats = self.agent.update(batch)
                        critic_losses.append(stats["critic_loss"])
                        actor_losses.append(stats["actor_loss"])
                        n_updates += 1

                step_num = step + 1
                if step_num in ckpt_step_targets:
                    saved_ckpts.append((step_num, ckpt_step_targets[step_num], self.agent.weights_dict()))
        else:
            assert isinstance(self.agent, PPOAgent)
            rollout_steps = int(algo_cfg.get("rollout_steps", 64))
            rollout = RolloutBuffer()
            obs, _ = train_env.reset()
            collected = 0
            while collected < total_steps:
                rollout.clear()
                steps_this = min(rollout_steps, total_steps - collected)
                last_done = False
                for _ in range(steps_this):
                    act, log_prob, val = self.agent.act_with_value(obs)
                    next_obs, rew, terminated, truncated, _ = train_env.step(act)
                    done = terminated or truncated
                    rollout.add(obs, act, log_prob, rew, val, done)
                    collected += 1
                    last_done = done
                    obs = train_env.reset()[0] if done else next_obs
                last_val = 0.0 if last_done else self.agent.value(obs)
                adv, ret = rollout.compute_gae(last_val, self.agent.gamma, self.agent.gae_lambda)
                stats = self.agent.update(
                    np.stack(rollout.obs, axis=0),
                    np.stack(rollout.actions, axis=0),
                    np.asarray(rollout.log_probs, dtype=np.float32),
                    adv,
                    ret,
                    rng=rng,
                )
                critic_losses.append(stats["critic_loss"])
                actor_losses.append(stats["actor_loss"])
                n_updates += 1

        self.agent.eval()

        best_inner_sharpe = float("nan")
        best_inner_ret = float("nan")
        best_ckpt_step = total_steps
        if saved_ckpts and inner_val_env is not None:
            alpha_grid = [float(a) for a in algo_cfg.get("blend_alpha_grid", [1.0, 0.7, 0.4, 0.15])]
            best_score: tuple[float, float, float] | None = None
            best_weights = saved_ckpts[-1][2]
            best_alpha = 1.0
            for ck_step, _ck_frac, ck_weights in saved_ckpts:
                self.agent.load_weights_dict(ck_weights)
                for alpha_cand in alpha_grid:
                    sh, nret = _evaluate_policy_sharpe_on_env(
                        inner_val_env,
                        self,
                        blend_alpha=alpha_cand,
                    )
                    cand_key = (sh, nret, -alpha_cand)
                    if best_score is None or cand_key > best_score:
                        best_score = cand_key
                        best_inner_sharpe = sh
                        best_inner_ret = nret
                        best_ckpt_step = ck_step
                        best_weights = ck_weights
                        best_alpha = alpha_cand
            self.agent.load_weights_dict(best_weights)
            self.blend_alpha = float(best_alpha)

        final_rew = _evaluate_policy_on_env(train_env, self.agent)

        out_metrics: dict[str, float] = {
            "algorithm": 0.0 if self.algorithm == "sac" else 1.0,
            "random_mean_reward": float(rand_rew),
            "init_mean_reward": float(init_rew),
            "final_mean_reward": float(final_rew),
            "init_critic_loss": float(critic_losses[0]) if critic_losses else 0.0,
            "final_critic_loss": float(critic_losses[-1]) if critic_losses else 0.0,
            "init_actor_loss": float(actor_losses[0]) if actor_losses else 0.0,
            "final_actor_loss": float(actor_losses[-1]) if actor_losses else 0.0,
            "total_steps": float(total_steps),
            "n_updates": float(n_updates),
            "n_params": float(self.count_parameters()),
            "blend_alpha": float(self.blend_alpha),
            "selected_ckpt_step": float(best_ckpt_step),
        }
        if math.isfinite(best_inner_sharpe):
            out_metrics["inner_val_sharpe"] = float(best_inner_sharpe)
            out_metrics["inner_val_net_return"] = float(best_inner_ret)
        return out_metrics

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        x1_threshold: float | None = None,
        alts_unlocked_override: bool | None = None,
        easy_to_borrow_assets: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Strictly validate F2 wiring inputs and return SCORES_SCHEMA rows with target_dollars + CASH."""
        if self.agent is None:
            raise RuntimeError("F2 model must be fitted or loaded before predict().")
        rt = _to_utc_ts(run_time)
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)

        obs, slot_metas, pf_meta, overflow_picks = encode_f2_observation(
            score_inputs,
            raw_inputs,
            max_picks=self.max_picks,
            config=self.config,
            rules_cfg=self._rules_cfg,
            assets_cfg=self._assets_cfg,
            easy_to_borrow_assets=easy_to_borrow_assets,
            x1_threshold=x1_threshold if x1_threshold is not None else self.x1_unlock_threshold,
            alts_unlocked_override=alts_unlocked_override,
        )
        raw_action = self.act_deterministic(obs)
        dollars, summary = project_allocations(
            raw_action,
            slot_metas,
            pf_meta,
            config=self.config,
            rules_cfg=self._rules_cfg,
        )

        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        out_name = str(self.config.get("output_name", "target_dollars"))

        rows: list[dict[str, Any]] = []
        skipped_missing_reasons = {"f1_missing", "equity_market_off", "crypto_market_off"}
        for meta, usd in zip(slot_metas, dollars.tolist()):
            if meta.asset_id is None:
                continue
            mf = 1 if meta.skip_reason in skipped_missing_reasons else 0
            val = float(usd) if math.isfinite(usd) else 0.0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": out_name,
                    "asset_id": str(meta.asset_id),
                    "value": np.float64(val),
                    "missing_flag": np.int8(mf),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )

        for ov in overflow_picks:
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": out_name,
                    "asset_id": str(ov["asset_id"]),
                    "value": np.float64(0.0),
                    "missing_flag": np.int8(1 if int(ov.get("f1_missing", 0)) != 0 else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )

        # Always emit the CASH allocation row keeping equity/margin accounting exact
        cash_val = float(summary["projected_cash"])
        rows.append(
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": out_name,
                "asset_id": "CASH",
                "value": np.float64(cash_val if math.isfinite(cash_val) else 0.0),
                "missing_flag": np.int8(0),
                "fold_id": str(fold_id),
                "trained_through": tt,
            }
        )

        df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def count_parameters(self) -> int:
        if self.agent is None:
            return 0
        return self.agent.count_parameters()

    def save(self, path: Path | str) -> Path:
        """Persist pure tensor state dicts (safe weights_only=True reload) + JSON metadata."""
        if self.agent is None:
            raise RuntimeError("Cannot save an unfitted F2 model.")
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_file = out_dir / "weights.pt"
        torch.save(self.agent.weights_dict(), weights_file)

        meta: dict[str, Any] = {
            "model_id": self.model_id,
            "algorithm": self.algorithm,
            "config": self.config,
            "max_picks": self.max_picks,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "use_equal_size_anchor": bool(self.use_equal_size_anchor),
            "blend_alpha": float(self.blend_alpha),
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "x1_unlock_threshold": self.x1_unlock_threshold,
            "weights_file": weights_file.name,
            "n_params": self.count_parameters(),
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "F2InvestmentAmountModel":
        """Reload F2 model identically from disk on CPU (or GPU once data gate is signed)."""
        resolved_device = enforce_cpu_when_locked(device)
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        obj = cls(config=meta["config"])
        obj.algorithm = str(meta["algorithm"])
        obj.max_picks = int(meta["max_picks"])
        obj.obs_dim = int(meta["obs_dim"])
        obj.act_dim = int(meta["act_dim"])
        use_anchor = bool(meta.get("use_equal_size_anchor", False))
        obj.use_equal_size_anchor = use_anchor
        obj.blend_alpha = float(meta.get("blend_alpha", 1.0))
        tt = meta.get("trained_through")
        obj.trained_through = _to_utc_ts(tt) if tt else None
        x1_th = meta.get("x1_unlock_threshold")
        obj.x1_unlock_threshold = float(x1_th) if x1_th is not None else None

        obj.agent = obj._build_agent(
            obj.obs_dim,
            obj.act_dim,
            resolved_device,
            use_anchor=use_anchor,
        )
        weights_file = in_dir / str(meta.get("weights_file", "weights.pt"))
        state = torch.load(weights_file, map_location=resolved_device, weights_only=True)
        obj.agent.load_weights_dict(state)
        return obj
