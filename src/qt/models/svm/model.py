"""The SVM relevance net (component doc 08 §4): ``layers`` × (Linear → ReLU → Dropout), then one
output logit; Kaiming normal (fan_in) on every linear layer, zero biases. Trained with the
shared trainer's ``loss="mse"`` (MSE on the sigmoid, 0/1 label)."""

from __future__ import annotations

from torch import nn

from qt.common.config import SvmCfg
from qt.models.train.trainer import Builder


def _linear(n_in: int, n_out: int) -> nn.Linear:
    lin = nn.Linear(n_in, n_out)
    nn.init.kaiming_normal_(lin.weight, mode="fan_in", nonlinearity="relu")
    nn.init.zeros_(lin.bias)
    return lin


def builder(cfg: SvmCfg) -> Builder:
    def build(n_in: int, n_out: int, dropout: float) -> nn.Module:
        layers, d = [], n_in
        for _ in range(cfg.layers):
            layers += [_linear(d, cfg.hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = cfg.hidden
        return nn.Sequential(*layers, _linear(d, n_out))

    return build
