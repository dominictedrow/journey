"""Feed freshness & Ledoit-Wolf/Diagonal Mahalanobis SCOD corruption gate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf

from dt.common.config import FreshnessGateCfg


@dataclass(frozen=True)
class FeedHealth:
    """Real-time feed staleness and feature snapshot checked before any new risk."""

    quote_age_s: float
    bar_age_s: float
    feature_vector: np.ndarray | None = None
    critical_feed_missing: bool = False


@dataclass(frozen=True)
class ScodVerdict:
    """Output of SCOD + feed-freshness check. ``allow_flatten`` is unconditionally True."""

    allow_new_risk: bool
    allow_flatten: bool
    mahalanobis_dist: float
    reasons: tuple[str, ...]


class ScodFeedGate:
    """Rejects new risk on stale/missing feeds or Mahalanobis OOD shifts; never blocks FLATTEN."""

    def __init__(self, cfg: FreshnessGateCfg | None = None, ridge: float = 1e-4) -> None:
        self.cfg = cfg or FreshnessGateCfg(
            max_quote_age_s=30.0,
            max_bar_age_s=95.0,
            scod_mahalanobis_max=6.0,
        )
        self.ridge = ridge
        self._mean: np.ndarray | None = None
        self._precision: np.ndarray | None = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, clean_features: np.ndarray, use_ledoit_wolf: bool = True) -> ScodFeedGate:
        """Fit baseline mean and Ledoit-Wolf (or diagonal) precision matrix on training data."""
        x = np.asarray(clean_features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError(f"Expected 2D array with >= 2 samples, got shape {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("clean_features must be strictly finite")

        n_samples, n_features = x.shape
        self._mean = x.mean(axis=0)

        if use_ledoit_wolf and n_samples > n_features + 2:
            lw = LedoitWolf(assume_centered=False).fit(x)
            cov = lw.covariance_ + self.ridge * np.eye(n_features, dtype=np.float64)
            self._precision = np.linalg.inv(cov)
        else:
            # Diagonal variance fallback for small-sample regimes
            var = np.var(x, axis=0, ddof=1) + self.ridge
            self._precision = np.diag(1.0 / var)

        self._is_fitted = True
        return self

    def mahalanobis_distance(self, feature_vector: np.ndarray) -> float:
        """Compute root-Mahalanobis distance ``sqrt((x - mu)^T Sigma^-1 (x - mu))``."""
        if not self._is_fitted or self._mean is None or self._precision is None:
            return 0.0
        x = np.asarray(feature_vector, dtype=np.float64).reshape(-1)
        if x.shape != self._mean.shape:
            raise ValueError(
                f"Feature dim mismatch: expected {self._mean.shape[0]}, got {x.shape[0]}"
            )
        if not np.all(np.isfinite(x)):
            return float("inf")
        diff = x - self._mean
        quad = float(diff @ self._precision @ diff)
        return math.sqrt(max(0.0, quad))

    def check(self, health: FeedHealth) -> ScodVerdict:
        """Evaluate freshness and SCOD OOD status. Defaults to NO TRADE on any violation."""
        reasons: list[str] = []

        if health.critical_feed_missing:
            reasons.append("critical_feed_missing")

        if (not math.isfinite(health.quote_age_s)) or health.quote_age_s < 0.0:
            reasons.append("invalid_quote_age")
        elif health.quote_age_s > self.cfg.max_quote_age_s:
            reasons.append(
                f"stale_quote_feed:{health.quote_age_s:.1f}s>{self.cfg.max_quote_age_s:.1f}s"
            )

        if (not math.isfinite(health.bar_age_s)) or health.bar_age_s < 0.0:
            reasons.append("invalid_bar_age")
        elif health.bar_age_s > self.cfg.max_bar_age_s:
            reasons.append(
                f"stale_bar_feed:{health.bar_age_s:.1f}s>{self.cfg.max_bar_age_s:.1f}s"
            )

        mdist = 0.0
        if health.feature_vector is not None:
            arr = np.asarray(health.feature_vector, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(arr)):
                mdist = float("inf")
                reasons.append("non_finite_features")
            elif self._is_fitted:
                mdist = self.mahalanobis_distance(arr)
                if mdist > self.cfg.scod_mahalanobis_max:
                    reasons.append(
                        f"scod_ood_breach:{mdist:.2f}>{self.cfg.scod_mahalanobis_max:.2f}"
                    )

        return ScodVerdict(
            allow_new_risk=(len(reasons) == 0),
            allow_flatten=True,  # Hard invariant: never block FLATTEN exits
            mahalanobis_dist=float(mdist),
            reasons=tuple(reasons),
        )
