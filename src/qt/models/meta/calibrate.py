"""Meta Learner conviction calibration: monotone per-market Platt scaling & isotonic regression.

Maps raw cross-asset Transformer scalar scores ``s`` to calibrated directional conviction
``c = P(label == +1 | label != 0, s, market) in [eps, 1 - eps]`` with:
- Separate calibrators for ``equity`` (equities + ETFs) vs ``crypto`` so differing score
  scales and base rates never contaminate each other.
- Smooth, strictly non-decreasing Platt scaling (L2-regularized logistic regression with
  slope ``a >= 0``) as the default, preventing step-function plateau collapse on noisy
  calibration slices.
- Full backward-compatibility when loading legacy pooled ``isotonic.npz`` artifacts (e.g. @7).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from qt.models.meta.data import ASSET_CLASS_TO_ID
from qt.models.train.calibrate import fit_isotonic

DEFAULT_CALIBRATION_EPS: float = 0.02
DEFAULT_PLATT_L2: float = 0.01
DEFAULT_MIN_MARKET_SAMPLES: int = 20
CRYPTO_CLASS_ID: int = ASSET_CLASS_TO_ID["crypto"]
CAL_FORMAT_V2: str = "meta_cal_v2"

CalibrationMethod = Literal["platt", "isotonic"]


@dataclass(frozen=True)
class Platt1D:
    """Monotone 1D Platt (logistic) calibrator: ``c = clip(sigmoid(a * s + b), eps, 1 - eps)``."""

    slope: float  # >= 0.0 (monotone non-decreasing)
    intercept: float
    eps: float = DEFAULT_CALIBRATION_EPS

    @classmethod
    def fit(
        cls,
        scores: np.ndarray,
        y_up: np.ndarray,
        *,
        eps: float = DEFAULT_CALIBRATION_EPS,
        l2: float = DEFAULT_PLATT_L2,
    ) -> Platt1D:
        """Fit monotone Platt scaling (``slope >= 0``) on decisive binary labels ``y_up``."""
        eps_f = float(eps)
        if not (0.0 <= eps_f < 0.5):
            raise ValueError(f"eps must be in [0.0, 0.5), got {eps_f}")
        l2_f = float(l2)
        if l2_f < 0.0:
            raise ValueError(f"l2 must be >= 0.0, got {l2_f}")

        x = np.asarray(scores, dtype=np.float64).reshape(-1)
        y = np.asarray(y_up, dtype=np.float64).reshape(-1)
        keep = np.isfinite(x) & np.isfinite(y)
        x = x[keep]
        y = y[keep]

        if len(x) == 0:
            return cls(slope=0.0, intercept=0.0, eps=eps_f)

        p0 = float(np.clip(np.mean(y), max(eps_f, 1e-4), min(1.0 - eps_f, 1.0 - 1e-4)))
        b0 = float(np.log(p0 / (1.0 - p0)))
        sd = float(np.std(x))
        if len(x) < 2 or sd < 1e-12:
            return cls(slope=0.0, intercept=b0, eps=eps_f)

        mu = float(np.mean(x))
        xz = (x - mu) / sd

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a_z = float(params[0])
            b_z = float(params[1])
            logits = a_z * xz + b_z
            nll = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
            reg = 0.5 * l2_f * a_z * a_z
            p = expit(logits)
            diff = (p - y) / float(len(xz))
            ga = float(np.dot(diff, xz)) + l2_f * a_z
            gb = float(np.sum(diff))
            return nll + reg, np.array([ga, gb], dtype=np.float64)

        res = minimize(
            _loss_and_grad,
            x0=np.array([0.05, b0], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 20.0), (-10.0, 10.0)],
        )
        a_z = float(max(0.0, res.x[0]))
        b_z = float(res.x[1])
        slope = a_z / sd
        intercept = b_z - slope * mu
        if not (np.isfinite(slope) and np.isfinite(intercept)):
            return cls(slope=0.0, intercept=b0, eps=eps_f)
        return cls(slope=slope, intercept=intercept, eps=eps_f)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        logits = np.clip(self.slope * s + self.intercept, -60.0, 60.0)
        c = np.clip(expit(logits), self.eps, 1.0 - self.eps)
        return np.where(np.isfinite(s), c, np.nan)


@dataclass(frozen=True)
class Isotonic1D:
    """Monotone 1D isotonic calibrator clipped to ``[eps, 1 - eps]``."""

    x_thresholds: np.ndarray
    y_thresholds: np.ndarray
    eps: float = DEFAULT_CALIBRATION_EPS

    @classmethod
    def fit(
        cls,
        scores: np.ndarray,
        y_up: np.ndarray,
        *,
        eps: float = DEFAULT_CALIBRATION_EPS,
    ) -> Isotonic1D:
        eps_f = float(eps)
        if not (0.0 <= eps_f < 0.5):
            raise ValueError(f"eps must be in [0.0, 0.5), got {eps_f}")
        x = np.asarray(scores, dtype=np.float64).reshape(-1)
        y = np.asarray(y_up, dtype=np.float64).reshape(-1)
        keep = np.isfinite(x) & np.isfinite(y)
        x = x[keep]
        y = y[keep]
        if len(x) == 0:
            return cls(
                x_thresholds=np.array([0.0], dtype=np.float64),
                y_thresholds=np.array([0.5], dtype=np.float64),
                eps=eps_f,
            )
        if len(x) == 1:
            p = float(np.clip(y[0], eps_f, 1.0 - eps_f))
            return cls(
                x_thresholds=np.array([float(x[0])], dtype=np.float64),
                y_thresholds=np.array([p], dtype=np.float64),
                eps=eps_f,
            )
        iso = fit_isotonic(x, y)
        return cls(
            x_thresholds=np.asarray(iso.X_thresholds_, dtype=np.float64),
            y_thresholds=np.clip(
                np.asarray(iso.y_thresholds_, dtype=np.float64), eps_f, 1.0 - eps_f
            ),
            eps=eps_f,
        )

    def predict(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        c = np.interp(s, self.x_thresholds, self.y_thresholds)
        c = np.clip(c, self.eps, 1.0 - self.eps)
        return np.where(np.isfinite(s), c, np.nan)


Cal1D = Platt1D | Isotonic1D


@dataclass(frozen=True)
class MetaCalibrator:
    """Per-market (equity/ETF vs crypto) or pooled monotone calibrator for ``MetaLearner``.

    Serializes cleanly to ``isotonic.npz`` and transparently loads legacy ``@7`` pooled
    isotonic ``.npz`` files (containing ``x_thresholds``, ``y_thresholds``, ``eps``).
    """

    method: CalibrationMethod
    per_market: bool
    eps: float
    global_cal: Cal1D
    equity_cal: Cal1D | None = None
    crypto_cal: Cal1D | None = None
    platt_l2: float = DEFAULT_PLATT_L2

    @classmethod
    def fit(
        cls,
        scores: np.ndarray,
        labels: np.ndarray,
        *,
        asset_class: np.ndarray | None = None,
        method: CalibrationMethod = "platt",
        per_market: bool = True,
        eps: float = DEFAULT_CALIBRATION_EPS,
        platt_l2: float = DEFAULT_PLATT_L2,
        min_market_samples: int = DEFAULT_MIN_MARKET_SAMPLES,
    ) -> MetaCalibrator:
        """Fit ``s -> P(label == +1 | label != 0)`` overall and (optionally) per market."""
        if method not in ("platt", "isotonic"):
            raise ValueError(f"unsupported calibration method {method!r}")
        eps_f = float(eps)
        if not (0.0 <= eps_f < 0.5):
            raise ValueError(f"isotonic_eps must be in [0.0, 0.5), got {eps_f}")

        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(s) != len(y):
            raise ValueError(f"scores length ({len(s)}) != labels length ({len(y)})")

        keep = np.isfinite(s) & (y != 0)
        s_k = s[keep]
        y_up = (y[keep] == 1).astype(np.float64)

        def _fit_1d(x_arr: np.ndarray, y_arr: np.ndarray) -> Cal1D:
            if method == "platt":
                return Platt1D.fit(x_arr, y_arr, eps=eps_f, l2=platt_l2)
            return Isotonic1D.fit(x_arr, y_arr, eps=eps_f)

        global_cal = _fit_1d(s_k, y_up)
        equity_cal: Cal1D | None = None
        crypto_cal: Cal1D | None = None

        if per_market and asset_class is not None:
            ac = np.asarray(asset_class, dtype=np.int64).reshape(-1)
            if len(ac) != len(s):
                raise ValueError(f"asset_class length ({len(ac)}) != scores length ({len(s)})")
            ac_k = ac[keep]
            is_cr = ac_k == CRYPTO_CLASS_ID
            is_eq = ~is_cr
            equity_cal = (
                _fit_1d(s_k[is_eq], y_up[is_eq])
                if int(np.sum(is_eq)) >= int(min_market_samples)
                else global_cal
            )
            crypto_cal = (
                _fit_1d(s_k[is_cr], y_up[is_cr])
                if int(np.sum(is_cr)) >= int(min_market_samples)
                else global_cal
            )

        return cls(
            method=method,
            per_market=bool(per_market and equity_cal is not None and crypto_cal is not None),
            eps=eps_f,
            global_cal=global_cal,
            equity_cal=equity_cal,
            crypto_cal=crypto_cal,
            platt_l2=float(platt_l2),
        )

    def predict(
        self,
        scores: np.ndarray,
        asset_class: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map raw scores ``s`` monotonically to calibrated ``c in [eps, 1 - eps]``."""
        s = np.asarray(scores, dtype=np.float64)
        if (
            not self.per_market
            or asset_class is None
            or self.equity_cal is None
            or self.crypto_cal is None
        ):
            return self.global_cal.predict(s)

        ac = np.asarray(asset_class, dtype=np.int64)
        if ac.shape != s.shape:
            raise ValueError(f"asset_class shape {ac.shape} != scores shape {s.shape}")
        is_cr = ac == CRYPTO_CLASS_ID
        out = np.empty_like(s, dtype=np.float64)
        if np.any(~is_cr):
            out[~is_cr] = self.equity_cal.predict(s[~is_cr])
        if np.any(is_cr):
            out[is_cr] = self.crypto_cal.predict(s[is_cr])
        return out

    def describe(self) -> dict[str, object]:
        """Return a JSON-serializable summary of fitted calibrator parameters."""
        def _one(cal: Cal1D | None) -> dict[str, object] | None:
            if cal is None:
                return None
            if isinstance(cal, Platt1D):
                return {
                    "type": "platt",
                    "slope": float(cal.slope),
                    "intercept": float(cal.intercept),
                }
            return {
                "type": "isotonic",
                "n_thresholds": int(len(cal.x_thresholds)),
                "y_min": float(np.min(cal.y_thresholds)),
                "y_max": float(np.max(cal.y_thresholds)),
            }

        return {
            "method": self.method,
            "per_market": self.per_market,
            "eps": float(self.eps),
            "platt_l2": float(self.platt_l2),
            "global": _one(self.global_cal),
            "equity": _one(self.equity_cal),
            "crypto": _one(self.crypto_cal),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "cal_format": np.array(CAL_FORMAT_V2),
            "method": np.array(self.method),
            "per_market": np.array(self.per_market, dtype=np.bool_),
            "eps": np.array(self.eps, dtype=np.float64),
            "platt_l2": np.array(self.platt_l2, dtype=np.float64),
        }

        def _pack(prefix: str, cal: Cal1D | None) -> None:
            if cal is None:
                return
            if isinstance(cal, Platt1D):
                payload[f"{prefix}_slope"] = np.array(cal.slope, dtype=np.float64)
                payload[f"{prefix}_intercept"] = np.array(cal.intercept, dtype=np.float64)
            else:
                payload[f"{prefix}_x"] = cal.x_thresholds.astype(np.float64)
                payload[f"{prefix}_y"] = cal.y_thresholds.astype(np.float64)

        _pack("global", self.global_cal)
        if self.per_market:
            _pack("equity", self.equity_cal)
            _pack("crypto", self.crypto_cal)

        with path.open("wb") as f:
            np.savez(f, **payload)

    @classmethod
    def load(cls, path: Path) -> MetaCalibrator:
        with np.load(path) as z:
            # Legacy v1 format (e.g. meta_learner@7): x_thresholds, y_thresholds, eps
            if "cal_format" not in z:
                eps = float(z["eps"]) if "eps" in z else DEFAULT_CALIBRATION_EPS
                iso = Isotonic1D(
                    x_thresholds=z["x_thresholds"].astype(np.float64),
                    y_thresholds=z["y_thresholds"].astype(np.float64),
                    eps=eps,
                )
                return cls(
                    method="isotonic",
                    per_market=False,
                    eps=eps,
                    global_cal=iso,
                    equity_cal=None,
                    crypto_cal=None,
                )

            method_str = str(z["method"].item())
            if method_str not in ("platt", "isotonic"):
                raise ValueError(f"unknown calibration method in artifact: {method_str!r}")
            method: CalibrationMethod = method_str  # type: ignore[assignment]
            per_market = bool(z["per_market"].item())
            eps = float(z["eps"].item())
            platt_l2 = float(z["platt_l2"].item()) if "platt_l2" in z else DEFAULT_PLATT_L2

            def _unpack(prefix: str) -> Cal1D | None:
                if method == "platt":
                    sk, ik = f"{prefix}_slope", f"{prefix}_intercept"
                    if sk not in z or ik not in z:
                        return None
                    return Platt1D(
                        slope=float(z[sk].item()),
                        intercept=float(z[ik].item()),
                        eps=eps,
                    )
                xk, yk = f"{prefix}_x", f"{prefix}_y"
                if xk not in z or yk not in z:
                    return None
                return Isotonic1D(
                    x_thresholds=z[xk].astype(np.float64),
                    y_thresholds=z[yk].astype(np.float64),
                    eps=eps,
                )

            global_cal = _unpack("global")
            if global_cal is None:
                raise ValueError(f"corrupt calibrator artifact {path}: missing global calibrator")
            equity_cal = _unpack("equity") if per_market else None
            crypto_cal = _unpack("crypto") if per_market else None
            return cls(
                method=method,
                per_market=bool(per_market and equity_cal is not None and crypto_cal is not None),
                eps=eps,
                global_cal=global_cal,
                equity_cal=equity_cal,
                crypto_cal=crypto_cal,
                platt_l2=platt_l2,
            )


def compute_calibration_ece(
    convictions: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) on decisive tokens (``label != 0``)."""
    c = np.asarray(convictions, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    nz = (y != 0) & np.isfinite(c)
    if not np.any(nz):
        return float("nan")
    p = np.clip(c[nz], 0.0, 1.0)
    y_up = (y[nz] == 1).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n_tot = float(len(p))
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(float(np.mean(p[m])) - float(np.mean(y_up[m])))
    return float(ece)
