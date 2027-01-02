"""Baseline comparators from docs/PLAN.md 'When to keep a model' table.

All comparators are deterministic, CPU-only, strictly point-in-time (known_time <= run_time),
validate inputs against contracts.wiring.WIRING_TABLE, and emit SCORES_SCHEMA DataFrames.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from contracts.asof import filter_pit
from contracts.validators import _to_utc_ts, validate_scores
from contracts.wiring import WIRING_TABLE, validate_wiring_inputs
from src.models.n3_n6.dataset import resolve_decider_threshold
from src.paths import CONFIGS_DIR


def load_baselines_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load baselines.yaml overlaid with frozen rules.yaml and assets.yaml defaults."""
    cfg_path = Path(config_path) if config_path is not None else CONFIGS_DIR / "models" / "baselines.yaml"
    cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    rules_path = CONFIGS_DIR / "rules.yaml"
    if rules_path.is_file():
        rules = yaml.safe_load(rules_path.read_text(encoding="utf-8")) or {}
        f2_cfg = cfg.setdefault("benchmarks", {}).setdefault("f2_equal_size", {})
        shorts_r = rules.get("shorts", {})
        dir_r = rules.get("direction", {})
        filt_r = rules.get("filters", {})
        if "max_single_short_nav_frac" in shorts_r:
            f2_cfg["max_single_short_nav_frac"] = float(shorts_r["max_single_short_nav_frac"])
        if "min_account_equity_usd" in shorts_r:
            f2_cfg["min_account_equity_usd"] = float(shorts_r["min_account_equity_usd"])
        if "require_alpaca_easy_to_borrow" in shorts_r:
            f2_cfg["require_alpaca_easy_to_borrow"] = bool(shorts_r["require_alpaca_easy_to_borrow"])
        if "crypto_allow_short" in dir_r:
            f2_cfg["crypto_allow_short"] = bool(dir_r["crypto_allow_short"])
        if "skip_if_already_held" in filt_r:
            f2_cfg["skip_if_already_held"] = bool(filt_r["skip_if_already_held"])

        o4_cfg = cfg.setdefault("benchmarks", {}).setdefault("o4_fixed_vol_levels", {})
        exit_r = rules.get("starting_exit_levels", {})
        if "take_profit_daily_vol_mult" in exit_r:
            o4_cfg["take_profit_daily_vol_mult"] = float(exit_r["take_profit_daily_vol_mult"])
        if "stop_loss_daily_vol_mult" in exit_r:
            o4_cfg["stop_loss_daily_vol_mult"] = float(exit_r["stop_loss_daily_vol_mult"])
    return cfg


def _load_assets_yaml() -> dict[str, Any]:
    path = CONFIGS_DIR / "assets.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _is_crypto_asset(asset_id: str, crypto_set: set[str] | None = None) -> bool:
    aid = str(asset_id).upper()
    if crypto_set is not None and aid in crypto_set:
        return True
    return "/USD" in aid or aid.endswith("-USD") or aid.endswith("USDT")


def _make_scores_df(
    rows: list[dict[str, Any]],
    *,
    enforce_oof_gap: bool = False,
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            {
                "run_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "model_id": pd.Series(dtype="object"),
                "output_name": pd.Series(dtype="object"),
                "asset_id": pd.Series(dtype="object"),
                "value": pd.Series(dtype="float64"),
                "missing_flag": pd.Series(dtype="int8"),
                "fold_id": pd.Series(dtype="object"),
                "trained_through": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )
    df = pd.DataFrame(rows)
    df["run_time"] = pd.to_datetime(df["run_time"], utc=True).astype("datetime64[ns, UTC]")
    df["trained_through"] = pd.to_datetime(df["trained_through"], utc=True).astype("datetime64[ns, UTC]")
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    validate_scores(df, enforce_oof_gap=enforce_oof_gap, allow_live=True)
    return df


def _resolve_trained_through(run_time: pd.Timestamp, trained_through: pd.Timestamp | str | None) -> pd.Timestamp:
    return _to_utc_ts(trained_through) if trained_through is not None else run_time


def _compile_phrase_pattern(terms: Sequence[str]) -> re.Pattern[str] | None:
    cleaned = [t.strip() for t in terms if t and str(t).strip()]
    if not cleaned:
        return None
    # Match longest phrases first with word boundaries
    ordered = sorted(set(cleaned), key=len, reverse=True)
    body = "|".join(re.escape(term) for term in ordered)
    return re.compile(rf"\b(?:{body})\b", flags=re.IGNORECASE)


def _article_text(row: Mapping[str, Any]) -> str:
    hl = row.get("headline")
    bd = row.get("body")
    parts: list[str] = []
    if hl is not None and not (isinstance(hl, float) and np.isnan(hl)):
        parts.append(str(hl))
    if bd is not None and not (isinstance(bd, float) and np.isnan(bd)):
        parts.append(str(bd))
    return " ".join(parts).strip()


def _extract_n2_probs(
    score_inputs: Mapping[str, Any] | None,
    run_time: pd.Timestamp,
) -> tuple[float | None, float | None]:
    """Read latest N2 (equities_prob, crypto_prob) <= run_time if provided."""
    if not score_inputs or "N2" not in score_inputs or score_inputs["N2"] is None:
        return None, None
    n2 = score_inputs["N2"]
    if isinstance(n2, Mapping):
        eq_p = n2.get("trade_equities_prob")
        cr_p = n2.get("trade_crypto_prob")
        return (
            float(eq_p) if eq_p is not None and np.isfinite(float(eq_p)) else None,
            float(cr_p) if cr_p is not None and np.isfinite(float(cr_p)) else None,
        )
    if isinstance(n2, pd.DataFrame) and not n2.empty:
        sub = n2.loc[n2["model_id"] == "N2"].copy()
        if sub.empty:
            return None, None
        sub = sub.loc[pd.to_datetime(sub["run_time"], utc=True) <= run_time]
        if "trained_through" in sub.columns and not sub.empty:
            sub = sub.loc[pd.to_datetime(sub["trained_through"], utc=True) <= run_time]
        sub = sub.sort_values("run_time")
        if sub.empty:
            return None, None
        eq_p = None
        cr_p = None
        for out_name, target in (("trade_equities_prob", "eq"), ("trade_crypto_prob", "cr")):
            rows = sub.loc[sub["output_name"] == out_name]
            if not rows.empty:
                last = rows.iloc[-1]
                if int(last["missing_flag"]) == 0 and np.isfinite(float(last["value"])):
                    if target == "eq":
                        eq_p = float(last["value"])
                    else:
                        cr_p = float(last["value"])
        return eq_p, cr_p
    return None, None


def _extract_n1_weights(
    score_inputs: Mapping[str, Any] | None,
    run_time: pd.Timestamp,
) -> dict[str, float]:
    """Read article_id -> relevance weight from N1 scores <= run_time (missing_flag=0 only)."""
    if not score_inputs or "N1" not in score_inputs or score_inputs["N1"] is None:
        return {}
    n1 = score_inputs["N1"]
    if isinstance(n1, Mapping):
        return {
            str(k): float(np.clip(float(v), 0.0, 1.0))
            for k, v in n1.items()
            if v is not None and np.isfinite(float(v))
        }
    if isinstance(n1, pd.DataFrame) and not n1.empty:
        sub = n1.loc[(n1["model_id"] == "N1") & (n1["output_name"] == "relevance")].copy()
        if sub.empty:
            return {}
        sub = sub.loc[pd.to_datetime(sub["run_time"], utc=True) <= run_time]
        if "trained_through" in sub.columns and not sub.empty:
            sub = sub.loc[pd.to_datetime(sub["trained_through"], utc=True) <= run_time]
        sub = sub.sort_values("run_time")
        sub = sub.loc[sub["missing_flag"] == 0]
        if sub.empty:
            return {}
        out: dict[str, float] = {}
        for row in sub.itertuples(index=False):
            val = float(row.value)
            if np.isfinite(val):
                out[str(row.asset_id)] = float(np.clip(val, 0.0, 1.0))
        return out
    return {}


def _extract_symbols(val: Any) -> set[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    if isinstance(val, (list, tuple, set)):
        return {str(s).upper() for s in val}
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        seq = val.tolist()
        if isinstance(seq, list):
            return {str(s).upper() for s in seq}
    return {str(val).upper()}


# ---------------------------------------------------------------------------
# 1. N1 Baseline: simple keyword-count relevance scorer
# ---------------------------------------------------------------------------


class KeywordFilterBaseline:
    """PLAN.md N1 baseline: keyword-count relevance score normalized into [0, 1]."""

    model_id = "N1"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        base_cfg = load_baselines_config()["benchmarks"]["n1_keyword_filter"]
        self.config: dict[str, Any] = {**base_cfg, **dict(config or {})}
        self.method = str(self.config.get("method", "linear_clip"))
        self.norm_divisor = max(float(self.config.get("norm_divisor", 5.0)), 1e-6)
        self.keywords: list[str] = [str(k) for k in self.config.get("keywords", [])]
        self._pattern = _compile_phrase_pattern(self.keywords)

    def count_keywords(self, text: str | None) -> int:
        if not text or self._pattern is None:
            return 0
        return len(self._pattern.findall(str(text)))

    def score_text(self, text: str | None) -> float:
        hits = self.count_keywords(text)
        if self.method == "linear_clip":
            return float(np.clip(hits / self.norm_divisor, 0.0, 1.0))
        if self.method == "saturating":
            return float(hits / (hits + self.norm_divisor))
        raise ValueError(f"Unknown keyword filter method '{self.method}'.")

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        raw_inputs: Mapping[str, Any] | None,
        score_inputs: Mapping[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
        )
        rt = _to_utc_ts(run_time)
        tt = _resolve_trained_through(rt, trained_through)
        articles = (raw_inputs or {}).get("articles_since_last_run")
        if articles is None or (isinstance(articles, pd.DataFrame) and articles.empty):
            return _make_scores_df([])
        pit = filter_pit(articles, rt, time_col="known_time", reject_future=False)
        if pit.empty:
            return _make_scores_df([])

        rows: list[dict[str, Any]] = []
        for rec in pit.to_dict(orient="records"):
            art_id = str(rec["article_id"])
            text = _article_text(rec)
            if not text:
                val = 0.0
                miss = 1
            else:
                val = self.score_text(text)
                miss = 0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": "relevance",
                    "asset_id": art_id,
                    "value": val,
                    "missing_flag": miss,
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
        return _make_scores_df(rows)


# ---------------------------------------------------------------------------
# 2. N2 Baseline: always answering "both"
# ---------------------------------------------------------------------------


class AlwaysBothDeciderBaseline:
    """PLAN.md N2 baseline: always predicts trade_equities_prob=1.0, trade_crypto_prob=1.0."""

    model_id = "N2"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        base_cfg = load_baselines_config()["benchmarks"]["n2_always_both"]
        self.config: dict[str, Any] = {**base_cfg, **dict(config or {})}
        self.equities_asset_id = str(self.config.get("equities_asset_id", "SPY"))
        self.crypto_asset_id = str(self.config.get("crypto_asset_id", "BTC/USD"))

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: Mapping[str, Any] | None = None,
        raw_inputs: Mapping[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
        )
        rt = _to_utc_ts(run_time)
        tt = _resolve_trained_through(rt, trained_through)
        rows = [
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": "trade_equities_prob",
                "asset_id": self.equities_asset_id,
                "value": float(self.config.get("trade_equities_prob", 1.0)),
                "missing_flag": 0,
                "fold_id": fold_id,
                "trained_through": tt,
            },
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": "trade_crypto_prob",
                "asset_id": self.crypto_asset_id,
                "value": float(self.config.get("trade_crypto_prob", 1.0)),
                "missing_flag": 0,
                "fold_id": fold_id,
                "trained_through": tt,
            },
        ]
        return _make_scores_df(rows)


# ---------------------------------------------------------------------------
# 3. N3-N6 Baseline: basic lexicon sentiment score
# ---------------------------------------------------------------------------


class LexiconSentimentBaseline:
    """PLAN.md N3-N6 baseline: basic positive/negative word lexicon sentiment weighted by N1."""

    def __init__(self, model_id: str = "N3", config: Mapping[str, Any] | None = None) -> None:
        if model_id not in ("N3", "N4", "N5", "N6"):
            raise ValueError(f"LexiconSentimentBaseline supports N3..N6, got '{model_id}'.")
        self.model_id = model_id
        self.spec = WIRING_TABLE[model_id]
        base_cfg = load_baselines_config()["benchmarks"]["n3_n6_lexicon_sentiment"]
        user_cfg = dict(config or {})
        self.config: dict[str, Any] = {**base_cfg, **user_cfg}
        assets_cfg = _load_assets_yaml()
        self.sector_etfs: list[str] = list(
            self.config.get("sector_etfs") or list(assets_cfg.get("sector_etfs", {}).values())
        )
        self.approved_coins: list[str] = list(
            self.config.get("approved_coins")
            or list(assets_cfg.get("crypto_core", [])) + list(assets_cfg.get("crypto_alts_candidates", []))
        )
        self.smoothing = max(float(self.config.get("smoothing", 1.0)), 1e-6)
        market = "equities" if model_id in ("N3", "N5") else "crypto"
        mkt_thresh_key = f"decider_threshold_{market}"
        if "decider_threshold" in user_cfg and mkt_thresh_key not in user_cfg:
            self.decider_threshold = float(user_cfg["decider_threshold"])
        else:
            self.decider_threshold = resolve_decider_threshold(self.config, market)
        self.equity_benchmark = str(self.config.get("equity_benchmark", "SPY"))
        self.crypto_benchmark = str(self.config.get("crypto_benchmark", "BTC/USD"))
        self.macro_sources = {
            str(s).lower() for s in self.config.get("macro_sources", ["fed", "fed_fomc", "gdelt"])
        } | {"fed", "fed_fomc"}
        self._pos_pat = _compile_phrase_pattern(self.config.get("positive_words", []))
        self._neg_pat = _compile_phrase_pattern(self.config.get("negative_words", []))

    def score_text(self, text: str | None) -> float:
        """Compute lexicon sentiment in [-1, 1] as (pos - neg) / (pos + neg + smoothing)."""
        if not text:
            return 0.0
        s = str(text)
        pos = len(self._pos_pat.findall(s)) if self._pos_pat is not None else 0
        neg = len(self._neg_pat.findall(s)) if self._neg_pat is not None else 0
        if pos == 0 and neg == 0:
            return 0.0
        return float(np.clip((pos - neg) / (pos + neg + self.smoothing), -1.0, 1.0))

    def _weighted_mean_sentiment(
        self,
        records: list[dict[str, Any]],
        weights: Mapping[str, float],
    ) -> tuple[float, int]:
        if not records:
            return 0.0, 1
        num = 0.0
        den = 0.0
        unweighted_scores: list[float] = []
        for rec in records:
            text = _article_text(rec)
            if not text:
                continue
            sc = self.score_text(text)
            unweighted_scores.append(sc)
            art_id = str(rec["article_id"])
            w = float(weights.get(art_id, 1.0)) if weights else 1.0
            if w <= 0.0 or not np.isfinite(w):
                continue
            num += w * sc
            den += w
        if not unweighted_scores:
            return 0.0, 1
        if den <= 0.0:
            return float(np.clip(float(np.mean(unweighted_scores)), -1.0, 1.0)), 0
        return float(np.clip(num / den, -1.0, 1.0)), 0

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: Mapping[str, Any] | None = None,
        raw_inputs: Mapping[str, Any] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
        )
        rt = _to_utc_ts(run_time)
        tt = _resolve_trained_through(rt, trained_through)
        is_equity = self.model_id in ("N3", "N5")
        art_key = "equity_articles" if is_equity else "crypto_articles"
        out_name = self.spec.output_names[0]

        n2_provided = bool(score_inputs and "N2" in score_inputs and score_inputs["N2"] is not None)
        eq_prob, cr_prob = _extract_n2_probs(score_inputs, rt)
        market_prob = eq_prob if is_equity else cr_prob
        n2_missing = n2_provided and (market_prob is None)
        market_disabled = (market_prob is not None and market_prob < self.decider_threshold) or n2_missing

        if market_disabled:
            targets = (
                [self.equity_benchmark]
                if self.model_id == "N3"
                else (
                    [self.crypto_benchmark]
                    if self.model_id == "N4"
                    else (self.sector_etfs if self.model_id == "N5" else self.approved_coins)
                )
            )
            return _make_scores_df(
                [
                    {
                        "run_time": rt,
                        "model_id": self.model_id,
                        "output_name": out_name,
                        "asset_id": aid,
                        "value": 0.0,
                        "missing_flag": 1,
                        "fold_id": fold_id,
                        "trained_through": tt,
                    }
                    for aid in targets
                ]
            )

        articles = (raw_inputs or {}).get(art_key)
        records: list[dict[str, Any]] = []
        if isinstance(articles, pd.DataFrame) and not articles.empty:
            pit = filter_pit(articles, rt, time_col="known_time", reject_future=False)
            records = pit.to_dict(orient="records")

        n1_weights = _extract_n1_weights(score_inputs, rt)
        mkt_sent, mkt_miss = self._weighted_mean_sentiment(records, n1_weights)

        rows: list[dict[str, Any]] = []
        if self.model_id in ("N3", "N4"):
            aid = self.equity_benchmark if self.model_id == "N3" else self.crypto_benchmark
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": out_name,
                    "asset_id": aid,
                    "value": mkt_sent,
                    "missing_flag": mkt_miss,
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
        else:
            targets = self.sector_etfs if self.model_id == "N5" else self.approved_coins
            scale = float(
                self.config.get("return_scale_n5", 0.02)
                if self.model_id == "N5"
                else self.config.get("return_scale_n6", 0.04)
            )
            for aid in targets:
                aid_u = aid.upper()
                ticker_base = aid_u.split("/")[0]
                matched = [
                    r
                    for r in records
                    if aid_u in _extract_symbols(r.get("symbols"))
                    or ticker_base in _extract_symbols(r.get("symbols"))
                    or str(r.get("source", "")).lower() in self.macro_sources
                ]
                if matched:
                    sent, miss = self._weighted_mean_sentiment(matched, n1_weights)
                else:
                    sent, miss = mkt_sent, mkt_miss
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": self.model_id,
                        "output_name": out_name,
                        "asset_id": aid,
                        "value": float(sent * scale),
                        "missing_flag": miss,
                        "fold_id": fold_id,
                        "trained_through": tt,
                    }
                )
        return _make_scores_df(rows)


# ---------------------------------------------------------------------------
# 4. F1 Baseline: ranking by recent returns (momentum)
# ---------------------------------------------------------------------------


class MomentumRankerBaseline:
    """PLAN.md F1 baseline: ranks candidate equities & coins by trailing PIT return."""

    model_id = "F1"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        base_cfg = load_baselines_config()["benchmarks"]["f1_momentum_ranker"]
        self.config: dict[str, Any] = {**base_cfg, **dict(config or {})}
        self.lookback_days = int(self.config.get("lookback_days", 20))
        self.min_obs = int(self.config.get("min_observations", 2))
        self.decider_threshold = float(self.config.get("decider_threshold", 0.50))

    def _compute_trailing_returns_from_series(
        self,
        series_df: pd.DataFrame,
        run_time: pd.Timestamp,
        assets: Sequence[str] | None = None,
    ) -> dict[str, float]:
        pit = filter_pit(series_df, run_time, time_col="known_time", reject_future=False)
        if pit.empty:
            return {}
        sub = pit.loc[pit["field"] == "close_1d"].copy()
        if sub.empty:
            return {}
        if assets is not None:
            sub = sub.loc[sub["asset_id"].isin(list(assets))].copy()
        # First-published deduplication (earliest known_time per asset/event_time)
        sub = (
            sub.sort_values(["asset_id", "event_time", "known_time", "source", "value"])
            .drop_duplicates(subset=["asset_id", "event_time"], keep="first")
            .sort_values(["asset_id", "event_time"])
        )
        out: dict[str, float] = {}
        for aid, grp in sub.groupby("asset_id", sort=True):
            closes = pd.to_numeric(grp["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            closes = closes[np.isfinite(closes) & (closes > 0.0)]
            if closes.size < self.min_obs:
                out[str(aid)] = float("nan")
                continue
            step = min(self.lookback_days, closes.size - 1)
            ret = float(closes[-1] / closes[-1 - step] - 1.0)
            out[str(aid)] = ret if np.isfinite(ret) else float("nan")
        return out

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        raw_inputs: Mapping[str, Any] | None,
        score_inputs: Mapping[str, Any] | None = None,
        candidate_assets: Sequence[str] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
        )
        rt = _to_utc_ts(run_time)
        tt = _resolve_trained_through(rt, trained_through)
        eq_prob, cr_prob = _extract_n2_probs(score_inputs, rt)

        af = (raw_inputs or {}).get("asset_features")
        mom_scores: dict[str, float] = {}
        if isinstance(af, pd.DataFrame) and not af.empty:
            if {"asset_id", "event_time", "known_time", "field", "value"}.issubset(af.columns):
                mom_scores = self._compute_trailing_returns_from_series(af, rt, candidate_assets)
            elif "asset_id" in af.columns:
                ret_col = next(
                    (c for c in ("recent_return", f"ret_{self.lookback_days}d", "ret_20d", "momentum", "return") if c in af.columns),
                    None,
                )
                if ret_col is not None:
                    work = af.copy()
                    if "known_time" in work.columns:
                        work = filter_pit(work, rt, time_col="known_time", reject_future=False)
                    for row in work.itertuples(index=False):
                        aid = str(getattr(row, "asset_id"))
                        if candidate_assets is not None and aid not in candidate_assets:
                            continue
                        val = float(getattr(row, ret_col))
                        mom_scores[aid] = val if np.isfinite(val) else float("nan")
        elif isinstance(af, Mapping):
            for aid, val in af.items():
                if candidate_assets is not None and str(aid) not in candidate_assets:
                    continue
                fv = float(val) if val is not None else float("nan")
                mom_scores[str(aid)] = fv if np.isfinite(fv) else float("nan")

        if candidate_assets is not None:
            ordered_assets = list(dict.fromkeys(str(a) for a in candidate_assets))
        else:
            ordered_assets = sorted(mom_scores.keys())

        rows: list[dict[str, Any]] = []
        for aid in ordered_assets:
            is_cr = _is_crypto_asset(aid)
            market_off = (cr_prob is not None and cr_prob < self.decider_threshold) if is_cr else (
                eq_prob is not None and eq_prob < self.decider_threshold
            )
            val = mom_scores.get(aid, float("nan"))
            if market_off or not np.isfinite(val):
                out_val = 0.0
                miss = 1
            else:
                out_val = float(val)
                miss = 0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": "rank_score",
                    "asset_id": aid,
                    "value": out_val,
                    "missing_flag": miss,
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
        return _make_scores_df(rows)


# ---------------------------------------------------------------------------
# 5. F2 Baseline: equal-sized positions (3% short cap & long-only crypto)
# ---------------------------------------------------------------------------


def compute_causal_asset_vols(
    candles: Any,
    run_time: pd.Timestamp,
    asset_ids: Sequence[str] | None = None,
    *,
    window: int = 20,
    vol_floor: float = 0.005,
    vol_cap: float = 0.15,
) -> dict[str, float]:
    """Compute strictly causal trailing daily log-return volatility per asset (known_time <= run_time)."""
    if not isinstance(candles, pd.DataFrame) or candles.empty:
        return {}
    pit = filter_pit(candles, run_time, time_col="known_time", reject_future=False)
    if pit.empty:
        return {}
    if "field" in pit.columns:
        sub = pit.loc[pit["field"] == "close_1d"]
    else:
        sub = pit
    if sub.empty:
        return {}
    if asset_ids is not None:
        aids_set = {str(a) for a in asset_ids}
        sub = sub.loc[sub["asset_id"].astype(str).isin(aids_set)]
        if sub.empty:
            return {}
    dedup = (
        sub.sort_values(["asset_id", "event_time", "known_time"])
        .drop_duplicates(subset=["asset_id", "event_time"], keep="last")
    )
    vols: dict[str, float] = {}
    win = max(int(window), 2)
    for aid, grp in dedup.groupby("asset_id", sort=False):
        c = pd.to_numeric(grp["value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        c = c[np.isfinite(c) & (c > 0.0)]
        if c.size < 3:
            continue
        tail = c[-(win + 1) :]
        lr = np.diff(np.log(tail))
        if lr.size < 2:
            continue
        s = float(np.std(lr, ddof=1))
        if np.isfinite(s) and s > 0.0:
            vols[str(aid)] = float(np.clip(s, vol_floor, vol_cap))
    return vols


class EqualSizeBaseline:
    """PLAN.md F2 baseline: equal-dollar or inverse-volatility allocation respecting rules.yaml constraints."""

    model_id = "F2"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        base_cfg = load_baselines_config()["benchmarks"]["f2_equal_size"]
        self.config: dict[str, Any] = {**base_cfg, **dict(config or {})}
        self.top_k_long = int(self.config.get("top_k_long", 10))
        self.bottom_k_short = int(self.config.get("bottom_k_short", 5))
        self.target_gross_frac = float(self.config.get("target_gross_frac", 1.0))
        self.max_single_long_nav_frac = float(self.config.get("max_single_long_nav_frac", 0.08))
        self.max_single_short_nav_frac = float(self.config.get("max_single_short_nav_frac", 0.03))
        self.min_account_equity_usd = float(self.config.get("min_account_equity_usd", 2000.0))
        self.crypto_allow_short = bool(self.config.get("crypto_allow_short", False))
        self.cash_buffer_frac = float(self.config.get("cash_buffer_frac", 0.10))
        self.weighting_mode = str(self.config.get("weighting_mode", "equal")).strip().lower()
        self.vol_window = int(self.config.get("vol_window", 20))
        self.vol_floor = float(self.config.get("vol_floor", 0.005))
        self.vol_cap = float(self.config.get("vol_cap", 0.15))
        self.default_daily_vol = float(self.config.get("default_daily_vol", 0.02))
        self.skip_if_already_held = bool(self.config.get("skip_if_already_held", True))
        self.require_etb = bool(self.config.get("require_alpaca_easy_to_borrow", True))
        self.decider_threshold = float(self.config.get("decider_threshold", 0.50))
        self.min_dollar_trade = float(self.config.get("min_dollar_trade", 1.0))

    def compute_equal_sizes(
        self,
        rank_scores: Mapping[str, float],
        *,
        nav_usd: float,
        available_cash_usd: float | None = None,
        open_positions: Sequence[str] | Mapping[str, float] | None = None,
        easy_to_borrow: Mapping[str, bool] | None = None,
        equities_enabled: bool = True,
        crypto_enabled: bool = True,
        asset_vols: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Compute signed target dollars per asset (positive=long, negative=short, 0=skip)."""
        nav = float(nav_usd)
        if not np.isfinite(nav) or nav <= 0.0:
            return {str(k): 0.0 for k in rank_scores}
        cash = nav if available_cash_usd is None else max(float(available_cash_usd), 0.0)
        held: set[str] = set()
        if open_positions is not None:
            if isinstance(open_positions, Mapping):
                held = {str(k) for k, v in open_positions.items() if abs(float(v)) > 0.0}
            else:
                held = {str(k) for k in open_positions}

        # Filter eligible candidates
        eligible: list[tuple[str, float]] = []
        for aid, sc in rank_scores.items():
            a = str(aid)
            if sc is None or not np.isfinite(float(sc)):
                continue
            if self.skip_if_already_held and a in held:
                continue
            is_cr = _is_crypto_asset(a)
            if is_cr and not crypto_enabled:
                continue
            if not is_cr and not equities_enabled:
                continue
            eligible.append((a, float(sc)))

        out: dict[str, float] = {str(k): 0.0 for k in rank_scores}
        if not eligible:
            return out

        eligible.sort(key=lambda x: (-x[1], x[0]))

        # Select longs (top_k strictly positive rank_score; bearish stocks/coins are never bought)
        longs: list[str] = []
        for aid, sc in eligible:
            if len(longs) >= self.top_k_long:
                break
            if sc > 0.0:
                longs.append(aid)

        # Select shorts (bottom_k stocks ONLY, respecting min_equity, crypto long-only, ETB)
        shorts: list[str] = []
        can_short = nav >= self.min_account_equity_usd
        if can_short and self.bottom_k_short > 0:
            long_set = set(longs)
            for aid, sc in reversed(eligible):
                if len(shorts) >= self.bottom_k_short:
                    break
                if aid in long_set:
                    continue
                if _is_crypto_asset(aid) and not self.crypto_allow_short:
                    continue
                if sc >= 0.0:
                    continue
                if self.require_etb and easy_to_borrow is not None and not bool(easy_to_borrow.get(aid, False)):
                    continue
                shorts.append(aid)

        selected = longs + shorts
        if not selected:
            return out

        budget = min(cash, nav * max(0.0, 1.0 - self.cash_buffer_frac))
        target_gross = min(budget, nav * self.target_gross_frac)

        max_long = nav * self.max_single_long_nav_frac
        max_short = nav * self.max_single_short_nav_frac

        if self.weighting_mode == "inverse_vol" and asset_vols:
            inv_vols: dict[str, float] = {}
            for aid in selected:
                raw_v = asset_vols.get(aid, self.default_daily_vol)
                v = float(raw_v) if (raw_v is not None and np.isfinite(float(raw_v)) and float(raw_v) > 0.0) else self.default_daily_vol
                v_clamped = float(np.clip(v, self.vol_floor, self.vol_cap))
                inv_vols[aid] = 1.0 / v_clamped
            tot_iv = sum(inv_vols.values())
            raw_legs = {aid: target_gross * (inv_vols[aid] / tot_iv) for aid in selected} if tot_iv > 0.0 else {
                aid: target_gross / float(len(selected)) for aid in selected
            }
        else:
            equal_leg = target_gross / float(len(selected))
            raw_legs = {aid: equal_leg for aid in selected}

        allocations: dict[str, float] = {}
        for aid in longs:
            allocations[aid] = min(raw_legs[aid], max_long)
        for aid in shorts:
            allocations[aid] = -min(raw_legs[aid], max_short)

        # Scale down uniformly if total gross exceeds available budget
        gross = sum(abs(v) for v in allocations.values())
        if gross > budget and gross > 0.0:
            scale = budget / gross
            allocations = {k: v * scale for k, v in allocations.items()}

        for aid, amt in allocations.items():
            if abs(amt) >= self.min_dollar_trade:
                out[aid] = float(amt)
        return out

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: Mapping[str, Any] | None = None,
        raw_inputs: Mapping[str, Any] | None = None,
        easy_to_borrow: Mapping[str, bool] | None = None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
        )
        rt = _to_utc_ts(run_time)
        tt = _resolve_trained_through(rt, trained_through)

        eq_prob, cr_prob = _extract_n2_probs(score_inputs, rt)
        eq_on = True if eq_prob is None else eq_prob >= self.decider_threshold
        cr_on = True if cr_prob is None else cr_prob >= self.decider_threshold

        # Parse F1 rank scores
        rank_map: dict[str, float] = {}
        f1 = (score_inputs or {}).get("F1")
        if isinstance(f1, pd.DataFrame) and not f1.empty:
            sub = f1.loc[(f1["model_id"] == "F1") & (f1["output_name"] == "rank_score")].copy()
            sub = sub.loc[pd.to_datetime(sub["run_time"], utc=True) <= rt].sort_values("run_time")
            sub = sub.drop_duplicates(subset=["asset_id"], keep="last")
            for row in sub.itertuples(index=False):
                if int(row.missing_flag) == 0 and np.isfinite(float(row.value)):
                    rank_map[str(row.asset_id)] = float(row.value)
        elif isinstance(f1, Mapping):
            for k, v in f1.items():
                if v is not None and np.isfinite(float(v)):
                    rank_map[str(k)] = float(v)

        cash_raw = (raw_inputs or {}).get("cash", 100000.0)
        cash = float(cash_raw) if cash_raw is not None and np.isfinite(float(cash_raw)) else 0.0
        open_pos = (raw_inputs or {}).get("open_positions")
        pos_value = 0.0
        held_list: list[str] = []
        if isinstance(open_pos, Mapping):
            for k, v in open_pos.items():
                fv = float(v)
                if abs(fv) > 0.0:
                    held_list.append(str(k))
                    pos_value += abs(fv)
        elif isinstance(open_pos, pd.DataFrame) and not open_pos.empty:
            if "asset_id" in open_pos.columns:
                held_list = [str(x) for x in open_pos["asset_id"].tolist()]
            if "market_value" in open_pos.columns:
                pos_value = float(pd.to_numeric(open_pos["market_value"], errors="coerce").abs().sum())
        elif isinstance(open_pos, (list, tuple, set)):
            held_list = [str(x) for x in open_pos]

        nav_usd = cash + pos_value
        asset_vols = (
            compute_causal_asset_vols(
                (raw_inputs or {}).get("recent_candles"),
                rt,
                list(rank_map.keys()),
                window=self.vol_window,
                vol_floor=self.vol_floor,
                vol_cap=self.vol_cap,
            )
            if self.weighting_mode == "inverse_vol"
            else None
        )
        sizes = self.compute_equal_sizes(
            rank_map,
            nav_usd=nav_usd,
            available_cash_usd=cash,
            open_positions=held_list,
            easy_to_borrow=easy_to_borrow,
            equities_enabled=eq_on,
            crypto_enabled=cr_on,
            asset_vols=asset_vols,
        )

        rows = [
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": "target_dollars",
                "asset_id": aid,
                "value": float(amt),
                "missing_flag": 0 if abs(amt) > 0.0 else 1,
                "fold_id": fold_id,
                "trained_through": tt,
            }
            for aid, amt in sorted(sizes.items())
        ]
        return _make_scores_df(rows)


# ---------------------------------------------------------------------------
# 6. O4 Baseline: fixed 2.8x daily vol TP / 1.4x daily vol SL
# ---------------------------------------------------------------------------


def compute_fixed_vol_levels(
    entry_price: float,
    daily_vol: float,
    *,
    direction: str = "long",
    tp_mult: float = 2.8,
    sl_mult: float = 1.4,
    min_daily_vol: float = 1e-4,
    max_daily_vol: float = 0.50,
    min_price_frac: float = 1e-4,
) -> dict[str, float]:
    """Compute valid strictly ordered (entry, take_profit, stop_loss) using fixed daily-vol multiples."""
    entry = float(entry_price)
    if not np.isfinite(entry) or entry <= 0.0:
        raise ValueError(f"entry_price must be finite and > 0, got {entry_price}.")
    vol = float(np.clip(daily_vol if np.isfinite(daily_vol) else min_daily_vol, min_daily_vol, max_daily_vol))
    min_px = entry * float(min_price_frac)
    dir_norm = str(direction).strip().lower()
    if dir_norm in ("long", "buy", "bull", "bullish"):
        tp = entry * (1.0 + float(tp_mult) * vol)
        sl = max(min_px, entry * (1.0 - float(sl_mult) * vol))
        if sl >= entry:
            sl = max(min_px, entry * (1.0 - min_price_frac))
        if tp <= entry:
            tp = entry * (1.0 + min_price_frac)
    elif dir_norm in ("short", "sell", "bear", "bearish"):
        tp = max(min_px, entry * (1.0 - float(tp_mult) * vol))
        sl = entry * (1.0 + float(sl_mult) * vol)
        if tp >= entry:
            tp = max(min_px, entry * (1.0 - min_price_frac))
        if sl <= entry:
            sl = entry * (1.0 + min_price_frac)
    else:
        raise ValueError(f"Unknown direction '{direction}'. Use 'long' or 'short'.")
    return {
        "entry_price": float(entry),
        "take_profit_price": float(tp),
        "stop_loss_price": float(sl),
    }


class FixedVolExitBaseline:
    """PLAN.md O4 baseline: fixed 2.8x daily vol take profit / 1.4x daily vol stop loss."""

    model_id = "O4"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        base_cfg = load_baselines_config()["benchmarks"]["o4_fixed_vol_levels"]
        self.config: dict[str, Any] = {**base_cfg, **dict(config or {})}
        self.tp_mult = float(self.config.get("take_profit_daily_vol_mult", 2.8))
        self.sl_mult = float(self.config.get("stop_loss_daily_vol_mult", 1.4))
        self.default_horizon_days = float(self.config.get("default_horizon_days", 10.0))
        self.crypto_horizon_days = float(self.config.get("crypto_horizon_days", 14.0))
        self.default_daily_vol = float(self.config.get("default_daily_vol", 0.02))
        self.min_daily_vol = float(self.config.get("min_daily_vol", 1e-4))
        self.max_daily_vol = float(self.config.get("max_daily_vol", 0.50))
        self.min_price_frac = float(self.config.get("min_price_frac", 1e-4))
        self.fallback_ref_price = float(self.config.get("fallback_ref_price", 100.0))

    def _extract_model_outputs(
        self,
        score_inputs: Mapping[str, Any] | None,
        model_id: str,
        run_time: pd.Timestamp,
    ) -> dict[str, dict[str, tuple[float, int]]]:
        """Return {asset_id: {output_name: (value, missing_flag)}}."""
        out: dict[str, dict[str, tuple[float, int]]] = {}
        if not score_inputs or model_id not in score_inputs or score_inputs[model_id] is None:
            return out
        obj = score_inputs[model_id]
        if isinstance(obj, pd.DataFrame) and not obj.empty:
            sub = obj.loc[obj["model_id"] == model_id].copy()
            sub = sub.loc[pd.to_datetime(sub["run_time"], utc=True) <= run_time].sort_values("run_time")
            sub = sub.drop_duplicates(subset=["asset_id", "output_name"], keep="last")
            for row in sub.itertuples(index=False):
                aid = str(row.asset_id)
                out.setdefault(aid, {})[str(row.output_name)] = (float(row.value), int(row.missing_flag))
        elif isinstance(obj, Mapping):
            # Support {output_name: val} (single asset) or {asset_id: {output_name: val}}
            if any(isinstance(v, Mapping) for v in obj.values()):
                for aid, inner in obj.items():
                    if isinstance(inner, Mapping):
                        out[str(aid)] = {
                            str(k): (float(v), 0) if v is not None and np.isfinite(float(v)) else (0.0, 1)
                            for k, v in inner.items()
                        }
            else:
                out["SPY"] = {
                    str(k): (float(v), 0) if v is not None and np.isfinite(float(v)) else (0.0, 1)
                    for k, v in obj.items()
                }
        return out

    def predict(
        self,
        *,
        run_time: pd.Timestamp | str,
        score_inputs: Mapping[str, Any] | None = None,
        raw_inputs: Mapping[str, Any] | None = None,
        assets: Sequence[str] | None = None,
        directions: Mapping[str, str] | None = None,
        vol_is_daily: bool = False,
        fold_id: str = "live",
        trained_through: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        # O4 receives ZERO raw inputs per Wiring Table!
        validate_wiring_inputs(
            self.model_id,
            score_models=(score_inputs or {}).keys(),
            raw_input_keys=(raw_inputs or {}).keys(),
        )
        rt = _to_utc_ts(run_time)
        tt = _resolve_trained_through(rt, trained_through)

        o1 = self._extract_model_outputs(score_inputs, "O1", rt)
        o2 = self._extract_model_outputs(score_inputs, "O2", rt)
        o3 = self._extract_model_outputs(score_inputs, "O3", rt)

        if assets is not None:
            asset_list = list(dict.fromkeys(str(a) for a in assets))
        else:
            asset_list = sorted(set(o1) | set(o2) | set(o3))
        if not asset_list:
            return _make_scores_df([])

        rows: list[dict[str, Any]] = []
        for aid in asset_list:
            m1 = o1.get(aid, {})
            m2 = o2.get(aid, {})
            m3 = o3.get(aid, {})
            any_missing = 0

            # Entry price from O2 optimal_limit_price
            ent_pair = m2.get("optimal_limit_price")
            if ent_pair is not None and ent_pair[1] == 0 and np.isfinite(ent_pair[0]) and ent_pair[0] > 0.0:
                entry = float(ent_pair[0])
            else:
                entry = self.fallback_ref_price
                any_missing = 1

            # Daily volatility from O3 path_vol (converted from horizon vol unless vol_is_daily=True)
            vol_pair = m3.get("path_vol")
            if vol_pair is not None and vol_pair[1] == 0 and np.isfinite(vol_pair[0]) and vol_pair[0] > 0.0:
                raw_vol = float(vol_pair[0])
                if vol_is_daily:
                    daily_vol = raw_vol
                else:
                    h_days = self.crypto_horizon_days if _is_crypto_asset(aid) else self.default_horizon_days
                    daily_vol = raw_vol / float(np.sqrt(h_days))
            else:
                daily_vol = self.default_daily_vol
                any_missing = 1

            # Direction from explicit map (if provided) or O1 (prob_bullish vs prob_bearish); crypto is long-only
            if directions is not None and aid in directions:
                direction = "long" if _is_crypto_asset(aid) else str(directions[aid])
            else:
                bull_pair = m1.get("prob_bullish")
                bear_pair = m1.get("prob_bearish")
                if (
                    bull_pair is not None
                    and bear_pair is not None
                    and bull_pair[1] == 0
                    and bear_pair[1] == 0
                ):
                    direction = "short" if (bear_pair[0] > bull_pair[0] and not _is_crypto_asset(aid)) else "long"
                else:
                    direction = "long"
                    any_missing = 1

            levels = compute_fixed_vol_levels(
                entry,
                daily_vol,
                direction=direction,
                tp_mult=self.tp_mult,
                sl_mult=self.sl_mult,
                min_daily_vol=self.min_daily_vol,
                max_daily_vol=self.max_daily_vol,
                min_price_frac=self.min_price_frac,
            )
            for out_name in ("entry_price", "take_profit_price", "stop_loss_price"):
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": self.model_id,
                        "output_name": out_name,
                        "asset_id": aid,
                        "value": levels[out_name],
                        "missing_flag": any_missing,
                        "fold_id": fold_id,
                        "trained_through": tt,
                    }
                )
        return _make_scores_df(rows)
