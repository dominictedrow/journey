"""Tests for Wave 1 Task M7: Models N3, N4, N5, N6 (shared LLM + 4 LoRA adapters).

Covers all 5 'Finished when' criteria across ALL FOUR models (N3, N4, N5, N6):
1. Exact wiring table inputs and exact output schema/shapes (1, 1, 11 sectors, 13 coins).
2. Memorizes 32 fake examples per model while keeping shared base weights frozen & unchanged
   and isolating LoRA adapters from each other.
3. Missing values, empty articles, N1/N2 missing_flag=1, and N2 skipped markets produce finite
   outputs without crashing.
4. Save and reload (both shared-suite and standalone) yields identical outputs.
5. Runs cleanly on CPU with tiny_cpu config, enforces require_data_gate() on real/hf_4bit paths,
   and blocks GPU / HF downloads while gate is unsigned.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.schemas import SCORES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.n3_n6 import (
    ADAPTER_NAMES,
    MODEL_CLASSES,
    BackboneConfig,
    LoRALinear,
    build_n3_n6_dataset_from_tables,
    build_shared_n3_n6_models,
    extract_macro_state,
    load_hf_4bit_backbone,
    load_n3_n6_config,
    load_shared_n3_n6,
    pack_sample_for_llm,
    resolve_model_assets,
    save_shared_n3_n6,
    score_all_n3_n6,
    sort_articles_by_n1_relevance,
    train_real,
    train_smoke,
    write_n3_n6_scores,
)
from src.models.n3_n6 import train as n3_n6_train_mod
from tests.fake_data.loader import load_fake_tables


@pytest.fixture(scope="module")
def fake_tables() -> dict[str, pd.DataFrame]:
    return load_fake_tables()


def _make_sample_articles(rt: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "article_id": ["art_lo", "art_hi", "art_mid", "art_unscored"],
            "published_time": [
                rt - pd.Timedelta(hours=20),
                rt - pd.Timedelta(hours=12),
                rt - pd.Timedelta(hours=6),
                rt - pd.Timedelta(hours=2),
            ],
            "known_time": [
                rt - pd.Timedelta(hours=19, minutes=50),
                rt - pd.Timedelta(hours=11, minutes=50),
                rt - pd.Timedelta(hours=5, minutes=50),
                rt - pd.Timedelta(hours=1, minutes=50),
            ],
            "symbols": [["SPY"], ["SPY", "XLK"], ["BTC/USD", "SOL/USD"], ["ETH/USD"]],
            "headline": [
                "Minor retail sales revision announced overnight",
                "Federal Reserve signals patient rate stance as CPI cools sharply",
                "Bitcoin ETF inflows accelerate alongside rising global liquidity",
                "Ethereum developer call outlines minor client maintenance",
            ],
            "body": [
                "Small routine update with limited market impact.",
                "Macro risk appetite surged across equities and technology leaders.",
                "Digital asset treasuries increased spot crypto allocations.",
                "Routine release notes published without protocol changes.",
            ],
            "source": ["alpaca_news", "fed", "alpaca_news", "alpaca_news"],
        }
    )


def _make_n1_scores(
    rt: pd.Timestamp,
    values: dict[str, tuple[float, int]],
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(rt, 12)
    rows = []
    for aid, (val, mf) in values.items():
        rows.append(
            {
                "run_time": rt,
                "model_id": "N1",
                "output_name": "relevance",
                "asset_id": aid,
                "value": float(val),
                "missing_flag": int(mf),
                "fold_id": "wf_test_1",
                "trained_through": tt,
            }
        )
    return pd.DataFrame(rows)[list(SCORES_COLUMNS)]


def _make_n2_scores(
    rt: pd.Timestamp,
    *,
    eq_prob: float = 0.85,
    cr_prob: float = 0.80,
    eq_mf: int = 0,
    cr_mf: int = 0,
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(rt, 12)
    return pd.DataFrame(
        {
            "run_time": [rt, rt],
            "model_id": ["N2", "N2"],
            "output_name": ["trade_equities_prob", "trade_crypto_prob"],
            "asset_id": ["SPY", "BTC/USD"],
            "value": np.array([eq_prob, cr_prob], dtype=np.float64),
            "missing_flag": np.array([eq_mf, cr_mf], dtype=np.int8),
            "fold_id": ["wf_test_1", "wf_test_1"],
            "trained_through": [tt, tt],
        }
    )[list(SCORES_COLUMNS)]


def _make_macro_raw() -> dict[str, dict[str, float]]:
    return {
        "fomc": {"fomc_tone": 0.4},
        "cpi": {"us_cpi_yoy": 2.9},
        "sentiment_positioning": {
            "aaii_bull_bear": 12.5,
            "fear_greed_index": 64.0,
            "cftc_sp500_net_pos": 45.0,
            "cftc_btc_net_pos": 18.0,
            "consumer_sentiment_umich": 71.0,
        },
    }


def _make_valid_inputs(model_id: str, rt: pd.Timestamp, *, eq_prob: float = 0.85, cr_prob: float = 0.80):
    arts = _make_sample_articles(rt)
    art_key = "equity_articles" if model_id in ("N3", "N5") else "crypto_articles"
    n1 = _make_n1_scores(
        rt,
        {
            "art_lo": (0.15, 0),
            "art_hi": (0.95, 0),
            "art_mid": (0.65, 0),
        },
    )
    n2 = _make_n2_scores(rt, eq_prob=eq_prob, cr_prob=cr_prob)
    macro = _make_macro_raw()
    return {"N1": n1, "N2": n2}, {art_key: arts, **macro}


# ---------------------------------------------------------------------------
# Criterion 1: Exact wiring table inputs and exact output shape / schema
# ---------------------------------------------------------------------------


def test_wiring_and_output_schemas_all_four_models() -> None:
    cfg = load_n3_n6_config(tiny=True)
    models = build_shared_n3_n6_models(cfg)

    expected_counts = {"N3": 1, "N4": 1, "N5": 11, "N6": 13}
    expected_outputs = {
        "N3": "equity_risk_on",
        "N4": "crypto_risk_on",
        "N5": "sector_projected_return",
        "N6": "coin_projected_return",
    }
    expected_art_keys = {
        "N3": "equity_articles",
        "N4": "crypto_articles",
        "N5": "equity_articles",
        "N6": "crypto_articles",
    }

    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)

    for mid in ADAPTER_NAMES:
        spec = WIRING_TABLE[mid]
        assert spec.upstream_scores == ("N1", "N2")
        assert spec.raw_inputs == (expected_art_keys[mid], "fomc", "cpi", "sentiment_positioning")
        assert spec.output_names == (expected_outputs[mid],)

        model = models[mid]
        sc_in, raw_in = _make_valid_inputs(mid, rt)
        out = model.predict(
            run_time=rt,
            score_inputs=sc_in,
            raw_inputs=raw_in,
            fold_id="wf_1",
            trained_through=tt,
        )
        assert tuple(out.columns) == SCORES_COLUMNS
        assert len(out) == expected_counts[mid]
        assert set(out["model_id"]) == {mid}
        assert set(out["output_name"]) == {expected_outputs[mid]}
        assert out["asset_id"].tolist() == resolve_model_assets(mid, cfg)
        assert np.isfinite(out["value"].to_numpy(dtype=np.float64)).all()
        assert set(out["missing_flag"]) == {0}
        validate_scores(out, enforce_oof_gap=True)

        # Reject unlisted upstream score
        bad_sc = {**sc_in, "P1": pd.DataFrame()}
        with pytest.raises(ValueError, match=f"Wiring violation for {mid}"):
            model.predict(run_time=rt, score_inputs=bad_sc, raw_inputs=raw_in)

        # Reject unlisted raw input (including swapped equity/crypto article key!)
        wrong_art = "crypto_articles" if expected_art_keys[mid] == "equity_articles" else "equity_articles"
        bad_raw = {**raw_in, wrong_art: pd.DataFrame()}
        with pytest.raises(ValueError, match=f"Wiring violation for {mid}"):
            model.predict(run_time=rt, score_inputs=sc_in, raw_inputs=bad_raw)


# ---------------------------------------------------------------------------
# Relevance sorting, context truncation, macro first-published, LoRA unit test
# ---------------------------------------------------------------------------


def test_relevance_sorting_truncation_and_weighting() -> None:
    cfg = load_n3_n6_config(tiny=True)
    cfg["inputs"]["max_context_tokens"] = 48
    cfg["inputs"]["max_macro_tokens"] = 14
    cfg["inputs"]["min_article_tokens"] = 8
    cfg["architecture"]["max_seq_len"] = 48

    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    arts = _make_sample_articles(rt)
    n1 = _make_n1_scores(
        rt,
        {
            "art_lo": (0.10, 0),
            "art_hi": (0.95, 0),
            "art_mid": (0.65, 0),
        },
    )
    sorted_recs = sort_articles_by_n1_relevance(arts, n1, rt)
    # Highest N1 relevance first; unscored article last
    assert [r["article_id"] for r in sorted_recs] == ["art_hi", "art_mid", "art_lo", "art_unscored"]
    assert sorted_recs[-1]["n1_missing"] == 1

    packed = pack_sample_for_llm(
        articles_df=arts,
        n1_scores_df=n1,
        n2_scores_df=_make_n2_scores(rt),
        raw_macro_inputs=_make_macro_raw(),
        run_time=rt,
        market="equities",
        config=cfg,
    )
    assert packed["input_ids"].shape == (48,)
    assert packed["kept_article_ids"][0] == "art_hi"
    assert packed["n_articles_dropped"] >= 1  # truncated to fit context window
    assert np.any(np.isclose(packed["token_weights"], 0.95))
    assert not np.any(packed["token_weights"][~packed["article_token_mask"]] != 0.0)

    # Verify changing N1 relevance weights changes the model output (weighting is active)
    model = build_shared_n3_n6_models(cfg)["N3"]
    sc_hi, raw_eq = _make_valid_inputs("N3", rt)
    sc_alt = {
        "N1": _make_n1_scores(rt, {"art_lo": (0.99, 0), "art_hi": (0.05, 0), "art_mid": (0.10, 0)}),
        "N2": sc_hi["N2"],
    }
    p1 = model.predict(run_time=rt, score_inputs=sc_hi, raw_inputs=raw_eq, fold_id="wf_1", trained_through=subtract_xnys_sessions(rt, 12))
    p2 = model.predict(run_time=rt, score_inputs=sc_alt, raw_inputs=raw_eq, fold_id="wf_1", trained_through=subtract_xnys_sessions(rt, 12))
    assert not np.allclose(p1["value"].to_numpy(), p2["value"].to_numpy())


def test_macro_first_published_only_prevents_revision_leak() -> None:
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    ev = pd.Timestamp("2025-05-01T12:30:00Z")
    cpi_df = pd.DataFrame(
        {
            "asset_id": ["MACRO", "MACRO"],
            "event_time": [ev, ev],
            "known_time": [ev + pd.Timedelta(minutes=1), ev + pd.Timedelta(days=5)],
            "field": ["us_cpi_yoy", "us_cpi_yoy"],
            "value": [2.8, 9.9],  # later revision must be ignored
            "source": ["alfred", "alfred_revised"],
        }
    )
    vals, missing, _ = extract_macro_state({"cpi": cpi_df}, rt)
    # us_cpi_yoy is index 1 (after fomc_tone at index 0)
    assert missing[1] == 0.0
    assert vals[1] == pytest.approx(2.8)


def test_lora_linear_frozen_base_and_adapter_isolation() -> None:
    layer = LoRALinear(8, 6, rank=2, alpha=4.0, adapter_names=("N3", "N4"))
    assert not layer.base.weight.requires_grad
    base_init = layer.base.weight.detach().clone()
    n4_a_init = layer.lora_A["N4"].detach().clone()
    n4_b_init = layer.lora_B["N4"].detach().clone()

    # Initially B=0 so both adapters emit identical base output
    x = torch.randn(4, 8)
    assert torch.allclose(layer(x, "N3"), layer(x, "N4"))

    opt = torch.optim.SGD([layer.lora_A["N3"], layer.lora_B["N3"]], lr=0.1)
    y = torch.ones(4, 6)
    for _ in range(15):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(layer(x, "N3"), y)
        loss.backward()
        opt.step()

    assert torch.equal(layer.base.weight.detach(), base_init)
    assert torch.equal(layer.lora_A["N4"].detach(), n4_a_init)
    assert torch.equal(layer.lora_B["N4"].detach(), n4_b_init)
    assert not torch.allclose(layer(x, "N3"), layer(x, "N4"))


# ---------------------------------------------------------------------------
# Criterion 2: Shared base + memorizes 32 fake examples for ALL FOUR models
# ---------------------------------------------------------------------------


def test_shared_base_and_memorizes_32_fake_examples(tmp_path: Path) -> None:
    cfg = load_n3_n6_config(tiny=True)
    fresh = build_shared_n3_n6_models(cfg)
    base_ref = fresh["N3"].backbone
    assert all(fresh[mid].backbone is base_ref for mid in ADAPTER_NAMES)

    # Snapshot frozen base weights + N4/N5/N6 initial adapters before smoke training
    base_before = base_ref.get_base_state_dict()
    adapters_before = {mid: base_ref.get_adapter_state_dict(mid) for mid in ADAPTER_NAMES}

    # Train ONLY N3 first to verify N4/N5/N6 adapters stay bit-for-bit untouched
    tables = load_fake_tables()
    ds_n3 = build_n3_n6_dataset_from_tables(
        model_id="N3",
        articles_df=tables["articles"],
        series_df=tables["series"],
        upstream_scores_df=tables["scores"],
        config=cfg,
        max_samples=32,
        enforce_oof_gap=True,
    )
    m_n3_only = fresh["N3"].fit_smoke(ds_n3)
    assert m_n3_only["n_samples"] == 32.0
    assert m_n3_only["final_loss"] < m_n3_only["initial_loss"] * 0.25
    assert m_n3_only["r2"] > 0.75

    # Base weights untouched AND other adapters untouched
    for k, v in base_ref.get_base_state_dict().items():
        assert torch.equal(v, base_before[k]), f"Base param {k} mutated!"
    for other in ("N4", "N5", "N6"):
        for k, v in base_ref.get_adapter_state_dict(other).items():
            assert torch.equal(v, adapters_before[other][k]), f"Adapter {other} param {k} mutated!"

    # Train ALL 4 models end-to-end via train_smoke() on 32 fake examples
    models, metrics = train_smoke(out_dir=tmp_path / "suite_smoke", n_samples=32, use_tiny=True)
    shared = models["N3"].backbone
    assert all(models[mid].backbone is shared for mid in ADAPTER_NAMES)
    assert shared.count_base_parameters() > 0

    for mid in ADAPTER_NAMES:
        m = metrics[mid]
        assert m["n_samples"] == 32.0
        assert m["final_loss"] < m["initial_loss"] * 0.25, f"{mid} did not memorize: {m}"
        assert m["mse_reduction_frac"] > 0.75, f"{mid} weak MSE reduction: {m}"
        assert m["r2"] > 0.75, f"{mid} low R2: {m}"
        assert m["n_adapter_params"] > 0
        assert m["n_adapter_params"] < m["n_base_params"]


# ---------------------------------------------------------------------------
# Criterion 3: Missing values, empty articles, N1/N2 missing_flag=1, skipped market
# ---------------------------------------------------------------------------


def test_missing_values_empty_articles_and_skipped_market_all_models() -> None:
    cfg = load_n3_n6_config(tiny=True)
    models = build_shared_n3_n6_models(cfg)
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)

    for mid in ADAPTER_NAMES:
        model = models[mid]
        art_key = "equity_articles" if mid in ("N3", "N5") else "crypto_articles"
        expected_n = len(model.asset_ids)

        # Case A: All raw inputs empty/None and no upstream scores
        out_empty = model.predict(
            run_time=rt,
            score_inputs={"N1": None, "N2": None},
            raw_inputs={art_key: None, "fomc": None, "cpi": None, "sentiment_positioning": None},
            fold_id="wf_1",
            trained_through=tt,
        )
        assert len(out_empty) == expected_n
        assert np.isfinite(out_empty["value"].to_numpy()).all()
        assert set(out_empty["missing_flag"]) == {1}

        # Case B: Blank article text + NaN macro values + N1 missing_flag=1 + N2 missing_flag=1
        blank_arts = pd.DataFrame(
            {
                "article_id": ["blank_1"],
                "published_time": [rt - pd.Timedelta(hours=1)],
                "known_time": [rt - pd.Timedelta(minutes=30)],
                "symbols": [[]],
                "headline": [None],
                "body": [np.nan],
                "source": ["alpaca_news"],
            }
        )
        n1_miss = _make_n1_scores(rt, {"blank_1": (float("nan"), 1)})
        n2_miss = _make_n2_scores(rt, eq_prob=0.9, cr_prob=0.9, eq_mf=1, cr_mf=1)
        out_nan = model.predict(
            run_time=rt,
            score_inputs={"N1": n1_miss, "N2": n2_miss},
            raw_inputs={
                art_key: blank_arts,
                "fomc": {"fomc_tone": float("nan")},
                "cpi": {"us_cpi_yoy": float("inf")},
                "sentiment_positioning": {},
            },
            fold_id="wf_1",
            trained_through=tt,
        )
        assert np.isfinite(out_nan["value"].to_numpy()).all()
        assert set(out_nan["missing_flag"]) == {1}

        # Case C: Valid articles but ALL N1 scores missing_flag=1 (fallback weight still works!)
        arts = _make_sample_articles(rt)
        n1_all_mf = _make_n1_scores(
            rt,
            {aid: (0.0, 1) for aid in arts["article_id"]},
        )
        n2_on = _make_n2_scores(rt, eq_prob=0.85, cr_prob=0.85)
        out_n1_mf = model.predict(
            run_time=rt,
            score_inputs={"N1": n1_all_mf, "N2": n2_on},
            raw_inputs={art_key: arts, **_make_macro_raw()},
            fold_id="wf_1",
            trained_through=tt,
        )
        assert np.isfinite(out_n1_mf["value"].to_numpy()).all()
        assert set(out_n1_mf["missing_flag"]) == {0}

        # Case D: N2 turns OFF this market -> learned missing value + missing_flag=1
        with torch.no_grad():
            sentinel = torch.linspace(0.11, 0.11 * expected_n, expected_n)
            model.head.learned_missing_value.copy_(sentinel)
        n2_off = (
            _make_n2_scores(rt, eq_prob=0.10, cr_prob=0.90)
            if model.market == "equities"
            else _make_n2_scores(rt, eq_prob=0.90, cr_prob=0.10)
        )
        out_skip = model.predict(
            run_time=rt,
            score_inputs={"N1": _make_n1_scores(rt, {"art_hi": (0.9, 0)}), "N2": n2_off},
            raw_inputs={art_key: arts, **_make_macro_raw()},
            fold_id="wf_1",
            trained_through=tt,
        )
        assert set(out_skip["missing_flag"]) == {1}
        assert np.allclose(out_skip["value"].to_numpy(), sentinel.numpy(), atol=1e-6)

        # Case E: Future known_time article strictly rejected (PIT leak guard)
        future_arts = pd.DataFrame(
            {
                "article_id": ["future_1"],
                "published_time": [rt + pd.Timedelta(hours=1)],
                "known_time": [rt + pd.Timedelta(hours=2)],
                "symbols": [["SPY", "BTC/USD"]],
                "headline": ["Tomorrow news leaked"],
                "body": ["Should never be visible at run_time."],
                "source": ["alpaca_news"],
            }
        )
        with pytest.raises(ContractViolationError):
            model.predict(
                run_time=rt,
                score_inputs={"N1": None, "N2": n2_on},
                raw_inputs={art_key: future_arts, **_make_macro_raw()},
                fold_id="wf_1",
                trained_through=tt,
            )


# ---------------------------------------------------------------------------
# Criterion 4: Save and reload produces identical outputs (suite + standalone)
# ---------------------------------------------------------------------------


def test_save_and_reload_identical_outputs(tmp_path: Path) -> None:
    cfg = load_n3_n6_config(tiny=True)
    models = build_shared_n3_n6_models(cfg)
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)

    # Perturb adapters + heads deterministically so outputs are non-trivial
    torch.manual_seed(7)
    for mid in ADAPTER_NAMES:
        for p in models[mid].backbone.get_adapter_parameters(mid):
            with torch.no_grad():
                p.add_(torch.randn_like(p) * 0.05)

    # 1) Shared suite save/load (base.pt written ONCE!)
    suite_dir = tmp_path / "shared_n3_n6"
    save_shared_n3_n6(models, suite_dir)
    assert (suite_dir / "base.pt").is_file()
    assert all((suite_dir / "adapters" / f"{mid}.pt").is_file() for mid in ADAPTER_NAMES)

    reloaded_suite = load_shared_n3_n6(suite_dir)
    assert all(reloaded_suite[mid].backbone is reloaded_suite["N3"].backbone for mid in ADAPTER_NAMES)

    for mid in ADAPTER_NAMES:
        sc_in, raw_in = _make_valid_inputs(mid, rt)
        df_orig = models[mid].predict(run_time=rt, score_inputs=sc_in, raw_inputs=raw_in, fold_id="wf_1", trained_through=tt)
        df_re = reloaded_suite[mid].predict(run_time=rt, score_inputs=sc_in, raw_inputs=raw_in, fold_id="wf_1", trained_through=tt)
        assert np.allclose(df_orig["value"].to_numpy(), df_re["value"].to_numpy(), atol=0.0, rtol=0.0)

        # 2) Standalone save/load per model class
        solo_dir = tmp_path / f"solo_{mid}"
        models[mid].save(solo_dir)
        solo_re = MODEL_CLASSES[mid].load(solo_dir)
        df_solo = solo_re.predict(run_time=rt, score_inputs=sc_in, raw_inputs=raw_in, fold_id="wf_1", trained_through=tt)
        assert np.allclose(df_orig["value"].to_numpy(), df_solo["value"].to_numpy(), atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# Criterion 5: CPU scoring pipeline + CLI smoke + hard training lock enforcement
# ---------------------------------------------------------------------------


def test_score_pipeline_and_parquet_roundtrip(fake_tables: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    cfg = load_n3_n6_config(tiny=True)
    models = build_shared_n3_n6_models(cfg)
    run_times = sorted(fake_tables["scores"]["run_time"].unique())[-2:]
    tt = subtract_xnys_sessions(run_times[0], 12)

    scores_df = score_all_n3_n6(
        models,
        articles_df=fake_tables["articles"],
        series_df=fake_tables["series"],
        upstream_scores_df=fake_tables["scores"],
        run_times=run_times,
        fold_id="wf_smoke",
        trained_through=tt,
        enforce_oof_gap=True,
    )
    assert tuple(scores_df.columns) == SCORES_COLUMNS
    assert set(scores_df["model_id"]) == {"N3", "N4", "N5", "N6"}
    # (1 + 1 + 11 + 13) = 26 rows per run_time -> 52 rows total
    assert len(scores_df) == 26 * len(run_times)
    validate_scores(scores_df, enforce_oof_gap=True)

    pq_path = tmp_path / "n3_n6_scores.parquet"
    write_n3_n6_scores(scores_df, pq_path, allow_live=False)
    loaded = read_parquet(pq_path, "scores")
    assert len(loaded) == len(scores_df)
    validate_scores(loaded, enforce_oof_gap=True)


def test_cli_smoke_runs_on_cpu(tmp_path: Path) -> None:
    import yaml

    cfg = load_n3_n6_config(tiny=True)
    cfg["smoke_training"]["max_epochs"] = 2
    fast_cfg_path = tmp_path / "fast_n3_n6.yaml"
    fast_cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_dir = tmp_path / "cli_smoke"
    metrics = n3_n6_train_mod.main(
        ["--smoke", "--config", str(fast_cfg_path), "--out-dir", str(out_dir), "--n-samples", "32"]
    )
    assert set(metrics.keys()) == {"N3", "N4", "N5", "N6"}
    assert (out_dir / "base.pt").is_file()
    assert (out_dir / "metadata.json").is_file()


def test_data_gate_lock_and_first_line_ast_guard() -> None:
    # AST check: require_data_gate MUST be the first executable statement of train_real
    train_src = Path(n3_n6_train_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(train_src)
    train_real_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_real")
    body = train_real_fn.body
    # Skip docstring
    first_stmt = body[1] if (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)) else body[0]
    assert isinstance(first_stmt, ast.Expr)
    assert isinstance(first_stmt.value, ast.Call)
    assert isinstance(first_stmt.value.func, ast.Name)
    assert first_stmt.value.func.id == "require_data_gate"

    # Runtime lock enforcement on real training, CLI real path, BaseV2Model.fit, hf_4bit loader, GPU request
    with pytest.raises(DataGateLockedError):
        train_real()
    with pytest.raises(DataGateLockedError):
        n3_n6_train_mod.main([])
    with pytest.raises(DataGateLockedError):
        load_hf_4bit_backbone(BackboneConfig(mode="hf_4bit"))
    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda")

    m = MODEL_CLASSES["N3"](load_n3_n6_config(tiny=True))
    with pytest.raises(DataGateLockedError):
        m.fit({"samples": [], "targets": None})
