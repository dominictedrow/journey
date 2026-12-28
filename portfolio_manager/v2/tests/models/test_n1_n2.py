"""Tests for Wave 1 Task M6: Model N1 (News filter) and Model N2 (Market decider).

Covers all 5 'Finished when' criteria for BOTH N1 and N2 plus offline HuggingFace
ModernBERT/DeBERTa-v3 architecture checks, PIT leak guards, causal invariance,
and hard training-lock enforcement. Strictly CPU-only on tests/fake_data/.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError, enforce_cpu_when_locked
from src.models.n1 import (
    N1NewsFilterModel,
    build_n1_dataset_from_tables,
    load_n1_config,
    score_n1,
    write_n1_scores,
)
from src.models.n1 import train as n1_train_mod
from src.models.n1 import train_real as n1_train_real
from src.models.n1 import train_smoke as n1_train_smoke
from src.models.n1.dataset import extract_n1_raw_inputs
from src.models.n2 import (
    N2MarketDeciderModel,
    build_decider_labels,
    decide_market_regime,
    load_n2_config,
    score_n2,
    write_n2_scores,
)
from src.models.n2 import train as n2_train_mod
from src.models.n2 import train_real as n2_train_real
from src.models.n2 import train_smoke as n2_train_smoke
from src.models.n2.dataset import align_articles_and_n1_scores, extract_n2_inputs
from tests.fake_data.loader import load_fake_tables


@pytest.fixture(scope="module")
def fake_tables() -> dict[str, pd.DataFrame]:
    return load_fake_tables()


def _make_sample_articles(rt: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "article_id": ["art_1", "art_2", "art_3"],
            "published_time": [
                rt - pd.Timedelta(hours=18),
                rt - pd.Timedelta(hours=10),
                rt - pd.Timedelta(hours=2),
            ],
            "known_time": [
                rt - pd.Timedelta(hours=17, minutes=55),
                rt - pd.Timedelta(hours=9, minutes=55),
                rt - pd.Timedelta(hours=1, minutes=55),
            ],
            "symbols": [["SPY"], ["BTC/USD", "ETH/USD"], ["NVDA", "SPY"]],
            "headline": [
                "Federal Reserve holds interest rates steady amid cooling CPI",
                "Bitcoin ETF inflows surge as global liquidity expands",
                "NVIDIA beats revenue estimates on AI data center demand",
            ],
            "body": [
                "Policy statement emphasized patience on inflation progress.",
                "Institutional crypto positioning rose for a third consecutive week.",
                "Management guided next quarter revenue above consensus.",
            ],
            "source": ["fed", "alpaca_news", "alpaca_news"],
        }
    )


def _make_n1_scores_for_articles(
    articles_df: pd.DataFrame,
    rt: pd.Timestamp,
    values: list[float],
    missing_flags: list[int] | None = None,
    *,
    fold_id: str = "wf_test_1",
) -> pd.DataFrame:
    tt = subtract_xnys_sessions(rt, 12)
    n = len(articles_df)
    mf = missing_flags if missing_flags is not None else [0] * n
    df = pd.DataFrame(
        {
            "run_time": [rt] * n,
            "model_id": ["N1"] * n,
            "output_name": ["relevance"] * n,
            "asset_id": articles_df["article_id"].tolist(),
            "value": np.asarray(values, dtype=np.float64),
            "missing_flag": np.asarray(mf, dtype=np.int8),
            "fold_id": [fold_id] * n,
            "trained_through": [tt] * n,
        }
    )[list(SCORES_COLUMNS)]
    return coerce_utc_timestamps(df, ("run_time", "trained_through"))


def _tiny_modernbert_config_dict() -> dict:
    from transformers import ModernBertConfig

    return ModernBertConfig(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
    ).to_dict()


def _tiny_deberta_config_dict() -> dict:
    from transformers import DebertaV2Config

    return DebertaV2Config(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
    ).to_dict()


# ---------------------------------------------------------------------------
# Criterion 1: Exact wiring validation & exact output schema
# ---------------------------------------------------------------------------


def test_n1_wiring_and_output_schema() -> None:
    spec = WIRING_TABLE["N1"]
    assert spec.upstream_scores == ()
    assert spec.raw_inputs == ("articles_since_last_run",)
    assert spec.output_names == ("relevance",)

    model = N1NewsFilterModel(load_n1_config(tiny=True))
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)
    arts = _make_sample_articles(rt)

    out = model.predict(
        run_time=rt,
        score_inputs={},
        raw_inputs={"articles_since_last_run": arts},
        fold_id="wf_1",
        trained_through=tt,
    )
    assert tuple(out.columns) == SCORES_COLUMNS
    assert len(out) == 3
    assert set(out["model_id"]) == {"N1"}
    assert set(out["output_name"]) == {"relevance"}
    assert out["asset_id"].tolist() == ["art_1", "art_2", "art_3"]
    assert np.all((out["value"] >= 0.0) & (out["value"] <= 1.0))
    assert set(out["missing_flag"]) == {0}
    validate_scores(out, enforce_oof_gap=True)

    # Reject unlisted upstream scores
    with pytest.raises(ValueError, match="Wiring violation for N1"):
        model.predict(
            run_time=rt,
            score_inputs={"P1": pd.DataFrame()},
            raw_inputs={"articles_since_last_run": arts},
        )
    # Reject unlisted raw inputs
    with pytest.raises(ValueError, match="Wiring violation for N1"):
        model.predict(
            run_time=rt,
            score_inputs={},
            raw_inputs={"articles_since_last_run": arts, "spy_candles": pd.DataFrame()},
        )


def test_n2_wiring_and_output_schema() -> None:
    spec = WIRING_TABLE["N2"]
    assert spec.upstream_scores == ("N1",)
    assert spec.raw_inputs == ("filtered_articles",)
    assert spec.output_names == ("trade_equities_prob", "trade_crypto_prob")

    model = N2MarketDeciderModel(load_n2_config(tiny=True))
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    tt = subtract_xnys_sessions(rt, 12)
    arts = _make_sample_articles(rt)
    n1_df = _make_n1_scores_for_articles(arts, rt, [0.9, 0.7, 0.4])

    out = model.predict(
        run_time=rt,
        score_inputs={"N1": n1_df},
        raw_inputs={"filtered_articles": arts},
        fold_id="wf_1",
        trained_through=tt,
    )
    assert tuple(out.columns) == SCORES_COLUMNS
    assert len(out) == 2
    assert set(out["model_id"]) == {"N2"}
    assert out["output_name"].tolist() == ["trade_equities_prob", "trade_crypto_prob"]
    assert out["asset_id"].tolist() == ["SPY", "BTC/USD"]
    assert np.all((out["value"] >= 0.0) & (out["value"] <= 1.0))
    assert set(out["missing_flag"]) == {0}
    validate_scores(out, enforce_oof_gap=True)

    # Reject unlisted upstream scores
    with pytest.raises(ValueError, match="Wiring violation for N2"):
        model.predict(
            run_time=rt,
            score_inputs={"N1": n1_df, "P1": pd.DataFrame()},
            raw_inputs={"filtered_articles": arts},
        )
    # Reject unlisted raw inputs
    with pytest.raises(ValueError, match="Wiring violation for N2"):
        model.predict(
            run_time=rt,
            score_inputs={"N1": n1_df},
            raw_inputs={"filtered_articles": arts, "fomc": pd.DataFrame()},
        )


# ---------------------------------------------------------------------------
# Criterion 2: Memorizes 32 fake examples (gradient/learning works)
# ---------------------------------------------------------------------------


def test_n1_memorizes_32_fake_examples(fake_tables: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    ds = build_n1_dataset_from_tables(
        fake_tables["articles"],
        fake_tables["labels"],
        load_n1_config(tiny=True),
        max_samples=32,
        allow_synthetic_labels=True,
    )
    y = np.clip(ds["targets"], 1e-7, 1.0 - 1e-7)
    bce_floor = float(-(y * np.log(y) + (1.0 - y) * np.log(1.0 - y)).mean())

    model, metrics = n1_train_smoke(out_dir=tmp_path / "n1_smoke", n_samples=32, use_tiny=True)
    assert metrics["n_samples"] == 32.0
    assert metrics["final_loss"] < metrics["initial_loss"]
    # Soft targets in (0, 1) have non-zero BCE entropy floor H(y); verify KL excess collapses near 0.
    assert (metrics["final_loss"] - bce_floor) < 0.01
    assert metrics["mse_reduction_frac"] > 0.95
    assert metrics["r2"] > 0.95
    assert next(model.net.parameters()).device.type == "cpu"


def test_n2_memorizes_32_fake_examples(tmp_path: Path) -> None:
    model, metrics = n2_train_smoke(out_dir=tmp_path / "n2_smoke", n_samples=32, use_tiny=True)
    assert metrics["n_samples"] == 32.0
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.40
    assert metrics["final_acc"] >= 0.90
    assert metrics["final_acc"] > metrics["initial_acc"]
    assert next(model.net.parameters()).device.type == "cpu"


# ---------------------------------------------------------------------------
# Criterion 3: Missing values, empty articles, skipped N1 produce finite outputs
# ---------------------------------------------------------------------------


def test_n1_handles_missing_and_empty_inputs() -> None:
    model = N1NewsFilterModel(load_n1_config(tiny=True))
    rt = pd.Timestamp("2025-05-15T20:00:00Z")

    # Empty DataFrame
    empty_arts = _make_sample_articles(rt).iloc[0:0]
    out_empty = model.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": empty_arts})
    assert out_empty.empty
    assert tuple(out_empty.columns) == SCORES_COLUMNS
    validate_scores(out_empty, enforce_oof_gap=True, allow_live=True)

    # None raw input and omitted key
    out_none = model.predict(run_time=rt, score_inputs=None, raw_inputs={"articles_since_last_run": None})
    assert out_none.empty
    out_omitted = model.predict(run_time=rt, score_inputs={}, raw_inputs={})
    assert out_omitted.empty

    # Null/NaN/empty headline, body, symbols, and explicit missing_flag
    dirty = pd.DataFrame(
        {
            "article_id": ["ok_hl_no_body", "all_blank", "explicit_missing"],
            "published_time": [rt - pd.Timedelta(hours=3), rt - pd.Timedelta(hours=2), pd.NaT],
            "known_time": [
                rt - pd.Timedelta(hours=2),
                rt - pd.Timedelta(hours=1),
                rt - pd.Timedelta(minutes=30),
            ],
            "symbols": [None, [], ["SPY"]],
            "headline": ["Oil rises on supply cut", None, "Fed minutes released"],
            "body": [None, float("nan"), ""],
            "source": ["alpaca_news", "gdelt", "fed"],
            "missing_flag": [0, 0, 1],
        }
    )
    out_dirty = model.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": dirty})
    assert len(out_dirty) == 3
    assert np.isfinite(out_dirty["value"].to_numpy()).all()
    assert np.all((out_dirty["value"] >= 0.0) & (out_dirty["value"] <= 1.0))
    assert out_dirty["missing_flag"].tolist() == [0, 1, 1]
    validate_scores(out_dirty, enforce_oof_gap=True, allow_live=True)


def test_n2_handles_empty_articles_and_skipped_n1(fake_tables: dict[str, pd.DataFrame]) -> None:
    model = N2MarketDeciderModel(load_n2_config(tiny=True))
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    arts = _make_sample_articles(rt)
    empty_arts = arts.iloc[0:0]

    # Case A: empty articles + empty N1
    out_a = model.predict(run_time=rt, score_inputs={"N1": None}, raw_inputs={"filtered_articles": empty_arts})
    assert len(out_a) == 2
    assert np.isfinite(out_a["value"].to_numpy()).all()
    assert np.all((out_a["value"] >= 0.0) & (out_a["value"] <= 1.0))
    assert out_a["missing_flag"].tolist() == [1, 1]

    # Case B: missing N1 key completely + None articles
    out_b = model.predict(run_time=rt, score_inputs={}, raw_inputs={})
    assert np.allclose(out_a["value"].to_numpy(), out_b["value"].to_numpy(), atol=1e-7)
    assert out_b["missing_flag"].tolist() == [1, 1]

    # Case C: articles present, N1 scores all marked missing_flag=1 or NaN/Inf/out-of-range
    corrupted_n1 = _make_n1_scores_for_articles(
        arts,
        rt,
        values=[float("nan"), float("inf"), -2.5],
        missing_flags=[1, 1, 1],
    )
    out_c = model.predict(run_time=rt, score_inputs={"N1": corrupted_n1}, raw_inputs={"filtered_articles": arts})
    assert len(out_c) == 2
    assert np.isfinite(out_c["value"].to_numpy()).all()
    assert out_c["missing_flag"].tolist() == [1, 1]

    # Case D: partial N1 coverage (only art_1 present with missing_flag=0)
    partial_n1 = _make_n1_scores_for_articles(arts.iloc[:1], rt, values=[0.85], missing_flags=[0])
    out_d = model.predict(run_time=rt, score_inputs={"N1": partial_n1}, raw_inputs={"filtered_articles": arts})
    assert len(out_d) == 2
    assert np.isfinite(out_d["value"].to_numpy()).all()
    assert out_d["missing_flag"].tolist() == [0, 0]

    # Case E: generic fake_data/scores.parquet (asset_id="SPY", not article_id) doesn't crash
    out_e = model.predict(
        run_time=pd.Timestamp(fake_tables["scores"]["run_time"].max()).tz_convert("UTC"),
        score_inputs={"N1": fake_tables["scores"].loc[fake_tables["scores"]["model_id"] == "N1"]},
        raw_inputs={"filtered_articles": arts},
    )
    assert len(out_e) == 2
    assert np.isfinite(out_e["value"].to_numpy()).all()


# ---------------------------------------------------------------------------
# Criterion 4: Save and reload produces identical outputs (tiny_cpu + offline HF)
# ---------------------------------------------------------------------------


def test_n1_save_and_reload_exact_match(tmp_path: Path) -> None:
    model, _ = n1_train_smoke(n_samples=32, use_tiny=True)
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    arts = _make_sample_articles(rt)
    ref = model.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": arts})

    for target in (tmp_path / "n1_dir", tmp_path / "n1.pt"):
        model.save(target)
        reloaded = N1NewsFilterModel.load(target)
        got = reloaded.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": arts})
        assert np.allclose(ref["value"].to_numpy(), got["value"].to_numpy(), atol=1e-7, rtol=0.0)
        assert ref["asset_id"].tolist() == got["asset_id"].tolist()
        assert ref["missing_flag"].tolist() == got["missing_flag"].tolist()


def test_n2_save_and_reload_exact_match(tmp_path: Path) -> None:
    model, _ = n2_train_smoke(n_samples=32, use_tiny=True)
    assert model.trained_through is not None
    # Query strictly after trained_through (live causal invariant enforced by validate_scores).
    rt = model.trained_through + pd.Timedelta(days=1)
    arts = _make_sample_articles(rt)
    n1_df = _make_n1_scores_for_articles(arts, rt, [0.9, 0.5, 0.2])
    ref = model.predict(run_time=rt, score_inputs={"N1": n1_df}, raw_inputs={"filtered_articles": arts})

    for target in (tmp_path / "n2_dir", tmp_path / "n2.pt"):
        model.save(target)
        reloaded = N2MarketDeciderModel.load(target)
        got = reloaded.predict(run_time=rt, score_inputs={"N1": n1_df}, raw_inputs={"filtered_articles": arts})
        assert np.allclose(ref["value"].to_numpy(), got["value"].to_numpy(), atol=1e-7, rtol=0.0)
        assert ref["output_name"].tolist() == got["output_name"].tolist()

    # Also confirm querying before trained_through is rejected as a leak violation.
    with pytest.raises(ContractViolationError, match="trained_through > run_time"):
        model.predict(
            run_time=model.trained_through - pd.Timedelta(days=1),
            score_inputs={"N1": None},
            raw_inputs={"filtered_articles": arts.iloc[0:0]},
        )


@pytest.mark.parametrize("cfg_fn", [_tiny_modernbert_config_dict, _tiny_deberta_config_dict])
def test_offline_hf_backbones_forward_and_reload(tmp_path: Path, cfg_fn) -> None:
    hf_dict = cfg_fn()
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    arts = _make_sample_articles(rt)

    n1_cfg = {
        "model_id": "N1",
        "mode": "hf",
        "inputs": {"max_seq_len": 24, "include_date": True, "include_symbols": True},
        "architecture": {
            "hf_backbone": "offline-test",
            "load_pretrained": False,
            "hf_config_dict": hf_dict,
            "dropout": 0.0,
            "head_hidden": 16,
        },
    }
    n1_model = N1NewsFilterModel(n1_cfg)
    n1_ref = n1_model.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": arts})
    assert len(n1_ref) == 3
    assert np.all((n1_ref["value"] >= 0.0) & (n1_ref["value"] <= 1.0))
    n1_model.save(tmp_path / f"n1_hf_{hf_dict['model_type']}")
    n1_reloaded = N1NewsFilterModel.load(tmp_path / f"n1_hf_{hf_dict['model_type']}")
    n1_got = n1_reloaded.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": arts})
    assert np.allclose(n1_ref["value"].to_numpy(), n1_got["value"].to_numpy(), atol=1e-6, rtol=0.0)

    n2_cfg = {
        "model_id": "N2",
        "mode": "hf",
        "inputs": {"max_seq_len": 24, "max_articles": 6, "include_date": True, "include_symbols": True},
        "architecture": {
            "hf_backbone": "offline-test",
            "load_pretrained": False,
            "hf_config_dict": hf_dict,
            "article_chunk_size": 2,
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 32,
            "dropout": 0.0,
            "head_hidden": 16,
        },
    }
    n2_model = N2MarketDeciderModel(n2_cfg)
    n1_scores = _make_n1_scores_for_articles(arts, rt, [0.8, 0.4, 0.6], fold_id="live")
    n2_ref = n2_model.predict(run_time=rt, score_inputs={"N1": n1_scores}, raw_inputs={"filtered_articles": arts})
    assert len(n2_ref) == 2
    assert np.all((n2_ref["value"] >= 0.0) & (n2_ref["value"] <= 1.0))
    n2_model.save(tmp_path / f"n2_hf_{hf_dict['model_type']}")
    n2_reloaded = N2MarketDeciderModel.load(tmp_path / f"n2_hf_{hf_dict['model_type']}")
    n2_got = n2_reloaded.predict(
        run_time=rt, score_inputs={"N1": n1_scores}, raw_inputs={"filtered_articles": arts}
    )
    assert np.allclose(n2_ref["value"].to_numpy(), n2_got["value"].to_numpy(), atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# Criterion 5: CPU run, parameter budgets, and hard training-lock enforcement
# ---------------------------------------------------------------------------


def test_training_lock_enforced_as_first_line() -> None:
    # AST check: line 1 of train_real() body (after docstring) calls require_data_gate()
    for mod in (n1_train_mod, n2_train_mod):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_real")
        first_stmt = fn.body[1] if isinstance(fn.body[0], ast.Expr) else fn.body[0]
        assert isinstance(first_stmt, ast.Expr) and isinstance(first_stmt.value, ast.Call)
        assert isinstance(first_stmt.value.func, ast.Name)
        assert first_stmt.value.func.id == "require_data_gate"

    # Runtime lock checks (unsigned gate)
    with pytest.raises(DataGateLockedError):
        n1_train_real(gate_path=Path("nonexistent_gate.json"))
    with pytest.raises(DataGateLockedError):
        n2_train_real(gate_path=Path("nonexistent_gate.json"))
    with pytest.raises(DataGateLockedError):
        n1_train_mod.main([])
    with pytest.raises(DataGateLockedError):
        n2_train_mod.main([])
    with pytest.raises(DataGateLockedError):
        N1NewsFilterModel(load_n1_config(tiny=True)).fit({"texts": ["a"], "targets": [0.5]})
    with pytest.raises(DataGateLockedError):
        N2MarketDeciderModel(load_n2_config(tiny=True)).fit({"windows": [{}], "targets": [[0.0, 1.0]]})
    with pytest.raises(DataGateLockedError):
        enforce_cpu_when_locked("cuda")


def test_cli_smoke_paths_cpu(tmp_path: Path) -> None:
    m1 = n1_train_mod.main(["--smoke", "--out-dir", str(tmp_path / "cli_n1"), "--n-samples", "16"])
    m2 = n2_train_mod.main(["--smoke", "--out-dir", str(tmp_path / "cli_n2"), "--n-samples", "16"])
    assert m1["final_loss"] < m1["initial_loss"]
    assert m2["final_loss"] < m2["initial_loss"]
    assert (tmp_path / "cli_n1" / "weights.pt").is_file()
    assert (tmp_path / "cli_n2" / "weights.pt").is_file()


# ---------------------------------------------------------------------------
# Causal properties, N1 relevance weighting, labels, PIT leak guards & scoring
# ---------------------------------------------------------------------------


def test_n2_relevance_weighting_and_padding_invariance() -> None:
    torch.manual_seed(7)
    cfg_6 = load_n2_config(tiny=True)
    cfg_6["inputs"]["max_articles"] = 6
    cfg_6["architecture"]["max_articles"] = 6
    model_6 = N2MarketDeciderModel(cfg_6)

    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    arts = _make_sample_articles(rt)
    w_high = _make_n1_scores_for_articles(arts, rt, [1.0, 1.0, 1.0])
    w_zero = _make_n1_scores_for_articles(arts, rt, [0.0, 0.0, 0.0])

    p_high = model_6.predict(run_time=rt, score_inputs={"N1": w_high}, raw_inputs={"filtered_articles": arts})
    p_zero = model_6.predict(run_time=rt, score_inputs={"N1": w_zero}, raw_inputs={"filtered_articles": arts})
    assert not np.allclose(p_high["value"].to_numpy(), p_zero["value"].to_numpy(), atol=1e-5)

    # Verify strict causal padding invariance: padding 3 articles to max_articles=6 vs 12 gives identical output.
    win = align_articles_and_n1_scores(arts, w_high, rt, max_articles=6)
    probs_6, _ = model_6.predict_window(win)
    model_6.arch_cfg.max_articles = 12
    # Resize pos_emb with identical prefix weights to verify causal mask isolates padding slots.
    old_pos = model_6.net.pos_emb.weight.detach().clone()
    new_pos = torch.nn.Embedding(13, model_6.arch_cfg.d_model)
    with torch.no_grad():
        new_pos.weight[:7].copy_(old_pos)
        new_pos.weight[7:].zero_()
    model_6.net.pos_emb = new_pos
    model_6.net.cfg.max_articles = 12
    probs_12, _ = model_6.predict_window(win)
    assert np.allclose(probs_6, probs_12, atol=1e-6, rtol=0.0)


def test_decider_labels_and_regime_mapping() -> None:
    # Equities: either direction beyond 0.25 -> 1; Crypto: upside only beyond 0.25 -> 1
    eq, cr = build_decider_labels([-0.30, 0.10, 0.30, -0.50], [-0.40, 0.25, 0.26, 0.80], cutoff=0.25)
    assert eq.tolist() == [1.0, 0.0, 1.0, 1.0]
    assert cr.tolist() == [0.0, 0.0, 1.0, 1.0]
    assert decide_market_regime(0.8, 0.8) == "both"
    assert decide_market_regime(0.8, 0.2) == "equities"
    assert decide_market_regime(0.2, 0.8) == "crypto"
    assert decide_market_regime(0.2, 0.2) == "none"


def test_pit_leak_guards_and_end_to_end_scoring(fake_tables: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    rt = pd.Timestamp("2025-05-15T20:00:00Z")
    future_arts = _make_sample_articles(rt)
    future_arts.loc[2, "known_time"] = rt + pd.Timedelta(minutes=5)

    n1 = N1NewsFilterModel(load_n1_config(tiny=True))
    n2 = N2MarketDeciderModel(load_n2_config(tiny=True))

    with pytest.raises(ContractViolationError):
        n1.predict(run_time=rt, score_inputs={}, raw_inputs={"articles_since_last_run": future_arts})
    with pytest.raises(ContractViolationError):
        n2.predict(run_time=rt, score_inputs={"N1": None}, raw_inputs={"filtered_articles": future_arts})

    # Extract helpers safely drop future articles instead of leaking them
    raw_n1 = extract_n1_raw_inputs(future_arts, rt, n1.config)
    assert len(raw_n1["articles_since_last_run"]) == 2
    _, raw_n2 = extract_n2_inputs(future_arts, None, rt, n2.config)
    assert len(raw_n2["filtered_articles"]) == 2

    # End-to-end N1 -> N2 scoring + Parquet write/read round-trip on fake_data
    articles_df = fake_tables["articles"]
    run_times = sorted(pd.to_datetime(articles_df["known_time"], utc=True).dt.normalize().unique())[-4:]
    tt = subtract_xnys_sessions(pd.Timestamp(run_times[0]).tz_convert("UTC"), 12)

    n1_scores = score_n1(n1, articles_df, run_times, fold_id="wf_fake", trained_through=tt)
    n2_scores = score_n2(n2, articles_df, n1_scores, run_times, fold_id="wf_fake", trained_through=tt)
    assert not n1_scores.empty
    assert len(n2_scores) == 2 * len(run_times)

    p1 = write_n1_scores(n1_scores, tmp_path / "n1_scores.parquet")
    p2 = write_n2_scores(n2_scores, tmp_path / "n2_scores.parquet")
    validate_scores(read_parquet(p1, "scores"), enforce_oof_gap=True)
    validate_scores(read_parquet(p2, "scores"), enforce_oof_gap=True)
