"""Wave 4 audit tests for LLM trunk, fine-tune job, and inference."""

from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.nn import functional as F

from qt.common import config
from qt.common.config import LlmCfg
from qt.models import registry
from qt.models.llm import infer as infer_mod
from qt.models.llm import job as job_mod
from qt.models.llm import trunk as trunk_mod
from qt.models.llm.data import event_class
from qt.models.llm.infer import (
    INPUT_Z_CLIP,
    LoadedLlm,
    load_registered_llm,
    score_day,
    standardize_panel,
)
from qt.models.llm.job import (
    IndexedFineTuneDataset,
    _ArticleRecord,
    _streaming_feature_stats,
    extract_8k_items,
)
from qt.models.llm.numeric import NumericEmbedder, NumericSpec
from qt.models.llm.passes import NewsLLM, NewsLlmSpec
from qt.models.llm.train import FineTuneResult
from qt.models.llm.trunk import DecoderTrunk, TrunkSpec
from qt.models.svm.vocab import Vocab


def _tiny_tokenizer() -> Tokenizer:
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<num>": 3,
        "<mask>": 4,
        "<sep>": 5,
        "apple": 6,
        "earnings": 7,
        "beat": 8,
        "guidance": 9,
        "raised": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<mask>"))
    tok.pre_tokenizer = Whitespace()
    return tok


def _write_registered_bundle(
    root: Path,
    name: str,
    version: int,
    *,
    llm_context: str = "full",
    active_context: str | None = "hybrid",
    include_mean: bool = True,
    asset_mean: np.ndarray | None = None,
    asset_std: np.ndarray | None = None,
    market_mean: np.ndarray | None = None,
    market_std: np.ndarray | None = None,
) -> Path:
    settings = config.load()
    tok = _tiny_tokenizer()
    voc = Vocab(
        terms=["earnings", "guidance", "beat"],
        idf=np.ones(3, dtype=np.float32),
        ngram=(1, 1),
    )
    base = settings.config.models.llm.model_dump(mode="json")
    base["layers"] = 2
    base["heads"] = 2
    base["d"] = 16
    base["context"] = llm_context
    cfg = LlmCfg.model_validate(base)

    asset_ids = [1, 2, 3]
    asset_tickers = ["AAPL", "MSFT", "NVDA"]
    af_keys = [("ret_1d", 1), ("gli", 1)]
    mf_keys = [("vix_level", 1), ("gli_mkt", 1)]

    spec = NewsLlmSpec.from_cfg(
        cfg,
        vocab_size=tok.get_vocab_size(),
        n_assets=len(asset_ids),
        n_asset_features=len(af_keys),
        n_market_features=len(mf_keys),
        n_keywords=len(voc.terms),
        dropout=0.0,
        checkpointing=False,
    )
    torch.manual_seed(11)
    model = NewsLLM(spec).eval()

    d = registry.model_dir(name, version, root)
    d.mkdir(parents=True, exist_ok=True)
    meta_cfg: dict = {"llm": cfg.model_dump(mode="json")}
    if active_context is not None:
        meta_cfg["active_context"] = active_context
    (d / "meta.json").write_text(json.dumps({"config": meta_cfg}), encoding="utf-8")
    torch.save(model.state_dict(), d / "weights.pt")
    tok.save(str(d / "tokenizer.json"))
    voc.save(d)

    a_std = np.array([0.02, 1e11], dtype=np.float32) if asset_std is None else asset_std
    m_std = np.array([5.0, 1e11], dtype=np.float32) if market_std is None else market_std
    npz_kwargs: dict[str, np.ndarray] = {"asset_std": a_std, "market_std": m_std}
    if include_mean:
        npz_kwargs["asset_mean"] = (
            np.array([0.001, 1e13], dtype=np.float32) if asset_mean is None else asset_mean
        )
        npz_kwargs["market_mean"] = (
            np.array([20.0, 1e13], dtype=np.float32) if market_mean is None else market_mean
        )
    np.savez(d / "feature_std.npz", **npz_kwargs)
    (d / "schema.json").write_text(
        json.dumps(
            {
                "asset_ids": asset_ids,
                "asset_tickers": asset_tickers,
                "asset_feature_keys": [list(k) for k in af_keys],
                "market_feature_keys": [list(k) for k in mf_keys],
            }
        ),
        encoding="utf-8",
    )
    return d


# ---------------------------------------------------------------- Fix 1: FlashAttention SDPA
def test_trunk_all_true_valid_mask_short_circuits_to_flash_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    spec = TrunkSpec(vocab_size=64, layers=2, heads=4, d=32, dropout=0.0)
    trunk = DecoderTrunk(spec).eval()
    x = torch.randn(2, 10, 32)

    sdpa_calls: list[tuple[bool, bool]] = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        sdpa_calls.append((attn_mask is None, bool(is_causal)))
        return orig_sdpa(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs
        )

    mask_calls = 0
    orig_build = trunk_mod.build_causal_mask

    def spy_build(m):
        nonlocal mask_calls
        mask_calls += 1
        return orig_build(m)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)
    monkeypatch.setattr(trunk_mod, "build_causal_mask", spy_build)

    # 1. valid_mask=None -> fast causal SDPA, no mask allocation.
    out_none = trunk.forward_embeds(x, valid_mask=None)
    assert mask_calls == 0
    assert sdpa_calls == [(True, True), (True, True)]

    # 2. All-True valid_mask -> short-circuits to fast causal SDPA, identical output.
    sdpa_calls.clear()
    all_valid = torch.ones((2, 10), dtype=torch.bool)
    out_all = trunk.forward_embeds(x, valid_mask=all_valid)
    assert mask_calls == 0
    assert sdpa_calls == [(True, True), (True, True)]
    assert torch.equal(out_none, out_all)

    # 3. Padded valid_mask -> builds causal mask and passes attn_mask!=None, is_causal=False.
    sdpa_calls.clear()
    padded = torch.ones((2, 10), dtype=torch.bool)
    padded[1, -2:] = False
    _ = trunk.forward_embeds(x, valid_mask=padded)
    assert mask_calls == 1
    assert sdpa_calls == [(False, False), (False, False)]


# ---------------------------------------------------------------- Fix 2: Numeric standardization
def test_streaming_stats_and_standardization_under_bf16() -> None:
    # Feature 0: ret_1d ~ 1e-2; Feature 1: gli ~ 1e13 with 1e11 variation; Feature 2: constant.
    d1, d2, d3 = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)
    panels = {
        d1: np.array([[0.01, 1.00e13, 5.0], [0.02, 1.01e13, 5.0]], dtype=np.float32),
        d2: np.array([[0.03, 1.02e13, 5.0], [np.nan, 1.03e13, 5.0]], dtype=np.float32),
        # Val/holdout day with huge outlier — must NOT affect train stats.
        d3: np.array([[999.0, 9.0e15, 5.0], [-999.0, 9.0e15, 5.0]], dtype=np.float32),
    }
    mean, std = _streaming_feature_stats(panels, [d1, d2], (2, 3))
    assert mean[0] == pytest.approx(0.02, rel=1e-5)
    assert std[0] == pytest.approx(np.std([0.01, 0.02, 0.03]), rel=1e-4)
    assert mean[1] == pytest.approx(1.015e13, rel=1e-5)
    assert np.isfinite(std[1]) and std[1] == pytest.approx(
        np.std([1.00e13, 1.01e13, 1.02e13, 1.03e13]), rel=1e-3
    )
    assert np.isnan(std[2])  # constant feature stays NaN for delta Huber masking

    z = standardize_panel(panels[d2], mean, std)
    assert np.isnan(z[1, 0])  # NaN preserved for NumericEmbedder.nan_emb
    assert z[0, 2] == pytest.approx(0.0)  # constant feature centered to 0
    assert np.nanmax(np.abs(z)) <= INPUT_Z_CLIP

    # Extreme outlier on val day is clipped to ±INPUT_Z_CLIP.
    z_val = standardize_panel(panels[d3], mean, std)
    assert z_val[0, 0] == pytest.approx(INPUT_Z_CLIP)
    assert z_val[1, 0] == pytest.approx(-INPUT_Z_CLIP)
    assert z_val[0, 1] == pytest.approx(INPUT_Z_CLIP)

    # NumericEmbedder in bf16 stays finite and well-behaved on standardized gli ~ 1e13.
    emb = NumericEmbedder(NumericSpec(n_assets=2, n_asset_features=3, n_market_features=2, d=16))
    a_t = torch.from_numpy(z).unsqueeze(0).to(torch.bfloat16)
    m_t = torch.zeros((1, 2), dtype=torch.bfloat16)
    emb_bf16 = emb.to(torch.bfloat16)
    out = emb_bf16(a_t, m_t)
    assert torch.isfinite(out.tokens).all()


def test_indexed_finetune_dataset_standardizes_inputs_but_keeps_raw_deltas() -> None:
    d1, d2 = date(2025, 1, 2), date(2025, 1, 3)
    asset_panels = {
        d1: np.array([[0.01, 1.00e13], [0.02, 1.02e13]], dtype=np.float32),
        d2: np.array([[0.03, 1.01e13], [0.02, 1.02e13]], dtype=np.float32),
    }
    market_panels = {
        d1: np.array([20.0, 1.00e13], dtype=np.float32),
        d2: np.array([22.0, 1.01e13], dtype=np.float32),
    }
    a_mean, a_std = _streaming_feature_stats(asset_panels, [d1], (2, 2))
    m_mean = np.array([20.0, 1.00e13], dtype=np.float32)
    m_std = np.array([2.0, 1.0e11], dtype=np.float32)

    rec = _ArticleRecord(
        article_id=1,
        released_at=datetime(2025, 1, 2, 15, 0, tzinfo=UTC),
        known_at=datetime(2025, 1, 3, 21, 0, tzinfo=UTC),
        text_ids=[1, 6, 5],
        mentioned_mask=np.array([True, False], dtype=bool),
        keyword_idx=np.array([0], dtype=np.int32),
        sentiment_target=10,
        event_target=0,
        day_t=d1,
        day_next=d2,
    )
    ds = IndexedFineTuneDataset(
        [rec],
        asset_panels,
        market_panels,
        a_std,
        m_std,
        n_keywords=3,
        delta_clip=1.0,
        asset_mean=a_mean,
        market_mean=m_mean,
    )
    sample = ds[0]
    # Inputs are standardized (not ~1e13).
    assert np.all(np.abs(sample.asset_values) <= INPUT_Z_CLIP)
    assert np.all(np.abs(sample.market_values) <= INPUT_Z_CLIP)
    # Market delta target uses raw values: (22 - 20)/2 = +1.0, (1.01e13 - 1.00e13)/1e11 = +1.0.
    assert sample.market_delta_target[0] == pytest.approx(1.0)
    assert sample.market_delta_target[1] == pytest.approx(1.0)


# ---------------------------------------------------------------- Fix 3: EDGAR 8-K item codes
def test_extract_8k_items_and_event_class_mapping() -> None:
    cfg = config.load().config.models.llm

    # Standard edgar_8k title format: "<company> 8-K items 2.02,9.01\n<body>"
    text_202 = "AAA Corp 8-K items 2.02,9.01\nRoutine filing cover page without keywords."
    items = extract_8k_items(text_202)
    assert items == ["2.02", "9.01"]
    assert cfg.events[event_class("edgar_8k", text_202, items, cfg)] == "earnings"

    # List-string format from SEC JSON
    text_101 = "Acme Inc 8-K items ['9.01', '1.01']\nFiling notice."
    items_101 = extract_8k_items(text_101)
    assert items_101 == ["9.01", "1.01"]
    assert cfg.events[event_class("edgar_8k", text_101, items_101, cfg)] == "m_and_a"

    # Explicit metadata items takes precedence
    items_502 = extract_8k_items("Generic text", items=["5.02"])
    assert items_502 == ["5.02"]
    ev_502 = event_class("edgar_8k", "Generic text", items_502, cfg)
    assert cfg.events[ev_502] == "management_change"

    # Fallback to body "Item 1.03" when title has no items
    text_body = "Acme Inc 8-K items\nItem 1.03 Bankruptcy or Receivership."
    items_103 = extract_8k_items(text_body)
    assert items_103 == ["1.03"]
    assert cfg.events[event_class("edgar_8k", text_body, items_103, cfg)] == "bankruptcy_delisting"

    # Unmapped item -> other
    items_999 = extract_8k_items("Acme 8-K items 9.99\nNothing.")
    assert cfg.events[event_class("edgar_8k", "Nothing.", items_999, cfg)] == "other"


# ---------------------------------------------------------------- Fix 4: Blackout pause
def test_fit_does_not_register_when_paused_for_blackout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = config.load()
    pre_dir = tmp_path / "pretrain_corpus"
    pre_dir.mkdir()
    tok = _tiny_tokenizer()
    tok.save(str(pre_dir / "tokenizer.json"))
    ft_dir = tmp_path / "ft_ckpt"

    # Build a frozen-safe settings copy with temp paths.
    llm_cfg = settings.config.models.llm
    new_pre = llm_cfg.pretrain.model_copy(
        update={"corpus_dir": str(pre_dir), "ckpt_dir": str(tmp_path / "pretrain_ckpt")}
    )
    new_ft = llm_cfg.finetune.model_copy(
        update={"ckpt_dir": str(ft_dir), "val_frac": 0.25, "embargo_days": 1}
    )
    new_llm = llm_cfg.model_copy(update={"pretrain": new_pre, "finetune": new_ft})
    new_models = settings.config.models.model_copy(update={"llm": new_llm})
    settings = replace(
        settings, config=settings.config.model_copy(update={"models": new_models})
    )

    voc = Vocab(terms=["earnings", "guidance"], idf=np.ones(2, dtype=np.float32), ngram=(1, 1))
    monkeypatch.setattr(job_mod, "_active_svm_vocab", lambda conn, root: voc)

    base = datetime(2025, 1, 2, 15, 0, tzinfo=UTC)
    arts_df = pd.DataFrame(
        [
            {
                "article_id": i + 1,
                "source": "edgar_8k",
                "released_at": base + timedelta(days=i * 3),
                "tickers": ["AAPL"],
                "text": "AAPL 8-K items 2.02,9.01\napple earnings beat",
            }
            for i in range(6)
        ]
    )
    import qt.labels.build as lbl_build
    import qt.models.llm.train as llm_train
    import qt.models.svm.job as svm_job
    import qt.models.svm.label as svm_label

    monkeypatch.setattr(svm_job, "load_articles", lambda conn, st, asof: arts_df.copy())
    monkeypatch.setattr(
        lbl_build,
        "adjusted_series",
        lambda conn, st, asof, tickers: (
            pd.DataFrame([{"ticker": "AAPL", "asset_class": "equity"}], index=[1]),
            {1: pd.Series([100.0])},
            lambda ac, tk: None,
        ),
    )
    monkeypatch.setattr(svm_label, "return_frame", lambda s, b, cfg: pd.DataFrame())
    monkeypatch.setattr(
        job_mod,
        "_article_sentiment_and_known",
        lambda arts, rets, asof, n_bins: {
            int(r.article_id): (10, r.released_at + timedelta(days=1))
            for r in arts.itertuples(index=False)
        },
    )

    days = [date(2025, 1, 2) + timedelta(days=i) for i in range(25)]
    a_panels = {
        d: np.array([[0.01 * i, 1e13 + i * 1e11]], dtype=np.float32) for i, d in enumerate(days)
    }
    m_panels = {
        d: np.array([20.0 + i, 1e13 + i * 1e11], dtype=np.float32) for i, d in enumerate(days)
    }
    monkeypatch.setattr(
        job_mod,
        "_load_or_build_panel_cache",
        lambda conn, st, mn, mx, cdir: (
            [1],
            ["AAPL"],
            [("ret_1d", 1), ("gli", 1)],
            [("vix", 1), ("gli_mkt", 1)],
            a_panels,
            m_panels,
        ),
    )

    captured_events: list[int] = []

    def fake_finetune(spec, ft_cfg, res_cfg, train_ds, val_ds, **kwargs):
        captured_events.extend(s.event_target for s in train_ds)
        return FineTuneResult(
            status="paused_blackout",
            epoch=1,
            total_epochs=3,
            active_context="hybrid",
            fallback_to_hybrid=False,
            fallback_reason=None,
            best_val_loss=1.23,
            val_metrics={"total_loss": 1.23},
            ckpt_path=ft_dir / "latest.pt",
            best_ckpt_path=ft_dir / "best.pt",
            history_path=ft_dir / "history.jsonl",
        )

    monkeypatch.setattr(llm_train, "finetune_llm", fake_finetune)

    reg_mock = MagicMock()
    monkeypatch.setattr(registry, "register", reg_mock)
    conn = MagicMock()

    name, version, res = job_mod.fit(
        conn, settings, datetime(2025, 2, 1, tzinfo=UTC), root=tmp_path
    )

    assert name == job_mod.NAME
    assert version is None
    assert res.status == "paused_blackout"
    reg_mock.assert_not_called()
    conn.commit.assert_not_called()
    # Feature stats were still persisted in ckpt_dir.
    stats = np.load(ft_dir / "feature_std.npz")
    assert {"asset_mean", "asset_std", "market_mean", "market_std"}.issubset(stats.files)
    # Fix 3 also verified end-to-end inside fit(): 8-K item 2.02 mapped to "earnings".
    earnings_idx = settings.config.models.llm.events.index("earnings")
    assert captured_events and all(ev == earnings_idx for ev in captured_events)


# ---------------------------------------------------------------- Fix 5: active_context & CUDA
def test_load_registered_llm_honors_active_context_and_feature_means(tmp_path: Path) -> None:
    _write_registered_bundle(
        tmp_path, "llm_ctx", 1, llm_context="full", active_context="hybrid", include_mean=True
    )
    loaded = load_registered_llm("llm_ctx", 1, gpu=None, root=tmp_path)
    assert loaded.cfg.context == "full"
    assert loaded.active_context == "hybrid"
    assert loaded.model.spec.numeric.context == "hybrid"
    assert loaded.asset_mean is not None and loaded.market_mean is not None

    # Backward compatibility: legacy artifact without active_context or mean arrays.
    _write_registered_bundle(
        tmp_path, "llm_legacy", 1, llm_context="hybrid", active_context=None, include_mean=False
    )
    legacy = load_registered_llm("llm_legacy", 1, gpu=None, root=tmp_path)
    assert legacy.active_context == "hybrid"
    assert legacy.asset_mean is None and legacy.market_mean is None


def test_score_day_uses_active_context_standardization_microbatches_bf16_and_empty_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_registered_bundle(
        tmp_path, "llm_mb", 1, llm_context="full", active_context="hybrid", include_mean=True
    )
    settings = config.load()
    loaded_cpu = load_registered_llm("llm_mb", 1, gpu=None, root=tmp_path)

    # Simulate a CUDA-bound LoadedLlm (keeping tensors on CPU for deterministic test) to verify
    # autocast("cuda", bfloat16), micro-batching, active_context, and empty_cache.
    calls: list[dict] = []
    orig_forward = loaded_cpu.model.forward

    def spy_forward(text_ids, asset_values, market_values, **kwargs):
        calls.append(
            {
                "batch": int(text_ids.shape[0]),
                "context": kwargs.get("context"),
                "max_abs_asset": float(asset_values.abs().max().item()),
                "max_abs_market": float(market_values.abs().max().item()),
            }
        )
        return orig_forward(text_ids, asset_values, market_values, **kwargs)

    monkeypatch.setattr(loaded_cpu.model, "forward", spy_forward)
    monkeypatch.setattr(infer_mod, "load_registered_llm", lambda *a, **kw: loaded_cpu)

    # Raw panel has gli ~ 1e13; standardization must bring inputs into [-10, 10] before forward.
    raw_a = np.array([[0.01, 1.02e13], [0.02, 0.99e13], [-0.01, 1.00e13]], dtype=np.float32)
    raw_m = np.array([22.0, 1.01e13], dtype=np.float32)
    monkeypatch.setattr(infer_mod, "_panel_from_matrix", lambda *a, **kw: (raw_a, raw_m))

    arts_df = pd.DataFrame(
        [
            {
                "article_id": 100 + i,
                "source": "cnbc_markets",
                "tickers": ["AAPL"],
                "text": f"apple earnings beat guidance raised {'extra ' * i}",
            }
            for i in range(5)
        ]
    )
    monkeypatch.setattr(infer_mod, "_load_selected_articles", lambda *a, **kw: arts_df)
    monkeypatch.setattr(infer_mod, "write_article_digests", lambda *a, **kw: 5)
    monkeypatch.setattr(infer_mod, "write_risk_events", lambda *a, **kw: 0)
    monkeypatch.setattr(infer_mod, "_recent_catalyst_assets", lambda *a, **kw: set())
    monkeypatch.setattr(infer_mod, "write_adjusted_features", lambda *a, **kw: 1)

    res = score_day(
        MagicMock(),
        settings,
        "llm_mb",
        1,
        "run-1",
        datetime(2026, 11, 24, 23, 0, tzinfo=UTC),
        [100, 101, 102, 103, 104],
        root=tmp_path,
        micro_batch=2,
    )
    assert res.news_available is True
    # 5 articles with micro_batch=2 -> 3 forward calls: [2, 2, 1]
    assert [c["batch"] for c in calls] == [2, 2, 1]
    # Honored active_context="hybrid" (NOT cfg.context="full")
    assert all(c["context"] == "hybrid" for c in calls)
    # Numeric inputs were standardized before NumericEmbedder (not ~1e13)
    assert all(c["max_abs_asset"] <= INPUT_Z_CLIP for c in calls)
    assert all(c["max_abs_market"] <= INPUT_Z_CLIP for c in calls)

    # Verify CUDA autocast(bf16) + torch.cuda.empty_cache() path.
    autocast_calls: list[tuple[str, torch.dtype]] = []
    empty_cache_calls = 0

    @contextlib.contextmanager
    def fake_autocast(device_type: str, dtype: torch.dtype = torch.bfloat16, **kwargs):
        autocast_calls.append((device_type, dtype))
        yield

    def fake_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_cuda_loaded = LoadedLlm(
        model=loaded_cpu.model,
        tokenizer=loaded_cpu.tokenizer,
        vocab=loaded_cpu.vocab,
        cfg=loaded_cpu.cfg,
        asset_ids=loaded_cpu.asset_ids,
        asset_tickers=loaded_cpu.asset_tickers,
        asset_feature_keys=loaded_cpu.asset_feature_keys,
        market_feature_keys=loaded_cpu.market_feature_keys,
        asset_std=loaded_cpu.asset_std,
        market_std=loaded_cpu.market_std,
        device=SimpleNamespace(type="cuda"),  # type: ignore[arg-type]
        asset_mean=loaded_cpu.asset_mean,
        market_mean=loaded_cpu.market_mean,
        active_context=loaded_cpu.active_context,
    )
    # Keep tensor creation on CPU while device.type == "cuda" for pure-unit verification.
    orig_as_tensor = torch.as_tensor
    orig_full = torch.full
    orig_zeros = torch.zeros
    orig_tensor = torch.tensor
    orig_from_numpy = torch.from_numpy

    class _FakeCudaTensorProxy:
        pass

    monkeypatch.setattr(infer_mod, "load_registered_llm", lambda *a, **kw: fake_cuda_loaded)
    monkeypatch.setattr(torch, "autocast", fake_autocast)
    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda data, dtype=None, device=None: orig_as_tensor(data, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda size, fill_value, **kw: orig_full(
            size, fill_value, dtype=kw.get("dtype"), device="cpu"
        ),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *size, **kw: orig_zeros(*size, dtype=kw.get("dtype"), device="cpu"),
    )
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda data, **kw: orig_tensor(data, dtype=kw.get("dtype"), device="cpu"),
    )
    monkeypatch.setattr(
        torch,
        "from_numpy",
        lambda arr: SimpleNamespace(to=lambda **kw: orig_from_numpy(arr).to(dtype=kw.get("dtype"))),
    )

    score_day(
        MagicMock(),
        settings,
        "llm_mb",
        1,
        "run-2",
        datetime(2026, 11, 24, 23, 0, tzinfo=UTC),
        [100, 101, 102],
        root=tmp_path,
        micro_batch=2,
    )
    assert autocast_calls == [
        ("cuda", torch.bfloat16),
        ("cuda", torch.bfloat16),
        ("cuda", torch.bfloat16),
    ]
    assert empty_cache_calls == 1


@pytest.mark.gpu
def test_score_day_real_cuda0_bf16_and_empty_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    _write_registered_bundle(
        tmp_path, "llm_cuda", 1, llm_context="full", active_context="hybrid", include_mean=True
    )
    settings = config.load()
    loaded_gpu = load_registered_llm("llm_cuda", 1, gpu=0, root=tmp_path)
    assert loaded_gpu.device.type == "cuda"
    assert loaded_gpu.device.index == 0

    empty_cache_calls = 0
    orig_empty = torch.cuda.empty_cache

    def spy_empty():
        nonlocal empty_cache_calls
        empty_cache_calls += 1
        orig_empty()

    monkeypatch.setattr(infer_mod, "load_registered_llm", lambda *a, **kw: loaded_gpu)
    monkeypatch.setattr(torch.cuda, "empty_cache", spy_empty)

    raw_a = np.array([[0.01, 1.02e13], [0.02, 0.99e13], [-0.01, 1.00e13]], dtype=np.float32)
    raw_m = np.array([22.0, 1.01e13], dtype=np.float32)
    monkeypatch.setattr(infer_mod, "_panel_from_matrix", lambda *a, **kw: (raw_a, raw_m))
    arts_df = pd.DataFrame(
        [
            {
                "article_id": 200 + i,
                "source": "cnbc_markets",
                "tickers": ["AAPL"],
                "text": "apple earnings beat guidance raised",
            }
            for i in range(3)
        ]
    )
    monkeypatch.setattr(infer_mod, "_load_selected_articles", lambda *a, **kw: arts_df)
    monkeypatch.setattr(infer_mod, "write_article_digests", lambda *a, **kw: 3)
    monkeypatch.setattr(infer_mod, "write_risk_events", lambda *a, **kw: 0)
    monkeypatch.setattr(infer_mod, "_recent_catalyst_assets", lambda *a, **kw: set())
    monkeypatch.setattr(infer_mod, "write_adjusted_features", lambda *a, **kw: 1)

    res = score_day(
        MagicMock(),
        settings,
        "llm_cuda",
        1,
        "run-gpu",
        datetime(2026, 11, 24, 23, 0, tzinfo=UTC),
        [200, 201, 202],
        root=tmp_path,
        micro_batch=2,
    )
    assert res.news_available is True
    assert np.isfinite(res.asset_delta).all()
    assert np.isfinite(res.market_delta).all()
    assert empty_cache_calls == 1
