"""Models N3, N4, N5, and N6: shared causal LLM backbone + 4 LoRA adapters + task heads."""

from src.models.n3_n6.backbone import (
    ADAPTER_NAMES,
    BackboneConfig,
    HF4BitLoRABackbone,
    LoRALinear,
    TinyCausalTransformerBackbone,
    build_shared_backbone,
    load_hf_4bit_backbone,
)
from src.models.n3_n6.dataset import (
    build_n3_n6_dataset_from_tables,
    build_n3_n6_targets_from_series,
    extract_macro_state,
    extract_n3_n6_inputs,
    pack_sample_for_llm,
    resolve_model_assets,
    sort_articles_by_n1_relevance,
)
from src.models.n3_n6.model import (
    MODEL_CLASSES,
    N3EquityRiskLLMModel,
    N4CryptoRiskLLMModel,
    N5SectorIncreaseLLMModel,
    N6CoinIncreaseLLMModel,
    NewsTaskAdapterHead,
    build_shared_n3_n6_models,
    load_n3_n6_config,
    load_shared_n3_n6,
    save_shared_n3_n6,
)
from src.models.n3_n6.score import score_all_n3_n6, score_n3_n6_model, write_n3_n6_scores
from src.models.n3_n6.train import train_real, train_smoke

__all__ = [
    "ADAPTER_NAMES",
    "MODEL_CLASSES",
    "BackboneConfig",
    "HF4BitLoRABackbone",
    "LoRALinear",
    "N3EquityRiskLLMModel",
    "N4CryptoRiskLLMModel",
    "N5SectorIncreaseLLMModel",
    "N6CoinIncreaseLLMModel",
    "NewsTaskAdapterHead",
    "TinyCausalTransformerBackbone",
    "build_n3_n6_dataset_from_tables",
    "build_n3_n6_targets_from_series",
    "build_shared_backbone",
    "build_shared_n3_n6_models",
    "extract_macro_state",
    "extract_n3_n6_inputs",
    "load_hf_4bit_backbone",
    "load_n3_n6_config",
    "load_shared_n3_n6",
    "pack_sample_for_llm",
    "resolve_model_assets",
    "save_shared_n3_n6",
    "score_all_n3_n6",
    "score_n3_n6_model",
    "sort_articles_by_n1_relevance",
    "train_real",
    "train_smoke",
    "write_n3_n6_scores",
]
