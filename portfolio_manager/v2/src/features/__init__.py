"""Shared point-in-time (PIT) feature builders for Portfolio Manager v2."""

from src.features.asset_features import (
    ASSET_FEATURE_COLUMNS,
    EPS_FIELD_PRIORITY,
    GICS_SECTOR_CODES,
    SP500_BENCHMARK_COLUMNS,
    FeatureScaler,
    build_asset_features,
    compute_asset_features_at_time,
    filter_pit_sp500_members,
    load_assets_config,
)
from src.features.macro_features import (
    EXTRA_CLEAN_MACRO_FIELDS,
    build_macro_features,
    get_default_gdp_economies,
    get_default_macro_fields,
    join_macro_panel_asof,
    macro_feature_names,
)
from src.features.pit_join import (
    NON_DATA_CALENDAR_FIELDS,
    build_pit_feature_table,
    check_sealed_guard,
    join_feature_and_label_tables_duckdb,
    load_clean_series_tables,
    load_labels_table,
    load_membership_intervals,
)

__all__ = [
    "ASSET_FEATURE_COLUMNS",
    "EPS_FIELD_PRIORITY",
    "EXTRA_CLEAN_MACRO_FIELDS",
    "GICS_SECTOR_CODES",
    "NON_DATA_CALENDAR_FIELDS",
    "SP500_BENCHMARK_COLUMNS",
    "FeatureScaler",
    "build_asset_features",
    "build_macro_features",
    "build_pit_feature_table",
    "check_sealed_guard",
    "compute_asset_features_at_time",
    "filter_pit_sp500_members",
    "get_default_gdp_economies",
    "get_default_macro_fields",
    "join_feature_and_label_tables_duckdb",
    "join_macro_panel_asof",
    "load_assets_config",
    "load_clean_series_tables",
    "load_labels_table",
    "load_membership_intervals",
    "macro_feature_names",
]
