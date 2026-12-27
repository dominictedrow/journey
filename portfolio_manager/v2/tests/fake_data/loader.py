"""Helper to load (and generate on demand) the frozen fake_data Parquet tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from contracts.schemas import read_parquet
from src.paths import FAKE_DATA_DIR
from tests.fake_data.generate import generate_fake_dataset

TABLE_FILES = ("series", "articles", "order_book", "labels", "scores")


def load_fake_tables(data_dir: Path | str | None = None) -> dict[str, pd.DataFrame]:
    """Load all five synthetic Parquet tables, generating them deterministically if absent."""
    target = Path(data_dir) if data_dir is not None else FAKE_DATA_DIR
    if not all((target / f"{t}.parquet").is_file() for t in TABLE_FILES):
        generate_fake_dataset(target)
    return {t: read_parquet(target / f"{t}.parquet", t) for t in TABLE_FILES}
