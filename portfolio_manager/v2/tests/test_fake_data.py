"""Tests for Wave 0 W3 synthetic dataset generator."""

from __future__ import annotations

from pathlib import Path

from contracts.validators import validate_table
from tests.fake_data.generate import generate_fake_dataset
from tests.fake_data.loader import load_fake_tables


def test_fake_dataset_generates_and_passes_all_validators(tmp_path: Path) -> None:
    paths = generate_fake_dataset(tmp_path, seed=42, n_days=90)
    assert set(paths.keys()) == {"series", "articles", "order_book", "labels", "scores"}
    tables = load_fake_tables(tmp_path)
    for name, df in tables.items():
        assert len(df) > 0, f"Table '{name}' is empty"
        validate_table(name, df)
