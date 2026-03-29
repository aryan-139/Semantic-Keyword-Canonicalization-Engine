"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from canonicalization.utils.config import Config

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_csv_path() -> Path:
    return FIXTURES_DIR / "sample_keywords.csv"


@pytest.fixture
def config() -> Config:
    return Config()


@pytest.fixture
def sample_df(sample_csv_path: Path) -> pd.DataFrame:
    from canonicalization.stages import ingest
    cfg = Config()
    return ingest.run(sample_csv_path, cfg)
