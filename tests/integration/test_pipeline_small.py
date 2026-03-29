"""
Integration test: run the full pipeline on the 50-row sample fixture.

This test requires the ML dependencies to be installed. Skip with:
    pytest -m "not integration"
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

FIXTURES_DIR = Path(__file__).parents[1] / "fixtures"


@pytest.mark.integration
def test_full_pipeline_runs_on_sample(tmp_path):
    """The pipeline must complete without error on the 50-row sample dataset."""
    from canonicalization import pipeline

    mapping = pipeline.run(
        input_path=str(FIXTURES_DIR / "sample_keywords.csv"),
        force_recompute=True,
        log_level="WARNING",
    )

    assert isinstance(mapping, pd.DataFrame)
    assert "keyword_id" in mapping.columns
    assert "canonical_keyword_id" in mapping.columns
    assert "is_singleton" in mapping.columns
    assert len(mapping) > 0


@pytest.mark.integration
def test_math_cluster_groups_correctly():
    """math / maths / mathematics should end up in the same cluster."""
    from canonicalization import pipeline

    mapping = pipeline.run(
        input_path=str(FIXTURES_DIR / "sample_keywords.csv"),
        force_recompute=False,
        log_level="WARNING",
    )

    # Find cluster IDs for each math variant
    math_ids = {1, 2, 3}  # keyword_ids for mathematics, maths, math in the fixture
    rows = mapping[mapping["keyword_id"].isin(math_ids)]

    # All three must map to the same canonical keyword
    canonical_ids = rows["canonical_keyword_id"].unique()
    assert len(canonical_ids) == 1, (
        f"math/maths/mathematics mapped to different canonicals: {canonical_ids}"
    )


@pytest.mark.integration
def test_output_files_created(tmp_path):
    """All expected output files must be written after the pipeline runs."""
    from canonicalization import pipeline
    from canonicalization.utils.config import Config

    cfg = Config()
    pipeline.run(
        input_path=str(FIXTURES_DIR / "sample_keywords.csv"),
        force_recompute=False,
        log_level="WARNING",
    )

    assert Path(cfg.output["canonical_mapping"]).exists()
    assert Path(cfg.output["cluster_audit"]).exists()
    assert Path(cfg.output["singleton_report"]).exists()
