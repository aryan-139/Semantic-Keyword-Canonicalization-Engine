"""Unit tests for the ingest stage."""

from __future__ import annotations

import io
import pandas as pd
import pytest

from canonicalization.stages.ingest import run
from canonicalization.utils.config import Config


def test_ingest_basic(sample_csv_path, config):
    df = run(sample_csv_path, config)
    assert "keyword_id" in df.columns
    assert "normalized_spelling" in df.columns
    assert "content_tagged_to" in df.columns
    assert "is_short" in df.columns
    assert len(df) > 0


def test_ingest_strips_hashtag(tmp_path, config):
    csv = tmp_path / "kw.csv"
    csv.write_text("keyword_id,spelling,content_tagged_to\n1,#math,10\n2,math,5\n")
    df = run(csv, config)
    # Both #math and math normalize to "math" — should be deduplicated to 1 row
    assert len(df) == 1
    assert df.iloc[0]["content_tagged_to"] == 15  # counts summed
    assert df.iloc[0]["normalized_spelling"] == "math"


def test_ingest_deduplication_sums_counts(tmp_path, config):
    csv = tmp_path / "kw.csv"
    csv.write_text(
        "keyword_id,spelling,content_tagged_to\n"
        "1,mathematics,50\n"
        "2,Mathematics,30\n"
        "3,MATHEMATICS,20\n"
    )
    df = run(csv, config)
    assert len(df) == 1
    assert df.iloc[0]["content_tagged_to"] == 100


def test_ingest_missing_column_raises(tmp_path, config):
    csv = tmp_path / "bad.csv"
    csv.write_text("keyword_id,spelling\n1,math\n")
    with pytest.raises(ValueError, match="missing columns"):
        run(csv, config)


def test_ingest_short_keywords_flagged(tmp_path, config):
    csv = tmp_path / "kw.csv"
    csv.write_text("keyword_id,spelling,content_tagged_to\n1,ai,10\n2,mathematics,20\n")
    df = run(csv, config)
    ai_row = df[df["normalized_spelling"] == "ai"].iloc[0]
    math_row = df[df["normalized_spelling"] == "mathematics"].iloc[0]
    assert ai_row["is_short"] is True or ai_row["is_short"] == True
    assert math_row["is_short"] is False or math_row["is_short"] == False
