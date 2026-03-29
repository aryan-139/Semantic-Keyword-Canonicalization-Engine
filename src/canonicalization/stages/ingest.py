"""Stage 1 — Ingest: load, validate, deduplicate, and normalize keywords."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from canonicalization.models.schemas import NormalizedKeyword
from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger
from canonicalization.utils.text import normalize_spelling

log = get_logger(__name__)


def run(input_path: str | Path, config: Config) -> pd.DataFrame:
    """
    Load a CSV with columns [keyword_id, spelling, content_tagged_to],
    validate, deduplicate, and normalize.

    Returns a DataFrame with columns:
        keyword_id, original_spelling, normalized_spelling,
        content_tagged_to, is_short, merged_from
    """
    input_path = Path(input_path)
    log.info("ingest.start", path=str(input_path))

    # ── Load ──────────────────────────────────────────────────────────────────
    df = pd.read_csv(input_path, dtype={"keyword_id": int, "content_tagged_to": int})
    required_cols = {"keyword_id", "spelling", "content_tagged_to"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing columns: {missing}")

    df = df.dropna(subset=["spelling"])
    df["spelling"] = df["spelling"].astype(str).str.strip()
    df = df[df["spelling"] != ""]

    log.info("ingest.loaded", rows=len(df))

    # ── Normalize spellings ───────────────────────────────────────────────────
    df["normalized_spelling"] = df["spelling"].map(normalize_spelling)
    df["original_spelling"] = df["spelling"]

    # ── Deduplicate on normalized_spelling ────────────────────────────────────
    # Keep the row with the lowest keyword_id as the "surviving" record,
    # sum content_tagged_to counts, and record merged keyword_ids.
    groups = df.groupby("normalized_spelling", sort=False)

    records = []
    for norm_spelling, group in groups:
        group = group.sort_values("keyword_id")
        primary = group.iloc[0]
        merged_ids = group["keyword_id"].tolist()[1:]
        total_count = int(group["content_tagged_to"].sum())

        records.append(
            {
                "keyword_id": int(primary["keyword_id"]),
                "original_spelling": primary["original_spelling"],
                "normalized_spelling": norm_spelling,
                "content_tagged_to": total_count,
                "is_short": len(norm_spelling) <= config.graph["short_keyword_max_len"],
                "merged_from": merged_ids,
            }
        )

    result = pd.DataFrame(records)

    dupes = len(df) - len(result)
    if dupes:
        log.info("ingest.deduped", exact_duplicates_merged=dupes)

    log.info(
        "ingest.complete",
        unique_keywords=len(result),
        short_keywords=int(result["is_short"].sum()),
    )
    return result
