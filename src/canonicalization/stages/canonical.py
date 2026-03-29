"""Stage 6 — Canonical: select the dominant keyword for each cluster."""

from __future__ import annotations

import json
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger
from canonicalization.utils.text import is_normalized_form, length_score

log = get_logger(__name__)


def run(
    df: pd.DataFrame,
    labels: NDArray[np.int64],
    embeddings: NDArray[np.float32],
    g: ig.Graph,
    config: Config,
) -> pd.DataFrame:
    """
    For each cluster, score every member and select the canonical keyword.

    Returns a DataFrame with columns:
        keyword_id, canonical_keyword_id, canonical_spelling, cluster_id, is_singleton
    """
    cfg = config.canonical
    weights = cfg["weights"]
    overrides = _load_overrides(config)

    df = df.copy().reset_index(drop=True)
    df["_label"] = labels

    cluster_ids = np.unique(labels[labels >= 0])
    results = []

    for cluster_id in cluster_ids:
        member_mask = df["_label"] == cluster_id
        members = df[member_mask].copy()
        member_indices = members.index.tolist()

        canonical_id = _select_canonical(
            members, member_indices, embeddings, g, weights, cfg, overrides
        )
        canonical_row = members[members["keyword_id"] == canonical_id].iloc[0]

        for _, row in members.iterrows():
            results.append(
                {
                    "keyword_id": row["keyword_id"],
                    "original_spelling": row["original_spelling"],
                    "canonical_keyword_id": canonical_id,
                    "canonical_spelling": canonical_row["original_spelling"],
                    "cluster_id": f"c_{cluster_id:06d}",
                    "is_singleton": False,
                }
            )

    # Singletons map to themselves
    singleton_mask = df["_label"] == -1
    for _, row in df[singleton_mask].iterrows():
        results.append(
            {
                "keyword_id": row["keyword_id"],
                "original_spelling": row["original_spelling"],
                "canonical_keyword_id": row["keyword_id"],
                "canonical_spelling": row["original_spelling"],
                "cluster_id": f"s_{row['keyword_id']:08d}",
                "is_singleton": True,
            }
        )

    log.info(
        "canonical.complete",
        clusters=len(cluster_ids),
        singletons=int(singleton_mask.sum()),
    )
    return pd.DataFrame(results)


def _select_canonical(
    members: pd.DataFrame,
    member_indices: list[int],
    embeddings: NDArray[np.float32],
    g: ig.Graph,
    weights: dict,
    cfg: dict,
    overrides: dict[str, int],
) -> int:
    """Return the keyword_id of the canonical keyword for this cluster."""
    # Check for manual override
    for spelling, kw_id in overrides.items():
        match = members[members["keyword_id"] == kw_id]
        if not match.empty:
            log.debug("canonical.override_applied", keyword_id=kw_id, spelling=spelling)
            return int(kw_id)

    n = len(members)
    min_len = cfg["min_length_for_no_penalty"]

    # ── Component 1: normalized content count ─────────────────────────────────
    counts = members["content_tagged_to"].to_numpy(dtype=float)
    count_range = counts.max() - counts.min()
    if count_range > 0:
        norm_counts = (counts - counts.min()) / count_range
    else:
        norm_counts = np.ones(n)

    # ── Component 2: is normalized form ──────────────────────────────────────
    norm_form = members["original_spelling"].map(is_normalized_form).to_numpy(dtype=float)

    # ── Component 3: length score ─────────────────────────────────────────────
    lengths = members["normalized_spelling"].map(
        lambda s: length_score(s, min_length=min_len)
    ).to_numpy(dtype=float)

    # ── Component 4: eigenvector centrality in cluster subgraph ──────────────
    sub_g = g.subgraph(member_indices)
    try:
        centrality = np.array(sub_g.eigenvector_centrality(directed=False, scale=True))
    except Exception:
        centrality = np.ones(n) / n

    # ── Composite score ───────────────────────────────────────────────────────
    scores = (
        weights["content"] * norm_counts
        + weights["normalized_form"] * norm_form
        + weights["length_penalty"] * lengths
        + weights["centrality"] * centrality
    )

    # Tie-break: lexicographically smallest spelling
    members = members.copy()
    members["_score"] = scores
    members = members.sort_values(
        ["_score", "normalized_spelling"], ascending=[False, True]
    )
    return int(members.iloc[0]["keyword_id"])


def _load_overrides(config: Config) -> dict[str, int]:
    """Load manual canonical overrides from JSON. Returns spelling → keyword_id."""
    path = Path(config.canonical["overrides_path"])
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {entry["spelling"]: entry["keyword_id"] for entry in data.get("overrides", [])}
