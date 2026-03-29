"""Cluster quality validation checks run after the pipeline completes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger
from canonicalization.utils.metrics import mean_intra_cluster_similarity, silhouette_sample

log = get_logger(__name__)


def run(
    df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    embeddings: NDArray[np.float32],
    cluster_labels: NDArray[np.int64],
    config: Config,
) -> dict:
    """
    Compute quality metrics and emit warnings for out-of-spec clusters.

    Returns a summary dict suitable for logging or CI assertions.
    """
    val_cfg = config.validation
    results: dict = {}

    # ── Silhouette score ──────────────────────────────────────────────────────
    sil = silhouette_sample(
        embeddings,
        cluster_labels,
        sample_size=val_cfg["silhouette_sample_size"],
    )
    results["silhouette_score"] = sil
    if not np.isnan(sil) and sil < val_cfg["min_silhouette_score"]:
        log.warning(
            "quality.low_silhouette",
            score=round(sil, 4),
            threshold=val_cfg["min_silhouette_score"],
        )

    # ── Per-cluster intra-sim check ───────────────────────────────────────────
    idx_lookup = {kid: i for i, kid in enumerate(df["keyword_id"])}
    non_singletons = mapping_df[~mapping_df["is_singleton"]]
    groups = non_singletons.groupby("cluster_id")

    flagged_clusters = []
    intra_sims = []
    for cluster_id, group in groups:
        indices = [idx_lookup[kid] for kid in group["keyword_id"] if kid in idx_lookup]
        sim = mean_intra_cluster_similarity(embeddings, indices)
        intra_sims.append(sim)
        if sim < val_cfg["min_mean_intra_cluster_sim"]:
            flagged_clusters.append({"cluster_id": cluster_id, "mean_intra_sim": round(sim, 4), "size": len(group)})

    results["mean_intra_cluster_sim"] = float(np.mean(intra_sims)) if intra_sims else float("nan")
    results["flagged_clusters"] = flagged_clusters

    # ── Singleton fraction ────────────────────────────────────────────────────
    n_total = len(mapping_df)
    n_singletons = int(mapping_df["is_singleton"].sum())
    singleton_frac = n_singletons / n_total if n_total else 0.0
    results["singleton_fraction"] = singleton_frac
    if singleton_frac > val_cfg["max_singleton_fraction"]:
        log.warning("quality.high_singleton_fraction", fraction=round(singleton_frac, 4))

    # ── Top cluster size fraction ─────────────────────────────────────────────
    if not groups.ngroups == 0:
        cluster_sizes = non_singletons.groupby("cluster_id").size()
        top_frac = cluster_sizes.max() / n_total
        results["top_cluster_fraction"] = float(top_frac)
        if top_frac > val_cfg["max_top_cluster_fraction"]:
            log.warning("quality.top_cluster_too_large", fraction=round(float(top_frac), 4))

    log.info(
        "quality.summary",
        silhouette=round(sil, 4) if not np.isnan(sil) else "nan",
        mean_intra_sim=round(results["mean_intra_cluster_sim"], 4),
        singleton_fraction=round(singleton_frac, 4),
        flagged_clusters=len(flagged_clusters),
    )
    return results
