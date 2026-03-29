"""Stage 5 — Cluster: Leiden community detection + HDBSCAN noise handling."""

from __future__ import annotations

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger
from canonicalization.utils.metrics import mean_intra_cluster_similarity

log = get_logger(__name__)


def run(
    g: ig.Graph,
    df: pd.DataFrame,
    embeddings: NDArray[np.float32],
    config: Config,
) -> NDArray[np.int64]:
    """
    Assign a cluster_id (int64) to each keyword.
    Singletons get cluster_id == -1.

    Returns:
        labels: int64 array of length n_keywords
    """
    cfg = config.clustering
    n = len(df)
    labels = np.full(n, -1, dtype=np.int64)

    log.info("cluster.leiden_start", nodes=g.vcount(), edges=g.ecount())

    # ── Primary: Leiden on the full graph ─────────────────────────────────────
    partition = leidenalg.find_partition(
        g,
        leidenalg.ModularityVertexPartition,
        weights="weight",
        n_iterations=-1,        # run until convergence
        seed=cfg["leiden_seed"],
    )

    for cluster_idx, members in enumerate(partition):
        for node in members:
            labels[node] = cluster_idx

    n_clusters = len(partition)
    n_singletons_leiden = int((labels == -1).sum())
    log.info(
        "cluster.leiden_complete",
        clusters=n_clusters,
        singletons_remaining=n_singletons_leiden,
    )

    # ── Oversized cluster sub-division ───────────────────────────────────────
    max_size = cfg["max_cluster_size"]
    min_sim = cfg["min_intra_sim_for_split"]
    sub_res = cfg["sub_divide_resolution"]
    next_cluster_id = n_clusters

    for cluster_idx, members in enumerate(partition):
        if len(members) <= max_size:
            continue
        mean_sim = mean_intra_cluster_similarity(embeddings, list(members))
        if mean_sim >= min_sim:
            log.warning(
                "cluster.large_but_coherent",
                cluster_id=cluster_idx,
                size=len(members),
                mean_intra_sim=round(mean_sim, 4),
            )
            continue

        log.info(
            "cluster.subdivide",
            cluster_id=cluster_idx,
            size=len(members),
            mean_intra_sim=round(mean_sim, 4),
        )
        sub_g = g.subgraph(list(members))
        sub_partition = leidenalg.find_partition(
            sub_g,
            leidenalg.ModularityVertexPartition,
            weights="weight",
            n_iterations=-1,
            seed=cfg["leiden_seed"],
            resolution_parameter=sub_res,
        )
        for sub_cluster, sub_members in enumerate(sub_partition):
            new_id = next_cluster_id + sub_cluster
            for local_node in sub_members:
                global_node = list(members)[local_node]
                labels[global_node] = new_id
        next_cluster_id += len(sub_partition)

    # ── Singletons: mark disconnected nodes ──────────────────────────────────
    # Nodes with no edges in the graph are true singletons regardless of Leiden
    degrees = np.array(g.degree())
    isolated = np.where(degrees == 0)[0]
    labels[isolated] = -1

    n_singletons_final = int((labels == -1).sum())
    n_clusters_final = len(np.unique(labels[labels >= 0]))
    log.info(
        "cluster.complete",
        total_clusters=n_clusters_final,
        singletons=n_singletons_final,
        singleton_fraction=round(n_singletons_final / n, 4),
    )

    if n_singletons_final / n > config.validation["max_singleton_fraction"]:
        log.warning(
            "cluster.high_singleton_rate",
            fraction=round(n_singletons_final / n, 4),
            suggestion="Consider lowering similarity_threshold in config",
        )

    return labels
