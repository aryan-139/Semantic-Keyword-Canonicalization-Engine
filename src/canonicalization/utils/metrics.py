"""Quality metrics for cluster validation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def mean_intra_cluster_similarity(
    embeddings: NDArray[np.float32], indices: list[int]
) -> float:
    """
    Compute mean pairwise cosine similarity for all members of a cluster.
    Assumes embeddings are already L2-normalized (inner product = cosine sim).

    Returns 1.0 for singleton clusters (trivially perfect).
    """
    if len(indices) <= 1:
        return 1.0
    vecs = embeddings[indices]  # (n, d)
    # All-pairs inner product matrix (cosine sim after L2 norm)
    sim_matrix = vecs @ vecs.T  # (n, n)
    # Exclude self-similarity (diagonal)
    n = len(indices)
    mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(mask, False)
    return float(sim_matrix[mask].mean())


def silhouette_sample(
    embeddings: NDArray[np.float32],
    labels: NDArray[np.int64],
    sample_size: int = 10_000,
    random_state: int = 42,
) -> float:
    """
    Compute silhouette score on a random sample of keywords.
    Returns NaN if there are fewer than 2 clusters or too few samples.
    """
    from sklearn.metrics import silhouette_score

    n = len(labels)
    unique_labels = np.unique(labels[labels >= 0])  # exclude singletons (-1)
    if len(unique_labels) < 2:
        return float("nan")

    # Sample from non-singleton points only
    valid_mask = labels >= 0
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < 2:
        return float("nan")

    rng = np.random.default_rng(random_state)
    if len(valid_idx) > sample_size:
        sample_idx = rng.choice(valid_idx, size=sample_size, replace=False)
    else:
        sample_idx = valid_idx

    try:
        score = silhouette_score(
            embeddings[sample_idx],
            labels[sample_idx],
            metric="cosine",
        )
        return float(score)
    except Exception:
        return float("nan")
