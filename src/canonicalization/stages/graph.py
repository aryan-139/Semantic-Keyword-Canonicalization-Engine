"""Stage 4 — Graph: build a sparse similarity graph from k-NN results."""

from __future__ import annotations

from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger

log = get_logger(__name__)


def build(
    df: pd.DataFrame,
    similarities: NDArray[np.float32],
    neighbor_ids: NDArray[np.int64],
    config: Config,
    force_rebuild: bool = False,
) -> ig.Graph:
    """
    Build a symmetrized undirected igraph from FAISS k-NN results.

    Edges are kept only when cosine similarity exceeds the configured threshold
    (stricter threshold applied for short keywords).

    The graph is cached as a scipy sparse matrix in `artifacts/knn_graph.npz`.
    """
    graph_path = Path(config.graph["graph_path"])
    graph_path.parent.mkdir(parents=True, exist_ok=True)

    if graph_path.exists() and not force_rebuild:
        log.info("graph.cache_hit", path=str(graph_path))
        coo = sp.load_npz(str(graph_path))
        return _sparse_to_igraph(coo, n=len(df))

    n = len(df)
    k = similarities.shape[1]
    threshold = config.graph["similarity_threshold"]
    short_threshold = config.graph["short_keyword_threshold"]
    is_short = df["is_short"].to_numpy()

    log.info("graph.build_start", n=n, k=k, threshold=threshold)

    rows, cols, data = [], [], []

    for i in range(n):
        t = short_threshold if is_short[i] else threshold
        for j_pos in range(k):
            j = int(neighbor_ids[i, j_pos])
            sim = float(similarities[i, j_pos])
            if j < 0 or sim < t:
                continue
            rows.append(i)
            cols.append(j)
            data.append(sim)

    # Build directed COO, then symmetrize: keep max(sim(a,b), sim(b,a))
    coo_directed = sp.coo_matrix(
        (data, (rows, cols)), shape=(n, n), dtype=np.float32
    ).tocsr()
    coo_sym = coo_directed.maximum(coo_directed.T).tocoo()

    sp.save_npz(str(graph_path), coo_sym)
    log.info(
        "graph.build_complete",
        nodes=n,
        edges=coo_sym.nnz // 2,
        path=str(graph_path),
    )
    return _sparse_to_igraph(coo_sym, n=n)


def _sparse_to_igraph(coo: sp.coo_matrix, n: int) -> ig.Graph:
    """Convert a scipy COO matrix (upper + lower triangle) to an igraph Graph."""
    coo = coo.tocoo()
    # Keep only upper triangle to avoid duplicate edges
    mask = coo.row < coo.col
    src = coo.row[mask].tolist()
    dst = coo.col[mask].tolist()
    weights = coo.data[mask].tolist()

    g = ig.Graph(n=n, directed=False)
    g.add_edges(list(zip(src, dst)))
    g.es["weight"] = weights
    return g
