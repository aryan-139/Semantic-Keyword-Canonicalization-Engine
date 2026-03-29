"""Stage 3 — Index: build and persist a FAISS IVFFlat ANN index."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger

log = get_logger(__name__)


def build(
    embeddings: NDArray[np.float32],
    config: Config,
    force_rebuild: bool = False,
) -> faiss.Index:
    """
    Train and persist a FAISS IVFFlat index for inner-product (cosine) search.
    Loads from disk if the index already exists and force_rebuild is False.
    """
    index_path = Path(config.faiss["index_path"])
    index_path.parent.mkdir(parents=True, exist_ok=True)

    if index_path.exists() and not force_rebuild:
        log.info("index.cache_hit", path=str(index_path))
        return faiss.read_index(str(index_path))

    n, d = embeddings.shape
    # FAISS requires nlist <= n; for small datasets auto-reduce
    nlist = min(config.faiss["nlist"], max(1, n // 4))

    log.info("index.build_start", n=n, d=d, nlist=nlist)

    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = config.faiss["nprobe"]

    faiss.write_index(index, str(index_path))
    log.info("index.build_complete", ntotal=index.ntotal, path=str(index_path))
    return index


def query(
    index: faiss.Index,
    embeddings: NDArray[np.float32],
    k: int,
    nprobe: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """
    Query all vectors against the index for their top-k neighbors.

    Returns:
        similarities: (n, k) float32 — cosine similarities
        neighbor_ids: (n, k) int64  — positional indices into embeddings
    """
    index.nprobe = nprobe
    similarities, neighbor_ids = index.search(embeddings, k + 1)  # +1 to exclude self
    # Drop self-match (always index 0 at distance ~1.0)
    return similarities[:, 1:], neighbor_ids[:, 1:]
