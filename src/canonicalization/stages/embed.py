"""Stage 2 — Embed: generate L2-normalized sentence embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger

log = get_logger(__name__)


def run(
    df: pd.DataFrame,
    config: Config,
    force_recompute: bool = False,
) -> NDArray[np.float32]:
    """
    Encode keywords with the configured sentence-transformer model.

    If `artifacts/embeddings.npy` already exists and force_recompute is False,
    the cached embeddings are loaded instead of re-encoding.

    Returns:
        embeddings: float32 array of shape (n_keywords, embedding_dim),
                    L2-normalized so inner product == cosine similarity.
    """
    cache_path = Path(config.embedding["cache_path"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_recompute:
        log.info("embed.cache_hit", path=str(cache_path))
        embeddings = np.load(cache_path)
        if len(embeddings) == len(df):
            return embeddings
        log.warning(
            "embed.cache_size_mismatch",
            cached=len(embeddings),
            expected=len(df),
            action="recomputing",
        )

    log.info("embed.start", model=config.embedding["model"], n=len(df))

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.embedding["model"])

    # BGE models perform better with an instruction prefix
    instruction = config.embedding.get("instruction", "")
    sentences = [
        instruction + s for s in df["normalized_spelling"].tolist()
    ] if instruction else df["normalized_spelling"].tolist()

    device = config.embedding["device"]
    if device == "auto":
        import torch
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    embeddings = model.encode(
        sentences,
        batch_size=config.embedding["batch_size"],
        show_progress_bar=True,
        device=device,
        convert_to_numpy=True,
        normalize_embeddings=config.embedding["normalize"],
    )
    embeddings = embeddings.astype(np.float32)

    np.save(cache_path, embeddings)
    log.info("embed.complete", shape=list(embeddings.shape), cached_to=str(cache_path))
    return embeddings
