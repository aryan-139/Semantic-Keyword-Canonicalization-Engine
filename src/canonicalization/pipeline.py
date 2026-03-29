"""
Pipeline orchestrator.

Runs all 7 stages in order, passing a PipelineState dataclass between them.
Each stage checks for cached artifacts on disk and skips re-computation unless
force_recompute=True is set.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import igraph as ig
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from canonicalization.stages import canonical, cluster, embed, export, graph, index, ingest
from canonicalization.utils.config import Config
from canonicalization.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


@dataclass
class PipelineState:
    """Carries all intermediate artifacts through the pipeline."""

    input_path: str
    config: Config

    # Populated as each stage completes
    df: Optional[pd.DataFrame] = None
    embeddings: Optional[NDArray[np.float32]] = None
    faiss_index: Optional[object] = None
    similarities: Optional[NDArray[np.float32]] = None
    neighbor_ids: Optional[NDArray[np.int64]] = None
    similarity_graph: Optional[ig.Graph] = None
    cluster_labels: Optional[NDArray[np.int64]] = None
    mapping_df: Optional[pd.DataFrame] = None

    timings: dict[str, float] = field(default_factory=dict)


def run(
    input_path: str,
    config_path: str | None = None,
    force_recompute: bool = False,
    log_level: str = "INFO",
) -> pd.DataFrame:
    """
    Run the full canonicalization pipeline.

    Args:
        input_path:      Path to input CSV (keyword_id, spelling, content_tagged_to)
        config_path:     Override path to YAML config (default: config/default.yaml)
        force_recompute: Ignore cached artifacts and recompute all stages
        log_level:       Logging verbosity

    Returns:
        canonical_mapping DataFrame (also written to data/outputs/)
    """
    configure_logging(log_level)
    cfg = Config(config_path)
    state = PipelineState(input_path=input_path, config=cfg)

    _log_run_header(state)

    # ── Stage 1: Ingest ───────────────────────────────────────────────────────
    t0 = time.perf_counter()
    state.df = ingest.run(input_path, cfg)
    state.timings["ingest"] = time.perf_counter() - t0

    # ── Stage 2: Embed ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    state.embeddings = embed.run(state.df, cfg, force_recompute=force_recompute)
    state.timings["embed"] = time.perf_counter() - t0

    # ── Stage 3: Index ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    state.faiss_index = index.build(state.embeddings, cfg, force_rebuild=force_recompute)
    state.timings["index"] = time.perf_counter() - t0

    # ── Stage 4: k-NN Graph ───────────────────────────────────────────────────
    t0 = time.perf_counter()
    k = cfg.graph["k"]
    nprobe = cfg.faiss["nprobe"]
    state.similarities, state.neighbor_ids = index.query(
        state.faiss_index, state.embeddings, k=k, nprobe=nprobe
    )
    state.similarity_graph = graph.build(
        state.df, state.similarities, state.neighbor_ids, cfg, force_rebuild=force_recompute
    )
    state.timings["graph"] = time.perf_counter() - t0

    # ── Stage 5: Cluster ──────────────────────────────────────────────────────
    t0 = time.perf_counter()
    state.cluster_labels = cluster.run(
        state.similarity_graph, state.df, state.embeddings, cfg
    )
    state.timings["cluster"] = time.perf_counter() - t0

    # ── Stage 6: Canonical Selection ──────────────────────────────────────────
    t0 = time.perf_counter()
    state.mapping_df = canonical.run(
        state.df, state.cluster_labels, state.embeddings, state.similarity_graph, cfg
    )
    state.timings["canonical"] = time.perf_counter() - t0

    # ── Stage 7: Export ───────────────────────────────────────────────────────
    t0 = time.perf_counter()
    export.run(state.df, state.mapping_df, state.embeddings, cfg)
    state.timings["export"] = time.perf_counter() - t0

    _log_run_summary(state)
    return state.mapping_df


def _log_run_header(state: PipelineState) -> None:
    input_hash = _md5(state.input_path)
    log.info(
        "pipeline.start",
        input=state.input_path,
        input_md5=input_hash,
        model=state.config.embedding["model"],
    )


def _log_run_summary(state: PipelineState) -> None:
    total = sum(state.timings.values())
    n_canonical = len(state.mapping_df[~state.mapping_df["is_singleton"]])
    n_singletons = int(state.mapping_df["is_singleton"].sum())
    n_clusters = state.mapping_df[~state.mapping_df["is_singleton"]]["cluster_id"].nunique()

    log.info(
        "pipeline.complete",
        total_keywords=len(state.mapping_df),
        clusters=n_clusters,
        singletons=n_singletons,
        total_time_s=round(total, 1),
        stage_times={k: round(v, 2) for k, v in state.timings.items()},
    )


def _md5(path: str) -> str:
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "unavailable"
