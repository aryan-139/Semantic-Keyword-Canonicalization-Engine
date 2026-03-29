"""Stage 7 — Export: write canonical mapping, cluster audit, and singleton report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from canonicalization.utils.config import Config
from canonicalization.utils.logging import get_logger
from canonicalization.utils.metrics import mean_intra_cluster_similarity

log = get_logger(__name__)


def run(
    df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    embeddings: NDArray[np.float32],
    config: Config,
) -> None:
    """
    Write all output files:
    - data/outputs/canonical_mapping.csv
    - data/outputs/cluster_audit.jsonl
    - data/outputs/singleton_keywords.csv
    """
    out_cfg = config.output
    for path in [out_cfg["canonical_mapping"], out_cfg["cluster_audit"], out_cfg["singleton_report"]]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    # ── 1. Canonical mapping CSV ──────────────────────────────────────────────
    mapping_df[
        ["keyword_id", "original_spelling", "canonical_keyword_id", "canonical_spelling", "cluster_id", "is_singleton"]
    ].to_csv(out_cfg["canonical_mapping"], index=False)
    log.info("export.canonical_mapping", path=out_cfg["canonical_mapping"], rows=len(mapping_df))

    # ── 2. Cluster audit JSONL ────────────────────────────────────────────────
    # Build a lookup: keyword_id → row index in df
    df_indexed = df.set_index("keyword_id")
    idx_lookup = {kid: i for i, kid in enumerate(df["keyword_id"])}

    val_cfg = config.validation
    min_sim_flag = val_cfg["min_mean_intra_cluster_sim"]

    non_singletons = mapping_df[~mapping_df["is_singleton"]]
    cluster_groups = non_singletons.groupby("cluster_id")

    audit_path = out_cfg["cluster_audit"]
    with open(audit_path, "w") as f:
        for cluster_id, group in cluster_groups:
            canonical_id = int(group["canonical_keyword_id"].iloc[0])
            canonical_spelling = group["canonical_spelling"].iloc[0]

            member_indices = [idx_lookup[kid] for kid in group["keyword_id"] if kid in idx_lookup]
            mean_sim = mean_intra_cluster_similarity(embeddings, member_indices)

            canonical_idx = idx_lookup.get(canonical_id)
            members_out = []
            for _, row in group.iterrows():
                kid = int(row["keyword_id"])
                mid = idx_lookup.get(kid)
                if canonical_idx is not None and mid is not None:
                    sim_to_can = float(
                        np.dot(embeddings[mid], embeddings[canonical_idx])
                    )
                else:
                    sim_to_can = 1.0 if kid == canonical_id else 0.0
                raw = df_indexed.loc[kid] if kid in df_indexed.index else None
                members_out.append(
                    {
                        "keyword_id": kid,
                        "spelling": row["original_spelling"],
                        "content_tagged_to": int(raw["content_tagged_to"]) if raw is not None else 0,
                        "sim_to_canonical": round(sim_to_can, 4),
                    }
                )

            flags = []
            if mean_sim < min_sim_flag:
                flags.append(f"low_intra_sim:{round(mean_sim, 4)}")
            if len(group) > config.clustering["max_cluster_size"]:
                flags.append("oversized")

            canonical_content = int(
                df_indexed.loc[canonical_id]["content_tagged_to"]
                if canonical_id in df_indexed.index
                else 0
            )
            record = {
                "cluster_id": cluster_id,
                "size": len(group),
                "canonical": {
                    "keyword_id": canonical_id,
                    "spelling": canonical_spelling,
                    "content_tagged_to": canonical_content,
                },
                "members": sorted(members_out, key=lambda m: -m["sim_to_canonical"]),
                "mean_intra_cluster_sim": round(mean_sim, 4),
                "flags": flags,
            }
            f.write(json.dumps(record) + "\n")

    log.info("export.cluster_audit", path=audit_path, clusters=len(cluster_groups))

    # ── 3. Singleton report CSV ───────────────────────────────────────────────
    singletons = mapping_df[mapping_df["is_singleton"]].copy()
    singletons = singletons.merge(
        df[["keyword_id", "content_tagged_to"]],
        on="keyword_id",
        how="left",
    )
    singletons[["keyword_id", "original_spelling", "content_tagged_to"]].to_csv(
        out_cfg["singleton_report"], index=False
    )
    log.info(
        "export.singleton_report",
        path=out_cfg["singleton_report"],
        singletons=len(singletons),
    )
