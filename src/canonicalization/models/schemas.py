"""Pydantic schemas for the canonicalization pipeline."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class RawKeyword(BaseModel):
    """A keyword row as it arrives from the input CSV."""

    keyword_id: int
    spelling: str
    content_tagged_to: int = Field(ge=0)

    @field_validator("spelling")
    @classmethod
    def spelling_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("spelling must not be empty")
        return v


class NormalizedKeyword(BaseModel):
    """A keyword after ingest normalization."""

    keyword_id: int
    original_spelling: str
    normalized_spelling: str  # lowercase, no leading #
    content_tagged_to: int
    is_short: bool            # len(normalized_spelling) <= config short_keyword_max_len
    merged_from: list[int] = Field(default_factory=list)  # IDs merged into this record


class ClusterMember(BaseModel):
    """A keyword within a cluster, with its similarity to the canonical keyword."""

    keyword_id: int
    spelling: str
    content_tagged_to: int
    sim_to_canonical: float = Field(ge=0.0, le=1.0)
    canonical_score: float


class Cluster(BaseModel):
    """A group of semantically similar keywords."""

    cluster_id: str
    canonical_keyword_id: int
    canonical_spelling: str
    canonical_content_tagged_to: int
    members: list[ClusterMember]
    mean_intra_cluster_sim: float
    flags: list[str] = Field(default_factory=list)


class CanonicalMapping(BaseModel):
    """The final output row: maps a keyword_id to its canonical keyword_id."""

    keyword_id: int
    original_spelling: str
    canonical_keyword_id: int
    canonical_spelling: str
    cluster_id: str
    is_singleton: bool


class SingletonKeyword(BaseModel):
    """A keyword that could not be assigned to any cluster."""

    keyword_id: int
    spelling: str
    content_tagged_to: int
    nearest_neighbors: list[dict]  # [{keyword_id, spelling, similarity}]
