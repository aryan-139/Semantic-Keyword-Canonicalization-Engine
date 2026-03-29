"""YAML configuration loader with dot-notation access."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Loads config/default.yaml and exposes values via dot-notation."""

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            path = Path(__file__).resolve().parents[3] / "config" / "default.yaml"
        with open(path) as f:
            self._data: dict[str, Any] = yaml.safe_load(f)

    # ── Section accessors ─────────────────────────────────────────────────────

    @property
    def embedding(self) -> dict[str, Any]:
        return self._data["embedding"]

    @property
    def faiss(self) -> dict[str, Any]:
        return self._data["faiss"]

    @property
    def graph(self) -> dict[str, Any]:
        return self._data["graph"]

    @property
    def clustering(self) -> dict[str, Any]:
        return self._data["clustering"]

    @property
    def canonical(self) -> dict[str, Any]:
        return self._data["canonical"]

    @property
    def output(self) -> dict[str, Any]:
        return self._data["output"]

    @property
    def validation(self) -> dict[str, Any]:
        return self._data["validation"]

    # ── Generic access ────────────────────────────────────────────────────────

    def get(self, *keys: str, default: Any = None) -> Any:
        """Drill into nested keys, e.g. config.get('embedding', 'model')."""
        node = self._data
        for key in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(key, default)
        return node

    def __repr__(self) -> str:
        return f"Config({self._data})"
