"""Unit tests for canonical keyword selection scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from canonicalization.utils.text import is_normalized_form, length_score


def test_higher_content_count_wins():
    """The keyword with the most content associations should win."""
    # Simulate: math(3), maths(56), mathematics(52)
    # maths should win given 70% weight on content
    data = {
        "keyword_id": [1, 2, 3],
        "original_spelling": ["mathematics", "maths", "math"],
        "normalized_spelling": ["mathematics", "maths", "math"],
        "content_tagged_to": [52, 56, 3],
        "is_short": [False, False, False],
        "merged_from": [[], [], []],
    }
    df = pd.DataFrame(data)

    import igraph as ig
    import numpy as np
    from canonicalization.utils.config import Config
    from canonicalization.stages.canonical import _select_canonical

    cfg = Config()
    g = ig.Graph(n=3, directed=False)
    g.add_edges([(0, 1), (1, 2), (0, 2)])
    g.es["weight"] = [0.93, 0.91, 0.88]

    embeddings = np.random.default_rng(0).random((3, 384)).astype(np.float32)
    # L2 normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    weights = cfg.canonical["weights"]
    canonical_cfg = cfg.canonical

    canonical_id = _select_canonical(
        df,
        [0, 1, 2],
        embeddings,
        g,
        weights,
        canonical_cfg,
        {},
    )
    # maths (keyword_id=2) has highest content count (56)
    assert canonical_id == 2


def test_hashtag_spelling_penalized():
    assert not is_normalized_form("#math")
    assert is_normalized_form("math")


def test_short_keyword_penalized():
    assert length_score("ml", min_length=4) == 0.5
    assert length_score("machine learning", min_length=4) == 1.0
