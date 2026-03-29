"""Unit tests for text normalization utilities."""

import pytest
from canonicalization.utils.text import normalize_spelling, is_normalized_form, length_score


@pytest.mark.parametrize("input_spell,expected", [
    ("  mathematics  ", "mathematics"),
    ("#math", "math"),
    ("##Physics", "physics"),
    ("MACHINE LEARNING", "machine learning"),
    ("Data  Science", "data  science"),
    ("Café", "café"),
])
def test_normalize_spelling(input_spell: str, expected: str) -> None:
    assert normalize_spelling(input_spell) == expected


@pytest.mark.parametrize("spelling,expected", [
    ("mathematics", True),
    ("#math", False),
    ("MATHS", False),
    ("math!", False),
    ("machine-learning", True),
    ("data science", True),
])
def test_is_normalized_form(spelling: str, expected: bool) -> None:
    assert is_normalized_form(spelling) == expected


@pytest.mark.parametrize("spelling,min_len,expected", [
    ("mathematics", 4, 1.0),
    ("ml", 4, 0.5),
    ("ai", 4, 0.5),
    ("data", 4, 1.0),
    ("cs", 3, 0.5),
    ("bio", 3, 1.0),
])
def test_length_score(spelling: str, min_len: int, expected: float) -> None:
    assert length_score(spelling, min_length=min_len) == expected
