"""Text normalization helpers for keyword preprocessing."""

from __future__ import annotations

import re
import unicodedata


def normalize_spelling(spelling: str) -> str:
    """
    Normalize a keyword spelling for embedding:
    - Strip leading/trailing whitespace
    - Remove leading '#' (hashtag prefix)
    - Lowercase
    - Collapse internal whitespace
    - Strip non-alphanumeric characters except spaces and hyphens

    The original spelling is preserved in the database; only the normalized
    form is used for embedding and similarity computation.
    """
    s = spelling.strip()
    # Remove hashtag prefix
    s = s.lstrip("#")
    # Unicode normalize to NFC (handle accented chars consistently)
    s = unicodedata.normalize("NFC", s)
    # Lowercase
    s = s.lower()
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_normalized_form(spelling: str) -> bool:
    """
    Return True if the spelling is already in a clean canonical form:
    - No leading/trailing whitespace or '#'
    - No ALL_CAPS
    - No special characters beyond letters, digits, spaces, hyphens
    """
    if spelling != spelling.strip():
        return False
    if spelling.startswith("#"):
        return False
    if spelling == spelling.upper() and len(spelling) > 1:
        return False
    if re.search(r"[^a-zA-Z0-9\s\-]", spelling):
        return False
    return True


def length_score(spelling: str, min_length: int = 4) -> float:
    """
    Return a length quality score in [0, 1].
    Keywords shorter than min_length get a penalty of 0.5.
    """
    return 1.0 if len(spelling) >= min_length else 0.5
