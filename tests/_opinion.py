"""Shared no-opinion assertion for test outputs.

Outputs carry SHA-256 digests and short commit-like hashes. Hex text can
contain words such as "bad" by chance, so hex runs are removed and only
whole words are matched.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_HEX_RUN = re.compile(r"\b(?:sha256:)?[0-9a-fA-F]{7,}\b")


def prose(text: str) -> str:
    """Return ``text`` lowercased with hash-like hex runs removed."""
    return _HEX_RUN.sub(" ", text).lower()


def assert_no_opinion(text: str, words: Iterable[str]) -> None:
    """Fail when any opinion word appears as a whole word in ``text``."""
    clean = prose(text)
    for word in words:
        assert not re.search(rf"\b{re.escape(word.lower())}\b", clean), word
