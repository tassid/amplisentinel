"""Regression tests for the shared no-opinion assertion."""

from __future__ import annotations

import pytest

from tests._opinion import assert_no_opinion, prose

WORDS = ("bad", "good", "should", "você deve")


def test_hex_digests_do_not_trigger_false_positives():
    text = "sha256: 0badc0ffee9badf00d1234567890abcdef ledger=3bad9a82c050 ok"
    assert_no_opinion(text, WORDS)
    assert "bad" not in prose(text)


@pytest.mark.parametrize("text", ["This looks BAD.", "you should rerun", "Você deve filtrar"])
def test_real_opinion_words_are_caught(text):
    with pytest.raises(AssertionError):
        assert_no_opinion(text, WORDS)


def test_word_boundaries_avoid_substring_hits():
    assert_no_opinion("goodness_of_fit=0.91 badge=none", ("bad", "good"))
