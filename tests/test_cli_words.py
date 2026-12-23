"""Lists, counts and absent values on the terminal come in words, not in Python notation."""

from __future__ import annotations

from amplisentinel.cli import _plain
from amplisentinel.common import round_value
from amplisentinel.doctor import _default_runner
from amplisentinel.report import _esc


def test_plain_words_for_lists_counts_and_absent_values() -> None:
    assert _plain(["V3-V4", "V4"]) == "V3-V4, V4"
    assert _plain({"case": 2, "control": 1}) == "case: 2, control: 1"
    assert _plain({"silva": ["138.1", "138.2"]}) == "silva: 138.1, 138.2"
    assert _plain(None) == "não definido"
    assert _plain([]) == _plain({}) == "nenhum"
    assert _plain(0.0) == "0.0"


def test_doctor_says_in_words_that_a_tool_did_not_answer() -> None:
    assert _default_runner(["sleep", "5"], timeout=0.2) == (-1, "sem resposta em 0.2 s")


def test_report_writes_yes_and_no() -> None:
    assert (_esc(True), _esc(False), _esc(None), _esc(0)) == ("yes", "no", "", "0")


def test_small_numbers_are_not_rounded_to_zero() -> None:
    assert round_value(0.0000123456) == 0.0000123456
    assert round_value(200 / 3) == 66.66666667
    assert round_value(12345678901) == 12345678901.0
    assert round_value(0) == 0
