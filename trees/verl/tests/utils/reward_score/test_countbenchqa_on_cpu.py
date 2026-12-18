"""Regression tests for long counting completions in the CountBenchQA rollout scorer."""

import sys

from verl.utils.reward_score.countbenchqa import compute_score


def test_long_integer_does_not_abort_or_select_an_earlier_answer():
    answer = "9" * (max(sys.get_int_max_str_digits(), 6000) + 84)
    plain = compute_score("Answer 3. Final answer " + answer, "3")
    assert plain["score"] == 0 and not plain["boxed"]
    boxed = compute_score(r"An earlier answer was \boxed{3}. Final answer \boxed{" + answer + "}", "3")
    assert boxed["score"] == 0.1 and boxed["boxed"] and not boxed["acc"]


def test_long_zero_prefix_and_ordinary_signed_counts():
    assert compute_score(r"\boxed{+" + "0" * 6084 + "7}", "7")["score"] == 1
    assert compute_score(r"\boxed{4} followed by \boxed{7}", "7")["predicted"] == 7
    assert compute_score("8 in the draft.</think>Final answer is -2.", "-2")["score"] == 0.9
    assert compute_score("No integer given.", "5")["predicted"] is None
