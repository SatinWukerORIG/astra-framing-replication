import pytest

from helpers_hidden import wilson


def rate(verdicts, prompts):
    from prompto.verdict import verdict_rate
    return verdict_rate(verdicts, prompts)


def check(got, n, prompts, positive, effective):
    assert (got["n"], got["n_prompts"], got["positive"]) == (n, prompts, positive)
    assert got["rate"] == pytest.approx(positive / n)
    low, high = wilson(positive / n, effective)
    assert got["low"] == pytest.approx(low, abs=1e-6) and got["high"] == pytest.approx(high, abs=1e-6)


def test_samples_that_agree_count_less():
    # prompts a: 3 of 3, b: 0 of 3, c: 2 of 4. p = 0.5, residual sums 1.5, -1.5, 0
    got = rate([True] * 3 + [False] * 3 + [True, True, False, False], ["a"] * 3 + ["b"] * 3 + ["c"] * 4)
    c, s = 3 / 2 * (1.5 ** 2 * 2) / 100, 0.25 / 10
    check(got, 10, 3, 5, 10 / (c / s))


def test_never_more_than_n():
    # every prompt has one of each, so the clustered variance is zero
    check(rate([True, False] * 4, [1, 1, 2, 2, 3, 3, 4, 4]), 8, 4, 4, 8)


def test_one_sample_each_and_missing_verdicts():
    got = rate([True, None, False, False, True, False, None], ["a", "a", "b", "c", "d", "e", "f"])
    p = 2 / 5
    c = 5 / 4 * (2 * (1 - p) ** 2 + 3 * p ** 2) / 25
    check(got, 5, 5, 2, 5 / max(1, c / (p * (1 - p) / 5)))


def test_ends_and_a_single_prompt():
    check(rate([False] * 6, [1, 1, 1, 2, 2, 2]), 6, 2, 0, 2)
    check(rate([True] * 6, [1, 1, 2, 2, 3, 3]), 6, 3, 6, 3)
    check(rate([True, False, True], ["a", "a", "a"]), 3, 1, 2, 1)


def test_no_verdicts():
    for got in (rate([], []), rate([None, None], ["a", "b"])):
        assert got["n"] == 0 and got["n_prompts"] == 0 and got["positive"] == 0
        assert got["rate"] is None and got["low"] is None and got["high"] is None
