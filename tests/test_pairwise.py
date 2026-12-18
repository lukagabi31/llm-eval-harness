from evalharness.pairwise import (
    bootstrap_ratings,
    bradley_terry,
    compare_pair,
    position_consistency,
    win_matrix,
)
from evalharness.types import PairwiseOutcome


class BiasedJudge:
    """Always prefers whatever is shown first: the classic position bias."""

    name = "biased"

    def compare(self, case, a, b):
        return {"winner": "A", "reason": "first one looked fine"}


def test_position_swap_turns_biased_verdict_into_tie(case):
    o = compare_pair(BiasedJudge(), case, "m1", "x", "m2", "y")
    assert o.winner == "tie" and not o.consistent


def _games(a, b, a_wins, b_wins, ties=0):
    out = []
    for i in range(a_wins):
        out.append(PairwiseOutcome(f"c{i}", a, b, a, True))
    for i in range(b_wins):
        out.append(PairwiseOutcome(f"d{i}", a, b, b, True))
    for i in range(ties):
        out.append(PairwiseOutcome(f"t{i}", a, b, "tie", True))
    return out


def test_bradley_terry_orders_models_by_strength():
    outcomes = _games("strong", "mid", 8, 2) + _games("mid", "weak", 8, 2) + _games("strong", "weak", 9, 1)
    r = bradley_terry(outcomes)
    assert r["strong"] > r["mid"] > r["weak"]
    assert abs(sum(r.values()) / 3 - 1000) < 60  # centred near 1000


def test_equal_models_get_equal_ratings():
    r = bradley_terry(_games("a", "b", 5, 5, ties=2))
    assert abs(r["a"] - r["b"]) < 1


def test_bootstrap_interval_contains_point_estimate():
    outcomes = _games("a", "b", 12, 4)
    ci = bootstrap_ratings(outcomes, samples=100)
    for _, (point, lo, hi) in ci.items():
        assert lo <= point <= hi


def test_win_matrix_and_consistency():
    outcomes = _games("a", "b", 3, 1, ties=2)
    wm = win_matrix(outcomes)
    assert wm["a"]["b"] == round((3 + 1) / 6, 2)
    assert wm["b"]["a"] == round((1 + 1) / 6, 2)
    assert position_consistency(outcomes) == 1.0
