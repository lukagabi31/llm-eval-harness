"""Side-by-side comparisons and Bradley-Terry ratings with bootstrap confidence intervals."""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict

from .judge import Judge
from .types import PairwiseOutcome, TestCase


def compare_pair(judge: Judge, case: TestCase, model_a: str, resp_a: str,
                 model_b: str, resp_b: str) -> PairwiseOutcome:
    """Ask the judge twice with the answers swapped. Judges favour one position surprisingly often;
    a verdict only counts if it survives the swap, otherwise the pair is recorded as a tie."""
    first = judge.compare(case, resp_a, resp_b)
    second = judge.compare(case, resp_b, resp_a)
    w1 = {"A": model_a, "B": model_b}.get(first["winner"], "tie")
    w2 = {"A": model_b, "B": model_a}.get(second["winner"], "tie")
    consistent = w1 == w2
    return PairwiseOutcome(
        case_id=case.id,
        model_a=model_a,
        model_b=model_b,
        winner=w1 if consistent else "tie",
        consistent=consistent,
        reason=first.get("reason", ""),
    )


def run_pairwise(judge: Judge, cases: dict[str, TestCase],
                 responses: dict[str, dict[str, str]]) -> list[PairwiseOutcome]:
    """responses[model][case_id] -> text. Compares every model pair on every shared case."""
    outcomes = []
    for a, b in itertools.combinations(sorted(responses), 2):
        for case_id, case in cases.items():
            if case_id in responses[a] and case_id in responses[b]:
                outcomes.append(compare_pair(judge, case, a, responses[a][case_id], b, responses[b][case_id]))
    return outcomes


def bradley_terry(outcomes: list[PairwiseOutcome], iters: int = 200) -> dict[str, float]:
    """Fit Bradley-Terry strengths with the classic MM algorithm (ties count as half a win each).

    Returns ratings on an Elo-like scale (mean 1000) so they are easy to read in a report.
    """
    models = sorted({o.model_a for o in outcomes} | {o.model_b for o in outcomes})
    if not models:
        return {}
    wins: dict[str, float] = defaultdict(float)
    games: dict[tuple[str, str], float] = defaultdict(float)
    for o in outcomes:
        pair = tuple(sorted((o.model_a, o.model_b)))
        games[pair] += 1
        if o.winner == "tie":
            wins[o.model_a] += 0.5
            wins[o.model_b] += 0.5
        else:
            wins[o.winner] += 1
    # A tiny prior keeps undefeated / winless models finite.
    for m in models:
        wins[m] += 0.1
    strength = {m: 1.0 for m in models}
    for _ in range(iters):
        new = {}
        for m in models:
            denom = 0.0
            for (x, y), n in games.items():
                if m in (x, y):
                    other = y if m == x else x
                    denom += n / (strength[m] + strength[other])
            new[m] = wins[m] / denom if denom else strength[m]
        # Normalise by the geometric mean so ratings average exactly 1000 on the log scale.
        gmean = math.exp(sum(math.log(s) for s in new.values()) / len(new))
        strength = {m: s / gmean for m, s in new.items()}
    return {m: round(1000 + 400 * math.log10(s), 1) for m, s in strength.items()}


def bootstrap_ratings(outcomes: list[PairwiseOutcome], samples: int = 300,
                      seed: int = 7) -> dict[str, tuple[float, float, float]]:
    """Resample cases (not individual games) to get 95% intervals that respect per-case correlation."""
    by_case: dict[str, list[PairwiseOutcome]] = defaultdict(list)
    for o in outcomes:
        by_case[o.case_id].append(o)
    case_ids = sorted(by_case)
    point = bradley_terry(outcomes)
    if not case_ids:
        return {}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sample = [o for cid in (rng.choice(case_ids) for _ in case_ids) for o in by_case[cid]]
        for m, r in bradley_terry(sample, iters=100).items():
            draws[m].append(r)
    out = {}
    for m, r in point.items():
        vals = sorted(draws[m]) or [r]
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        out[m] = (r, round(lo, 1), round(hi, 1))
    return out


def win_matrix(outcomes: list[PairwiseOutcome]) -> dict[str, dict[str, float]]:
    """Row model's win rate against column model (ties count half)."""
    tally: dict[tuple[str, str], list[float]] = defaultdict(list)
    for o in outcomes:
        for me, other in ((o.model_a, o.model_b), (o.model_b, o.model_a)):
            tally[(me, other)].append(1.0 if o.winner == me else 0.5 if o.winner == "tie" else 0.0)
    models = sorted({m for pair in tally for m in pair})
    return {
        a: {b: round(sum(tally[(a, b)]) / len(tally[(a, b)]), 2) for b in models if (a, b) in tally}
        for a in models
    }


def position_consistency(outcomes: list[PairwiseOutcome]) -> float:
    return round(sum(o.consistent for o in outcomes) / len(outcomes), 3) if outcomes else 1.0
