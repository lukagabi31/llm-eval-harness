"""Run suites against models, cache responses, score them and compare models side by side."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .judge import Judge
from .metrics import evaluate
from .pairwise import bootstrap_ratings, position_consistency, run_pairwise, win_matrix
from .providers import Provider, build_prompt
from .types import CaseResult, PairwiseOutcome, Suite, TestCase


class ResponseCache:
    """Append-only JSONL cache keyed by model + prompt, so re-running a suite costs nothing."""

    def __init__(self, path: Path | None):
        self.path = path
        self._data: dict[str, str] = {}
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._data[row["key"]] = row["response"]

    @staticmethod
    def key(model: str, system: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\x00{system}\x00{prompt}".encode()).hexdigest()

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, response: str) -> None:
        self._data[key] = response
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "response": response}) + "\n")


@dataclass
class RunResult:
    results: list[CaseResult]
    pairwise: list[PairwiseOutcome]
    ratings: dict[str, tuple[float, float, float]]
    wins: dict[str, dict[str, float]]
    consistency: float
    judge: str
    suites: list[Suite] = field(default_factory=list)

    def summary(self) -> dict[str, dict[str, float]]:
        by_model: dict[str, list[CaseResult]] = defaultdict(list)
        for r in self.results:
            by_model[r.model].append(r)
        out = {}
        for model, rows in sorted(by_model.items()):
            metric_scores: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                for m in r.metrics:
                    metric_scores[m.name].append(m.score)
            out[model] = {
                "score": round(sum(r.score for r in rows) / len(rows), 3),
                "pass_rate": round(sum(r.passed for r in rows) / len(rows), 3),
                "hard_fails": sum(any(m.hard_fail for m in r.metrics) for r in rows),
                **{k: round(sum(v) / len(v), 3) for k, v in metric_scores.items()},
            }
        return out

    def to_json(self) -> dict:
        return {
            "judge": self.judge,
            "summary": self.summary(),
            "ratings": {m: {"rating": r, "ci95": [lo, hi]} for m, (r, lo, hi) in self.ratings.items()},
            "win_matrix": self.wins,
            "position_consistency": self.consistency,
            "results": [r.to_dict() for r in self.results],
            "pairwise": [o.__dict__ for o in self.pairwise],
        }


def run(suites: list[Suite], providers: list[Provider], judge: Judge,
        cache_path: Path | None = None, workers: int = 4, judge_scores: bool = True) -> RunResult:
    cache = ResponseCache(cache_path)
    cases: dict[str, tuple[Suite, TestCase]] = {}
    for suite in suites:
        for case in suite.cases:
            cases[f"{suite.name}/{case.id}"] = (suite, case)

    def one(provider: Provider, key: str) -> CaseResult:
        suite, case = cases[key]
        system, prompt = build_prompt(case)
        ckey = ResponseCache.key(provider.name, system, prompt)
        start = time.perf_counter()
        response = cache.get(ckey)
        if response is None:
            response = provider.generate(case, system, prompt)
            cache.put(ckey, response)
        latency = (time.perf_counter() - start) * 1000
        metrics, score, no_hard_fail = evaluate(case, response)
        return CaseResult(
            suite=suite.name,
            case_id=case.id,
            category=case.category,
            model=provider.name,
            response=response,
            metrics=metrics,
            score=score,
            passed=no_hard_fail and score >= suite.pass_threshold,
            judge=judge.score(case, response) if judge_scores else None,
            latency_ms=round(latency, 1),
        )

    jobs = [(p, k) for p in providers for k in cases]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: one(*job), jobs))

    responses: dict[str, dict[str, str]] = defaultdict(dict)
    for r in results:
        responses[r.model][f"{r.suite}/{r.case_id}"] = r.response
    flat_cases = {k: c for k, (_, c) in cases.items()}
    outcomes = run_pairwise(judge, flat_cases, responses) if len(providers) > 1 else []

    return RunResult(
        results=results,
        pairwise=outcomes,
        ratings=bootstrap_ratings(outcomes),
        wins=win_matrix(outcomes),
        consistency=position_consistency(outcomes),
        judge=judge.name,
        suites=suites,
    )
