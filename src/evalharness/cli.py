"""Command-line interface.

    evalharness validate suites/
    evalharness run suites/ --models mock:faithful mock:hallucinator --out reports/latest
    evalharness run suites/ --models openai:gpt-4o-mini gemini:gemini-2.0-flash --judge openai:gpt-4o
    evalharness run suites/ --models mock:faithful --gate mock:faithful --min-score 0.85   # CI quality gate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .dataset import SuiteError, load_suites
from .judge import HeuristicJudge, LLMJudge
from .providers import ProviderError, get_provider
from .report import write_reports
from .runner import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalharness", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check suite files without calling any model")
    v.add_argument("paths", nargs="+")

    r = sub.add_parser("run", help="run suites against models and write reports")
    r.add_argument("paths", nargs="+", help="suite files or folders")
    r.add_argument("--models", nargs="+", required=True, help="e.g. mock:faithful openai:gpt-4o-mini")
    r.add_argument("--judge", default="heuristic", help="'heuristic' or a model spec such as openai:gpt-4o")
    r.add_argument("--out", default="reports/latest")
    r.add_argument("--cache", default=".cache/responses.jsonl")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--gate", help="model that must meet --min-score, for CI regression gates")
    r.add_argument("--min-score", type=float, default=0.8)
    args = parser.parse_args(argv)

    try:
        suites = load_suites(args.paths)
    except SuiteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "validate":
        total = sum(len(s.cases) for s in suites)
        for s in suites:
            print(f"ok  {s.name:<24} {len(s.cases):>3} cases")
        print(f"{len(suites)} suites, {total} cases")
        return 0

    try:
        providers = [get_provider(m) for m in args.models]
        judge = HeuristicJudge() if args.judge == "heuristic" else LLMJudge(get_provider(args.judge))
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result = run(suites, providers, judge, cache_path=Path(args.cache) if args.cache else None,
                 workers=args.workers)
    paths = write_reports(result, Path(args.out))

    summary = result.summary()
    width = max(len(m) for m in summary)
    print(f"{'model':<{width}}  score  pass   hard_fails")
    for model, s in sorted(summary.items(), key=lambda kv: -kv[1]["score"]):
        print(f"{model:<{width}}  {s['score']:.2f}   {s['pass_rate']:>4.0%}  {s['hard_fails']}")
    print(f"\nreport: {paths['markdown']}")

    if args.gate:
        gate = summary.get(get_provider(args.gate).name)
        if gate is None:
            print(f"error: gate model {args.gate} was not run", file=sys.stderr)
            return 2
        if gate["score"] < args.min_score or gate["hard_fails"]:
            print(f"GATE FAILED: {args.gate} scored {gate['score']:.2f} "
                  f"(min {args.min_score}) with {gate['hard_fails']} hard fails", file=sys.stderr)
            return 1
        print(f"gate passed: {args.gate} scored {gate['score']:.2f} >= {args.min_score}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
