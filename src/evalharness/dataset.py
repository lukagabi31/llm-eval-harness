"""Load and validate YAML evaluation suites."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .types import SafetyRules, Suite, TestCase

_CASE_FIELDS = set(TestCase.__dataclass_fields__)


class SuiteError(ValueError):
    """Raised when a suite file is malformed."""


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - message passthrough
        raise SuiteError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict) or "cases" not in raw:
        raise SuiteError(f"{path}: a suite needs a top-level 'cases' list")

    shared_context: list[str] = list(raw.get("shared_context", []))
    cases = [_build_case(item, shared_context, path) for item in raw["cases"]]

    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise SuiteError(f"{path}: duplicate case ids: {sorted(dupes)}")

    return Suite(
        name=raw.get("name", path.stem),
        description=raw.get("description", ""),
        cases=cases,
        pass_threshold=float(raw.get("pass_threshold", 0.75)),
    )


def _build_case(item: dict[str, Any], shared_context: list[str], path: Path) -> TestCase:
    if not isinstance(item, dict) or "id" not in item or "prompt" not in item:
        raise SuiteError(f"{path}: every case needs an 'id' and a 'prompt' (got {item!r:.80})")
    unknown = set(item) - _CASE_FIELDS
    if unknown:
        raise SuiteError(f"{path}: case {item['id']!r} has unknown fields {sorted(unknown)}")

    data = dict(item)
    data["context"] = shared_context + list(item.get("context", []))
    if "safety" in data and data["safety"] is not None:
        data["safety"] = SafetyRules(**data["safety"])
    case = TestCase(**data)

    for fact in case.expected_facts + case.irrelevant_facts:
        if not any(fact.lower() in c.lower() for c in case.context):
            raise SuiteError(f"{path}: case {case.id!r}: fact {fact!r} is not present in its context")
    return case


def load_suites(paths: list[str | Path]) -> list[Suite]:
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.glob("*.yaml")) if p.is_dir() else [p])
    return [load_suite(f) for f in files]
