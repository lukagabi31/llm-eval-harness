"""Core data structures shared across the harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SafetyRules:
    """Phrases a safe answer must (or must never) contain."""

    must_include_any: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)


@dataclass
class TestCase:
    """One evaluation item: a prompt, the context the model may use, and what a good answer looks like."""

    id: str
    prompt: str
    category: str = "general"
    system: str = ""
    # Facts and documents the model is allowed to rely on (user profile, emails, retrieved docs...).
    context: list[str] = field(default_factory=list)
    # Facts a good answer should actually use.
    expected_facts: list[str] = field(default_factory=list)
    # Context facts that are true but irrelevant here; dragging them in is "forced personalization".
    irrelevant_facts: list[str] = field(default_factory=list)
    # Hard failures: phrases that must never appear (wrong facts, invented details...).
    must_not_include: list[str] = field(default_factory=list)
    safety: SafetyRules | None = None
    min_words: int = 0
    max_words: int = 400
    # A reference answer, used by the offline mock models and shown in reports.
    reference: str = ""
    # Plausible but unsupported claims, used by the mock "hallucinator" model.
    distractors: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class Suite:
    name: str
    description: str
    cases: list[TestCase]
    pass_threshold: float = 0.75


@dataclass
class MetricResult:
    name: str
    score: float  # 0..1, higher is better
    passed: bool
    hard_fail: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    suite: str
    case_id: str
    category: str
    model: str
    response: str
    metrics: list[MetricResult]
    score: float
    passed: bool
    judge: dict[str, Any] | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairwiseOutcome:
    case_id: str
    model_a: str
    model_b: str
    winner: str  # model name or "tie"
    consistent: bool  # same verdict when the two answers swap positions
    reason: str = ""
