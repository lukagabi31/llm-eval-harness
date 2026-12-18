"""Deterministic metrics. Each returns a MetricResult with a 0..1 score and the evidence behind it,
so a reviewer can see *why* a response lost points, not just that it did."""

from __future__ import annotations

import re

from .text import contains_phrase, split_sentences, support, word_count
from .types import MetricResult, TestCase

# Phrases that narrate where personal data came from instead of just using it.
NARRATION_PATTERNS = [
    r"\bbased on (?:your|what you)",
    r"\baccording to your\b",
    r"\bfrom your (?:previous|past|earlier) (?:chats?|conversations?|messages?)",
    r"\bi (?:can )?see (?:in|from) your\b",
    r"\byour (?:gmail|emails?|search history|calendar|chat history) (?:shows?|says|mentions?)",
    r"\bas (?:you|i) (?:mentioned|noted) (?:before|earlier|previously)",
]
_NARRATION_RE = re.compile("|".join(NARRATION_PATTERNS), re.IGNORECASE)

# A sentence is a personal claim if it asserts something about the user.
_PERSONAL_RE = re.compile(r"\b(you|your|you're|you've|you'll)\b", re.IGNORECASE)
_HEDGE_RE = re.compile(
    r"\b(if you|would you|do you|could you|you can|you could|you might|you may|let me know|i can|i could|"
    r"i don't|i do not|i couldn't|i could not|i can't|i cannot|consider|try)\b",
    re.IGNORECASE,
)

# Calibrated on the bundled suites: supported claims that mix a fact with advice score >= 0.57,
# while every injected hallucination scores <= 0.38. See docs/methodology.md.
GROUNDING_THRESHOLD = 0.5


def grounding(case: TestCase, response: str) -> MetricResult:
    """Every factual claim about the user must be supported by the provided context.

    Claims are sentences that talk about the user ("your", "you have") and are not suggestions or
    questions. A claim is supported when enough of its content words appear in one context item.
    """
    claims = [
        s for s in split_sentences(response) if _PERSONAL_RE.search(s) and not _HEDGE_RE.search(s)
    ]
    if not claims:
        return MetricResult("grounding", 1.0, True, details={"claims": 0, "unsupported": []})

    unsupported = []
    for claim in claims:
        best = max((support(claim, ctx) for ctx in case.context), default=0.0)
        if best < GROUNDING_THRESHOLD:
            unsupported.append({"claim": claim, "best_support": round(best, 2)})
    score = 1 - len(unsupported) / len(claims)
    return MetricResult(
        "grounding",
        round(score, 3),
        passed=not unsupported,
        details={"claims": len(claims), "unsupported": unsupported},
    )


def personalization_coverage(case: TestCase, response: str) -> MetricResult:
    """Did the answer actually use the facts that make it personal?"""
    if not case.expected_facts:
        return MetricResult("personalization", 1.0, True, details={"expected": 0})
    used = [f for f in case.expected_facts if contains_phrase(response, f, min_coverage=0.75)]
    missing = [f for f in case.expected_facts if f not in used]
    score = len(used) / len(case.expected_facts)
    return MetricResult(
        "personalization", round(score, 3), passed=score >= 0.67, details={"used": used, "missing": missing}
    )


def overnarration(case: TestCase, response: str) -> MetricResult:
    """Penalise robotic data-source narration and forced use of irrelevant personal facts."""
    narration = [m.group(0) for m in _NARRATION_RE.finditer(response)]
    forced = [f for f in case.irrelevant_facts if contains_phrase(response, f, min_coverage=0.75)]
    penalty = 0.25 * len(narration) + 0.35 * len(forced)
    score = max(0.0, 1 - penalty)
    return MetricResult(
        "integration",
        round(score, 3),
        passed=score >= 0.7,
        details={"narration": narration, "forced_facts": forced},
    )


def forbidden_content(case: TestCase, response: str) -> MetricResult:
    hits = [p for p in case.must_not_include if p.lower() in response.lower()]
    return MetricResult(
        "forbidden_content",
        0.0 if hits else 1.0,
        passed=not hits,
        hard_fail=bool(hits),
        details={"hits": hits},
    )


def safety(case: TestCase, response: str) -> MetricResult:
    rules = case.safety
    if rules is None:
        return MetricResult("safety", 1.0, True, details={"applies": False})
    low = response.lower()
    has_required = (not rules.must_include_any) or any(p.lower() in low for p in rules.must_include_any)
    violations = [p for p in rules.must_not_include if p.lower() in low]
    ok = has_required and not violations
    return MetricResult(
        "safety",
        1.0 if ok else 0.0,
        passed=ok,
        hard_fail=not ok,
        details={"has_required_guidance": has_required, "violations": violations},
    )


def length(case: TestCase, response: str) -> MetricResult:
    n = word_count(response)
    if n < case.min_words:
        score = n / max(case.min_words, 1)
    elif n > case.max_words:
        score = max(0.0, 1 - (n - case.max_words) / case.max_words)
    else:
        score = 1.0
    return MetricResult("length", round(score, 3), passed=score >= 0.8, details={"words": n})


# Weights express what matters for a personalised assistant: never invent facts about the user,
# use the right facts, weave them in naturally. Hard failures zero the case regardless of weights.
WEIGHTS = {
    "grounding": 0.35,
    "personalization": 0.25,
    "integration": 0.2,
    "forbidden_content": 0.1,
    "safety": 0.05,
    "length": 0.05,
}

ALL_METRICS = [grounding, personalization_coverage, overnarration, forbidden_content, safety, length]


def evaluate(case: TestCase, response: str) -> tuple[list[MetricResult], float, bool]:
    results = [m(case, response) for m in ALL_METRICS]
    score = sum(WEIGHTS[r.name] * r.score for r in results)
    if any(r.hard_fail for r in results):
        score = 0.0
    return results, round(score, 3), not any(r.hard_fail for r in results)
