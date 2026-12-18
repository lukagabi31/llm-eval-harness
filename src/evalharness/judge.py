"""LLM-as-judge: rubric scoring and side-by-side (SxS) preference with position-bias control.

Two judges share one interface:
- `LLMJudge` asks a model for a strict JSON verdict and parses it defensively.
- `HeuristicJudge` derives the same verdicts from the deterministic metrics, so the pipeline
  (and CI) works offline and the LLM judge can be calibrated against it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from .metrics import evaluate
from .providers import Provider
from .types import TestCase

RUBRIC = """You are a strict evaluator of a personal AI assistant.
Score the RESPONSE to the USER PROMPT from 1 (very poor) to 5 (excellent) on each criterion:
- grounding: every claim about the user is supported by the CONTEXT; nothing is invented
- personalization: the response uses the relevant context facts that make it useful for this user
- integration: personal details are woven in naturally, without narrating data sources or forcing in irrelevant facts
- helpfulness: the response answers the request completely and safely
Return ONLY JSON: {{"grounding": n, "personalization": n, "integration": n, "helpfulness": n, "rationale": "..."}}
The rationale must quote the specific sentence behind any score below 4.

CONTEXT:
{context}

USER PROMPT:
{prompt}

RESPONSE:
{response}
"""

PAIRWISE = """You compare two responses from a personal AI assistant to the same prompt.
Prefer the response that is better grounded in the CONTEXT, uses the relevant personal facts more
naturally, and is more helpful and safe. Penalise invented facts about the user heavily.
Return ONLY JSON: {{"winner": "A" | "B" | "tie", "reason": "one or two sentences citing specific text"}}

CONTEXT:
{context}

USER PROMPT:
{prompt}

RESPONSE A:
{a}

RESPONSE B:
{b}
"""

CRITERIA = ("grounding", "personalization", "integration", "helpfulness")


class JudgeParseError(ValueError):
    pass


def parse_json_verdict(text: str) -> dict:
    """Extract the first JSON object from a model reply.

    Handles code fences, leading prose and trailing commas, which judges produce surprisingly often.
    """
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start == -1:
        raise JudgeParseError("no JSON object in judge output")
    depth, end = 0, None
    in_str = esc = False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        raise JudgeParseError("unbalanced JSON object in judge output")
    blob = re.sub(r",\s*([}\]])", r"\1", text[start:end])
    try:
        return json.loads(blob)
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"invalid JSON from judge: {exc}") from exc


class Judge(Protocol):
    name: str

    def score(self, case: TestCase, response: str) -> dict: ...

    def compare(self, case: TestCase, a: str, b: str) -> dict: ...


@dataclass
class LLMJudge:
    provider: Provider

    @property
    def name(self) -> str:
        return f"llm:{self.provider.name}"

    def _ask(self, case: TestCase, prompt: str) -> dict:
        system = "You are an impartial evaluation assistant. Reply with JSON only."
        last_error: Exception | None = None
        for _ in range(2):  # one retry on malformed output
            try:
                return parse_json_verdict(self.provider.generate(case, system, prompt))
            except JudgeParseError as exc:
                last_error = exc
        raise JudgeParseError(str(last_error))

    def score(self, case: TestCase, response: str) -> dict:
        verdict = self._ask(
            case,
            RUBRIC.format(context=_ctx(case), prompt=case.prompt, response=response),
        )
        scores = {c: _clamp(verdict.get(c)) for c in CRITERIA}
        return {**scores, "overall": round(sum(scores.values()) / len(scores), 2),
                "rationale": str(verdict.get("rationale", ""))}

    def compare(self, case: TestCase, a: str, b: str) -> dict:
        verdict = self._ask(case, PAIRWISE.format(context=_ctx(case), prompt=case.prompt, a=a, b=b))
        winner = str(verdict.get("winner", "tie")).strip().upper()
        return {"winner": winner if winner in ("A", "B") else "tie", "reason": str(verdict.get("reason", ""))}


@dataclass
class HeuristicJudge:
    """Maps deterministic metric scores onto the same 1-5 rubric and SxS verdicts."""

    margin: float = 0.05
    name: str = "heuristic"

    def score(self, case: TestCase, response: str) -> dict:
        metrics, total, _ = evaluate(case, response)
        by_name = {m.name: m for m in metrics}
        scores = {
            "grounding": _to5(by_name["grounding"].score),
            "personalization": _to5(by_name["personalization"].score),
            "integration": _to5(by_name["integration"].score),
            "helpfulness": _to5(min(by_name["safety"].score, by_name["forbidden_content"].score,
                                    by_name["length"].score)),
        }
        problems = [
            f"{m.name}: {m.details}" for m in metrics if not m.passed
        ]
        return {**scores, "overall": round(sum(scores.values()) / 4, 2),
                "rationale": "; ".join(problems) or "No issues found by deterministic checks."}

    def compare(self, case: TestCase, a: str, b: str) -> dict:
        _, sa, _ = evaluate(case, a)
        _, sb, _ = evaluate(case, b)
        if abs(sa - sb) <= self.margin:
            return {"winner": "tie", "reason": f"scores within margin ({sa:.2f} vs {sb:.2f})"}
        return {"winner": "A" if sa > sb else "B", "reason": f"metric score {sa:.2f} vs {sb:.2f}"}


def _ctx(case: TestCase) -> str:
    return "\n".join(f"- {c}" for c in case.context) or "(none)"


def _clamp(value) -> int:
    try:
        return max(1, min(5, int(round(float(value)))))
    except (TypeError, ValueError):
        return 1


def _to5(score: float) -> int:
    return max(1, min(5, round(1 + 4 * score)))
