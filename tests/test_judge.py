from dataclasses import dataclass

import pytest

from evalharness.judge import HeuristicJudge, JudgeParseError, LLMJudge, parse_json_verdict


@pytest.mark.parametrize(
    "raw",
    [
        '{"winner": "A", "reason": "ok"}',
        'Sure! Here is my verdict:\n```json\n{"winner": "A", "reason": "ok",}\n```',
        'Verdict -> {"winner": "A", "reason": "a {brace} inside a string"} thanks',
    ],
)
def test_parse_json_verdict_tolerates_messy_judges(raw):
    assert parse_json_verdict(raw)["winner"] == "A"


@pytest.mark.parametrize("raw", ["no json here", '{"winner": "A"'])
def test_parse_json_verdict_rejects_garbage(raw):
    with pytest.raises(JudgeParseError):
        parse_json_verdict(raw)


@dataclass
class ScriptedProvider:
    replies: list[str]
    name: str = "scripted"

    def generate(self, case, system, prompt):
        return self.replies.pop(0)


def test_llm_judge_retries_once_then_clamps_scores(case):
    judge = LLMJudge(ScriptedProvider([
        "oops",
        '{"grounding": 7, "personalization": 4, "integration": "3", "helpfulness": null, "rationale": "x"}',
    ]))
    out = judge.score(case, "response")
    assert out["grounding"] == 5  # clamped
    assert out["integration"] == 3
    assert out["helpfulness"] == 1  # invalid -> minimum
    assert out["overall"] == 3.25


def test_llm_judge_normalises_winner(case):
    judge = LLMJudge(ScriptedProvider(['{"winner": "b", "reason": "r"}', '{"winner": "maybe"}']))
    assert judge.compare(case, "a", "b")["winner"] == "B"
    assert judge.compare(case, "a", "b")["winner"] == "tie"


def test_heuristic_judge_prefers_grounded_answer(case):
    judge = HeuristicJudge()
    good, bad = case.reference, case.reference + " " + case.distractors[0]
    assert judge.compare(case, good, bad)["winner"] == "A"
    assert judge.compare(case, bad, good)["winner"] == "B"
    assert judge.score(case, good)["overall"] == 5
