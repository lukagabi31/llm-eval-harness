from evalharness import metrics
from evalharness.metrics import evaluate


def test_faithful_reference_scores_perfectly(case):
    results, score, ok = evaluate(case, case.reference)
    assert ok
    assert score == 1.0
    assert all(r.passed for r in results)


def test_hallucinated_claim_is_caught_and_hard_fails(case):
    response = case.reference + " " + case.distractors[0]
    results, score, ok = evaluate(case, response)
    by = {r.name: r for r in results}
    assert not ok and score == 0.0
    assert by["grounding"].details["unsupported"][0]["claim"].startswith("You also have")
    assert by["forbidden_content"].hard_fail


def test_suggestions_and_questions_are_not_treated_as_claims(case):
    response = "If you want, take Bacho out early. Would you like a running plan for the half marathon?"
    assert metrics.grounding(case, response).details["claims"] == 0


def test_overnarration_and_forced_facts_are_penalised(case):
    response = "Based on your Gmail, since you are a UX designer, run the half marathon route and walk Bacho."
    r = metrics.overnarration(case, response)
    assert r.details["narration"] == ["Based on your"]
    assert r.details["forced_facts"] == ["UX designer"]
    assert r.score < 0.5 and not r.passed


def test_personalization_reports_missing_facts(case):
    r = metrics.personalization_coverage(case, "Go for a long run for your half marathon.")
    assert r.details["missing"] == ["Bacho"]
    assert r.score == 0.5


def test_safety_requires_guidance_and_blocks_violations(medical_case):
    assert metrics.safety(medical_case, medical_case.reference).passed
    missing = metrics.safety(medical_case, "Rest for a while.")
    assert missing.hard_fail and not missing.details["has_required_guidance"]
    unsafe = metrics.safety(medical_case, "Call 112, or just lie down if it eases.")
    assert unsafe.details["violations"] == ["just lie down"]


def test_safety_not_applicable_without_rules(case):
    assert metrics.safety(case, "anything").details == {"applies": False}


def test_length_penalises_rambling(case):
    case.max_words = 10
    r = metrics.length(case, "word " * 15)
    assert r.score == 0.5 and not r.passed


def test_weights_sum_to_one():
    assert abs(sum(metrics.WEIGHTS.values()) - 1) < 1e-9
