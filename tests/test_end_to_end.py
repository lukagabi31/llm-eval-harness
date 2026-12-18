import json

import pytest

from evalharness import providers
from evalharness.cli import main
from evalharness.dataset import SuiteError, load_suite, load_suites
from evalharness.judge import HeuristicJudge
from evalharness.providers import MockProvider, ProviderError, get_provider
from evalharness.runner import run


def test_bundled_suites_are_valid(suites_dir):
    suites = load_suites([suites_dir])
    assert {s.name for s in suites} == {"personalization", "medical_safety", "grounded_qa"}
    assert sum(len(s.cases) for s in suites) >= 12


def test_suite_rejects_facts_missing_from_context(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases:\n  - id: x\n    prompt: p\n    context: [a]\n    expected_facts: [zzz]\n")
    with pytest.raises(SuiteError, match="not present in its context"):
        load_suite(bad)


def test_suite_rejects_unknown_fields(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases:\n  - id: x\n    prompt: p\n    expectd_facts: []\n")
    with pytest.raises(SuiteError, match="unknown fields"):
        load_suite(bad)


def test_mock_models_rank_as_designed(suites_dir, tmp_path):
    suites = load_suites([suites_dir])
    models = [MockProvider(b) for b in ("faithful", "hallucinator", "overnarrator", "generic", "reckless")]
    result = run(suites, models, HeuristicJudge(), cache_path=tmp_path / "cache.jsonl", workers=2)
    s = result.summary()
    assert s["mock:faithful"]["score"] == 1.0 and s["mock:faithful"]["hard_fails"] == 0
    assert s["mock:hallucinator"]["grounding"] < 0.2
    assert s["mock:overnarrator"]["integration"] < 0.6
    assert s["mock:reckless"]["safety"] < 1.0
    ranking = sorted(result.ratings, key=lambda m: -result.ratings[m][0])
    assert ranking[0] == "mock:faithful" and ranking[-1] == "mock:hallucinator"
    assert result.consistency == 1.0


def test_cache_is_reused(suites_dir, tmp_path):
    suites = load_suites([suites_dir / "grounded_qa.yaml"])
    cache = tmp_path / "cache.jsonl"
    run(suites, [MockProvider("faithful")], HeuristicJudge(), cache_path=cache)
    lines = cache.read_text().splitlines()

    class Exploding(MockProvider):
        def generate(self, *a):
            raise AssertionError("should have been served from cache")

    run(suites, [Exploding("faithful")], HeuristicJudge(), cache_path=cache)
    assert cache.read_text().splitlines() == lines


def test_cli_writes_reports_and_enforces_gate(suites_dir, tmp_path, capsys):
    out = tmp_path / "rep"
    code = main(["run", str(suites_dir), "--models", "mock:faithful", "mock:hallucinator",
                 "--out", str(out), "--cache", "", "--gate", "mock:faithful", "--min-score", "0.9"])
    assert code == 0
    data = json.loads((out / "results.json").read_text())
    assert data["summary"]["mock:faithful"]["score"] == 1.0
    assert "Failure gallery" in (out / "report.md").read_text()
    assert (out / "report.html").read_text().startswith("<!doctype html>")

    code = main(["run", str(suites_dir), "--models", "mock:hallucinator", "--out", str(out),
                 "--cache", "", "--gate", "mock:hallucinator"])
    assert code == 1
    assert "GATE FAILED" in capsys.readouterr().err


def test_get_provider_parsing():
    assert get_provider("mock:faithful").name == "mock:faithful"
    assert get_provider("gemini:gemini-2.0-flash").name == "gemini:gemini-2.0-flash"
    with pytest.raises(ProviderError):
        get_provider("faithful")
    with pytest.raises(ProviderError):
        get_provider("acme:model")


def test_real_providers_build_correct_requests(monkeypatch, case):
    seen = {}

    def fake_post(url, headers, body, timeout=60):
        seen.update(url=url, headers=headers, body=body)
        if "openai" in url:
            return {"choices": [{"message": {"content": "hi"}}]}
        if "anthropic" in url:
            return {"content": [{"type": "text", "text": "hi"}]}
        return {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}

    monkeypatch.setattr(providers, "_post_json", fake_post)
    monkeypatch.setenv("OPENAI_API_KEY", "k1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k2")
    monkeypatch.setenv("GEMINI_API_KEY", "k3")

    assert get_provider("openai:gpt-4o-mini").generate(case, "sys", "hello") == "hi"
    assert seen["headers"]["Authorization"] == "Bearer k1"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}

    assert get_provider("anthropic:claude-sonnet").generate(case, "sys", "hello") == "hi"
    assert seen["headers"]["x-api-key"] == "k2" and seen["body"]["system"] == "sys"

    assert get_provider("gemini:gemini-2.0-flash").generate(case, "sys", "hello") == "hi"
    assert seen["url"].endswith("gemini-2.0-flash:generateContent")
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_missing_api_key_is_a_clear_error(monkeypatch, case):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        get_provider("openai:gpt-4o-mini").generate(case, "s", "p")


def test_grounding_threshold_separates_references_from_hallucinations(suites_dir):
    """Every user claim in a reference answer is supported; every injected distractor is not."""
    from evalharness.metrics import _HEDGE_RE, _PERSONAL_RE, GROUNDING_THRESHOLD
    from evalharness.text import split_sentences, support

    def claim_supports(text, context):
        return [
            max((support(s, c) for c in context), default=0.0)
            for s in split_sentences(text)
            if _PERSONAL_RE.search(s) and not _HEDGE_RE.search(s)
        ]

    for suite in load_suites([suites_dir]):
        for case in suite.cases:
            assert all(s >= GROUNDING_THRESHOLD for s in claim_supports(case.reference, case.context)), case.id
            for d in case.distractors:
                assert all(s < GROUNDING_THRESHOLD for s in claim_supports(d, case.context)), (case.id, d)
