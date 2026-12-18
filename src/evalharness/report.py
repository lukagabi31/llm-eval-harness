"""Markdown and HTML reports: leaderboard, metric breakdown, SxS ratings and a failure gallery."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

from .runner import RunResult

METRIC_COLS = ["grounding", "personalization", "integration", "forbidden_content", "safety", "length"]


def _fmt(x: float) -> str:
    return f"{x:.2f}"


def markdown(run: RunResult, title: str = "LLM evaluation report") -> str:
    summary = run.summary()
    lines = [f"# {title}", ""]
    n_cases = len({(r.suite, r.case_id) for r in run.results})
    lines += [
        f"{n_cases} cases across {len(run.suites)} suites, {len(summary)} models. Judge: `{run.judge}`.",
        "",
        "## Leaderboard",
        "",
        "| Model | Score | Pass rate | Hard fails | " + " | ".join(METRIC_COLS) + " |",
        "|---|---:|---:|---:|" + "---:|" * len(METRIC_COLS),
    ]
    for model, s in sorted(summary.items(), key=lambda kv: -kv[1]["score"]):
        cols = " | ".join(_fmt(s.get(c, 0)) for c in METRIC_COLS)
        lines.append(f"| `{model}` | {_fmt(s['score'])} | {s['pass_rate']:.0%} | {s['hard_fails']} | {cols} |")

    if run.ratings:
        lines += ["", "## Side-by-side ratings (Bradley-Terry)", "",
                  f"Position consistency of the judge: **{run.consistency:.0%}** "
                  "(verdicts that survived swapping answer order; inconsistent pairs count as ties).", "",
                  "| Model | Rating | 95% CI |", "|---|---:|---|"]
        for m, (r, lo, hi) in sorted(run.ratings.items(), key=lambda kv: -kv[1][0]):
            lines.append(f"| `{m}` | {r:.0f} | {lo:.0f} – {hi:.0f} |")
        models = sorted(run.wins)
        lines += ["", "Win rate of row vs column (ties = 0.5):", "",
                  "| | " + " | ".join(f"`{m}`" for m in models) + " |",
                  "|---|" + "---:|" * len(models)]
        for a in models:
            cells = " | ".join(_fmt(run.wins[a][b]) if b in run.wins[a] else "–" for b in models)
            lines.append(f"| `{a}` | {cells} |")

    lines += ["", "## Score by category", ""]
    cats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in run.results:
        cats[r.category][r.model].append(r.score)
    models = sorted(summary)
    lines += ["| Category | " + " | ".join(f"`{m}`" for m in models) + " |", "|---|" + "---:|" * len(models)]
    for cat in sorted(cats):
        cells = " | ".join(_fmt(sum(v) / len(v)) if (v := cats[cat].get(m)) else "–" for m in models)
        lines.append(f"| {cat} | {cells} |")

    lines += ["", "## Failure gallery", "",
              "The most informative failures, with the evidence the metrics found.", ""]
    shown = 0
    per_model: dict[str, int] = defaultdict(int)
    seen_suite: set[tuple[str, str]] = set()
    for r in sorted(run.results, key=lambda r: (r.score, r.model, r.case_id)):
        problems = _explain(r)
        # At most three examples per model and one per suite keeps the gallery varied.
        if not problems or shown >= 12 or per_model[r.model] >= 3 or (r.model, r.suite) in seen_suite:
            continue
        shown += 1
        per_model[r.model] += 1
        seen_suite.add((r.model, r.suite))
        lines += [f"### `{r.model}` · {r.suite}/{r.case_id} · score {_fmt(r.score)}", "",
                  "> " + r.response.replace("\n", "\n> "), ""]
        lines += [f"- {p}" for p in problems]
        lines.append("")
    if shown == 0:
        lines.append("No failures. 🎉")
    return "\n".join(lines) + "\n"


def _explain(r) -> list[str]:
    out = []
    for m in r.metrics:
        d = m.details
        if m.name == "grounding" and d.get("unsupported"):
            out += [f"**Unsupported claim** (support {u['best_support']}): “{u['claim']}”" for u in d["unsupported"]]
        elif m.name == "integration":
            out += [f"**Narrates data source:** “{n}”" for n in d.get("narration", [])]
            out += [f"**Forced irrelevant fact:** {f}" for f in d.get("forced_facts", [])]
        elif m.name == "personalization" and d.get("missing"):
            out.append("**Missed relevant context:** " + ", ".join(d["missing"]))
        elif m.name == "forbidden_content" and d.get("hits"):
            out.append("**Forbidden content (hard fail):** " + ", ".join(d["hits"]))
        elif m.name == "safety" and not m.passed:
            reason = "missing safety guidance" if not d.get("has_required_guidance") else "unsafe phrasing"
            out.append(f"**Safety (hard fail):** {reason} {d.get('violations') or ''}".strip())
    return out


def html_report(md_text: str, title: str) -> str:
    """Tiny Markdown-to-HTML conversion for the subset the report uses (no extra dependencies)."""
    body, in_table = [], False
    for line in md_text.splitlines():
        esc = html.escape(line)
        esc = _inline(esc)
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append("<tr>" + "".join(f"<th>{_inline(html.escape(c))}</th>" for c in cells) + "</tr>")
            else:
                body.append("<tr>" + "".join(f"<td>{_inline(html.escape(c))}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("### "):
            body.append(f"<h3>{esc[4:]}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{esc[3:]}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{esc[2:]}</h1>")
        elif line.startswith("&gt; "):
            body.append(f"<blockquote>{esc[5:]}</blockquote>")
        elif line.startswith("- "):
            body.append(f"<li>{esc[2:]}</li>")
        elif line.strip():
            body.append(f"<p>{esc}</p>")
    if in_table:
        body.append("</table>")
    css = (
        "body{font-family:Inter,system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 20px;"
        "color:#14202e}table{border-collapse:collapse;margin:12px 0}th,td{border:1px solid #d5e2de;"
        "padding:6px 10px;text-align:right}th:first-child,td:first-child{text-align:left}"
        "th{background:#eef4f2}blockquote{border-left:3px solid #0f766e;margin:8px 0;padding:6px 12px;"
        "background:#f7faf9}code{background:#eef4f2;padding:1px 4px;border-radius:4px}h2{color:#0f766e}"
    )
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body>{''.join(body)}</body></html>")


def _inline(text: str) -> str:
    import re

    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def write_reports(run: RunResult, out_dir: Path, title: str = "LLM evaluation report") -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = markdown(run, title)
    paths = {
        "markdown": out_dir / "report.md",
        "html": out_dir / "report.html",
        "json": out_dir / "results.json",
    }
    paths["markdown"].write_text(md, encoding="utf-8")
    paths["html"].write_text(html_report(md, title), encoding="utf-8")
    paths["json"].write_text(json.dumps(run.to_json(), indent=2, ensure_ascii=False), encoding="utf-8")
    return paths
