"""Small, dependency-free text utilities: normalisation, sentence splitting and fuzzy phrase matching."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be but by can could did do does for from had has have he her his i if in into is it
    its me my no not of on or our she so than that the their them then there these they this to too us was we
    were what when where which who will with would you your yours i'm you're it's""".split()
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    """Lower-cased tokens without stopwords, with a light plural/suffix strip so 'runs' matches 'run'."""
    out = set()
    for tok in tokens(text):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        out.add(_stem(tok))
    return out


def _stem(tok: str) -> str:
    for suffix in ("ing", "ies", "es", "s", "ed"):
        if len(tok) > len(suffix) + 2 and tok.endswith(suffix):
            return tok[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return tok


def split_sentences(text: str) -> list[str]:
    """Split prose and bullet lists into sentence-like claims."""
    pieces: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*•0123456789.) ").strip()
        if not line:
            continue
        pieces.extend(p.strip() for p in _SENTENCE_RE.split(line) if p.strip())
    return pieces


def contains_phrase(text: str, phrase: str, min_coverage: float = 1.0) -> bool:
    """True when `phrase` appears in `text`, either verbatim or with at least `min_coverage`
    of its content words present (order-insensitive)."""
    if normalize(phrase) in normalize(text):
        return True
    wanted = content_tokens(phrase)
    if not wanted:
        return False
    have = content_tokens(text)
    return len(wanted & have) / len(wanted) >= min_coverage


def support(claim: str, evidence: str) -> float:
    """Share of the claim's content words found in the evidence (0..1)."""
    claim_toks = content_tokens(claim)
    if not claim_toks:
        return 1.0
    return len(claim_toks & content_tokens(evidence)) / len(claim_toks)


def word_count(text: str) -> int:
    return len(tokens(text))
