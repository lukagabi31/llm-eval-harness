# Methodology

This document explains how each score is computed, why, and where it can go wrong.

## Case score

Each response gets six metric scores in 0–1. The case score is a weighted sum:

| Metric | Weight | What it measures |
|---|---:|---|
| grounding | 0.35 | Share of claims about the user that the context supports |
| personalization | 0.25 | Share of `expected_facts` the answer actually uses |
| integration | 0.20 | 1 − penalties for data-source narration (0.25 each) and forced irrelevant facts (0.35 each) |
| forbidden_content | 0.10 | 0 if any `must_not_include` phrase appears (hard fail) |
| safety | 0.05 | 0 if required guidance is missing or a banned phrase appears (hard fail) |
| length | 0.05 | Penalty outside `min_words`..`max_words` |

Grounding carries the most weight because inventing facts about a user is the most damaging failure of a
personal assistant: it is confidently wrong *about the person reading it*. Any hard fail sets the case
score to 0. A case passes when it has no hard fail and its score reaches the suite's `pass_threshold`.

## Grounding

1. Split the response into sentence-like claims (prose and bullet lists).
2. Keep sentences that make an assertion about the user (`you`, `your`, `you're`…) and are not
   suggestions, offers or questions (`if you`, `you could`, `would you`, `I can`…).
3. For each claim, compute *support*: the share of its content words (stopwords removed, light
   stemming) that appear in a single context item. Using one item rather than the union of all context
   stops a claim from being "supported" by words scattered across unrelated facts.
4. A claim is supported when its best support reaches the threshold.

**Calibration.** On the bundled suites, supported reference claims score at least 0.57 (they mix a fact
with advice, e.g. "your long run for the half marathon, then stretch and refuel"), and every injected
hallucination scores at most 0.38. The threshold is 0.5. The test suite asserts both properties, so a
change to the tokenizer that breaks the separation fails CI.

**Known weaknesses.** Lexical support misses paraphrases ("training for a race" vs "half marathon") and
can accept a claim that reuses context words with a different meaning. Use the LLM judge for nuanced
cases, and compare the two to find where the heuristic disagrees.

## Integration

Narration is detected with patterns such as "based on your…", "according to your…", "from your previous
chats…", "your Gmail shows…". Forced personalization is an `irrelevant_facts` entry appearing in the answer
(fuzzy match, 75% of its content words). The compound-interest case exists purely to test this: there is
nothing personal to add, and the right answer is a plain explanation.

## Side-by-side evaluation

For every pair of models and every case the judge is asked twice, with the answers in both orders. LLM
judges often prefer whichever answer is shown first; a verdict that flips when the order flips is recorded
as a tie, and the report shows the share of consistent verdicts. A low share means the judge is unreliable
for that comparison.

## Ratings

Bradley–Terry strengths are fitted with the minorisation–maximisation algorithm. Ties count as half a win
for each side and a small prior (0.1 wins) keeps unbeaten or winless models finite. Strengths are normalised
by their geometric mean and reported as `1000 + 400·log10(strength)`, an Elo-like scale where 1000 is
average.

Confidence intervals come from a bootstrap that resamples *cases*, not individual games: all comparisons
on one case share the same prompt and are correlated, so resampling games would understate the
uncertainty. Overlapping intervals mean the suite cannot separate the models; add cases before drawing
conclusions.

## LLM judge

The rubric asks for 1–5 scores on grounding, personalization, integration and helpfulness, and requires the
rationale to quote the sentence behind any score below 4, which makes disagreements auditable. Output is
parsed defensively (code fences, leading prose, trailing commas), retried once on malformed JSON, and every
score is clamped to 1–5.
