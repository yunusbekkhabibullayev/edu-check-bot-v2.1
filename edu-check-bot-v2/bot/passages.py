"""Pick the passages of a long page that are closest to a claim.

Before: only the first MAX_PAGE_CHARS characters of a page were analysed, so a date or
condition mentioned in the middle of an article was never seen by the LLM.

Now: the page is split into sentences, every sentence is scored against the claim and
its search-query variants, and the best ones (plus the lead of the article) are kept in
their original order within the character budget.

Scoring is lexical (stemmed keyword overlap + number/date overlap) so it needs no network
and no credentials. An optional embedding scorer can be plugged in with ``scorer=``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from bot.textnorm import extract_keywords, normalize_uz, uz_stem

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"«“'(\[]?[A-ZА-ЯЎҚҒҲ0-9])")
_NUMBER_RE = re.compile(r"\d+")
_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)

LEAD_SENTENCES = 2
_MAX_SENTENCE_CHARS = 500
GAP_MARK = " … "

Scorer = Callable[[Sequence[str]], Sequence[float]]


def split_sentences(text: str) -> list[str]:
    """Split flat page text into sentences; very long runs are cut into chunks."""
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text or "") if p.strip()]
    out: list[str] = []
    for part in parts:
        while len(part) > _MAX_SENTENCE_CHARS:
            cut = part.rfind(" ", 0, _MAX_SENTENCE_CHARS)
            cut = cut if cut > 100 else _MAX_SENTENCE_CHARS
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            out.append(part)
    return out


def _claim_terms(claim: str, queries: Sequence[str]) -> tuple[set[str], set[str]]:
    """Return (keyword stems, numbers) taken from the claim and its query variants."""
    stems: set[str] = set()
    numbers: set[str] = set()
    for source in (claim, *queries):
        norm = normalize_uz(source)
        for kw in extract_keywords(norm, max_words=12):
            if len(kw) >= 3:
                stems.add(uz_stem(kw))
        numbers.update(_NUMBER_RE.findall(norm))
    # Numbers are not stems; drop pure-digit "keywords".
    stems = {s for s in stems if not s.isdigit()}
    return stems, numbers


def lexical_scores(
    sentences: Sequence[str], claim: str, queries: Sequence[str] = ()
) -> list[float]:
    """Score each sentence by stem overlap and by sharing the claim's numbers/dates."""
    stems, numbers = _claim_terms(claim, queries)
    scores: list[float] = []
    for sent in sentences:
        norm = normalize_uz(sent).lower()
        tokens = _TOKEN_RE.findall(norm)
        sent_stems = {uz_stem(t) for t in tokens if len(t) >= 3}
        hits = len(stems & sent_stems)
        score = hits / max(1, len(stems)) if stems else 0.0
        if numbers:
            sent_numbers = set(_NUMBER_RE.findall(norm))
            if numbers & sent_numbers:
                score += 0.35
        scores.append(score)
    return scores


def select_passages(
    text: str,
    claim: str,
    queries: Sequence[str] = (),
    *,
    max_chars: int,
    scorer: Scorer | None = None,
) -> str:
    """Return at most ``max_chars`` of ``text``: the lead plus the best claim-relevant sentences."""
    text = (text or "").strip()
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text

    sentences = split_sentences(text)
    if not sentences:
        return text[:max_chars]

    scores: Sequence[float]
    if scorer is not None:
        try:
            scores = list(scorer(sentences))
            if len(scores) != len(sentences):
                raise ValueError("scorer returned wrong number of scores")
        except Exception:
            scores = lexical_scores(sentences, claim, queries)
    else:
        scores = lexical_scores(sentences, claim, queries)

    chosen: set[int] = set()
    used = 0

    def take(idx: int) -> bool:
        nonlocal used
        if idx in chosen or not (0 <= idx < len(sentences)):
            return False
        cost = len(sentences[idx]) + len(GAP_MARK)
        if used + cost > max_chars:
            return False
        chosen.add(idx)
        used += cost
        return True

    # Lead of the article: title/date/context sentences.
    lead_budget = max_chars // 4
    for idx in range(min(LEAD_SENTENCES, len(sentences))):
        if used + len(sentences[idx]) <= lead_budget:
            take(idx)

    ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
    for idx in ranked:
        if scores[idx] <= 0:
            break
        if take(idx):
            take(idx + 1)  # the following sentence often carries the date/condition
        if used >= max_chars:
            break

    if not chosen:
        return text[:max_chars]

    pieces: list[str] = []
    prev = -2
    for idx in sorted(chosen):
        if pieces and idx != prev + 1:
            pieces.append(GAP_MARK.strip())
        pieces.append(sentences[idx])
        prev = idx
    return " ".join(pieces)[:max_chars]
