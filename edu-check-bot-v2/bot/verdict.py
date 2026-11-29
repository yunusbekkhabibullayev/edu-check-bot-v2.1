"""Deterministic evidence scoring and verdict rules.

The LLM evaluates each source across factual dimensions (subject, action, number,
time, scope, location, condition) and per-atomic-claim entailment. The final
status is decided here, in code:

CONFIRMED           - an official source SUPPORTS all atomic claims and dimensions
                      (and no official source CONTRADICTS), or >= 2 independent
                      media sources SUPPORT it and nothing CONTRADICTS.
PARTIALLY_CONFIRMED - an official source (or >= 2 media) PARTIALLY_SUPPORTS the
                      claim, or SUPPORTS only some atomic claims/dimensions.
REFUTED             - an official source CONTRADICTS it and no official source
                      SUPPORTS it, or >= 2 independent media sources CONTRADICT
                      it and nothing SUPPORTS it.
UNVERIFIED          - everything else: nothing found, only one media source,
                      conflicting sources, or outdated information.

"Not found" is never "false".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import re
from typing import Literal

from bot.search import MIN_RELEVANCE_SCORE, SearchResult, compute_semantic_relevance
from bot.textnorm import normalize_uz

VerdictStatus = Literal["confirmed", "partially_confirmed", "refuted", "unverified"]
CanonicalStance = Literal["SUPPORTS", "PARTIALLY_SUPPORTS", "CONTRADICTS", "RELATED", "IRRELEVANT"]
Stance = Literal[
    "SUPPORTS",
    "PARTIALLY_SUPPORTS",
    "CONTRADICTS",
    "RELATED",
    "IRRELEVANT",
    "supports",
    "refutes",
    "partial",
    "related",
    "irrelevant",
]
DimensionMatch = Literal["match", "partial", "mismatch", "unknown"]
AtomicStatus = Literal["supported", "partially_supported", "contradicted", "not_found"]

UnverifiedReason = Literal[
    "no_sources",
    "no_evidence",
    "single_media",
    "partial_only",
    "conflict",
    "outdated",
    "stale_sources",
]

_TASHKENT_TZ = timezone(timedelta(hours=5))
_PRIMARY_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)

_STANCE_MAP: dict[str, CanonicalStance] = {
    "supports": "SUPPORTS",
    "partially_supports": "PARTIALLY_SUPPORTS",
    "partial": "PARTIALLY_SUPPORTS",
    "contradicts": "CONTRADICTS",
    "refutes": "CONTRADICTS",
    "related": "RELATED",
    "irrelevant": "IRRELEVANT",
}


@dataclass(frozen=True)
class FactualDimensions:
    """7-dimension factual alignment between a claim and a single source."""

    subject: DimensionMatch = "unknown"
    action: DimensionMatch = "unknown"
    number: DimensionMatch = "unknown"
    time: DimensionMatch = "unknown"
    scope: DimensionMatch = "unknown"
    location: DimensionMatch = "unknown"
    condition: DimensionMatch = "unknown"


@dataclass(frozen=True)
class AtomicEvidence:
    """Verification outcome for one atomic fact extracted from the claim."""

    fact: str
    status: AtomicStatus
    source_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class SourceAssessment:
    """LLM evaluation about one numbered source (1-based index into results)."""

    source_id: int
    stance: Stance
    dimensions: FactualDimensions | None = None
    evidence_quote: str = ""
    why_related: str = ""


@dataclass(frozen=True)
class Verdict:
    """Final verdict for a single claim."""

    status: VerdictStatus
    summary: str
    supporting: list[int] = field(default_factory=list)
    partial: list[int] = field(default_factory=list)
    refuting: list[int] = field(default_factory=list)
    related: list[int] = field(default_factory=list)
    checked: list[int] = field(default_factory=list)
    reason: UnverifiedReason | None = None
    atomic_results: tuple[AtomicEvidence, ...] = ()
    highlights: tuple[str, ...] = ()
    related_notes: dict[int, str] = field(default_factory=dict)
    rule_applied: str = ""
    assessment_details: dict[int, tuple[CanonicalStance, FactualDimensions | None]] = field(
        default_factory=dict
    )

    @property
    def used_sources(self) -> list[int]:
        """Sources that back the verdict."""
        if self.status == "confirmed":
            return self.supporting
        if self.status == "partially_confirmed":
            return self.partial or self.supporting
        if self.status == "refuted":
            return self.refuting
        return []


def normalize_stance(stance: str) -> CanonicalStance:
    """Map legacy or canonical stance strings to CanonicalStance."""
    return _STANCE_MAP.get((stance or "").strip().lower(), "IRRELEVANT")


def _apply_dimension_guard(stance: CanonicalStance, dims: FactualDimensions | None) -> CanonicalStance:
    """Prevent false-positive SUPPORTS when any factual dimension mismatches or is partial."""
    if dims is None or stance != "SUPPORTS":
        return stance

    values = (
        dims.subject,
        dims.action,
        dims.number,
        dims.time,
        dims.scope,
        dims.location,
        dims.condition,
    )
    if dims.number == "mismatch" or dims.time == "mismatch" or dims.action == "mismatch":
        return "CONTRADICTS"
    if any(v in {"mismatch", "partial"} for v in values):
        return "PARTIALLY_SUPPORTS"
    return stance


def is_stale(published: date | None, today: date, days: int = 365) -> bool:
    """True only when a publication date is known and strictly older than `days`."""
    if published is None:
        return False
    return (today - published).days > days


def _shingles(text: str, k: int = 8) -> set[tuple[str, ...]]:
    """Normalized k-word shingles for copy-cat media clustering."""
    words = re.sub(r"[^\w']+", " ", normalize_uz(text or "").lower()).split()
    if len(words) < 4:
        return set()
    if len(words) < k:
        return {tuple(words)}
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _primary_urls(text: str) -> set[str]:
    """Extract normalized URLs cited inside evidence text."""
    return {m.group(0).rstrip(".,;:").lower() for m in _PRIMARY_URL_RE.finditer(text or "")}


def _count_independent_media(
    ids: list[int],
    results: list[SearchResult],
    quotes: dict[int, str],
    texts: list[str],
) -> int:
    """Cluster media sources by domain, 8-word shingle overlap (>60%), or shared primary URL."""
    media_ids = [i for i in ids if results[i - 1].group == "media"]
    if len(media_ids) <= 1:
        return len(media_ids)

    shingle_map = {
        i: _shingles(quotes.get(i) or texts[i - 1][:1200]) for i in media_ids
    }
    url_map = {
        i: _primary_urls(f"{quotes.get(i, '')} {texts[i - 1][:1200]}") for i in media_ids
    }

    parent = {i: i for i in media_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for pos, a in enumerate(media_ids):
        for b in media_ids[pos + 1 :]:
            if results[a - 1].domain == results[b - 1].domain:
                union(a, b)
                continue
            if url_map[a] and url_map[b] and (url_map[a] & url_map[b]):
                union(a, b)
                continue
            sa, sb = shingle_map[a], shingle_map[b]
            if sa and sb:
                overlap = len(sa & sb) / min(len(sa), len(sb))
                if overlap > 0.60:
                    union(a, b)

    return len({find(i) for i in media_ids})


def _valid_assessments(
    assessments: list[SourceAssessment], total: int
) -> dict[int, tuple[CanonicalStance, FactualDimensions | None, str, str]]:
    """Keep the first assessment per valid 1-based id."""
    out: dict[int, tuple[CanonicalStance, FactualDimensions | None, str, str]] = {}
    for a in assessments:
        if type(a.source_id) is int and 1 <= a.source_id <= total and a.source_id not in out:
            out[a.source_id] = (
                normalize_stance(a.stance),
                a.dimensions,
                (a.why_related or "").strip(),
                (a.evidence_quote or "").strip(),
            )
    return out


def _is_relevant(
    claim: str,
    result: SearchResult,
    page_text: str,
    semantic_queries: Sequence[str] = (),
) -> bool:
    """A supporting/refuting source must share enough semantic/keyword overlap with the claim."""
    return (
        compute_semantic_relevance(
            claim, result.title, f"{result.snippet} {page_text[:4000]}", semantic_queries
        )
        >= MIN_RELEVANCE_SCORE
    )


def decide_verdict(
    claim: str,
    results: list[SearchResult],
    page_texts: list[str],
    assessments: list[SourceAssessment],
    *,
    outdated: bool = False,
    summary: str = "",
    highlights: Sequence[str] = (),
    atomic_results: Sequence[AtomicEvidence] = (),
    semantic_queries: Sequence[str] = (),
    published_dates: Sequence[date | None] = (),
    today: date | None = None,
    is_current_or_future_claim: bool = True,
) -> Verdict:
    """Turn per-source stances, factual dimensions, and atomic evidence into a final status."""
    checked = list(range(1, len(results) + 1))
    if not results:
        return Verdict(status="unverified", summary="", checked=[], reason="no_sources")

    parsed = _valid_assessments(assessments, len(results))
    texts = page_texts + [""] * (len(results) - len(page_texts))

    supporting: list[int] = []
    refuting: list[int] = []
    partial: list[int] = []
    related: list[int] = []
    related_notes: dict[int, str] = {}
    quotes: dict[int, str] = {}
    for idx, (raw_stance, dims, why_rel, quote) in parsed.items():
        quotes[idx] = quote
        result = results[idx - 1]
        if result.group == "aggregator":
            # Aggregators are shown only as RELATED context and never affect the verdict.
            if raw_stance != "IRRELEVANT":
                related.append(idx)
                if why_rel:
                    related_notes[idx] = why_rel[:150]
            continue

        stance = _apply_dimension_guard(raw_stance, dims)
        if stance in {"SUPPORTS", "CONTRADICTS"} and not _is_relevant(
            claim, result, texts[idx - 1], semantic_queries
        ):
            continue  # guard against "similar topic, unrelated page"
        if stance == "SUPPORTS":
            supporting.append(idx)
        elif stance == "CONTRADICTS":
            refuting.append(idx)
        elif stance == "PARTIALLY_SUPPORTS":
            partial.append(idx)
        elif stance == "RELATED":
            related.append(idx)
            if why_rel:
                related_notes[idx] = why_rel[:150]

    def official(ids: list[int]) -> list[int]:
        return [i for i in ids if results[i - 1].group == "official"]

    sup_off, ref_off, part_off = official(supporting), official(refuting), official(partial)
    sup_media_clusters = _count_independent_media(supporting, results, quotes, texts)
    ref_media_clusters = _count_independent_media(refuting, results, quotes, texts)
    part_media_clusters = _count_independent_media(partial, results, quotes, texts)

    def rank(ids: list[int]) -> list[int]:
        return sorted(ids, key=lambda i: (results[i - 1].tier, i))

    status: VerdictStatus = "unverified"
    reason: UnverifiedReason | None = None

    if sup_off and ref_off:
        reason = "conflict"
        rule_applied = "official_conflict"
    elif ref_off:
        status = "refuted"
        rule_applied = "official_refutes"
    elif sup_off:
        status = "confirmed"
        rule_applied = "official_supports"
    elif ref_media_clusters >= 2 and not supporting:
        status = "refuted"
        rule_applied = "two_independent_media_refute"
    elif sup_media_clusters >= 2 and not refuting:
        status = "confirmed"
        rule_applied = "two_independent_media_support"
    elif supporting and refuting:
        reason = "conflict"
        rule_applied = "media_conflict"
    elif part_off or part_media_clusters >= 2:
        status, reason = "partially_confirmed", "partial_only"
        rule_applied = "partial_evidence"
    elif sup_media_clusters >= 1 or ref_media_clusters >= 1:
        reason = "single_media"
        rule_applied = "single_media_cluster_only"
    elif partial:
        status, reason = "partially_confirmed", "partial_only"
        rule_applied = "partial_only"
    else:
        reason = "no_evidence"
        rule_applied = "no_supporting_or_refuting_evidence"

    # Atomic-claim-level false-positive guard:
    # A claim is CONFIRMED only if all extracted atomic claims are supported.
    atoms = tuple(atomic_results)
    if status == "confirmed" and atoms:
        if any(a.status == "contradicted" for a in atoms):
            status, reason = "unverified", "conflict"
        elif any(a.status != "supported" for a in atoms):
            status, reason = "partially_confirmed", "partial_only"
            partial = list(dict.fromkeys([*partial, *supporting]))

    # Old news re-shared as new: never confirm it.
    if status == "confirmed" and outdated:
        status, reason = "unverified", "outdated"

    # Deterministic staleness check when all supporting sources have known dates > 365 days old.
    if status == "confirmed" and is_current_or_future_claim and published_dates:
        ref_today = today or datetime.now(_TASHKENT_TZ).date()
        sup_dates = [
            published_dates[i - 1]
            for i in supporting
            if 1 <= i <= len(published_dates)
        ]
        if sup_dates and all(d is not None for d in sup_dates) and all(
            is_stale(d, ref_today) for d in sup_dates
        ):
            status, reason = "unverified", "stale_sources"

    return Verdict(
        status=status,
        summary=summary.strip(),
        supporting=rank(supporting),
        partial=rank(partial),
        refuting=rank(refuting),
        related=rank(related),
        checked=checked,
        reason=reason,
        atomic_results=atoms,
        highlights=tuple(highlights),
        related_notes=related_notes,
        rule_applied=rule_applied,
        assessment_details={
            idx: (_apply_dimension_guard(raw_stance, dims), dims)
            for idx, (raw_stance, dims, _wr, _q) in parsed.items()
        },
    )
