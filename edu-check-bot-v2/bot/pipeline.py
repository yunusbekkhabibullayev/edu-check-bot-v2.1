"""Fact-checking pipeline, independent of Telegram.

USER TEXT
  -> scope.precheck            (deterministic, no LLM)
  -> triage                    (LLM: category + claim extraction, then code guard per claim)
  -> for each claim, in parallel:
       search_sources          (15 allowed sources only)
       analyze                 (page fetch + LLM stance per source)
       decide_verdict          (code rules)
  -> CheckReport
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace

from bot.analyzer import AnalysisError, analyze
from bot.llm import JSONModel, LLMError
from bot.query_gen import generate_search_queries
from bot.scope import ScopeKind, precheck
from bot.search import SearchResult, search_sources
from bot.triage import StructuredClaim, TriageDecision, triage
from bot.verdict import Verdict

logger = logging.getLogger(__name__)

SearchFn = Callable[[str], Awaitable[list[SearchResult]]]


@dataclass(frozen=True)
class ClaimResult:
    """Verdict for one claim plus the sources that were checked."""

    claim: str
    verdict: Verdict
    results: list[SearchResult] = field(default_factory=list)
    error: bool = False
    grounding_calls: int = 0


@dataclass(frozen=True)
class CheckReport:
    """Outcome of a full check: either a scope rejection or per-claim results."""

    rejection: ScopeKind | None = None
    claims: list[ClaimResult] = field(default_factory=list)

    @property
    def total_grounding_calls(self) -> int:
        return sum(c.grounding_calls for c in self.claims)

    @property
    def all_failed(self) -> bool:
        return bool(self.claims) and all(c.error for c in self.claims)

    @property
    def cacheable(self) -> bool:
        """Cache only definite answers; unverified/partial/failed claims may change soon."""
        return (
            self.rejection is None
            and bool(self.claims)
            and all(
                not c.error and c.verdict.status in {"confirmed", "refuted"} for c in self.claims
            )
        )


class FactChecker:
    """Runs triage and per-claim verification."""

    def __init__(
        self,
        llm: JSONModel,
        *,
        max_claims: int = 3,
        search_fn: SearchFn = search_sources,
    ) -> None:
        self._llm = llm
        self._max_claims = max_claims
        self._search = search_fn

    async def triage(self, text: str) -> TriageDecision:
        """LLM triage; raises LLMError on failure."""
        return await triage(text, self._llm, max_claims=self._max_claims)

    async def _check_claim(self, item: str | StructuredClaim) -> ClaimResult:
        started = time.monotonic()
        structured = item if isinstance(item, StructuredClaim) else None
        claim = structured.text if structured else item

        plan = await generate_search_queries(claim, self._llm)
        triage_queries = structured.search_queries if structured else ()
        if plan is not None:
            merged_queries = tuple(dict.fromkeys([*plan.queries, *triage_queries]))[:10]
            if structured is not None:
                merged_atoms = tuple(
                    dict.fromkeys([*structured.atomic_claims, *plan.atomic_claims])
                )[:8]
                structured = replace(
                    structured, atomic_claims=merged_atoms, search_queries=merged_queries
                )
            else:
                structured = StructuredClaim(
                    text=claim,
                    atomic_claims=plan.atomic_claims,
                    search_queries=merged_queries,
                )
        else:
            merged_queries = triage_queries

        search_stats: dict = {}
        if self._search is search_sources:
            results = await self._search(
                claim, semantic_queries=merged_queries, debug_stats=search_stats
            )
        elif merged_queries:
            results = await self._search(claim, semantic_queries=merged_queries)
        else:
            results = await self._search(claim)
        grounding_calls = int(search_stats.get("grounding_calls", 0))
        try:
            verdict, _pages = await analyze(
                claim, results, self._llm, structured_claim=structured
            )
        except AnalysisError:
            return ClaimResult(
                claim=claim,
                verdict=Verdict(status="unverified", summary="", reason="no_evidence"),
                results=results,
                error=True,
            )
        logger.info(
            "claim checked status=%s reason=%s sources=%d took=%.1fs",
            verdict.status,
            verdict.reason,
            len(results),
            time.monotonic() - started,
        )
        return ClaimResult(
            claim=claim,
            verdict=verdict,
            results=results,
            grounding_calls=grounding_calls,
        )

    async def check_claims(
        self, claims: Sequence[str | StructuredClaim]
    ) -> list[ClaimResult]:
        return list(await asyncio.gather(*(self._check_claim(c) for c in claims)))

    async def run(self, text: str) -> CheckReport:
        """Full pipeline (used by scripts and tests). Raises LLMError if triage fails."""
        scope = precheck(text)
        if not scope.allowed:
            return CheckReport(rejection=scope.kind)
        decision = await self.triage(text)
        if not decision.accepted:
            return CheckReport(rejection=decision.rejection or "unclear")
        items: Sequence[str | StructuredClaim] = decision.structured_claims or decision.claims
        return CheckReport(claims=await self.check_claims(items))


__all__ = ["CheckReport", "ClaimResult", "FactChecker", "LLMError"]
