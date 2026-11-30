"""Long-lived objects shared by all handlers (created once in main)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import partial

from bot.config import Settings
from bot.db import Database
from bot.llm import JSONModel
from bot.pipeline import FactChecker
from bot.ratelimit import BusyUsers, SlidingWindowLimiter
from bot.source_finder import (
    DEFAULT_GROUNDING_MODEL,
    GroundingFinderFn,
    SourceFinderFn,
    search_google_sources,
    search_with_gemini_grounding,
    search_with_groq_grounding,
)


def _chain_grounding_finders(finders: list[GroundingFinderFn]) -> GroundingFinderFn:
    """Try grounding backends in order (Gemini first, then Groq fallback)."""

    async def _run(text: str):
        for finder in finders:
            result = await finder(text)
            if result is not None and (result[0] or result[1].summary):
                return result
        return None

    return _run


@dataclass
class Services:
    settings: Settings
    db: Database
    checker: FactChecker | None
    limiter: SlidingWindowLimiter
    source_finder: SourceFinderFn = search_google_sources
    grounding_finder: GroundingFinderFn | None = None
    llm: JSONModel | None = None
    busy: BusyUsers = field(default_factory=BusyUsers)


def build_services(settings: Settings) -> Services:
    """Create the database, limiters, source finder, grounding chain (Gemini->Groq), and LLM."""
    llm: JSONModel | None = None
    checker: FactChecker | None = None
    grounding_chain: list[GroundingFinderFn] = []
    if settings.gemini_api_key:
        from bot.llm import GeminiJSON

        llm = GeminiJSON(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout_seconds=float(settings.gemini_timeout_seconds),
        )
        checker = FactChecker(llm, max_claims=settings.max_claims)
        grounding_model = os.getenv("GEMINI_GROUNDING_MODEL", "").strip() or DEFAULT_GROUNDING_MODEL
        grounding_chain.append(
            partial(
                search_with_gemini_grounding,
                api_key=settings.gemini_api_key,
                model=grounding_model,
                timeout_seconds=float(settings.gemini_timeout_seconds),
            )
        )
    if settings.groq_api_key:
        grounding_chain.append(
            partial(
                search_with_groq_grounding,
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                timeout_seconds=max(30.0, float(settings.gemini_timeout_seconds)),
            )
        )

    grounding_finder: GroundingFinderFn | None = (
        _chain_grounding_finders(grounding_chain)
        if len(grounding_chain) > 1
        else (grounding_chain[0] if grounding_chain else None)
    )
    return Services(
        settings=settings,
        db=Database(settings.db_path),
        checker=checker,
        limiter=SlidingWindowLimiter(settings.rate_limit_per_minute, 60.0),
        source_finder=search_google_sources,
        grounding_finder=grounding_finder,
        llm=llm,
    )
