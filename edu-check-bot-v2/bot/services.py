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
)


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
    """Create the database, limiters, source finder, grounding finder, and optional Gemini client."""
    llm: JSONModel | None = None
    checker: FactChecker | None = None
    grounding_finder: GroundingFinderFn | None = None
    if settings.gemini_api_key:
        from bot.llm import GeminiJSON

        llm = GeminiJSON(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout_seconds=float(settings.gemini_timeout_seconds),
        )
        checker = FactChecker(llm, max_claims=settings.max_claims)
        grounding_model = os.getenv("GEMINI_GROUNDING_MODEL", "").strip() or DEFAULT_GROUNDING_MODEL
        grounding_finder = partial(
            search_with_gemini_grounding,
            api_key=settings.gemini_api_key,
            model=grounding_model,
            timeout_seconds=float(settings.gemini_timeout_seconds),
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
