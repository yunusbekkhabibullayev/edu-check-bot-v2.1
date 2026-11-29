"""DuckDuckGo search backend."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from ddgs import DDGS

from bot.backends.base import RawResult

logger = logging.getLogger(__name__)

_SEARCH_TIMEOUT_SECONDS = 15.0
_DDGS_TIMEOUT_SECONDS = 10
_MAX_RETRIES = 1

SyncDDGSFn = Callable[[str, int], list[dict[str, str]]]


def sync_ddgs_search(query: str, max_results: int) -> list[dict[str, str]]:
    """Blocking DuckDuckGo text search."""
    with DDGS(timeout=_DDGS_TIMEOUT_SECONDS) as ddgs:
        results = ddgs.text(query, max_results=max_results)
    return list(results or [])


class DuckDuckGoBackend:
    """Async DuckDuckGo discovery backend with timeout and single retry."""

    name = "ddg"

    def __init__(
        self,
        *,
        search_fn: SyncDDGSFn | None = None,
        timeout_seconds: float = _SEARCH_TIMEOUT_SECONDS,
    ) -> None:
        self._search_fn = search_fn or sync_ddgs_search
        self._timeout = timeout_seconds

    async def search(self, query: str, max_results: int) -> list[RawResult]:
        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                rows = await asyncio.wait_for(
                    asyncio.to_thread(self._search_fn, query, max_results),
                    timeout=self._timeout,
                )
                out: list[RawResult] = []
                for item in rows:
                    url = (item.get("href") or item.get("url") or "").strip()
                    if not url:
                        continue
                    out.append(
                        RawResult(
                            url=url,
                            title=(item.get("title") or "").strip(),
                            snippet=(item.get("body") or item.get("snippet") or "").strip(),
                            source_backend=self.name,
                        )
                    )
                return out
            except Exception as exc:
                if "no results found" in str(exc).lower():
                    return []
                last_error = exc
                logger.warning("Search attempt %d failed (%s)", attempt + 1, type(exc).__name__)
        if last_error is not None:
            logger.warning("Giving up on search query after retry: %s", type(last_error).__name__)
        return []

