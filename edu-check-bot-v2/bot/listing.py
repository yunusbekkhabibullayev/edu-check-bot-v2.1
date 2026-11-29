"""Education category listing fetcher and matcher for kun.uz and daryo.uz."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from bot.config import (
    DEFAULT_LISTING_CACHE_MINUTES,
    DEFAULT_MAX_LISTING_PAGES,
    Source,
    SourceGroup,
    get_positive_env_int,
)
from bot.netsafe import host_matches_domain, resolves_to_public_ips
from bot.textnorm import extract_keywords, normalize_uz, uz_stem

logger = logging.getLogger(__name__)

TASHKENT_TZ = timezone(timedelta(hours=5))
BOT_USER_AGENT = "edu-check-bot/1.0 (+https://t.me/checkedubot)"

_FETCH_TIMEOUT_SECONDS = 10.0
_MAX_LISTING_BYTES = 2_621_440  # 2.5 MB
_MAX_REDIRECTS = 3
_PAGE_PAUSE_SECONDS = 1.0
_MIN_MATCH_SCORE = 0.40

_KUN_URL_RE = re.compile(r"^(?:https?://(?:www\.|m\.)?kun\.uz)?(/news/(\d{4})/(\d{2})/(\d{2})/([^/?#]+))")
_DARYO_URL_RE = re.compile(r"^(?:https?://(?:www\.)?daryo\.uz)?(/(\d{4})/(\d{2})/(\d{2})/([^/?#]+))")
_TIME_DATE_RE = re.compile(r"^\s*(\d{2}):(\d{2})\s*/\s*(\d{2})\.(\d{2})\.(\d{4})\s*")
_PREFIX_NOISE_RE = re.compile(r"^(?:foto|manba|video|audio|ilova)\s*:\s*", re.IGNORECASE)

_listing_cache: dict[str, tuple[float, list[Item]]] = {}
_listing_locks: dict[str, asyncio.Lock] = {}


class ListingUnavailableError(Exception):
    """Raised when a source's category listing cannot be fetched (403/429/captcha/error)."""


@dataclass(frozen=True)
class Item:
    """Represents a single article entry parsed from a category listing page."""

    title: str
    url: str
    date: datetime | None
    domain: str
    group: SourceGroup = "media"


def _get_lock(domain: str) -> asyncio.Lock:
    """Return per-domain asyncio.Lock for listing fetches."""
    lock = _listing_locks.get(domain)
    if lock is None:
        lock = asyncio.Lock()
        _listing_locks[domain] = lock
    return lock


async def _is_safe_listing_url(url: str, allowed_domain: str) -> bool:
    """Verify URL matches allowed_domain, uses http/https, and resolves to public IPs."""
    return host_matches_domain(url, allowed_domain) and await resolves_to_public_ips(url)


async def _fetch_listing_html(
    http_client: httpx.AsyncClient,
    url: str,
    allowed_domain: str,
) -> str:
    """Safely fetch listing HTML without bypassing 403/429/captcha protections."""
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        if not await _is_safe_listing_url(current_url, allowed_domain):
            raise ListingUnavailableError("listing_unavailable")

        async with http_client.stream("GET", current_url) as response:
            if 300 <= response.status_code < 400:
                location = response.headers.get("location")
                if not location:
                    raise ListingUnavailableError("listing_unavailable")
                current_url = urljoin(current_url, location)
                continue

            if response.status_code in {403, 429} or response.status_code >= 400:
                raise ListingUnavailableError("listing_unavailable")

            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type and content_type not in {"text/html", "application/xhtml+xml"}:
                raise ListingUnavailableError("listing_unavailable")

            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                remaining = _MAX_LISTING_BYTES - total
                if remaining <= 0:
                    break
                if len(chunk) > remaining:
                    chunks.append(chunk[:remaining])
                    break
                chunks.append(chunk)
                total += len(chunk)

            encoding = response.encoding or "utf-8"
            html = b"".join(chunks).decode(encoding, errors="replace")
            if not html.strip():
                raise ListingUnavailableError("listing_unavailable")
            if len(html) < 5000 and ("captcha" in html.lower() or "cf-browser-verification" in html.lower()):
                raise ListingUnavailableError("listing_unavailable")
            return html

    raise ListingUnavailableError("listing_unavailable")


def _slug_to_title(slug: str) -> str:
    """Convert a URL slug into a readable fallback title."""
    cleaned = re.sub(r"-\d+$", "", slug.strip("/"))
    return " ".join(cleaned.replace("-", " ").split())


def _clean_anchor_text(raw_text: str, slug: str) -> tuple[str, tuple[int, int] | None]:
    """Strip leading timestamp and Foto:/Manba: prefixes; return (title, (hour, minute)|None)."""
    text = " ".join(raw_text.split())
    hm: tuple[int, int] | None = None

    match = _TIME_DATE_RE.match(text)
    if match:
        hm = (int(match.group(1)), int(match.group(2)))
        text = text[match.end() :].strip()

    while True:
        updated = _PREFIX_NOISE_RE.sub("", text).strip()
        if updated == text:
            break
        text = updated

    if len(text) < 5:
        text = _slug_to_title(slug)

    return text, hm


def _parse_kun_uz_page(html: str, base_url: str, domain: str, group: SourceGroup) -> tuple[list[Item], str | None]:
    """Parse kun.uz category HTML for article items and optional ?next= pagination URL."""
    soup = BeautifulSoup(html, "html.parser")
    items: list[Item] = []
    next_url: str | None = None

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if "next=" in href and next_url is None:
            candidate = urljoin(base_url, href)
            if host_matches_domain(candidate, domain):
                next_url = candidate
            continue

        match = _KUN_URL_RE.match(href)
        if not match:
            continue

        path, year_s, month_s, day_s, slug = match.groups()
        full_url = f"https://kun.uz{path}"
        title, hm = _clean_anchor_text(anchor.get_text(" ", strip=True), slug)
        if not title:
            continue

        hour, minute = hm if hm else (0, 0)
        try:
            dt = datetime(int(year_s), int(month_s), int(day_s), hour, minute, tzinfo=TASHKENT_TZ)
        except ValueError:
            dt = None

        items.append(Item(title=title, url=full_url, date=dt, domain=domain, group=group))

    return items, next_url


def _parse_daryo_uz_page(
    html: str, base_url: str, domain: str, group: SourceGroup
) -> tuple[list[Item], str | None]:
    """Parse daryo.uz category HTML for /YYYY/MM/DD/... article items."""
    soup = BeautifulSoup(html, "html.parser")
    items: list[Item] = []

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        match = _DARYO_URL_RE.match(href)
        if not match:
            continue

        path, year_s, month_s, day_s, slug = match.groups()
        full_url = f"https://daryo.uz{path}"
        title, hm = _clean_anchor_text(anchor.get_text(" ", strip=True), slug)
        if not title:
            continue

        hour, minute = hm if hm else (0, 0)
        try:
            dt = datetime(int(year_s), int(month_s), int(day_s), hour, minute, tzinfo=TASHKENT_TZ)
        except ValueError:
            dt = None

        items.append(Item(title=title, url=full_url, date=dt, domain=domain, group=group))

    return items, None


ListingParser = Callable[[str, str, str, SourceGroup], "tuple[list[Item], str | None]"]

# One parser per site. Add a new entry here (and a fixture test) before adding
# category_urls for another source in config.py.
_PARSERS: dict[str, ListingParser] = {
    "kun.uz": _parse_kun_uz_page,
    "daryo.uz": _parse_daryo_uz_page,
}


async def _fetch_source_items(
    source: Source,
    *,
    http_client: httpx.AsyncClient | None = None,
    max_pages: int | None = None,
    pause_seconds: float = _PAGE_PAUSE_SECONDS,
) -> list[Item]:
    """Fetch and parse all category pages for a Source."""
    if not source.category_urls:
        return []

    pages_limit = max_pages if max_pages is not None else get_positive_env_int(
        "MAX_LISTING_PAGES", DEFAULT_MAX_LISTING_PAGES
    )

    parser = _PARSERS.get(source.domain)
    if parser is None:
        # No silent fallback to another site's parser: it would just find nothing.
        raise ListingUnavailableError(f"no listing parser for {source.domain}")

    own_client = http_client is None
    client = http_client or httpx.AsyncClient(
        timeout=_FETCH_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={"User-Agent": BOT_USER_AGENT},
    )

    collected: dict[str, Item] = {}
    try:
        for start_url in source.category_urls:
            current_url: str | None = start_url
            for page_idx in range(pages_limit):
                if not current_url:
                    break
                if page_idx > 0 and pause_seconds > 0:
                    await asyncio.sleep(pause_seconds)

                html = await _fetch_listing_html(client, current_url, source.domain)
                page_items, current_url = parser(html, current_url, source.domain, source.group)

                for item in page_items:
                    if item.url not in collected or len(item.title) > len(collected[item.url].title):
                        collected[item.url] = item
    finally:
        if own_client:
            await client.aclose()

    min_dt = datetime.min.replace(tzinfo=TASHKENT_TZ)
    return sorted(collected.values(), key=lambda it: it.date or min_dt, reverse=True)


async def get_category_items(
    source: Source,
    *,
    http_client: httpx.AsyncClient | None = None,
    max_pages: int | None = None,
    cache_minutes: int | None = None,
    pause_seconds: float = _PAGE_PAUSE_SECONDS,
) -> list[Item]:
    """Return cached or freshly fetched category Items sorted by date descending.

    Raises ListingUnavailableError when fetching fails and no stale cache is available.
    """
    if not source.category_urls:
        return []

    ttl_min = (
        cache_minutes
        if cache_minutes is not None
        else get_positive_env_int("LISTING_CACHE_MINUTES", DEFAULT_LISTING_CACHE_MINUTES)
    )
    ttl_seconds = ttl_min * 60
    now = time.monotonic()

    cached = _listing_cache.get(source.domain)
    if cached is not None and (now - cached[0]) < ttl_seconds:
        return cached[1]

    lock = _get_lock(source.domain)
    async with lock:
        now = time.monotonic()
        cached = _listing_cache.get(source.domain)
        if cached is not None and (now - cached[0]) < ttl_seconds:
            return cached[1]

        try:
            items = await _fetch_source_items(
                source,
                http_client=http_client,
                max_pages=max_pages,
                pause_seconds=pause_seconds,
            )
            _listing_cache[source.domain] = (time.monotonic(), items)
            return items
        except Exception as exc:
            if cached is not None:
                logger.warning(
                    "Using stale listing cache for %s (%s)",
                    source.domain,
                    type(exc).__name__,
                )
                return cached[1]
            logger.warning("listing_unavailable for %s (%s)", source.domain, type(exc).__name__)
            raise ListingUnavailableError("listing_unavailable") from exc


def find_matches(
    claim_normalized: str,
    items: list[Item],
    *,
    min_score: float = _MIN_MATCH_SCORE,
    limit: int = 5,
) -> list[tuple[Item, float]]:
    """Score listing items against normalized claim keywords and return top matches (>= 0.4)."""
    keywords = extract_keywords(claim_normalized, max_words=10)
    if not keywords:
        return []

    min_hits = 2 if len(keywords) >= 2 else 1
    matches: list[tuple[Item, float]] = []
    for item in items:
        slug_part = _slug_to_title(urlparse(item.url).path.rsplit("/", 1)[-1])
        tokens = re.sub(r"[^\w']+", " ", normalize_uz(f"{item.title} {slug_part}").lower()).split()
        token_set = {t.strip("'") for t in tokens if t.strip("'")}
        token_stems = {uz_stem(t) for t in token_set if len(t) >= 3}
        hits = 0
        for kw in keywords:
            kw_stem = uz_stem(kw)
            if kw in token_set or (len(kw_stem) >= 4 and kw_stem in token_stems):
                hits += 1
        score = hits / len(keywords)
        if hits >= min_hits and score >= min_score:
            matches.append((item, score))

    matches.sort(
        key=lambda pair: (
            -pair[1],
            -(pair[0].date.timestamp() if pair[0].date else 0.0),
        )
    )
    return matches[:limit]

