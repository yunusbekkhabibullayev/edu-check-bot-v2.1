"""Search across the 15 allowed sources with strict domain filtering.

Order of work for one claim:
  1. category listings (kun.uz / daryo.uz ta'lim bo'limlari) with their own time budget;
  2. DuckDuckGo `site:` queries for the remaining sources in up to 3 variants,
     stopping early once enough relevant candidates are found;
  3. relevance scoring, tier-aware ranking and group balancing.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import urlparse

from ddgs import DDGS
import httpx

import os

from bot.backends import DuckDuckGoBackend, GeminiGroundingBackend, RawResult, SearchBackend
from bot.config import (
    ALLOWED_SOURCES,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROUNDING_MAX_QUERIES_PER_CHECK,
    DEFAULT_MAX_PER_DOMAIN,
    DEFAULT_MAX_SELECTED_RESULTS,
    MIN_SCORE_BY_TIER,
    Source,
    SourceGroup,
    get_env_bool,
    get_positive_env_int,
    get_search_backends,
)
from bot.credibility import classify_open_source, is_commercial_or_marketplace, is_social_media
from bot.listing import ListingUnavailableError, find_matches, get_category_items
from bot.netsafe import normalized_host
from bot.textnorm import extract_keywords, normalize_uz, query_variants, uz_stem

logger = logging.getLogger(__name__)

_SEARCH_TIMEOUT_SECONDS = 15.0
_TOTAL_SEARCH_BUDGET_SECONDS = 35.0
_LISTING_BUDGET_SECONDS = 12.0
_VARIANT_PAUSE_SECONDS = 1.0
_DDGS_TIMEOUT_SECONDS = 10
_MAX_RETRIES = 1
_GROUP_SIZE = 4
_DDG_CONCURRENCY = 3
MIN_RELEVANCE_SCORE = 0.30
MAX_SELECTED_RESULTS = DEFAULT_MAX_SELECTED_RESULTS
MAX_PER_DOMAIN = DEFAULT_MAX_PER_DOMAIN
_ENOUGH_RELEVANT = 4
# Grounding hits come with a domain-only title and no snippet, so keyword overlap is
# meaningless for them. Google already judged them relevant: give them a neutral prior
# instead of dropping them; real relevance is checked later on the fetched page text.
GROUNDING_BACKEND = "gemini_grounding"
GROUNDING_PRIOR_SCORE = 0.5

_GOV_LANG_RE = re.compile(r"^/(oz|uz|ru|en)(/.*)?$")


@dataclass(frozen=True)
class SearchResult:
    """A validated search result from an allowed or open-web source."""

    title: str
    url: str
    snippet: str
    domain: str
    group: SourceGroup
    source_name: str = ""
    tier: int = 5
    published: date | None = None
    author: str = ""
    page_text: str | None = None
    # which discovery backend found it ("gemini_grounding", "ddg", ...); not part of identity
    backend: str = field(default="", compare=False)


def to_uzbek_latin(text: str) -> str:
    """Normalize Uzbek Cyrillic and new-alphabet Latin to standard Uzbek Latin."""
    return normalize_uz(text)


def min_score_for_tier(tier: int, override: float | None = None) -> float:
    """Return the minimum relevance threshold for a source tier."""
    if override is not None:
        return override
    return MIN_SCORE_BY_TIER.get(tier, MIN_RELEVANCE_SCORE)


def compute_relevance_score(claim: str, title: str, snippet: str) -> float:
    """Keyword overlap ratio (0.0..1.0) between claim and result text using uz_stem."""
    keywords = extract_keywords(claim, max_words=10)
    if not keywords:
        return 0.0
    tokens = re.sub(r"[^\w']+", " ", normalize_uz(f"{title} {snippet}").lower()).split()
    if not tokens:
        return 0.0
    token_set = {t.strip("'") for t in tokens if t.strip("'")}
    token_stems = {uz_stem(t) for t in token_set if len(t) >= 3}
    hits = 0
    for kw in keywords:
        kw_stem = uz_stem(kw)
        if kw in token_set or (len(kw_stem) >= 4 and kw_stem in token_stems):
            hits += 1
    return hits / len(keywords)


def compute_semantic_relevance(
    claim: str, title: str, snippet: str, semantic_queries: Sequence[str] = ()
) -> float:
    """Best relevance score across the claim and its semantic query variants."""
    best = compute_relevance_score(claim, title, snippet)
    for query in semantic_queries:
        score = compute_relevance_score(query, title, snippet)
        if score > best:
            best = score
    return best


def effective_relevance(
    claim: str, res: SearchResult, semantic_queries: Sequence[str] = ()
) -> float:
    """Relevance used for filtering/ranking; grounding hits never fall below the prior."""
    score = compute_semantic_relevance(claim, res.title, res.snippet, semantic_queries)
    if res.backend == GROUNDING_BACKEND:
        return max(score, GROUNDING_PRIOR_SCORE)
    return score


def _path_matches(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/").lower()
    return path == prefix or path.startswith(f"{prefix}/")


def match_allowed_source(url: str) -> Source | None:
    """Return the matching Source if url belongs strictly to ALLOWED_SOURCES, else None.

    gov.uz sections are accepted in any site language (/oz/, /uz/, /ru/, /en/).
    """
    host = normalized_host(url)
    if host is None:
        return None
    path = (urlparse(url.strip()).path or "/").lower()

    for source in ALLOWED_SOURCES:
        domain = source.domain.lower()
        if not (host == domain or host.endswith(f".{domain}")):
            continue
        if source.path_prefix is None:
            return source
        if _path_matches(path, source.path_prefix):
            return source
        # language-agnostic match for gov.uz/<lang>/<section>
        prefix_match = _GOV_LANG_RE.match(source.path_prefix.lower())
        path_match = _GOV_LANG_RE.match(path)
        if prefix_match and path_match and prefix_match.group(2):
            if _path_matches(path_match.group(2) or "/", prefix_match.group(2)):
                return source
    return None


def _normalize_url_key(url: str) -> str:
    """Normalize a URL for duplicate detection."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/") or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def _build_site_groups(
    sources: tuple[Source, ...] = ALLOWED_SOURCES,
    group_size: int = _GROUP_SIZE,
) -> list[list[Source]]:
    """Split sources into groups for OR-combined site: queries."""
    return [list(sources[i : i + group_size]) for i in range(0, len(sources), group_size)]


def _site_clause(src: Source) -> str:
    target = f"{src.domain}{src.path_prefix}" if src.path_prefix else src.domain
    return f"site:{target}"


def _format_group_query(sources: list[Source], query_text: str) -> str:
    site_clauses = [_site_clause(src) for src in sources]
    trimmed = " ".join(query_text.split())[:200]
    return f"({' OR '.join(site_clauses)}) {trimmed}".strip()


def _sync_ddgs_search(query: str, max_results: int) -> list[dict[str, str]]:
    """Blocking DuckDuckGo text search."""
    with DDGS(timeout=_DDGS_TIMEOUT_SECONDS) as ddgs:
        results = ddgs.text(query, max_results=max_results)
    return list(results or [])


async def _search_with_retry(query: str, max_results: int) -> list[dict[str, str]]:
    """Run a DDGS query in a thread with timeout and one retry on real errors."""
    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_sync_ddgs_search, query, max_results),
                timeout=_SEARCH_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            if "no results found" in str(exc).lower():
                return []
            last_error = exc
            logger.warning("Search attempt %d failed (%s)", attempt + 1, type(exc).__name__)
    if last_error is not None:
        logger.warning("Giving up on search query after retry: %s", type(last_error).__name__)
    return []


def _make_result(
    source: Source,
    *,
    title: str,
    url: str,
    snippet: str,
    published: date | None = None,
    page_text: str | None = None,
    backend: str = "",
) -> SearchResult:
    return SearchResult(
        title=title,
        url=url,
        snippet=snippet,
        domain=source.domain,
        group=source.group,
        source_name=source.name,
        tier=source.tier,
        published=published,
        page_text=page_text,
        backend=backend,
    )


def _collect_raw_results(
    batches: list[list[RawResult]],
    results: list[SearchResult],
    seen_urls: set[str],
    *,
    allow_open_web: bool = False,
) -> tuple[int, int]:
    """Filter RawResult batches against ALLOWED_SOURCES / credibility and deduplicate."""
    raw_count = 0
    added = 0
    for batch in batches:
        for item in batch:
            raw_count += 1
            url = (item.url or "").strip()
            if not url:
                continue
            title = (item.title or "").strip()
            snippet = (item.snippet or "").strip()
            if is_social_media(url):
                continue
            source = match_allowed_source(url)
            if source is None:
                if not allow_open_web or is_commercial_or_marketplace(url, title=title):
                    continue
                source = classify_open_source(url)
                if source is None:
                    continue
            url_key = _normalize_url_key(url)
            if url_key in seen_urls:
                continue
            seen_urls.add(url_key)
            results.append(
                _make_result(
                    source,
                    title=title,
                    url=url,
                    snippet=snippet,
                    backend=item.source_backend,
                )
            )
            added += 1
    return raw_count, added


def _collect_valid_results(
    batches: list[list[dict[str, str]]],
    results: list[SearchResult],
    seen_urls: set[str],
    *,
    allow_open_web: bool = False,
) -> tuple[int, int]:
    """Filter raw dict batches against ALLOWED_SOURCES (or open-web credibility) and deduplicate."""
    raw_batches = [
        [
            RawResult(
                url=(item.get("href") or item.get("url") or "").strip(),
                title=(item.get("title") or "").strip(),
                snippet=(item.get("body") or item.get("snippet") or "").strip(),
                source_backend="ddg",
            )
            for item in batch
        ]
        for batch in batches
    ]
    return _collect_raw_results(raw_batches, results, seen_urls, allow_open_web=allow_open_web)


def _select_top_balanced(
    claim: str,
    candidates: list[SearchResult],
    *,
    min_score: float | None = None,
    max_results: int | None = None,
    max_per_domain: int = MAX_PER_DOMAIN,
    debug_stats: dict[str, Any] | None = None,
    semantic_queries: Sequence[str] = (),
) -> list[SearchResult]:
    """Score with tier thresholds, diversify (max per domain), rank and balance groups."""
    cap = max_results if max_results is not None else get_positive_env_int(
        "MAX_SELECTED_RESULTS", MAX_SELECTED_RESULTS
    )
    scored: list[tuple[float, SearchResult]] = []
    dropped_low: list[dict[str, Any]] = []

    for res in candidates:
        threshold = min_score_for_tier(res.tier, min_score)
        score = effective_relevance(claim, res, semantic_queries)
        if score < threshold:
            dropped_low.append(
                {
                    "domain": res.domain,
                    "group": res.group,
                    "url": res.url,
                    "score": score,
                    "kept": False,
                    "reason": f"past ball ({score:.2f} < {threshold:.2f})",
                }
            )
        else:
            scored.append((score, res))

    scored.sort(key=lambda pair: (-pair[0], pair[1].tier))
    selected: list[tuple[float, SearchResult]] = []
    overflow: list[tuple[float, SearchResult]] = []
    domain_counts: dict[str, int] = {}

    for pair in scored:
        dom = pair[1].domain
        if len(selected) < cap and domain_counts.get(dom, 0) < max_per_domain:
            selected.append(pair)
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
        else:
            overflow.append(pair)

    # Make sure both an official and a media source are represented when available.
    for wanted in ("official", "media"):
        if selected and overflow and not any(r.group == wanted for _, r in selected):
            alt = next(
                (p for p in overflow if p[1].group == wanted and domain_counts.get(p[1].domain, 0) < max_per_domain),
                None,
            )
            if alt is None:
                continue
            for idx in range(len(selected) - 1, -1, -1):
                if selected[idx][1].group != wanted:
                    overflow.remove(alt)
                    old_dom = selected[idx][1].domain
                    domain_counts[old_dom] = max(0, domain_counts.get(old_dom, 1) - 1)
                    selected[idx] = alt
                    domain_counts[alt[1].domain] = domain_counts.get(alt[1].domain, 0) + 1
                    break

    selected_urls = {r.url for _, r in selected}
    if debug_stats is not None:
        rows: list[dict[str, Any]] = []
        for score, res in scored:
            kept = res.url in selected_urls
            rows.append(
                {
                    "domain": res.domain,
                    "group": res.group,
                    "tier": res.tier,
                    "url": res.url,
                    "score": score,
                    "kept": kept,
                    "reason": "qoldi" if kept else "limit/diversifikatsiya chegarasidan tashqarida",
                }
            )
        rows.extend(dropped_low)
        debug_stats["scored_items"] = rows

    selected.sort(key=lambda pair: (-pair[0], pair[1].tier))
    return [res for _, res in selected]


async def _search_listing_sources(
    listing_sources: tuple[Source, ...],
    normalized_claim: str,
    candidates: list[SearchResult],
    seen_urls: set[str],
    debug_stats: dict[str, Any] | None,
    budget_seconds: float,
    semantic_queries: Sequence[str] = (),
) -> list[Source]:
    """Fetch category listings; return the sources that must fall back to DDG."""
    if not listing_sources:
        return []

    try:
        outcomes = await asyncio.wait_for(
            asyncio.gather(
                *(get_category_items(src) for src in listing_sources), return_exceptions=True
            ),
            timeout=budget_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning("Listing fetch exceeded %.0fs budget", budget_seconds)
        outcomes = [ListingUnavailableError("timeout")] * len(listing_sources)

    unavailable: list[Source] = []
    for src, outcome in zip(listing_sources, outcomes):
        if isinstance(outcome, BaseException):
            unavailable.append(src)
            if debug_stats is not None:
                debug_stats["listing_unavailable"].append(src.domain)
            continue

        items = outcome
        best_by_url: dict[str, tuple[Any, float]] = {}
        for query in [normalized_claim, *semantic_queries]:
            for item, score in find_matches(query, items):
                prev = best_by_url.get(item.url)
                if prev is None or score > prev[1]:
                    best_by_url[item.url] = (item, score)
        matches = sorted(best_by_url.values(), key=lambda pair: -pair[1])

        if debug_stats is not None:
            dated = [it.date for it in items if it.date is not None]
            debug_stats["listings"].append(
                {
                    "domain": src.domain,
                    "total_items": len(items),
                    "oldest": min(dated).isoformat() if dated else None,
                    "newest": max(dated).isoformat() if dated else None,
                    "matches": [
                        {"title": it.title, "url": it.url, "score": score} for it, score in matches
                    ],
                }
            )

        for item, _score in matches:
            source = match_allowed_source(item.url)
            if source is None:
                continue
            url_key = _normalize_url_key(item.url)
            if url_key in seen_urls:
                continue
            seen_urls.add(url_key)
            candidates.append(
                _make_result(
                    source,
                    title=item.title,
                    url=item.url,
                    snippet=item.title,
                    published=item.date.date() if item.date else None,
                )
            )

    return unavailable


def _count_relevant(
    claim: str, candidates: list[SearchResult], semantic_queries: Sequence[str] = ()
) -> int:
    return sum(
        1
        for c in candidates
        if effective_relevance(claim, c, semantic_queries) >= min_score_for_tier(c.tier)
    )


_WIKI_LIMIT = 3
_WIKI_CHARS = 3000
_WIKI_USER_AGENT = "edu-check-bot/2.0 (+https://t.me/checkedubot)"
_WIKI_SOURCE = Source(name="Wikipedia", domain="wikipedia.org", group="encyclopedia", tier=5)


async def search_wikipedia(
    query: str,
    *,
    langs: tuple[str, ...] = ("uz", "en"),
    http_client: httpx.AsyncClient | None = None,
) -> list[SearchResult]:
    """Search Wikipedia API (uz, then en) for encyclopedic context."""
    keywords = extract_keywords(query, max_words=5)
    wiki_query = " ".join(keywords) if keywords else normalize_uz(query)
    if not wiki_query:
        return []

    async def _fetch_lang(client: httpx.AsyncClient, lang: str) -> list[SearchResult]:
        try:
            resp = await client.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "formatversion": 2,
                    "generator": "search",
                    "gsrsearch": wiki_query,
                    "gsrlimit": _WIKI_LIMIT,
                    "prop": "extracts|info",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": _WIKI_CHARS,
                    "inprop": "url",
                },
            )
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", [])
        except Exception as exc:
            logger.debug("Wikipedia search (%s) failed: %s", lang, type(exc).__name__)
            return []

        out: list[SearchResult] = []
        for page in sorted(pages, key=lambda p: p.get("index", 0)):
            extract = (page.get("extract") or "").strip()
            url = (page.get("fullurl") or "").strip()
            title = (page.get("title") or "").strip()
            if not extract or not url:
                continue
            out.append(
                _make_result(
                    _WIKI_SOURCE,
                    title=title,
                    url=url,
                    snippet=extract[:400],
                    page_text=extract[:_WIKI_CHARS],
                )
            )
        return out

    if http_client is not None:
        for lang in langs:
            found = await _fetch_lang(http_client, lang)
            if found:
                return found
        return []

    async with httpx.AsyncClient(
        timeout=6.0, headers={"User-Agent": _WIKI_USER_AGENT}
    ) as client:
        for lang in langs:
            found = await _fetch_lang(client, lang)
            if found:
                return found
    return []


def _default_backends(names: Sequence[str]) -> list[SearchBackend]:
    """Build SearchBackend instances from configured names."""
    out: list[SearchBackend] = []
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    for name in names:
        if name == "gemini_grounding" and api_key:
            out.append(GeminiGroundingBackend(api_key=api_key, model=model))
        elif name == "ddg":
            out.append(DuckDuckGoBackend(search_fn=lambda q, m: _sync_ddgs_search(q, m)))
    if not out:
        out.append(DuckDuckGoBackend(search_fn=lambda q, m: _sync_ddgs_search(q, m)))
    return out


async def _run_grounding_backend(
    backend: SearchBackend,
    queries: list[str],
    limit: int,
    candidates: list[SearchResult],
    seen_urls: set[str],
    debug_stats: dict[str, Any] | None,
) -> None:
    """Run a grounding discovery backend on up to `queries`, absorbing errors."""
    if not queries:
        return
    if debug_stats is not None:
        debug_stats["grounding_calls"] = debug_stats.get("grounding_calls", 0) + len(queries)
    raw_batches = await asyncio.gather(
        *(backend.search(q, limit) for q in queries),
        return_exceptions=True,
    )
    batches = [b for b in raw_batches if isinstance(b, list)]
    raw_count, added = _collect_raw_results(batches, candidates, seen_urls, allow_open_web=True)
    if debug_stats is not None:
        debug_stats["variants_tried"].append(backend.name)
        debug_stats["per_variant"].append(
            {"variant": backend.name, "raw_count": raw_count, "added": added}
        )
        debug_stats["raw_count"] += raw_count
        debug_stats["accepted_count"] = len(candidates)


async def search_sources(
    claim: str,
    *,
    semantic_queries: Sequence[str] = (),
    max_results_per_query: int | None = None,
    debug_stats: dict[str, Any] | None = None,
    pause_seconds: float = _VARIANT_PAUSE_SECONDS,
    listing_budget_seconds: float = _LISTING_BUDGET_SECONDS,
    include_wikipedia: bool | None = None,
    include_open_web: bool | None = None,
    backends: Sequence[SearchBackend] | None = None,
    grounding_max_queries: int | None = None,
) -> list[SearchResult]:
    """Search category listings, configured discovery backends (grounding/DDG), and Wikipedia."""
    if not claim or not claim.strip():
        return []

    use_wiki = (
        get_env_bool("ENABLE_WIKIPEDIA_SEARCH", True)
        if include_wikipedia is None
        else include_wikipedia
    )
    use_open_web = (
        get_env_bool("ENABLE_OPEN_WEB_SEARCH", True)
        if include_open_web is None
        else include_open_web
    )

    limit = max_results_per_query or get_positive_env_int("MAX_RESULTS_PER_QUERY", 8)
    grounding_cap = grounding_max_queries or get_positive_env_int(
        "GROUNDING_MAX_QUERIES_PER_CHECK", DEFAULT_GROUNDING_MAX_QUERIES_PER_CHECK
    )
    active_backends = list(backends) if backends is not None else _default_backends(get_search_backends())

    normalized_claim = normalize_uz(claim)
    norm_semantic = tuple(
        q for q in (normalize_uz(s) for s in semantic_queries) if q and q != normalized_claim
    )
    keywords = extract_keywords(normalized_claim, max_words=6)
    keyword_query = " ".join(keywords) if keywords else normalized_claim

    listing_sources = tuple(src for src in ALLOWED_SOURCES if src.category_urls)
    ddg_sources = tuple(src for src in ALLOWED_SOURCES if not src.category_urls)

    candidates: list[SearchResult] = []
    seen_urls: set[str] = set()

    if debug_stats is not None:
        debug_stats.update(
            variants_tried=[],
            per_variant=[],
            raw_count=0,
            accepted_count=0,
            scored_items=[],
            listings=[],
            listing_unavailable=[],
            grounding_calls=0,
        )

    unavailable_sources = await _search_listing_sources(
        listing_sources, normalized_claim, candidates, seen_urls, debug_stats,
        listing_budget_seconds, norm_semantic,
    )

    async def _run_ddg_stages(ddg_backend: SearchBackend | None = None) -> None:
        deadline = time.monotonic() + _TOTAL_SEARCH_BUDGET_SECONDS
        active_ddg_sources = ddg_sources + tuple(unavailable_sources)
        groups = _build_site_groups(active_ddg_sources)
        ddg_media_sources = [src for src in active_ddg_sources if src.group == "media"]

        variant_queries: list[tuple[str, list[str], bool]] = []
        if use_open_web:
            open_base = [normalized_claim, *norm_semantic[:2], keyword_query]
            open_queries = list(
                dict.fromkeys(
                    v[:120]
                    for q in open_base
                    if q and q.strip()
                    for v in query_variants(q)
                )
            )[:6]
            variant_queries.append(("d_open_web", open_queries, True))

        variant_queries.append(
            ("a_full", [_format_group_query(group, normalized_claim) for group in groups], False)
        )
        if norm_semantic:
            variant_queries.append(
                (
                    "b_semantic",
                    [_format_group_query(group, norm_semantic[0]) for group in groups],
                    False,
                )
            )
        variant_queries.extend([
            ("b_keywords", [_format_group_query(group, keyword_query) for group in groups], False),
            ("c_media", [f"{_site_clause(src)} {keyword_query}".strip() for src in ddg_media_sources], False),
        ])

        ddg_sem = asyncio.Semaphore(_DDG_CONCURRENCY)

        async def _bounded_search(query: str, per_query_limit: int) -> list[RawResult]:
            async with ddg_sem:
                if ddg_backend is not None:
                    return await ddg_backend.search(query, per_query_limit)
                rows = await _search_with_retry(query, per_query_limit)
                return [
                    RawResult(
                        url=(item.get("href") or item.get("url") or "").strip(),
                        title=(item.get("title") or "").strip(),
                        snippet=(item.get("body") or item.get("snippet") or "").strip(),
                        source_backend="ddg",
                    )
                    for item in rows
                ]

        for idx, (variant_name, queries, allow_open) in enumerate(variant_queries):
            if not queries:
                continue
            if (
                idx > 0
                and variant_name not in {"d_open_web", "a_full"}
                and _count_relevant(normalized_claim, candidates, norm_semantic) >= _ENOUGH_RELEVANT
            ):
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if idx > 0 and pause_seconds > 0:
                await asyncio.sleep(min(pause_seconds, remaining))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break

            try:
                raw_batches = await asyncio.wait_for(
                    asyncio.gather(
                        *(_bounded_search(q, limit) for q in queries),
                        return_exceptions=True,
                    ),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                logger.warning("Search variant %s timed out", variant_name)
                continue

            batches = [b for b in raw_batches if isinstance(b, list)]
            raw_count, added = _collect_raw_results(
                batches, candidates, seen_urls, allow_open_web=allow_open
            )
            if debug_stats is not None:
                debug_stats["variants_tried"].append(variant_name)
                debug_stats["per_variant"].append(
                    {"variant": variant_name, "raw_count": raw_count, "added": added}
                )
                debug_stats["raw_count"] += raw_count
                debug_stats["accepted_count"] = len(candidates)

    for b_idx, backend in enumerate(active_backends):
        if b_idx > 0 and _count_relevant(normalized_claim, candidates, norm_semantic) >= _ENOUGH_RELEVANT:
            break
        if backend.name == "ddg":
            await _run_ddg_stages(backend)
        else:
            g_queries = list(dict.fromkeys([normalized_claim, *norm_semantic]))[:grounding_cap]
            await _run_grounding_backend(
                backend, g_queries, limit, candidates, seen_urls, debug_stats
            )

    if use_wiki and _count_relevant(normalized_claim, candidates, norm_semantic) < _ENOUGH_RELEVANT:
        wiki_results = await search_wikipedia(norm_semantic[0] if norm_semantic else normalized_claim)
        for wr in wiki_results:
            url_key = _normalize_url_key(wr.url)
            if url_key not in seen_urls:
                seen_urls.add(url_key)
                candidates.append(wr)

    return _select_top_balanced(
        normalized_claim, candidates, debug_stats=debug_stats, semantic_queries=norm_semantic
    )
