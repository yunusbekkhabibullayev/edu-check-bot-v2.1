"""Offline tests for bot.listing and its integration with bot.search."""

from __future__ import annotations

import asyncio
import socket
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import bot.listing as listing
from bot.config import Source
from bot.listing import (
    ListingUnavailableError,
    _listing_cache,
    _listing_locks,
    find_matches,
    get_category_items,
)
from bot.search import search_sources

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "kun_uz_talim.html"


def _fake_public_dns(host: str, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]


def _reset_listing_state() -> None:
    _listing_cache.clear()
    _listing_locks.clear()


def test_kun_uz_parsing_cleaning_sorting_and_pagination() -> None:
    """Parses kun_uz_talim.html, cleans Foto:/timestamp, sorts newest-first, and stops at max_pages."""
    _reset_listing_state()
    page1_html = FIXTURE_PATH.read_text(encoding="utf-8")
    page2_html = """
    <html><body>
      <a href="/news/2026/11/01/maktablarda-yangi-darsliklar-tarqatildi-60001">
        09:00 / 01.11.2026 Maktablarda yangi darsliklar tarqatildi
      </a>
      <a href="/news/category/talim?next=2026-10-01T00%3A00%3A00.000Z">Ko'proq yangiliklar</a>
    </body></html>
    """
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        html = page2_html if "next=" in str(request.url) else page1_html
        return httpx.Response(200, text=html, headers={"Content-Type": "text/html"}, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    kun = Source(
        name="Kun.uz",
        domain="kun.uz",
        group="media",
        category_urls=("https://kun.uz/news/category/talim",),
    )

    with patch("bot.netsafe.socket.getaddrinfo", side_effect=_fake_public_dns):
        items = asyncio.run(
            get_category_items(kun, http_client=client, max_pages=2, pause_seconds=0.0)
        )

    assert len(requested_urls) == 2
    assert len(items) == 4
    # Sorted descending by date (pinned 2026-04-06 article is last, 2026-11-25 is first).
    dates = [it.date for it in items]
    assert dates == sorted(dates, reverse=True)
    assert items[0].date == datetime(2026, 11, 25, 14, 0, tzinfo=listing.TASHKENT_TZ)
    assert items[-1].date == datetime(2026, 4, 6, 10, 15, tzinfo=listing.TASHKENT_TZ)
    assert not items[0].title.startswith("Manba:")
    assert "Foto:" not in items[1].title


def test_listing_cache_and_concurrent_lock() -> None:
    """Concurrent get_category_items calls share a single HTTP fetch via cache + asyncio.Lock."""
    _reset_listing_state()
    page_html = FIXTURE_PATH.read_text(encoding="utf-8")
    fetch_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        fetch_count["n"] += 1
        return httpx.Response(200, text=page_html, headers={"Content-Type": "text/html"}, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    kun = Source(
        name="Kun.uz",
        domain="kun.uz",
        group="media",
        category_urls=("https://kun.uz/news/category/talim",),
    )

    async def run_concurrent() -> None:
        with patch("bot.netsafe.socket.getaddrinfo", side_effect=_fake_public_dns):
            res1, res2 = await asyncio.gather(
                get_category_items(kun, http_client=client, max_pages=1, pause_seconds=0.0),
                get_category_items(kun, http_client=client, max_pages=1, pause_seconds=0.0),
            )
            assert len(res1) == len(res2) == 3

    asyncio.run(run_concurrent())
    assert fetch_count["n"] == 1


def test_find_matches_normalizes_new_uzbek_alphabet() -> None:
    """Title with 'uçun' matches claim with 'uchun' via normalize_uz."""
    items = [
        listing.Item(
            title="Ayrim ta'lim muassasalari xodimlariga mehnat staji uçun ustamalar belgilandi",
            url="https://kun.uz/news/2026/11/17/ustamalar",
            date=datetime(2026, 11, 17, 19, 37, tzinfo=listing.TASHKENT_TZ),
            domain="kun.uz",
        ),
        listing.Item(
            title="Futbol bo'yicha terma jamoa o'yini",
            url="https://kun.uz/news/2026/11/17/futbol",
            date=datetime(2026, 11, 17, 12, 0, tzinfo=listing.TASHKENT_TZ),
            domain="kun.uz",
        ),
    ]

    matches = find_matches(
        "Ayrim ta'lim muassasalari xodimlariga mehnat staji uchun ustamalar belgilandi",
        items,
    )
    assert len(matches) == 1
    assert matches[0][0].domain == "kun.uz"
    assert matches[0][1] >= 0.9


def test_daryo_403_triggers_listing_unavailable_and_ddg_fallback() -> None:
    """When daryo.uz returns 403, listing_unavailable is raised and search_sources falls back to DDG."""
    _reset_listing_state()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Forbidden", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    daryo = Source(
        name="Daryo.uz",
        domain="daryo.uz",
        group="media",
        category_urls=("https://daryo.uz/category/talim/",),
    )

    with (
        patch("bot.netsafe.socket.getaddrinfo", side_effect=_fake_public_dns),
        pytest.raises(ListingUnavailableError),
    ):
        asyncio.run(get_category_items(daryo, http_client=client, max_pages=1, pause_seconds=0.0))

    # Verify search_sources falls back to DDG for daryo.uz when listing is unavailable,
    # while NOT sending DDG queries for kun.uz when kun.uz listing succeeds.
    kun_items = [
        listing.Item(
            title="Maktablarda ta'lim ustamalar belgilandi",
            url="https://kun.uz/news/2026/11/17/ustamalar",
            date=datetime(2026, 11, 17, tzinfo=listing.TASHKENT_TZ),
            domain="kun.uz",
        )
    ]

    async def fake_get_category(source: Source, **kwargs):
        if source.domain == "kun.uz":
            return kun_items
        raise ListingUnavailableError("listing_unavailable")

    seen_ddg_queries: list[str] = []

    def fake_ddgs(query: str, max_results: int):
        seen_ddg_queries.append(query)
        return []

    stats: dict = {}
    with (
        patch("bot.search.get_category_items", side_effect=fake_get_category),
        patch("bot.search._sync_ddgs_search", side_effect=fake_ddgs),
    ):
        results = asyncio.run(
            search_sources("Maktablarda ta'lim ustamalar", debug_stats=stats, pause_seconds=0.0)
        )

    assert stats["listing_unavailable"] == ["daryo.uz"]
    assert any("site:daryo.uz" in q for q in seen_ddg_queries)
    assert not any("site:kun.uz" in q for q in seen_ddg_queries)
    assert len(results) == 1
    assert results[0].domain == "kun.uz"



def test_source_without_parser_is_unavailable_instead_of_silently_empty() -> None:
    """Adding category_urls for a site with no parser must fail loudly (falls back to DDG)."""
    gazeta = Source(
        name="Gazeta.uz", domain="gazeta.uz", group="media",
        category_urls=("https://www.gazeta.uz/uz/education/",),
    )
    with pytest.raises(ListingUnavailableError):
        asyncio.run(get_category_items(gazeta, max_pages=1, pause_seconds=0.0))


def test_find_matches_uses_uz_stem() -> None:
    items = [
        listing.Item(
            title="Kontraktni to'lamagan talaba chetlashtirish tartibi",
            url="https://kun.uz/news/2026/11/20/kontrakt",
            date=datetime(2026, 11, 20, 12, 0, tzinfo=listing.TASHKENT_TZ),
            domain="kun.uz",
        )
    ]
    matches = find_matches("Kontrakt to'lamasa chetlashtiriladi", items)
    assert len(matches) == 1
    assert matches[0][1] >= 0.40


def test_find_matches_requires_at_least_two_hits_for_multi_word_query() -> None:
    items = [
        listing.Item(
            title="MDHdagi 1-raqamli oliygohda tahsil olish: Nazarbayev University O'zbekiston talabalari uchun imkoniyatlar",
            url="https://kun.uz/news/2026/11/02/nazarbayev",
            date=datetime(2026, 11, 2, 12, 0, tzinfo=listing.TASHKENT_TZ),
            domain="kun.uz",
        )
    ]
    assert find_matches("talabalar xakaton", items) == []
