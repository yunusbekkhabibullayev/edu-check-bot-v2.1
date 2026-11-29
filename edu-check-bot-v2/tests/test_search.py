"""Tests for bot.search domain filtering and search orchestration."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from bot.listing import ListingUnavailableError
from bot.search import SearchResult, match_allowed_source, search_sources, to_uzbek_latin


def test_match_allowed_source_valid_and_www() -> None:
    """Valid domains, subdomains, and www. variants are accepted with correct group."""
    kun = match_allowed_source("https://kun.uz/news/2026/11/28/talim")
    assert kun is not None
    assert kun.domain == "kun.uz"
    assert kun.group == "media"

    www_kun = match_allowed_source("https://www.kun.uz/news/123")
    assert www_kun is not None
    assert www_kun.domain == "kun.uz"

    sub_lex = match_allowed_source("https://docs.lex.uz/acts/12345")
    assert sub_lex is not None
    assert sub_lex.domain == "lex.uz"
    assert sub_lex.group == "official"

    www_gov = match_allowed_source("https://www.gov.uz/oz/edu/news/1")
    assert www_gov is not None
    assert www_gov.domain == "gov.uz"
    assert www_gov.path_prefix == "/oz/edu"
    assert www_gov.group == "official"


def test_match_allowed_source_rejects_fake_domains() -> None:
    """Lookalike and suffix-spoofed domains are rejected."""
    assert match_allowed_source("https://kun.uz.fake.com/news/1") is None
    assert match_allowed_source("https://fakekun.uz/news/1") is None
    assert match_allowed_source("https://daryo.uz.evil.org/post") is None
    assert match_allowed_source("ftp://kun.uz/file") is None
    assert match_allowed_source("not-a-url") is None


def test_match_allowed_source_gov_uz_paths() -> None:
    """Only the edu, uzedu and uzbmb sections are accepted for gov.uz."""
    assert match_allowed_source("https://gov.uz/oz/edu") is not None
    assert match_allowed_source("https://gov.uz/OZ/EDU/news/1") is not None
    assert match_allowed_source("https://gov.uz/oz/uzedu/pages/info") is not None
    assert match_allowed_source("https://gov.uz/oz/uzbmb/news/10") is not None

    # gov.uz sections are accepted in every site language
    assert match_allowed_source("https://gov.uz/ru/edu/news/5") is not None
    assert match_allowed_source("https://gov.uz/uz/uzedu") is not None

    assert match_allowed_source("https://gov.uz/oz/sport") is None
    assert match_allowed_source("https://gov.uz/ru/sport") is None
    assert match_allowed_source("https://gov.uz/oz/education") is None
    assert match_allowed_source("https://gov.uz/oz/eduX") is None
    assert match_allowed_source("https://gov.uz/") is None


def test_search_sources_filters_and_deduplicates_without_network() -> None:
    """search_sources filters disallowed URLs, deduplicates, and converts Cyrillic."""
    fake_rows = [
        {
            "title": "Rasmiy xabar",
            "href": "https://gov.uz/oz/uzedu/news/1",
            "body": "Maktab ta'limi haqida.",
        },
        {
            "title": "Dublikat www",
            "href": "https://www.gov.uz/oz/uzedu/news/1/",
            "body": "Takroriy natija.",
        },
        {
            "title": "Soxta sayt",
            "href": "https://kun.uz.fake.com/1",
            "body": "Soxta xabar.",
        },
        {
            "title": "Ruxsat etilmagan gov.uz bo'limi",
            "href": "https://gov.uz/oz/transport/1",
            "body": "Boshqa vazirlik.",
        },
        {
            "title": "Kun.uz xabari",
            "href": "https://kun.uz/news/talim",
            "body": "OAV xabari.",
        },
    ]

    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", side_effect=None, return_value=fake_rows) as mock_ddgs,
    ):
        results = asyncio.run(
            search_sources("Мактаб таълими янгилиги", max_results_per_query=5, pause_seconds=0.0)
        )

    # Only one relevant result, so all 3 variants run: 6 + 6 + 6 media = 18 calls.
    assert mock_ddgs.call_count == 18
    first_query = mock_ddgs.call_args_list[0].args[0]
    assert "Maktab ta'limi yangiligi" in first_query

    # Kun.uz had 0% relevance to "Maktab ta'limi yangiligi", so only gov.uz passes relevance filter.
    assert len(results) == 1
    assert results[0] == SearchResult(
        title="Rasmiy xabar",
        url="https://gov.uz/oz/uzedu/news/1",
        snippet="Maktab ta'limi haqida.",
        domain="gov.uz",
        group="official",
        source_name="Maktabgacha va maktab ta'limi vazirligi",
        tier=1,
    )


def test_to_uzbek_latin() -> None:
    """Cyrillic Uzbek text is transliterated to Latin."""
    assert to_uzbek_latin("Ўзбекистон таълим вазирлиги") == "O'zbekiston ta'lim vazirligi"


def test_search_continues_when_first_variant_is_irrelevant() -> None:
    """If variant (a) returns only irrelevant results, variants (b) and (c) still run."""
    seen_queries: list[str] = []

    def fake_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
        seen_queries.append(query)
        call_idx = len(seen_queries)
        if call_idx <= 6:
            # Variant (a) returns 7 irrelevant lex.uz results.
            return [
                {"title": f"Umumiy hujjat {i}", "href": f"https://lex.uz/docs/{i}", "body": "Boshqa mavzu."}
                for i in range(1, 8)
            ]
        if call_idx == 13:
            # Variant (c) media query returns the real kun.uz article.
            return [
                {
                    "title": "Ayrim ta'lim muassasalari xodimlariga mehnat staji uchun ustamalar belgilandi",
                    "href": "https://kun.uz/news/ustama",
                    "body": "Mehnat staji uchun ustamalar belgilandi.",
                }
            ]
        return []

    stats: dict = {}
    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", side_effect=fake_ddgs),
    ):
        results = asyncio.run(
            search_sources(
                "Ayrim ta'lim muassasalari xodimlariga mehnat staji uçun ustamalar belgilandi",
                debug_stats=stats,
                pause_seconds=0.0,
            )
        )

    assert stats["variants_tried"] == ["a_full", "b_keywords", "c_media"]
    assert len(seen_queries) == 18
    assert len(results) == 1
    assert results[0].domain == "kun.uz"


def test_search_drops_low_relevance_and_balances_groups() -> None:
    """Low-score (<0.30) items are dropped and top-6 includes both official and media."""
    fake_rows = [
        {"title": "Maktab ta'limi ustama qarori", "href": f"https://gov.uz/oz/edu/{i}", "body": "Maktab ta'limi ustama."}
        for i in range(1, 8)
    ] + [
        {"title": "Maktab ta'limi ustama xabari", "href": "https://kun.uz/news/1", "body": "Maktab ta'limi ustama."},
        {"title": "Futbol o'yini natijasi", "href": "https://daryo.uz/sport/1", "body": "Sport yangiligi."},
    ]

    stats: dict = {}
    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", return_value=fake_rows),
    ):
        results = asyncio.run(
            search_sources("Maktab ta'limi ustama", debug_stats=stats, pause_seconds=0.0)
        )

    assert len(results) == 3  # max 2 from gov.uz + 1 from kun.uz
    assert sum(r.domain == "gov.uz" for r in results) == 2
    groups = {r.group for r in results}
    assert "official" in groups
    assert "media" in groups
    assert all(r.domain != "daryo.uz" for r in results)



def test_search_stops_early_when_enough_relevant_results() -> None:
    """Variant (a) already gives >= 4 relevant candidates, so (b) and (c) are skipped."""
    rows = [
        {"title": f"Maktab ta'limi ustama {i}", "href": f"https://gov.uz/oz/edu/{i}", "body": "Maktab ta'limi ustama."}
        for i in range(1, 6)
    ]
    stats: dict = {}
    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", return_value=rows) as mock_ddgs,
    ):
        asyncio.run(search_sources("Maktab ta'limi ustama", debug_stats=stats, pause_seconds=0.0))
    assert stats["variants_tried"] == ["a_full"]
    assert mock_ddgs.call_count == 6


def test_slow_listing_does_not_starve_ddg() -> None:
    """A listing that hangs is cut by its own budget and its source falls back to DDG."""

    async def slow_listing(source, **kwargs):
        await asyncio.sleep(10)

    seen: list[str] = []

    def fake_ddgs(query: str, max_results: int):
        seen.append(query)
        return []

    stats: dict = {}
    with (
        patch("bot.search.get_category_items", side_effect=slow_listing),
        patch("bot.search._sync_ddgs_search", side_effect=fake_ddgs),
    ):
        asyncio.run(
            search_sources(
                "Maktab ta'limi ustama", debug_stats=stats, pause_seconds=0.0,
                listing_budget_seconds=0.05,
            )
        )
    assert sorted(stats["listing_unavailable"]) == ["daryo.uz", "kun.uz"]
    assert any("site:kun.uz" in q for q in seen)


def test_semantic_queries_find_and_keep_synonym_sources() -> None:
    """Semantic query variants allow matching official terminology when raw keywords differ."""
    rows = [
        {
            "title": "OTMlarda to'lov-kontrakt mablag'larini taqsimlash tartibi",
            "href": "https://gov.uz/oz/edu/news/99",
            "body": "Oliygoh o'quvchilari to'lov-kontrakt summasini teng taqsimlab to'lashi belgilandi.",
        }
    ]
    stats: dict = {}
    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", return_value=rows),
    ):
        results = asyncio.run(
            search_sources(
                "Talabalar kontraktni 4 bo'lib to'lashi mumkin",
                semantic_queries=["OTMlarda to'lov-kontrakt summasini teng taqsimlab to'lash"],
                debug_stats=stats,
                pause_seconds=0.0,
            )
        )
    assert "b_semantic" in stats["variants_tried"]
    assert len(results) == 1
    assert results[0].url == "https://gov.uz/oz/edu/news/99"


def test_wikipedia_search_returns_encyclopedia_results() -> None:
    import httpx
    from bot.search import search_wikipedia

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "index": 1,
                            "title": "O'zbekistonda oliy ta'lim",
                            "fullurl": "https://uz.wikipedia.org/wiki/O%27zbekistonda_oliy_ta%27lim",
                            "extract": "O'zbekistonda oliy ta'lim tizimi bakalavriat va magistraturadan iborat.",
                        }
                    ]
                }
            },
            request=request,
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await search_wikipedia("O'zbekistonda oliy ta'lim", http_client=client)

    results = asyncio.run(_run())
    assert len(results) == 1
    assert results[0].group == "encyclopedia"
    assert results[0].tier == 5
    assert "bakalavriat" in (results[0].page_text or "")


def test_open_web_filters_commercial_and_classifies_sources() -> None:
    rows = [
        {"title": "Kontrakt sotib olish", "href": "https://uzum.uz/product/kontrakt", "body": "Kontrakt to'lovi"},
        {"title": "Spot.uz ta'lim yangiligi", "href": "https://spot.uz/oz/2026/talim-kontrakt", "body": "Talabalar kontrakti haqida."},
        {"title": "Blog maqola", "href": "https://example.org/talim-kontrakt", "body": "Talabalar kontrakti haqida."},
    ]
    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", return_value=rows),
    ):
        results = asyncio.run(
            search_sources(
                "Talabalar kontrakti haqida",
                include_open_web=True,
                include_wikipedia=False,
                pause_seconds=0.0,
            )
        )
    urls = [r.url for r in results]
    assert "https://uzum.uz/product/kontrakt" not in urls
    assert "https://spot.uz/oz/2026/talim-kontrakt" in urls
    assert "https://example.org/talim-kontrakt" in urls
    spot = next(r for r in results if r.domain == "spot.uz")
    assert spot.group == "media" and spot.tier == 4


def test_tier_based_min_score_allows_official_with_lower_overlap() -> None:
    from bot.search import min_score_for_tier

    assert min_score_for_tier(1) == 0.10
    assert min_score_for_tier(3) == 0.15
    assert min_score_for_tier(4) == 0.25
    assert min_score_for_tier(5) == 0.30

    # 1 of 5 keywords matches -> score 0.20: kept for Tier 1 official, dropped for Tier 5 web
    rows = [
        {"title": "Kontrakt", "href": "https://gov.uz/oz/edu/1", "body": "Qaror"},
        {"title": "Kontrakt", "href": "https://example.org/post/1", "body": "Maqola"},
    ]
    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", return_value=rows),
    ):
        results = asyncio.run(
            search_sources(
                "Talaba kontrakt muddatida tolamasa chetlashtiriladi",
                include_open_web=True,
                include_wikipedia=False,
                pause_seconds=0.0,
            )
        )
    domains = [r.domain for r in results]
    assert "gov.uz" in domains
    assert "example.org" not in domains


def test_d_open_web_uses_apostrophe_variants_and_handles_group_timeout() -> None:
    seen_queries: list[str] = []

    def fake_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
        seen_queries.append(query)
        if "site:" in query:
            raise TimeoutError("ddg timeout")
        return [
            {"title": "Ta'lim to'lovi haqida", "href": "https://oliygoh.uz/post/1", "body": "Ta'lim to'lovi."}
        ]

    with (
        patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")),
        patch("bot.search._sync_ddgs_search", side_effect=fake_ddgs),
    ):
        results = asyncio.run(
            search_sources(
                "Ta'lim to'lovi",
                include_open_web=True,
                include_wikipedia=False,
                pause_seconds=0.0,
            )
        )
    assert any("'" in q for q in seen_queries)
    assert any("Talim" in q for q in seen_queries)
    assert len(results) == 1
    assert results[0].url == "https://oliygoh.uz/post/1"
