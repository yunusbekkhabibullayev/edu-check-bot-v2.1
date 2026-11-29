"""Regression tests for the search-quality fixes (grounding filter, redirects, open-web fetch, passages)."""

from __future__ import annotations

import asyncio
from datetime import date
from unittest.mock import patch

import httpx

from bot.analyzer import _fetch_page, analyze
from bot.backends import RawResult, resolve_grounding_url
from bot.listing import ListingUnavailableError
from bot.passages import select_passages, split_sentences
from bot.search import SearchResult, search_sources
from bot.triage import StructuredClaim
from tests.conftest import FakeLLM, analysis_response

CLAIM = "Maktablarda qishki ta'til 28-dekabrdan boshlanadi"


# --- 1. grounding hits (domain-only title, no snippet) must not be dropped by keyword overlap


def test_grounding_hit_with_domain_only_title_survives_relevance_filter() -> None:
    class Grounding:
        name = "gemini_grounding"

        async def search(self, query: str, max_results: int) -> list[RawResult]:
            return [
                RawResult(
                    url="https://www.gazeta.uz/oz/2025/12/04/winter-break/",
                    title="gazeta.uz",
                    snippet="",
                    source_backend="gemini_grounding",
                ),
                RawResult(
                    url="https://anhor.uz/uzl/yangiliklar/maktablarda-qishki-tatil",
                    title="anhor.uz",
                    snippet="",
                    source_backend="gemini_grounding",
                ),
            ]

    with patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")):
        results = asyncio.run(
            search_sources(
                CLAIM,
                backends=[Grounding()],
                include_wikipedia=False,
                include_open_web=False,
                pause_seconds=0.0,
            )
        )
    urls = {r.url for r in results}
    assert "https://www.gazeta.uz/oz/2025/12/04/winter-break/" in urls
    assert "https://anhor.uz/uzl/yangiliklar/maktablarda-qishki-tatil" in urls
    assert all(r.backend == "gemini_grounding" for r in results)


def test_non_grounding_hit_with_no_overlap_is_still_filtered() -> None:
    class Ddg:
        name = "ddg"

        async def search(self, query: str, max_results: int) -> list[RawResult]:
            return [
                RawResult(
                    url="https://www.gazeta.uz/oz/2025/12/04/x/",
                    title="Avtomobil bozori",
                    snippet="Yangi mashinalar narxi",
                    source_backend="ddg",
                )
            ]

    with patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")):
        results = asyncio.run(
            search_sources(
                CLAIM,
                backends=[Ddg()],
                include_wikipedia=False,
                include_open_web=False,
                pause_seconds=0.0,
            )
        )
    assert results == []


# --- 2. redirect resolution must not drop a source because the real site answers 403


def test_resolve_grounding_url_does_not_request_final_site(fake_dns) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.host == "vertexaisearch.cloud.google.com":
            return httpx.Response(
                302, headers={"Location": "https://kun.uz/news/2025/12/04/1"}, request=request
            )
        return httpx.Response(403, request=request)  # bot-blocking news site

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    final = asyncio.run(
        resolve_grounding_url("https://vertexaisearch.cloud.google.com/r/1", http_client=client)
    )
    assert final == "https://kun.uz/news/2025/12/04/1"
    assert seen == ["https://vertexaisearch.cloud.google.com/r/1"]  # final site never requested


def test_resolve_grounding_url_rejects_redirector_without_redirect(fake_dns) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="ok", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    assert (
        asyncio.run(
            resolve_grounding_url("https://vertexaisearch.cloud.google.com/r/2", http_client=client)
        )
        is None
    )


# --- 3. open-web media / aggregator pages must actually be fetched (used to be empty text)


def test_fetch_page_fetches_open_web_media_and_aggregator(fake_dns) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><body><p>Qishki ta'til 28-dekabrdan boshlanadi.</p></body></html>",
            headers={"Content-Type": "text/html; charset=utf-8"},
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    media = SearchResult("anhor.uz", "https://anhor.uz/uzl/yangiliklar/x", "", "anhor.uz", "media")
    aggregator = SearchResult("infoedu.uz", "https://infoedu.uz/oliygohlar/x", "", "infoedu.uz", "aggregator")
    for res in (media, aggregator):
        page = asyncio.run(_fetch_page(client, res))
        assert "28-dekabrdan" in page.text, res.domain


def test_fetch_page_open_web_still_blocks_private_ip(fake_dns) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not be called
        raise AssertionError("private host must not be requested")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    res = SearchResult("t", "http://127.0.0.1/admin", "snip", "127.0.0.1", "web")
    assert asyncio.run(_fetch_page(client, res)).text == "snip"


# --- 4. passage selection keeps the relevant sentence from the middle of a long page


def _long_page(needle: str, position: int = 120) -> str:
    filler = [f"Boshqa yangilik raqami {i} butunlay boshqa mavzuda yozilgan jumla." for i in range(300)]
    filler.insert(position, needle)
    return " ".join(filler)


def test_select_passages_short_text_unchanged() -> None:
    assert select_passages("Qisqa matn.", CLAIM, max_chars=500) == "Qisqa matn."


def test_select_passages_keeps_relevant_sentence_from_middle() -> None:
    needle = "Umumiy o'rta ta'lim maktablarida qishki ta'til 28-dekabrdan boshlanib, 10-yanvargacha davom etadi."
    page = _long_page(needle)
    assert len(page) > 6000
    out = select_passages(page, CLAIM, max_chars=1500)
    assert needle in out
    assert len(out) <= 1500
    # a naive "first N chars" cut would have lost it
    assert needle not in page[:1500]


def test_select_passages_keeps_lead_and_original_order() -> None:
    lead = "Gazeta.uz, 4-dekabr 2025. Maktablarda qishki ta'til e'lon qilindi."
    needle = "Ta'til 28-dekabrdan boshlanadi."
    page = lead + " " + _long_page(needle, position=200)
    out = select_passages(page, CLAIM, max_chars=1200)
    assert out.startswith("Gazeta.uz, 4-dekabr 2025.")
    assert out.index("Gazeta.uz") < out.index(needle)


def test_select_passages_falls_back_when_scorer_fails() -> None:
    needle = "Qishki ta'til 28-dekabrdan boshlanadi."
    page = _long_page(needle)

    def bad_scorer(_sentences):
        raise RuntimeError("embedding service down")

    out = select_passages(page, CLAIM, max_chars=1200, scorer=bad_scorer)
    assert needle in out


def test_split_sentences_cuts_overlong_runs() -> None:
    text = "so'z " * 600
    parts = split_sentences(text)
    assert len(parts) > 1
    assert all(len(p) <= 500 for p in parts)


# --- 5. end to end: analyze() shows the LLM the middle-of-page evidence


def test_analyze_prompt_contains_evidence_from_middle_of_long_page(fake_dns) -> None:
    needle = "Maktablarda qishki ta'til 28-dekabrdan boshlanishi rasman e'lon qilindi."
    html = "<html><body><p>" + _long_page(needle) + "</p></body></html>"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=html, headers={"Content-Type": "text/html"}, request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    results = [SearchResult("Ta'til", "https://gov.uz/oz/uzedu/news/9", "", "gov.uz", "official")]
    llm = FakeLLM().queue("_AnalysisSchema", analysis_response([(1, "supports")]))
    structured = StructuredClaim(text=CLAIM)
    verdict, pages = asyncio.run(
        analyze(
            CLAIM,
            results,
            llm,
            structured_claim=structured,
            http_client=client,
            today=date(2025, 12, 10),
        )
    )
    prompt = llm.calls[0][2]
    assert "28-dekabrdan boshlanishi rasman e'lon qilindi" in prompt
    assert verdict.status == "confirmed"
