"""Tests for pluggable search backends, Gemini grounding, redirect SSRF checks, and fallback."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from bot.backends import DuckDuckGoBackend, GeminiGroundingBackend, RawResult, resolve_grounding_url
from bot.config import get_search_backends
from bot.listing import ListingUnavailableError
from bot.search import search_sources


def _redirect_client(mapping: dict[str, tuple[int, str | None]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        status, loc = mapping.get(str(request.url), (200, None))
        headers = {"Location": loc} if loc else {}
        return httpx.Response(status, headers=headers, request=request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_resolve_grounding_url_follows_public_redirect_and_blocks_ssrf(fake_dns) -> None:
    client = _redirect_client(
        {
            "https://vertexaisearch.cloud.google.com/r/1": (302, "https://oliygoh.uz/post/1"),
            "https://vertexaisearch.cloud.google.com/r/ssrf": (302, "http://127.0.0.1:8080/admin"),
            "https://vertexaisearch.cloud.google.com/r/meta": (302, "http://169.254.169.254/latest"),
        }
    )

    async def _run():
        ok = await resolve_grounding_url("https://vertexaisearch.cloud.google.com/r/1", http_client=client)
        bad1 = await resolve_grounding_url("https://vertexaisearch.cloud.google.com/r/ssrf", http_client=client)
        bad2 = await resolve_grounding_url("https://vertexaisearch.cloud.google.com/r/meta", http_client=client)
        return ok, bad1, bad2

    ok, bad1, bad2 = asyncio.run(_run())
    assert ok == "https://oliygoh.uz/post/1"
    assert bad1 is None
    assert bad2 is None


def test_gemini_grounding_extracts_resolved_urls_and_ignores_prose(fake_dns) -> None:
    client = _redirect_client(
        {"https://vertexaisearch.cloud.google.com/r/abc": (302, "https://gov.uz/oz/edu/news/1")}
    )
    fake_response = SimpleNamespace(
        text="Bu yerdagi matn dalil sifatida olinmasligi kerak!",
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(
                            web=SimpleNamespace(
                                uri="https://vertexaisearch.cloud.google.com/r/abc",
                                title="Rasmiy xabar",
                            )
                        )
                    ]
                )
            )
        ],
    )
    backend = GeminiGroundingBackend("fake-key", http_client=client)

    async def _fake_call(query: str):
        return fake_response

    with patch.object(backend, "_call_grounding", side_effect=_fake_call):
        results = asyncio.run(backend.search("kontrakt", 5))

    assert len(results) == 1
    assert results[0] == RawResult(
        url="https://gov.uz/oz/edu/news/1",
        title="Rasmiy xabar",
        snippet="",
        source_backend="gemini_grounding",
    )


def test_search_sources_falls_back_from_failing_grounding_to_ddg_and_drops_social() -> None:
    class FailingGrounding:
        name = "gemini_grounding"

        async def search(self, query: str, max_results: int) -> list[RawResult]:
            raise RuntimeError("quota exceeded")

    def fake_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
        return [
            {"title": "Kontrakt insta", "href": "https://instagram.com/p/123", "body": "Kontrakt"},
            {"title": "Kontrakt tg", "href": "https://t.me/talim/45", "body": "Kontrakt"},
            {"title": "Kontrakt yt", "href": "https://youtube.com/watch?v=1", "body": "Kontrakt"},
            {"title": "Kontrakt fb", "href": "https://facebook.com/post/1", "body": "Kontrakt"},
            {"title": "Kontrakt tt", "href": "https://tiktok.com/@x/1", "body": "Kontrakt"},
            {"title": "Kontrakt haqida", "href": "https://oliygoh.uz/post/kontrakt", "body": "Kontrakt"},
        ]

    ddg = DuckDuckGoBackend(search_fn=fake_ddgs)
    stats: dict = {}
    with patch("bot.search.get_category_items", side_effect=ListingUnavailableError("offline")):
        results = asyncio.run(
            search_sources(
                "Talaba kontrakti",
                backends=[FailingGrounding(), ddg],
                grounding_max_queries=2,
                include_wikipedia=False,
                include_open_web=True,
                pause_seconds=0.0,
                debug_stats=stats,
            )
        )
    assert stats["grounding_calls"] == 1  # only 1 query ("Talaba kontrakti")
    assert [r.url for r in results] == ["https://oliygoh.uz/post/kontrakt"]


def test_config_search_backends_parsing() -> None:
    assert get_search_backends("") == ("ddg",)
    assert get_search_backends("gemini_grounding, ddg") == ("gemini_grounding", "ddg")
    assert get_search_backends("unknown") == ("ddg",)

