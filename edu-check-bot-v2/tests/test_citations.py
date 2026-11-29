"""Tests for citation extraction and lex.uz / gov.uz citation chasing."""

from __future__ import annotations

import asyncio

from bot.backends import DuckDuckGoBackend
from bot.citations import chase_citations, extract_doc_refs


def test_extract_doc_refs_uzbek_russian_and_limit() -> None:
    text = (
        "Vazirlar Mahkamasining 578-son qarori hamda 578-son qarori va "
        "постановление № 59 от 2020 года, shuningdek PF-123 farmoni va 12-son buyruq."
    )
    refs = extract_doc_refs(text, limit=2)
    assert len(refs) == 2
    assert refs[0] == "578-son qaror"
    assert refs[1] == "12-son buyruq"

    ru_refs = extract_doc_refs("Постановление № 578 о высшем образовании")
    assert ru_refs == ["578-son qaror"]


def test_chase_citations_queries_only_lex_and_gov_with_ref() -> None:
    seen_queries: list[str] = []

    def fake_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
        seen_queries.append(query)
        return [
            {"title": "578-son qaror", "href": "https://lex.uz/docs/578", "body": "Qaror matni"},
            {"title": "Blog", "href": "https://example.org/578", "body": "ignored"},
            {"title": "Vazirlik", "href": "https://gov.uz/oz/edu/news/578", "body": "Yangilik"},
            {"title": "Extra", "href": "https://gov.uz/oz/edu/news/999", "body": "capped"},
        ]

    backend = DuckDuckGoBackend(search_fn=fake_ddgs)
    chased = asyncio.run(chase_citations(["578-son qaror"], backend=backend))
    assert len(seen_queries) == 1
    assert "site:lex.uz OR site:gov.uz" in seen_queries[0]
    assert "578-son qaror" in seen_queries[0]
    assert [r.url for r in chased] == [
        "https://lex.uz/docs/578",
        "https://gov.uz/oz/edu/news/578",
    ]

