"""Tests for multi-angle search query generation (bot.query_gen)."""

from __future__ import annotations

import asyncio

from bot.llm import LLMError
from bot.query_gen import generate_search_queries
from tests.conftest import FakeLLM


def test_generate_search_queries_returns_diverse_angles() -> None:
    payload = {
        "normalized_claim": "Talaba kontraktni o'z vaqtida to'lamagani uchun o'qishdan chetlashtirilishi mumkin.",
        "atomic_claims": ["talaba", "to'lov-kontrakt", "muddatida to'lamaslik", "o'qishdan chetlashtirish"],
        "search_queries": [
            {"type": "exact", "q": "talaba kontraktni vaqtida to'lamasa o'qishdan chetlashtiriladimi"},
            {"type": "paraphrase", "q": "to'lov-kontrakt muddatida to'lanmasa talaba chetlashtiriladi"},
            {"type": "official", "q": "OTM talabalar safidan chetlashtirish tartibi to'lov-kontrakt"},
            {"type": "legal_basis", "q": "talabalarni o'qishdan chetlashtirish Vazirlar Mahkamasi qarori lex.uz"},
            {"type": "consequence", "q": "kontrakt to'lamagan talaba imtihondan chetlatish muddat uzaytirish"},
            {"type": "short_keywords", "q": "kontrakt to'lamaslik chetlashtirish"},
            {"type": "exact", "q": "talaba kontraktni vaqtida to'lamasa o'qishdan chetlashtiriladimi"},  # dup
        ],
        "related_topics": ["kontrakt to'lash muddatlari", "akademik ta'til"],
    }
    llm = FakeLLM().queue("_QueryPlanSchema", payload)
    plan = asyncio.run(generate_search_queries("Talaba kontraktni o'z vaqtida to'lamagani uchun o'qishdan", llm))
    assert plan is not None
    assert len(plan.queries) == 6  # deduplicated
    assert plan.typed_queries[0][0] == "exact"
    assert plan.typed_queries[1][0] == "paraphrase"
    assert "akademik ta'til" in plan.related_topics
    assert "o'qishdan chetlashtirish" in plan.atomic_claims


def test_generate_search_queries_falls_back_gracefully_on_llm_error() -> None:
    llm = FakeLLM().queue("_QueryPlanSchema", LLMError("timeout"))
    assert asyncio.run(generate_search_queries("Talaba kontraktni bo'lib to'lashi mumkin", llm)) is None

