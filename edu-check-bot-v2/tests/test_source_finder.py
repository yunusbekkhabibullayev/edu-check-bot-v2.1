"""Unit tests for bot.source_finder (text cleaning, query building, filtering, fallback)."""

from __future__ import annotations

import asyncio

from bot.llm import LLMError
from bot.search import SearchResult
from bot.source_finder import (
    SourceSummary,
    _extract_groq_sources,
    _parse_grounding_answer,
    answer_without_sources,
    build_search_queries,
    clean_announcement_text,
    search_google_sources,
    search_with_groq_grounding,
    summarize_sources,
)
from tests.conftest import FakeLLM

EDU_POST = """#XalqaroKimyoOlimpiadasi

❗️ 1-5-dekabr kunlari kimyo fanidan xalqaro olimpiada ötkaziladi

Oliy ta'limni rivojlantirish va global hamkorlik markazi tomonidan kimyo fani böyiça Abu Rayhon Beruniy nomidagi Xalqaro olimpiada (ABICO) taşkil etilmoqda.

Manzil: Xorazm viloyati, Ma'mun universiteti
https://t.me/eduuz/12345 @eduuz
Facebook | Instagram | YouTube | Telegram"""


def test_clean_announcement_text_strips_noise_and_normalizes_uzbek() -> None:
    lines = clean_announcement_text(EDU_POST)
    assert len(lines) >= 2
    assert lines[0] == "1-5-dekabr kunlari kimyo fanidan xalqaro olimpiada o'tkaziladi"
    assert "bo'yicha" in lines[1]
    assert "tashkil etilmoqda" in lines[1]
    joined = " ".join(lines)
    assert "#XalqaroKimyoOlimpiadasi" not in joined
    assert "t.me" not in joined
    assert "@eduuz" not in joined
    assert "Instagram" not in joined


def test_build_search_queries_uzbek_and_russian() -> None:
    uz_queries = build_search_queries(EDU_POST, max_queries=3)
    assert 2 <= len(uz_queries) <= 3
    assert uz_queries[0].startswith("1-5-dekabr kunlari kimyo fanidan")
    assert any("olimpiada" in q.lower() and "kimyo" in q.lower() for q in uz_queries)

    ru_post = (
        "❗️ Международная олимпиада по химии пройдет в Хорезме с 1 по 5 декабря\n"
        "Участники смогут подать заявки через официальный сайт.\n"
        "Telegram | Instagram"
    )
    ru_queries = build_search_queries(ru_post, max_queries=3)
    assert ru_queries
    assert "Международная олимпиада по химии" in ru_queries[0]


def test_search_google_sources_filters_noise_ranks_and_caps_domain() -> None:
    def fake_search(query: str, max_results: int, backend: str):
        assert backend == "yahoo"
        return [
            {
                "title": "Xalqaro kimyo olimpiadasi — gov.uz",
                "href": "https://gov.uz/oz/edu/news/view/238703",
                "body": "1-5-dekabr kunlari kimyo fanidan xalqaro olimpiada Xorazmda o'tkaziladi.",
            },
            {
                "title": "Kimyo olimpiadasi Xorazmda o'tadi",
                "href": "https://infoedu.uz/abico-2026-xalqaro-kimyo-olimpiadasi-xorazm",
                "body": "1-5-dekabr kunlari xalqaro kimyo olimpiadasi tashkil etiladi.",
            },
            {
                "title": "Kimyo olimpiadasi 2",
                "href": "https://infoedu.uz/abico-2026-2",
                "body": "Kimyo olimpiadasi haqida qo'shimcha maqola.",
            },
            {
                "title": "Kimyo olimpiadasi 3",
                "href": "https://infoedu.uz/abico-2026-3",
                "body": "Kimyo olimpiadasi haqida uchinchi maqola.",
            },
            {
                "title": "Instagram post",
                "href": "https://www.instagram.com/p/DeYMRl4imN8/",
                "body": "Xalqaro kimyo olimpiadasi haqida post",
            },
            {
                "title": "YouTube video",
                "href": "https://www.youtube.com/watch?v=wS9BJA1uw6Y",
                "body": "Xalqaro kimyo olimpiadasi",
            },
            {
                "title": "olimpiada api",
                "href": "https://olimpiada.edu.uz/api/content/home/",
                "body": "kimyo olimpiadasi",
            },
            {
                "title": "OLX kimyo kitobi",
                "href": "https://olx.uz/item/kimyo-olimpiada-kitob",
                "body": "kimyo olimpiada kitobi sotiladi",
            },
            {
                "title": "Migratsiya agentligi Rossiyada ishlayotgan o'zbekistonliklarga eslatma",
                "href": "https://kun.uz/news/2026/11/29/migratsiya-agentligi",
                "body": "Rossiyada ishlayotgan fuqarolar uchun eslatma",
            },
        ]

    results = asyncio.run(
        search_google_sources(EDU_POST, max_sources=6, max_per_domain=2, search_fn=fake_search)
    )
    urls = [r.url for r in results]
    assert "https://gov.uz/oz/edu/news/view/238703" in urls
    assert results[0].domain == "gov.uz"
    assert sum(1 for r in results if r.domain == "infoedu.uz") == 2
    assert all("instagram.com" not in u and "youtube.com" not in u for u in urls)
    assert all("/api/" not in u for u in urls)
    assert all("olx.uz" not in u for u in urls)
    assert all("migratsiya" not in u for u in urls)


def test_search_google_sources_falls_back_to_auto_backend() -> None:
    calls: list[str] = []

    def fake_search(query: str, max_results: int, backend: str):
        calls.append(backend)
        if backend == "yahoo":
            raise RuntimeError("yahoo blocked")
        return [
            {
                "title": "Xorazmda kimyo fanidan xalqaro olimpiada",
                "href": "https://www.talimbugun.uz/news/552",
                "body": "1-5-dekabr kunlari kimyo fanidan xalqaro olimpiada o'tkaziladi.",
            }
        ]

    results = asyncio.run(search_google_sources(EDU_POST, search_fn=fake_search))
    assert "yahoo" in calls and "startpage" in calls
    assert len(results) == 1
    assert results[0].url == "https://www.talimbugun.uz/news/552"


def test_search_google_sources_returns_empty_when_nothing_matches() -> None:
    def empty_search(query: str, max_results: int, backend: str):
        return []

    assert asyncio.run(search_google_sources(EDU_POST, search_fn=empty_search)) == []


def test_summarize_sources_with_llm_and_url_stripping() -> None:
    sources = [
        SearchResult(
            "Xalqaro kimyo olimpiadasi — gov.uz",
            "https://gov.uz/oz/edu/news/view/238703",
            "1-5-dekabr kunlari Xorazmda Abu Rayhon Beruniy nomidagi xalqaro kimyo olimpiadasi o'tkaziladi.",
            "gov.uz",
            "official",
            source_name="Oliy ta'lim vazirligi",
            tier=1,
        )
    ]
    llm = FakeLLM().queue(
        "_SourceSummarySchema",
        {
            "topic": "Xorazmda Abu Rayhon Beruniy nomidagi xalqaro kimyo olimpiadasi",
            "summary": "1-5-dekabr kunlari Xorazmda xalqaro kimyo olimpiadasi ötkaziladi. https://evil.example.com",
            "highlights": [
                "Sana: 2026-yil 1-5-dekabr",
                "Manzil: Xorazm viloyati, Ma'mun universiteti",
            ],
        },
    )
    res = asyncio.run(summarize_sources(EDU_POST, sources, llm=llm))
    assert isinstance(res, SourceSummary)
    assert res.topic == "Xorazmda Abu Rayhon Beruniy nomidagi xalqaro kimyo olimpiadasi"
    assert "o'tkaziladi" in res.summary
    assert "evil.example.com" not in res.summary
    assert res.highlights == (
        "Sana: 2026-yil 1-5-dekabr",
        "Manzil: Xorazm viloyati, Ma'mun universiteti",
    )


def test_summarize_sources_fallback_without_llm_and_on_error() -> None:
    sources = [
        SearchResult(
            "Uyda yakka tartibdagi ta'lim tartibi",
            "https://lex.uz/docs/123",
            "Uyda yakka tartibdagi ta'lim tibbiy-maslahat komissiyasi xulosasi asosida tashkil etiladi.",
            "lex.uz",
            "official",
            tier=2,
        ),
        SearchResult(
            "Tibbiy xulosa muddati",
            "https://kun.uz/news/1",
            "Xulosa olti oyga yoki to'liq o'quv yiliga beriladi.",
            "kun.uz",
            "media",
            tier=5,
        ),
    ]
    no_llm = asyncio.run(summarize_sources(EDU_POST, sources, llm=None))
    assert no_llm.topic
    assert "tibbiy-maslahat komissiyasi" in no_llm.summary
    assert len(no_llm.highlights) >= 1

    failing_llm = FakeLLM().queue("_SourceSummarySchema", LLMError("quota"))
    on_err = asyncio.run(summarize_sources(EDU_POST, sources, llm=failing_llm))
    assert on_err == no_llm


def test_summarize_sources_empty_returns_empty() -> None:
    res = asyncio.run(summarize_sources(EDU_POST, [], llm=FakeLLM()))
    assert res == SourceSummary(topic="", summary="", highlights=())


def test_answer_without_sources_returns_ai_summary_or_none() -> None:
    assert asyncio.run(answer_without_sources("Jizzaxda nechta OTM bor?", llm=None)) is None

    llm = FakeLLM().queue(
        "_SourceSummarySchema",
        {
            "topic": "Jizzax viloyatidagi universitetlar",
            "summary": "Jizzax viloyatida JDPU, JizPI va bir nechta xorijiy hamda nodavlat OTM filiallari faoliyat yuritadi.",
            "highlights": ["JDPU: Jizzax davlat pedagogika universiteti", "JizPI: Jizzax politexnika instituti"],
        },
    )
    ans = asyncio.run(answer_without_sources("Jizzaxda nechta universitet bor?", llm=llm))
    assert ans is not None
    assert "JDPU" in ans.summary
    assert len(ans.highlights) == 2

    err_llm = FakeLLM().queue("_SourceSummarySchema", LLMError("quota"))
    assert asyncio.run(answer_without_sources("Jizzaxda nechta universitet bor?", llm=err_llm)) is None


def test_parse_grounding_answer_strips_markdown_and_keeps_up_to_six_bullets() -> None:
    raw = (
        "HOLAT: MALUMOT\n"
        "**Jizzax viloyatida** jami 5 ta OTM faoliyat yuritadi.\n\n"
        "- **JDPU** — Jizzax davlat pedagogika universiteti\n"
        "- Jizzax politexnika instituti\n"
        "- O'zMU Jizzax filiali\n"
        "- Qozon federal universiteti Jizzax filiali\n"
        "- Sambhram universiteti\n"
    )
    parsed = _parse_grounding_answer("Jizzax viloyatida nechta universitet bor?", raw)
    assert parsed.verdict == "info"
    assert "Jizzax viloyatida jami 5 ta OTM" in parsed.summary
    assert "HOLAT" not in parsed.summary
    assert "**" not in parsed.summary
    assert len(parsed.highlights) == 5
    assert parsed.highlights[0].startswith("JDPU")

    refuted = _parse_grounding_answer(
        "2027-yilda kontrakt to'lovlari bekor bo'larkan",
        "HOLAT: RAD_ETILDI\n2026/2027-o'quv yili uchun kontrakt miqdorlari rasman tasdiqlangan, bekor qilinmagan.",
    )
    assert refuted.verdict == "refuted"
    assert "HOLAT" not in refuted.summary


def test_extract_groq_sources_skips_exa_social_and_cleans_titles() -> None:
    executed = [
        {
            "name": "browser.search",
            "search_results": {
                "results": [
                    {"title": "Exa internal", "url": "https://exa.ai/search?q=x"},
                    {"title": "Instagram", "url": "https://www.instagram.com/p/123"},
                    {"title": "Sambhram Home", "url": "https://sambhram.uz/uz/Universitet-haqida/"},
                    {"title": "Oliygoh", "url": "https://oliygoh.uz/oliygohlar/sambhram-universiteti"},
                ]
            },
        },
        {
            "name": "browser.open",
            "search_results": {
                "results": [
                    {
                        "title": "gov.uz - viewing lines [0 - 100] of 100",
                        "url": "https://gov.uz/oz/edu/news/view/1",
                    }
                ]
            },
        },
    ]
    sources = _extract_groq_sources(executed)
    urls = [s.url for s in sources]
    assert sources[0].domain == "gov.uz"
    assert sources[0].title == "gov.uz"
    assert "https://sambhram.uz/uz/Universitet-haqida/" in urls
    assert all("exa.ai" not in u and "instagram.com" not in u for u in urls)


def test_search_with_groq_grounding_parses_verdict_citations_and_urls() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "HOLAT: MALUMOT\n"
                                "Sambhram universiteti Jizzax shahrida joylashgan nodavlat OTMdir【0†L1】.\n"
                                "- Litsenziya: №0039 (2021-yil 16-noyabr)【0†L2】\n"
                            ),
                            "executed_tools": [
                                {
                                    "name": "browser.search",
                                    "search_results": {
                                        "results": [
                                            {
                                                "title": "Sambhram University",
                                                "url": "https://sambhram.uz/uz/Universitet-haqida/",
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = asyncio.run(
        search_with_groq_grounding("Sambhram University", api_key="gsk_test", http_client=client)
    )
    assert res is not None
    sources, summary = res
    assert len(sources) == 1
    assert sources[0].url == "https://sambhram.uz/uz/Universitet-haqida/"
    assert summary.verdict == "info"
    assert "【" not in summary.summary
    assert "Jizzax" in summary.summary
    assert summary.highlights == ("Litsenziya: №0039 (2021-yil 16-noyabr)",)
