"""Evidence scoring rules (spec sections 5-7, 13, 14)."""

from __future__ import annotations

from datetime import date

import pytest

from bot.credibility import classify_open_source
from bot.search import SearchResult
from bot.verdict import (
    AtomicEvidence,
    FactualDimensions,
    SourceAssessment as A,
    decide_verdict,
    is_stale,
)

CLAIM = "2026-yildan barcha universitetlarda kontrakt bekor qilinadi"
TEXT = "Universitetlarda kontrakt bekor qilinadi degan xabar 2026-yildan"


def _official(n: int = 1) -> SearchResult:
    return SearchResult(f"OTM kontrakt {n}", f"https://gov.uz/oz/edu/news/{n}", TEXT, "gov.uz", "official", tier=1)


def _media(domain: str, n: int = 1) -> SearchResult:
    return SearchResult(f"Kontrakt {n}", f"https://{domain}/news/{n}", TEXT, domain, "media")


def test_no_results_is_unverified_not_false() -> None:
    v = decide_verdict(CLAIM, [], [], [])
    assert v.status == "unverified"
    assert v.reason == "no_sources"


def test_official_support_confirms() -> None:
    v = decide_verdict(CLAIM, [_official(), _media("kun.uz")], [TEXT, TEXT], [A(1, "supports"), A(2, "supports")])
    assert v.status == "confirmed"
    assert v.used_sources == [1, 2]


def test_official_refutation_refutes() -> None:
    v = decide_verdict(CLAIM, [_official(), _media("kun.uz")], [TEXT, TEXT], [A(1, "refutes"), A(2, "supports")])
    assert v.status == "refuted"
    assert v.used_sources == [1]


def test_two_independent_media_confirm_but_one_does_not() -> None:
    text_a = "2026-yildan barcha universitetlarda kontrakt bekor qilinishi haqida rasmiy xabar berildi."
    text_b = "Oliy ta'lim muassasalarida 2026-yildan kontrakt to'lovlari bekor qilinadi, deya xabar qilindi."
    two = decide_verdict(
        CLAIM, [_media("kun.uz"), _media("daryo.uz")], [text_a, text_b], [A(1, "supports"), A(2, "supports")]
    )
    assert two.status == "confirmed"

    same_domain = decide_verdict(
        CLAIM, [_media("kun.uz", 1), _media("kun.uz", 2)], [TEXT, TEXT], [A(1, "supports"), A(2, "supports")]
    )
    assert same_domain.status == "unverified"
    assert same_domain.reason == "single_media"


def test_conflicting_official_sources_are_unverified() -> None:
    v = decide_verdict(CLAIM, [_official(1), _official(2)], [TEXT, TEXT], [A(1, "supports"), A(2, "refutes")])
    assert v.status == "unverified"
    assert v.reason == "conflict"


def test_partial_only_is_partially_confirmed() -> None:
    v = decide_verdict(CLAIM, [_official()], [TEXT], [A(1, "partial")])
    assert v.status == "partially_confirmed"
    assert v.reason == "partial_only"
    assert v.used_sources == [1]


def test_outdated_news_is_never_confirmed() -> None:
    v = decide_verdict(CLAIM, [_official()], [TEXT], [A(1, "supports")], outdated=True)
    assert v.status == "unverified"
    assert v.reason == "outdated"


def test_irrelevant_source_cannot_support_even_if_model_says_so() -> None:
    """Keyword guard: 'supports' on an unrelated page (different subject) is ignored."""
    unrelated = SearchResult(
        "Futbol yangiliklari", "https://gov.uz/oz/edu/9", "Terma jamoa g'alaba qozondi", "gov.uz", "official"
    )
    v = decide_verdict(CLAIM, [unrelated], ["Terma jamoa o'yini"], [A(1, "supports")])
    assert v.status == "unverified"


def test_invalid_and_duplicate_ids_are_ignored() -> None:
    v = decide_verdict(
        CLAIM, [_official()], [TEXT], [A(99, "supports"), A(0, "refutes"), A(1, "supports"), A(1, "refutes")]
    )
    assert v.status == "confirmed"
    assert v.refuting == []


def test_dimension_mismatch_prevents_false_positive_confirmed() -> None:
    """Even if LLM says SUPPORTS, number/time mismatch -> refuted; partial scope/subject -> partially_confirmed."""
    v_num = decide_verdict(
        CLAIM,
        [_official()],
        [TEXT],
        [A(1, "SUPPORTS", dimensions=FactualDimensions(subject="match", number="mismatch"))],
    )
    assert v_num.status == "refuted"

    v_scope = decide_verdict(
        CLAIM,
        [_official()],
        [TEXT],
        [A(1, "SUPPORTS", dimensions=FactualDimensions(subject="match", scope="partial"))],
    )
    assert v_scope.status == "partially_confirmed"
    assert v_scope.reason == "partial_only"


def test_atomic_claims_incomplete_downgrades_to_partially_confirmed() -> None:
    """If 'bo'lib to'lash' is supported but 'aynan 4 qism' is not_found, never return confirmed."""
    atoms = [
        AtomicEvidence("kontrakt to'lovi", "supported", (1,)),
        AtomicEvidence("bo'lib to'lash", "supported", (1,)),
        AtomicEvidence("aynan 4 qism", "not_found", ()),
    ]
    v = decide_verdict(CLAIM, [_official()], [TEXT], [A(1, "SUPPORTS")], atomic_results=atoms)
    assert v.status == "partially_confirmed"
    assert v.reason == "partial_only"
    assert v.used_sources == [1]


def test_atomic_claims_contradicted_blocks_confirmation() -> None:
    atoms = [
        AtomicEvidence("kontrakt to'lovi", "supported", (1,)),
        AtomicEvidence("4 qism", "contradicted", (1,)),
    ]
    v = decide_verdict(CLAIM, [_official()], [TEXT], [A(1, "SUPPORTS")], atomic_results=atoms)
    assert v.status == "unverified"
    assert v.reason == "conflict"


def test_wikipedia_alone_cannot_confirm_claim() -> None:
    wiki = SearchResult(
        "Kontrakt",
        "https://uz.wikipedia.org/wiki/Kontrakt",
        TEXT,
        "wikipedia.org",
        "encyclopedia",
        source_name="Wikipedia",
        tier=5,
    )
    v = decide_verdict(CLAIM, [wiki], [TEXT], [A(1, "SUPPORTS")])
    assert v.status == "unverified"
    assert v.reason == "no_evidence"


def test_related_source_provides_context_without_confirming() -> None:
    v = decide_verdict(
        CLAIM,
        [_official()],
        [TEXT],
        [A(1, "RELATED", why_related="Kontrakt muddatini uzaytirish tartibini tushuntiradi.")],
    )
    assert v.status == "unverified"
    assert v.reason == "no_evidence"
    assert v.related == [1]
    assert v.related_notes[1] == "Kontrakt muddatini uzaytirish tartibini tushuntiradi."


def _lex() -> SearchResult:
    return SearchResult("Qaror", "https://lex.uz/docs/1", TEXT, "lex.uz", "official", tier=2)


def _aggregator(domain: str = "oliygoh.uz") -> SearchResult:
    src = classify_open_source(f"https://{domain}/post/1")
    assert src is not None and src.group == "aggregator"
    return SearchResult("Kontrakt", f"https://{domain}/post/1", TEXT, src.domain, src.group, tier=src.tier)


@pytest.mark.parametrize(
    ("name", "results", "texts", "assessments", "dates", "expected_status", "expected_reason"),
    [
        ("lex_supports", [_lex()], [TEXT], [A(1, "SUPPORTS")], [date(2026, 11, 1)], "confirmed", None),
        (
            "two_independent_media",
            [_media("kun.uz"), _media("daryo.uz")],
            [
                "Oliy ta'lim muassasalarida talabalar uchun kontrakt to'lovini bo'lib to'lash joriy etildi.",
                "Bugungi yangiliklarda universitetlar bo'yicha qabul kvotalari va imtihonlar e'lon qilindi.",
            ],
            [A(1, "SUPPORTS"), A(2, "SUPPORTS")],
            [date(2026, 11, 1), date(2026, 11, 2)],
            "confirmed",
            None,
        ),
        (
            "two_copycat_media_shingles",
            [_media("kun.uz"), _media("daryo.uz")],
            [TEXT, TEXT],
            [
                A(1, "SUPPORTS", evidence_quote="2026-yildan barcha universitetlarda kontrakt bekor qilinadi va yangi tartib kuchga kiradi."),
                A(2, "SUPPORTS", evidence_quote="2026-yildan barcha universitetlarda kontrakt bekor qilinadi va yangi tartib kuchga kiradi."),
            ],
            [],
            "unverified",
            "single_media",
        ),
        (
            "two_copycat_media_same_primary_url",
            [_media("kun.uz"), _media("daryo.uz")],
            [TEXT, TEXT],
            [
                A(1, "SUPPORTS", evidence_quote="Manba: https://gov.uz/oz/edu/news/55 asosida xabar."),
                A(2, "SUPPORTS", evidence_quote="Rasmiy xabar https://gov.uz/oz/edu/news/55 ga ko'ra."),
            ],
            [],
            "unverified",
            "single_media",
        ),
        ("single_media", [_media("kun.uz")], [TEXT], [A(1, "SUPPORTS")], [], "unverified", "single_media"),
        ("no_sources", [], [], [], [], "unverified", "no_sources"),
        ("official_contradicts", [_official()], [TEXT], [A(1, "CONTRADICTS")], [], "refuted", None),
        ("stale_source", [_lex()], [TEXT], [A(1, "SUPPORTS")], [date(2024, 1, 1)], "unverified", "stale_sources"),
        ("unknown_date_not_stale", [_lex()], [TEXT], [A(1, "SUPPORTS")], [None], "confirmed", None),
        ("aggregator_ignored_for_verdict", [_aggregator("oliygoh.uz"), _aggregator("infoedu.uz")], [TEXT, TEXT], [A(1, "SUPPORTS"), A(2, "SUPPORTS")], [], "unverified", "no_evidence"),
    ],
)
def test_verdict_decision_matrix(
    name: str,
    results: list[SearchResult],
    texts: list[str],
    assessments: list[A],
    dates: list[date | None],
    expected_status: str,
    expected_reason: str | None,
) -> None:
    v = decide_verdict(
        CLAIM,
        results,
        texts,
        assessments,
        published_dates=dates,
        today=date(2026, 11, 29),
    )
    assert v.status == expected_status, name
    assert v.reason == expected_reason, name


def test_is_stale_helper() -> None:
    today = date(2026, 11, 29)
    assert not is_stale(None, today)
    assert not is_stale(date(2026, 1, 1), today)
    assert is_stale(date(2025, 11, 28), today)
