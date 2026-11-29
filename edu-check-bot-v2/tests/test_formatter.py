"""Telegram response formats (spec section 9, 11, 17, 18)."""

from __future__ import annotations

from datetime import date

from bot.formatter import (
    MAX_MESSAGE_LENGTH,
    format_report,
    format_source_links,
    format_sources,
    has_relevant_sources,
)
from bot.pipeline import CheckReport, ClaimResult
from bot.search import SearchResult
from bot.source_finder import SourceSummary
from bot.verdict import Verdict

OFFICIAL = SearchResult(
    "Rasmiy <b>xabar</b>", "https://gov.uz/oz/uzedu/news/1?a=1&b=2", "s", "gov.uz", "official",
    source_name="Maktabgacha va maktab ta'limi vazirligi", tier=1, published=date(2026, 11, 1),
)
MEDIA = SearchResult("Kun.uz xabari", "https://kun.uz/news/2", "s", "kun.uz", "media", source_name="Kun.uz")


def _report(*items: ClaimResult) -> CheckReport:
    return CheckReport(claims=list(items))


def test_confirmed_single_claim_format_and_escaping() -> None:
    item = ClaimResult(
        claim="Qishki ta'til <28-dekabrdan>",
        verdict=Verdict(
            "confirmed",
            "Vazirlik & OAV tasdiqladi.",
            supporting=[1, 2],
            checked=[1, 2],
            highlights=("Muddat: 28-dekabrdan boshlanadi.",),
        ),
        results=[OFFICIAL, MEDIA],
    )
    text = format_report(_report(item))
    assert text.startswith("🟢 <b>TASDIQLANGAN</b>")
    assert "<b>Da'vo:</b> Qishki ta&#x27;til &lt;28-dekabrdan&gt;" in text
    assert "<b>Qisqa izoh:</b> Vazirlik &amp; OAV tasdiqladi." in text
    assert "• <b>Muddat:</b> 28-dekabrdan boshlanadi." in text
    assert "href=" not in text  # sources only behind the button
    assert "Batafsil manbalar uchun pastdagi tugmani bosing" in text


def test_refuted_uses_nima_uchun() -> None:
    item = ClaimResult(
        claim="Kontrakt bekor qilinadi",
        verdict=Verdict("refuted", "Rasmiy hujjatda kontrakt saqlanishi yozilgan.", refuting=[1]),
        results=[OFFICIAL],
    )
    text = format_report(_report(item))
    assert text.startswith("🔴 <b>RAD ETILDI</b>")
    assert "<b>Nima uchun:</b>" in text


def test_unverified_explains_it_is_not_false_and_lists_checked_sources() -> None:
    item = ClaimResult(
        claim="Kontrakt bekor qilinadi",
        verdict=Verdict("unverified", "", checked=[1], reason="no_evidence"),
        results=[OFFICIAL],
    )
    text = format_report(_report(item))
    assert text.startswith("🟡 <b>TASDIQLANMAGAN</b>")
    assert "tasdiqlovchi yetarli ma&#x27;lumot topilmadi" in text
    assert "Ma&#x27;lumot topilmadi." in text
    assert "Batafsil manbalar" not in text
    assert "\"Tasdiqlanmadi\" degani \"yolg'on\" degani emas" in text

    related_item = ClaimResult(
        claim="Kontrakt bekor qilinadi",
        verdict=Verdict("unverified", "", related=[1], checked=[1], reason="no_evidence"),
        results=[OFFICIAL],
    )
    assert "Batafsil manbalar uchun pastdagi tugmani bosing" in format_report(_report(related_item))


def test_unverified_without_sources_says_manba_topilmadi() -> None:
    item = ClaimResult("Kontrakt bekor qilinadi", Verdict("unverified", "", reason="no_sources"), [])
    assert "Ma&#x27;lumot topilmadi." in format_report(_report(item))
    assert "Ma&#x27;lumot topilmadi." in format_sources(_report(item))


def test_multi_claim_is_compact_and_numbered() -> None:
    items = [
        ClaimResult("Maktablarda yangi forma", Verdict("confirmed", "Tasdiqlandi.", supporting=[1]), [OFFICIAL]),
        ClaimResult("O'qituvchilar maoshi 30% oshadi", Verdict("unverified", "", reason="no_evidence"), [MEDIA]),
        ClaimResult("Darslar 8:00 da", Verdict("refuted", "Rad etildi.", refuting=[1]), [OFFICIAL]),
    ]
    text = format_report(_report(*items))
    assert "Xabarda 3 ta da'vo topildi" in text
    assert "<b>1.</b> 🟢" in text and "<b>2.</b> 🟡" in text and "<b>3.</b> 🔴" in text
    assert "href=" not in text  # sources only behind the button
    assert len(text.splitlines()) <= 20


def test_sources_message_marks_roles_and_dates() -> None:
    item = ClaimResult(
        "Qishki ta'til", Verdict("confirmed", "ok", supporting=[1], checked=[1, 2]), [OFFICIAL, MEDIA]
    )
    text = format_sources(_report(item))
    assert "✅ Maktabgacha va maktab ta&#x27;limi vazirligi" in text
    assert "▫️" not in text
    assert "Kun.uz" not in text
    assert "(01.11.2026)" in text


def test_irrelevant_only_sources_shows_malumot_topilmadi() -> None:
    kun1 = SearchResult(
        "Migratsiya agentligi Rossiyada ishlayotgan o'zbekistonliklarga eslatma bilan chiqdi",
        "https://kun.uz/news/2026/11/29/migratsiya",
        "s",
        "kun.uz",
        "media",
        source_name="Kun.uz",
        published=date(2026, 11, 29),
    )
    kun2 = SearchResult(
        "Nazarbayev University O'zbekiston talabalari",
        "https://kun.uz/news/2026/11/02/nazarbayev",
        "s",
        "kun.uz",
        "media",
        source_name="Kun.uz",
        published=date(2026, 11, 2),
    )
    report = _report(
        ClaimResult(
            claim="Qo'shma xakatonlar tashkil etish",
            verdict=Verdict("unverified", "", checked=[1, 2], reason="no_evidence"),
            results=[kun1, kun2],
        )
    )
    assert has_relevant_sources(report) is False
    main = format_report(report)
    sources = format_sources(report)
    assert "Ma&#x27;lumot topilmadi." in main
    assert "Batafsil manbalar" not in main
    assert "Ma&#x27;lumot topilmadi." in sources
    assert "Kun.uz" not in sources
    assert "▫️" not in sources


def test_messages_respect_telegram_limit() -> None:
    many = [
        SearchResult("x" * 200, f"https://kun.uz/news/{i}?" + "q" * 400, "s", "kun.uz", "media")
        for i in range(60)
    ]
    item = ClaimResult("d" * 300, Verdict("confirmed", "s" * 400, supporting=list(range(1, 61))), many)
    report = _report(item, item, item)
    assert len(format_report(report)) <= MAX_MESSAGE_LENGTH
    sources = format_sources(report)
    assert len(sources) <= MAX_MESSAGE_LENGTH
    assert sources.count("<a ") == sources.count("</a>")


def test_partially_confirmed_format_and_sources() -> None:
    item = ClaimResult(
        claim="Talabalar kontraktni 4 bo'lib to'lash imkoniyatiga ega bo'ldi.",
        verdict=Verdict(
            "partially_confirmed",
            "Rasmiy manbada kontraktni bo'lib to'lash imkoniyati tasdiqlangan, ammo aynan 4 qism haqida ma'lumot topilmadi.",
            partial=[1],
            checked=[1],
            reason="partial_only",
        ),
        results=[OFFICIAL],
    )
    text = format_report(_report(item))
    assert text.startswith("🟡 <b>QISMAN TASDIQLANGAN</b>")
    assert "aynan 4 qism" in text
    assert "Batafsil manbalar uchun pastdagi tugmani bosing" in text
    sources = format_sources(_report(item))
    assert "🟡 Maktabgacha va maktab ta&#x27;limi vazirligi" in sources


def test_related_source_shows_marker_and_why_related_note() -> None:
    item = ClaimResult(
        claim="Kontrakt muddati",
        verdict=Verdict(
            "unverified",
            "",
            related=[1],
            checked=[1],
            reason="no_evidence",
            related_notes={1: "Kontrakt pulini qaytarish tartibini tushuntiradi."},
        ),
        results=[OFFICIAL],
    )
    sources = format_sources(_report(item))
    assert "📎 Maktabgacha va maktab ta&#x27;limi vazirligi" in sources
    assert "Kontrakt pulini qaytarish tartibini tushuntiradi." in sources
    assert "🔗 <b>Yaqin mavzudagi maqolalar</b>" in sources
    assert "Bular da'voni isbotlamaydi, faqat kontekst uchun." in sources
    assert len(sources) <= MAX_MESSAGE_LENGTH


def test_format_source_links_shows_links_without_verdict_or_malumot_topilmadi() -> None:
    assert format_source_links([]) == "Ma&#x27;lumot topilmadi."

    text = format_source_links([OFFICIAL, MEDIA])
    assert text.startswith("🔎 <b>Topilgan manbalar:</b>")
    assert "1. Maktabgacha va maktab ta&#x27;limi vazirligi — " in text
    assert 'href="https://gov.uz/oz/uzedu/news/1?a=1&amp;b=2"' in text
    assert "2. Kun.uz — " in text
    assert "(01.11.2026)" in text
    assert "TASDIQLANGAN" not in text
    assert "TASDIQLANMAGAN" not in text
    assert "RAD ETILDI" not in text


def test_format_source_links_with_summary_includes_highlights_and_links() -> None:
    summary = SourceSummary(
        topic="Xorazmda xalqaro kimyo olimpiadasi",
        summary="1-5-dekabr kunlari Xorazmda Abu Rayhon Beruniy nomidagi xalqaro kimyo olimpiadasi bo'lib o'tadi.",
        highlights=(
            "Sana: 2026-yil 1-5-dekabr",
            "Ishtirokchilar bakalavriat talabalari",
        ),
    )
    text = format_source_links([OFFICIAL, MEDIA], summary=summary)
    assert text.startswith("📌 <b>Mavzu:</b> Xorazmda xalqaro kimyo olimpiadasi")
    assert "<b>Qisqa ma'lumot:</b> 1-5-dekabr kunlari Xorazmda" in text
    assert "• <b>Sana:</b> 2026-yil 1-5-dekabr" in text
    assert "• Ishtirokchilar bakalavriat talabalari" in text
    assert "🔎 <b>Manbalar:</b>" in text
    assert 'href="https://gov.uz/oz/uzedu/news/1?a=1&amp;b=2"' in text
    assert "Bot rasmiy saytlar, OAV va Google qidiruv natijalariga tayanadi." in text
    assert "TASDIQLANGAN" not in text
    assert "RAD ETILDI" not in text
    assert len(text) <= MAX_MESSAGE_LENGTH


def test_format_source_links_ai_only_when_no_sources() -> None:
    ai_summary = SourceSummary(
        topic="Jizzax viloyatidagi universitetlar",
        summary="Jizzax viloyatida JDPU va JizPI kabi davlat oliygohlari mavjud.",
        highlights=("JDPU: Jizzax davlat pedagogika universiteti",),
    )
    text = format_source_links([], summary=ai_summary)
    assert "📌 <b>Mavzu:</b> Jizzax viloyatidagi universitetlar" in text
    assert "<b>Qisqa javob:</b> Jizzax viloyatida JDPU" in text
    assert "• <b>JDPU:</b> Jizzax davlat pedagogika universiteti" in text
    assert "Internetdan manba topilmadi, javob AI asosida berildi." in text
    assert "🔎 <b>Manbalar:</b>" not in text


def test_format_source_links_shows_verdict_badges_with_inline_sources() -> None:
    refuted = SourceSummary(
        topic="2027-yilda kontrakt to'lovlari bekor bo'larkan",
        summary="Bu xabar noto'g'ri: 2026/2027-o'quv yili uchun to'lov-kontrakt miqdorlari rasman tasdiqlangan.",
        highlights=("Kontrakt bekor qilinmagan",),
        verdict="refuted",
    )
    text = format_source_links([OFFICIAL], summary=refuted)
    assert text.startswith("🔴 <b>RAD ETILDI (SOXTA XABAR)</b>")
    assert "<b>Da'vo:</b>" in text
    assert "<b>Qisqa izoh:</b>" in text
    assert "🔎 <b>Manbalar:</b>" in text
    assert 'href="https://gov.uz/oz/uzedu/news/1?a=1&amp;b=2"' in text

    confirmed = SourceSummary(
        topic="Guliston davlat universitetida yangi yotoqxona ochildi",
        summary="Rasmiy manbalarda 484 o'rinli yotoqxona ochilgani tasdiqlangan.",
        verdict="confirmed",
    )
    assert format_source_links([OFFICIAL], summary=confirmed).startswith("🟢 <b>TASDIQLANGAN</b>")
