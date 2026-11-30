"""End-to-end handler tests for Google source-finder mode."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import bot.handlers as handlers
from bot.config import Settings
from bot.db import Database
from bot.ratelimit import SlidingWindowLimiter
from bot.scope import EDUCATION_ONLY_MESSAGE, SCOPE_REPLIES
from bot.search import SearchResult
from bot.services import Services
from bot.source_finder import SourceSummary
from tests.conftest import FakeLLM

POST = "1-5-dekabr kunlari kimyo fanidan Abu Rayhon Beruniy nomidagi xalqaro olimpiada o'tkaziladi."
OFFICIAL = SearchResult(
    "Abu Rayhon Beruniy nomidagi xalqaro kimyo olimpiadasi",
    "https://gov.uz/oz/edu/news/view/238703",
    "Xalqaro kimyo olimpiadasi Xorazmda o'tkaziladi.",
    "gov.uz",
    "official",
    source_name="Oliy ta'lim, fan va innovatsiyalar vazirligi",
    tier=1,
)
MEDIA = SearchResult(
    "Kimyo bo'yicha xalqaro olimpiada dekabr oyida Xorazmda o'tkaziladi",
    "https://infoedu.uz/abico-2026-xalqaro-kimyo-olimpiadasi-xorazm",
    "ABICO xalqaro kimyo olimpiadasi.",
    "infoedu.uz",
    "aggregator",
    source_name="infoedu.uz",
    tier=4,
)


def _message(
    text: str | None,
    user_id: int = 1001,
    caption: str | None = None,
    media_group_id: str | None = None,
) -> MagicMock:
    status = MagicMock()
    status.edit_text = AsyncMock()
    status.answer = AsyncMock()
    msg = MagicMock()
    msg.text = text
    msg.caption = caption
    msg.media_group_id = media_group_id
    msg.from_user = SimpleNamespace(id=user_id)
    msg.answer = AsyncMock(return_value=status)
    msg._status = status
    return msg


def _services(
    tmp_path: Path,
    results: list[SearchResult] | None = None,
    *,
    source_finder=None,
    grounding_finder=None,
    llm=None,
    **settings,
) -> Services:
    finder = source_finder or AsyncMock(return_value=list(results or []))
    cfg = Settings(telegram_bot_token="t", **settings)
    services = Services(
        settings=cfg,
        db=Database(tmp_path / "bot.db"),
        checker=None,
        limiter=SlidingWindowLimiter(cfg.rate_limit_per_minute, 60.0),
        source_finder=finder,
        grounding_finder=grounding_finder,
        llm=llm,
    )
    services.finder_mock = finder  # type: ignore[attr-defined]
    return services


def _final(msg: MagicMock) -> tuple[str, object]:
    call = msg._status.edit_text.call_args_list[-1]
    return call.args[0], call.kwargs.get("reply_markup")


def _send(msg: MagicMock, services: Services) -> None:
    asyncio.run(handlers.handle_text(msg, services))


def test_announcement_returns_source_links_without_verdict_and_caches(tmp_path: Path) -> None:
    services = _services(tmp_path, [OFFICIAL, MEDIA])
    msg = _message(POST)
    _send(msg, services)

    text, markup = _final(msg)
    assert "📌 <b>Mavzu:</b>" in text
    assert "<b>Qisqa ma'lumot:</b>" in text
    assert "🔎 <b>Manbalar:</b>" in text
    assert "https://gov.uz/oz/edu/news/view/238703" in text
    assert "https://infoedu.uz/abico-2026-xalqaro-kimyo-olimpiadasi-xorazm" in text
    assert "TASDIQLANGAN" not in text
    assert "RAD ETILDI" not in text
    assert "TASDIQLANMAGAN" not in text
    buttons = [b for row in markup.inline_keyboard for b in row]
    assert [b.text for b in buttons] == ["📋 Yana xabar tekshirish"]

    # Second identical query is served from cache without calling source_finder again.
    msg2 = _message(POST)
    _send(msg2, services)
    assert services.finder_mock.await_count == 1
    assert msg2.answer.call_args.args[0] == text


def test_announcement_uses_llm_summary_when_available(tmp_path: Path) -> None:
    llm = FakeLLM().queue(
        "_SourceSummarySchema",
        {
            "topic": "Xorazmda xalqaro kimyo olimpiadasi",
            "summary": "Xorazmda 1-5-dekabr kunlari Abu Rayhon Beruniy nomidagi xalqaro kimyo olimpiadasi tashkil etiladi.",
            "highlights": ["Sana: 1-5-dekabr", "Joy: Xorazm viloyati"],
        },
    )
    services = _services(tmp_path, [OFFICIAL, MEDIA], llm=llm)
    msg = _message(POST)
    _send(msg, services)

    text, _ = _final(msg)
    assert "📌 <b>Mavzu:</b> Xorazmda xalqaro kimyo olimpiadasi" in text
    assert "<b>Qisqa ma'lumot:</b> Xorazmda 1-5-dekabr kunlari" in text
    assert "• <b>Sana:</b> 1-5-dekabr" in text
    assert "🔎 <b>Manbalar:</b>" in text
    assert "https://gov.uz/oz/edu/news/view/238703" in text


def test_no_sources_found_replies_malumot_topilmadi_and_is_not_cached(tmp_path: Path) -> None:
    services = _services(tmp_path, [])
    msg = _message("Maktablarda mutlaqo topilmaydigan e'lon matni haqida xabar.")
    _send(msg, services)

    text, markup = _final(msg)
    assert text == "Ma&#x27;lumot topilmadi."
    buttons = [b for row in markup.inline_keyboard for b in row]
    assert [b.text for b in buttons] == ["📋 Yana xabar tekshirish"]
    assert asyncio.run(services.db.get_cached_check(msg.text)) is None


def test_no_sources_with_llm_returns_ai_answer_with_note(tmp_path: Path) -> None:
    llm = FakeLLM().queue(
        "_SourceSummarySchema",
        {
            "topic": "Jizzax viloyatidagi universitetlar",
            "summary": "Jizzax viloyatida bir nechta davlat va nodavlat oliygohlar faoliyat yuritadi.",
            "highlights": ["JDPU va JizPI asosiy davlat OTMlaridir."],
        },
    )
    services = _services(tmp_path, [], llm=llm)
    msg = _message("Jizzax viloyatida nechta universitet bor?")
    _send(msg, services)

    text, _ = _final(msg)
    assert "<b>Qisqa javob:</b> Jizzax viloyatida bir nechta davlat" in text
    assert "Internetdan manba topilmadi, javob AI asosida berildi." in text
    assert asyncio.run(services.db.get_cached_check(msg.text)) is None


def test_grounding_finder_is_primary_and_falls_back_when_none(tmp_path: Path) -> None:
    grounded_summary = SourceSummary(
        topic="Jizzax viloyatidagi universitetlar",
        summary="Jizzax viloyatida jami 5 ta OTM faoliyat yuritadi.",
        highlights=("JDPU", "JizPI", "O'zMU Jizzax filiali", "QFU Jizzax filiali", "Sambhram"),
    )
    grounding = AsyncMock(return_value=([OFFICIAL], grounded_summary))
    services = _services(tmp_path, [MEDIA], grounding_finder=grounding)
    msg = _message("Jizzax viloyatida nechta universitet bor?")
    _send(msg, services)

    text, _ = _final(msg)
    assert "jami 5 ta OTM" in text
    assert "https://gov.uz/oz/edu/news/view/238703" in text
    services.finder_mock.assert_not_awaited()

    # When grounding returns None (e.g. 20/day quota exhausted), falls back to source_finder.
    fallback_services = _services(
        tmp_path, [MEDIA], grounding_finder=AsyncMock(return_value=None)
    )
    msg2 = _message("Maktablarda yangi darsliklar haqida ma'lumot qidirish kerak")
    _send(msg2, fallback_services)
    text2, _ = _final(msg2)
    assert "https://infoedu.uz/abico-2026-xalqaro-kimyo-olimpiadasi-xorazm" in text2
    fallback_services.finder_mock.assert_awaited_once()


def test_non_education_messages_rejected_without_calling_search_or_llm(tmp_path: Path) -> None:
    grounding = AsyncMock(return_value=([OFFICIAL], SourceSummary("t", "s")))
    llm = FakeLLM()
    services = _services(tmp_path, [OFFICIAL], grounding_finder=grounding, llm=llm)

    for text in (
        "Bugun dollar kursi qancha?",
        "Toshkentda avtobuslar qayerdan yuradi?",
        "Universitet yonida avtobus yo'nalishi o'zgardimi?",
        "Bugun universitet yonida havo qanday?",
    ):
        msg = _message(text)
        _send(msg, services)
        msg.answer.assert_awaited_once_with(EDUCATION_ONLY_MESSAGE)

    navoiy = _message("Alisher Navoiy qachon tug'ilgan?", user_id=2001)
    _send(navoiy, services)
    navoiy.answer.assert_awaited_once_with(SCOPE_REPLIES["general_knowledge"])

    grounding.assert_not_awaited()
    services.finder_mock.assert_not_awaited()
    assert llm.calls == []


def test_caption_searched_and_media_group_captionless_ignored(tmp_path: Path) -> None:
    services = _services(tmp_path, [OFFICIAL])
    captioned = _message(None, caption=POST, media_group_id="album1")
    asyncio.run(handlers.handle_caption(captioned, services))
    text, _ = _final(captioned)
    assert "https://gov.uz/oz/edu/news/view/238703" in text

    # Extra captionless photos in the same forwarded album must not spam replies.
    album_photo = _message(None, media_group_id="album1")
    asyncio.run(handlers.handle_other(album_photo))
    album_photo.answer.assert_not_awaited()

    # Standalone photo without caption still asks for text.
    standalone_photo = _message(None, media_group_id=None)
    asyncio.run(handlers.handle_other(standalone_photo))
    standalone_photo.answer.assert_awaited_once_with(handlers.ASK_TEXT)


def test_daily_limit_rate_limit_busy_short_and_error(tmp_path: Path) -> None:
    services = _services(tmp_path, [OFFICIAL], daily_limit_per_user=1, rate_limit_per_minute=2)
    _send(_message(POST), services)

    limited = _message("Maktablarda boshqa bir xabar matni tekshirish uchun")
    _send(limited, services)
    limited.answer.assert_awaited_once_with(handlers.DAILY_LIMIT_REPLY)

    rate_limited = _message("Maktablarda uchinchi xabar matni tekshirish uchun")
    _send(rate_limited, services)
    rate_limited.answer.assert_awaited_once_with(handlers.RATE_LIMIT_REPLY)

    short_msg = _message("Qisqa", user_id=2002)
    _send(short_msg, services)
    short_msg.answer.assert_awaited_once_with(handlers.TOO_SHORT_REPLY)

    services.busy.try_acquire(3003)
    busy_msg = _message("Maktabda band holatni tekshirish uchun noyob matn", user_id=3003)
    _send(busy_msg, services)
    busy_msg.answer.assert_awaited_once_with(handlers.IN_PROGRESS_REPLY)

    failing_services = _services(tmp_path, source_finder=AsyncMock(side_effect=RuntimeError("boom")))
    err_msg = _message("Universitetda xatolikni tekshirish uchun noyob matn", user_id=4004)
    _send(err_msg, failing_services)
    assert _final(err_msg)[0] == handlers.UNEXPECTED_ERROR_REPLY


def test_expired_sources_button(tmp_path: Path) -> None:
    services = _services(tmp_path)
    cb = MagicMock()
    cb.data = "src:" + "0" * 24
    cb.answer = AsyncMock()
    cb.message = MagicMock(spec=handlers.types.Message)
    asyncio.run(handlers.handle_sources(cb, services))
    cb.answer.assert_awaited_once_with(handlers.SOURCES_EXPIRED_REPLY, show_alert=True)


def test_render_health_server_responds_200_and_404() -> None:
    import httpx
    from bot.main import _start_health_server

    async def _run() -> None:
        server = await _start_health_server(0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with httpx.AsyncClient() as client:
                r_get = await client.get(f"http://127.0.0.1:{port}/health")
                assert r_get.status_code == 200
                assert r_get.text.strip() == "ok"

                r_head = await client.head(f"http://127.0.0.1:{port}/health")
                assert r_head.status_code == 200

                r_404 = await client.get(f"http://127.0.0.1:{port}/nope")
                assert r_404.status_code == 404
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(_run())
