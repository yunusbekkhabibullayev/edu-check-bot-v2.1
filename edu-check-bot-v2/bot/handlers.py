"""Telegram handlers for edu-check-bot (private chats only).

Order of gates for a text message, cheapest first:
  rate limit -> length -> cache -> busy lock -> daily limit -> Google source search -> reply
"""

from __future__ import annotations

import hashlib
import logging

from aiogram import F, Router, types
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart

from bot.formatter import format_source_links
from bot.keyboards import AGAIN_DATA, again_keyboard, parse_sources_callback
from bot.scope import EDUCATION_ONLY_MESSAGE, precheck
from bot.services import Services
from bot.source_finder import answer_without_sources, summarize_sources

logger = logging.getLogger(__name__)

router = Router()
router.message.filter(F.chat.type == ChatType.PRIVATE)
router.callback_query.filter(F.message.chat.type == ChatType.PRIVATE)

MIN_TEXT_LENGTH = 10
MAX_TEXT_LENGTH = 4000

START_TEXT = (
    "Assalomu alaykum! Men umumiy savol-javob boti emasman.\n\n"
    "Men <b>faqat O'zbekiston ta'lim sohasiga oid</b> yangilik, xabar va da'volarni rasmiy ta'lim manbalari "
    "va ishonchli OAV asosida tekshiraman: maktab, bog'cha, universitet, institut, kollej, texnikum, "
    "imtihon, qabul, grant, stipendiya, kontrakt, o'qituvchilar, darsliklar, ta'til va ta'lim qarorlari.\n\n"
    "Tekshirmoqchi bo'lgan ta'limga oid xabar yoki da'voni yuboring."
)
HELP_TEXT = (
    "<b>Qanday ishlataman?</b>\n"
    "Faqat ta'lim sohasiga oid xabar, e'lon yoki da'voni yuboring (rasmli/videoli postni forward qilsangiz ham bo'ladi).\n\n"
    "<b>Natijalar:</b>\n"
    "🟢 Tasdiqlangan — rasmiy ta'lim manbalari tasdiqlaydi\n"
    "🔴 Rad etildi — rasmiy ma'lumotlarga zid yoki soxta xabar\n"
    "🟡 Tasdiqlanmagan — yetarli dalil topilmadi\n\n"
    "Ta'limga aloqasi bo'lmagan boshqa mavzulardagi savollarga javob bermayman."
)
ASK_TEXT = "Tekshirish uchun ta'lim sohasiga oid xabar yoki da'voni yuboring."
UNEXPECTED_ERROR_REPLY = "Kutilmagan xatolik yuz berdi. Keyinroq qayta urinib ko'ring."
DAILY_LIMIT_REPLY = "Bugungi qidiruvlar limiti tugadi. Ertaga qayta urinib ko'ring."
RATE_LIMIT_REPLY = "Juda tez yozyapsiz. Bir daqiqadan so'ng qayta urinib ko'ring."
IN_PROGRESS_REPLY = "Avvalgi so'rovingiz qidirilmoqda, kuting."
TOO_SHORT_REPLY = "Matn juda qisqa. " + ASK_TEXT
TOO_LONG_REPLY = f"Matn juda uzun (maksimal {MAX_TEXT_LENGTH} belgi). Qisqaroq matn yuboring."
SOURCES_EXPIRED_REPLY = "Bu qidiruv ma'lumotlari eskirgan. Xabarni qayta yuboring."


def _uid(user_id: int) -> str:
    """Short irreversible id for logs."""
    return hashlib.sha256(str(user_id).encode()).hexdigest()[:10]


async def _safe_edit(
    message: types.Message,
    text: str,
    *,
    reply_markup: types.InlineKeyboardMarkup | None = None,
    final: bool = False,
) -> None:
    """Edit a status message; for the final answer fall back to a new message."""
    try:
        await message.edit_text(text, reply_markup=reply_markup, disable_web_page_preview=True)
    except TelegramBadRequest:
        if final:
            await message.answer(text, reply_markup=reply_markup, disable_web_page_preview=True)


@router.message(CommandStart())
async def handle_start(message: types.Message) -> None:
    await message.answer(START_TEXT)


@router.message(Command("help"))
async def handle_help(message: types.Message) -> None:
    await message.answer(HELP_TEXT)


async def _run_check(message: types.Message, text: str, user_id: int, services: Services) -> None:
    """Daily limit -> Google source search -> reply. Caller holds the busy lock."""
    db, settings = services.db, services.settings

    if not await db.check_limit(user_id, settings.daily_limit_per_user, kind="check"):
        await message.answer(DAILY_LIMIT_REPLY)
        return

    status_msg = await message.answer("⏳ Google orqali manbalar qidirilmoqda...")
    try:
        grounded = (
            await services.grounding_finder(text)
            if services.grounding_finder is not None
            else None
        )
        if grounded is not None and (grounded[0] or grounded[1].summary):
            sources, summary = grounded
        else:
            sources = await services.source_finder(text)
            if sources:
                summary = await summarize_sources(text, sources, llm=services.llm)
            else:
                summary = await answer_without_sources(text, llm=services.llm)
        if summary is not None and summary.verdict == "not_education":
            logger.info("rejected by semantic scope user=%s", _uid(user_id))
            await _safe_edit(status_msg, EDUCATION_ONLY_MESSAGE, final=True)
            return
        reply_html = format_source_links(sources, summary=summary)
        await db.save_check(text, reply_html, "", cacheable=bool(sources))
        await db.increment_limit(user_id, kind="check")
        logger.info("search done user=%s sources=%d", _uid(user_id), len(sources))
        await _safe_edit(status_msg, reply_html, reply_markup=again_keyboard(), final=True)
    except Exception as exc:
        logger.error("Unexpected error while searching (%s)", type(exc).__name__)
        logger.debug("traceback", exc_info=exc)
        await _safe_edit(status_msg, UNEXPECTED_ERROR_REPLY, final=True)


async def process_text(message: types.Message, text: str, services: Services) -> None:
    """Entry point shared by text messages and media captions."""
    if message.from_user is None:
        return
    user_id = message.from_user.id
    text = text.strip()
    if not text:
        return

    if not services.limiter.hit(user_id):
        await message.answer(RATE_LIMIT_REPLY)
        return
    if len(text) < MIN_TEXT_LENGTH:
        await message.answer(TOO_SHORT_REPLY)
        return
    if len(text) > MAX_TEXT_LENGTH:
        await message.answer(TOO_LONG_REPLY)
        return

    # Mandatory education-only scope gate: runs BEFORE cache, search, grounding, and LLM.
    scope = precheck(text)
    if not scope.is_education_related:
        logger.info("rejected by precheck user=%s kind=%s", _uid(user_id), scope.kind)
        if scope.kind in {"off_topic", "finance"}:
            reply = EDUCATION_ONLY_MESSAGE
        else:
            reply = scope.reply or EDUCATION_ONLY_MESSAGE
        await message.answer(reply)
        return

    cached = await services.db.get_cached_check(
        text, ttl_seconds=services.settings.cache_ttl_hours * 3600
    )
    if cached is not None:
        await message.answer(
            cached.main_html,
            reply_markup=again_keyboard(),
            disable_web_page_preview=True,
        )
        return

    if not services.busy.try_acquire(user_id):
        await message.answer(IN_PROGRESS_REPLY)
        return
    try:
        await _run_check(message, text, user_id, services)
    finally:
        services.busy.release(user_id)


@router.message(F.text)
async def handle_text(message: types.Message, services: Services) -> None:
    await process_text(message, message.text or "", services)


@router.message(F.caption)
async def handle_caption(message: types.Message, services: Services) -> None:
    """Photo/video/document with a caption: search using the caption text."""
    await process_text(message, message.caption or "", services)


@router.message()
async def handle_other(message: types.Message) -> None:
    """Photos without caption, stickers, voice... Ignore captionless items of a media group."""
    if message.media_group_id is not None:
        return
    await message.answer(ASK_TEXT)


@router.callback_query(F.data.startswith("src:"))
async def handle_sources(callback: types.CallbackQuery, services: Services) -> None:
    check_id = parse_sources_callback(callback.data)
    stored = await services.db.get_check(check_id) if check_id else None
    if stored is None or not isinstance(callback.message, types.Message):
        await callback.answer(SOURCES_EXPIRED_REPLY, show_alert=True)
        return
    await callback.message.answer(
        stored.sources_html, reply_markup=again_keyboard(), disable_web_page_preview=True
    )
    await callback.answer()


@router.callback_query(F.data == AGAIN_DATA)
async def handle_again(callback: types.CallbackQuery) -> None:
    if isinstance(callback.message, types.Message):
        await callback.message.answer(ASK_TEXT)
    await callback.answer()
