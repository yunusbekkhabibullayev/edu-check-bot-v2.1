"""Inline keyboards and callback data."""

from __future__ import annotations

import re

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

SOURCES_PREFIX = "src:"
AGAIN_DATA = "again"
_CHECK_ID_RE = re.compile(r"^[0-9a-f]{24}$")


def result_keyboard(check_id: str) -> InlineKeyboardMarkup:
    """[🔎 Manbalarni ko'rish] [📋 Yana xabar tekshirish]"""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔎 Manbalarni ko'rish", callback_data=f"{SOURCES_PREFIX}{check_id}")],
            [InlineKeyboardButton(text="📋 Yana xabar tekshirish", callback_data=AGAIN_DATA)],
        ]
    )


def again_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="📋 Yana xabar tekshirish", callback_data=AGAIN_DATA)]]
    )


def parse_sources_callback(data: str | None) -> str | None:
    """Return the check id from 'src:<id>' callback data, validating its format."""
    if not data or not data.startswith(SOURCES_PREFIX):
        return None
    check_id = data[len(SOURCES_PREFIX) :]
    return check_id if _CHECK_ID_RE.match(check_id) else None
