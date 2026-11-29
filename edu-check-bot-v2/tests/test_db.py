"""SQLite limits, check storage and cache."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bot.db import TASHKENT_TZ, Database


def test_daily_limits_reset_at_tashkent_midnight_and_kinds_are_separate(tmp_path: Path) -> None:
    db = Database(tmp_path / "t.db")
    before = datetime(2026, 11, 28, 23, 59, tzinfo=TASHKENT_TZ)
    after = before + timedelta(minutes=2)

    async def run() -> None:
        assert await db.check_limit(1, 2, now=before)
        await db.increment_limit(1, now=before)
        await db.increment_limit(1, now=before)
        assert not await db.check_limit(1, 2, now=before)
        assert await db.check_limit(1, 2, kind="llm", now=before)  # separate counter
        assert await db.check_limit(1, 2, now=after)  # new Tashkent day

    asyncio.run(run())


def test_cache_returns_only_cacheable_and_fresh_and_never_stores_raw_text(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    db = Database(path)
    now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    text = "Maktablarda  QISHKI ta‘til boshlanadi"

    async def run() -> None:
        cid = await db.save_check(text, "<b>main</b>", "src", cacheable=True, now=now)
        await db.save_check("Boshqa OTM xabari", "m2", "s2", cacheable=False, now=now)

        hit = await db.get_cached_check("maktablarda qishki ta'til boshlanadi", now=now)
        assert hit is not None and hit.check_id == cid and hit.main_html == "<b>main</b>"
        assert await db.get_cached_check("Boshqa OTM xabari", now=now) is None  # not cacheable
        assert await db.get_cached_check(text, now=now + timedelta(hours=6, seconds=1)) is None
        stored = await db.get_check("Boshqa xabar".encode().hex()[:24], now=now)
        assert stored is None
        assert (await db.get_check(cid, now=now)).sources_html == "src"

    asyncio.run(run())

    with sqlite3.connect(path) as conn:
        dump = "\n".join(conn.iterdump())
    assert "QISHKI" not in dump and "qishki" not in dump


def test_old_v1_cache_table_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE response_cache (text_hash TEXT PRIMARY KEY, response_html TEXT, created_at INTEGER)")
        conn.execute("INSERT INTO response_cache VALUES ('x', 'Navoiy 1441', 1)")
    Database(path)
    with sqlite3.connect(path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "response_cache" not in tables
    assert {"checks", "user_usage", "llm_usage"} <= tables
