"""SQLite persistence: daily limits (UTC+5), check results, and the response cache.

* Raw user text is never stored: only a versioned SHA-256 hash of its normalized form.
* Bumping CACHE_VERSION invalidates every cached answer (e.g. after the scope rules
  change, old wrong answers can never be served again).
* Every connection is closed after use; writes use BEGIN IMMEDIATE.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from bot.textnorm import normalize_uz

TASHKENT_TZ = timezone(timedelta(hours=5))
CACHE_VERSION = "v8"
DEFAULT_CACHE_TTL_HOURS = 6
CACHE_TTL_SECONDS = DEFAULT_CACHE_TTL_HOURS * 60 * 60
CHECK_RETENTION_SECONDS = 7 * 24 * 60 * 60

UsageKind = Literal["check", "llm"]
_USAGE_TABLES: dict[UsageKind, str] = {"check": "user_usage", "llm": "llm_usage"}


def normalize_text(text: str) -> str:
    """Normalize text for cache key hashing."""
    return " ".join(normalize_uz(text).lower().split())


def hash_text(text: str) -> str:
    """Versioned SHA-256 hex digest of normalized text."""
    return hashlib.sha256(f"{CACHE_VERSION}:{normalize_text(text)}".encode()).hexdigest()


def _utc_timestamp(now: datetime | None = None) -> int:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return int(current.timestamp())


def _tashkent_date_str(now: datetime | None = None) -> str:
    current = now or datetime.now(TASHKENT_TZ)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(TASHKENT_TZ).date().isoformat()


@dataclass(frozen=True)
class StoredCheck:
    """A stored check result."""

    check_id: str
    main_html: str
    sources_html: str


class Database:
    """SQLite manager; sync work runs in a thread via asyncio.to_thread."""

    def __init__(self, db_path: str | Path = "edu_check.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
        with self._write() as conn:
            for table in _USAGE_TABLES.values():
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        user_id INTEGER NOT NULL,
                        usage_date TEXT NOT NULL,
                        count INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (user_id, usage_date)
                    )
                    """
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checks (
                    check_id TEXT PRIMARY KEY,
                    text_hash TEXT NOT NULL,
                    main_html TEXT NOT NULL,
                    sources_html TEXT NOT NULL,
                    cacheable INTEGER NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checks_hash ON checks (text_hash, created_at)"
            )
            # Old v1 cache (could contain answers produced before the scope guard existed).
            conn.execute("DROP TABLE IF EXISTS response_cache")

    # ---- usage limits -------------------------------------------------------

    def _sync_usage(self, kind: UsageKind, user_id: int, now: datetime | None) -> int:
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT count FROM {_USAGE_TABLES[kind]} WHERE user_id = ? AND usage_date = ?",
                (user_id, _tashkent_date_str(now)),
            ).fetchone()
        return int(row[0]) if row else 0

    def _sync_increment(
        self, kind: UsageKind, user_id: int, now: datetime | None, amount: int = 1
    ) -> None:
        step = max(1, amount)
        with self._write() as conn:
            conn.execute(
                f"""
                INSERT INTO {_USAGE_TABLES[kind]} (user_id, usage_date, count) VALUES (?, ?, ?)
                ON CONFLICT(user_id, usage_date) DO UPDATE SET count = count + ?
                """,
                (user_id, _tashkent_date_str(now), step, step),
            )

    async def check_limit(
        self, user_id: int, daily_limit: int, *, kind: UsageKind = "check",
        now: datetime | None = None,
    ) -> bool:
        """True if the user is still under daily_limit for this kind of usage."""
        return await asyncio.to_thread(self._sync_usage, kind, user_id, now) < daily_limit

    async def increment_limit(
        self, user_id: int, *, kind: UsageKind = "check", amount: int = 1,
        now: datetime | None = None,
    ) -> None:
        await asyncio.to_thread(self._sync_increment, kind, user_id, now, amount)

    # ---- checks and cache ---------------------------------------------------

    def _sync_save_check(
        self, text: str, main_html: str, sources_html: str, cacheable: bool, now: datetime | None
    ) -> str:
        check_id = secrets.token_hex(12)
        ts = _utc_timestamp(now)
        with self._write() as conn:
            conn.execute(
                """
                INSERT INTO checks (check_id, text_hash, main_html, sources_html, cacheable, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (check_id, hash_text(text), main_html, sources_html, int(cacheable), ts),
            )
            conn.execute(
                "DELETE FROM checks WHERE created_at < ?", (ts - CHECK_RETENTION_SECONDS,)
            )
        return check_id

    def _sync_get_cached(self, text: str, ttl_seconds: int, now: datetime | None) -> StoredCheck | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT check_id, main_html, sources_html FROM checks
                WHERE text_hash = ? AND cacheable = 1 AND created_at > ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (hash_text(text), _utc_timestamp(now) - ttl_seconds),
            ).fetchone()
        return StoredCheck(*row) if row else None

    def _sync_get_check(self, check_id: str, now: datetime | None) -> StoredCheck | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT check_id, main_html, sources_html FROM checks
                WHERE check_id = ? AND created_at > ?
                """,
                (check_id, _utc_timestamp(now) - CHECK_RETENTION_SECONDS),
            ).fetchone()
        return StoredCheck(*row) if row else None

    async def save_check(
        self, text: str, main_html: str, sources_html: str, *, cacheable: bool,
        now: datetime | None = None,
    ) -> str:
        """Store a finished check and return its id (used in the sources button)."""
        return await asyncio.to_thread(
            self._sync_save_check, text, main_html, sources_html, cacheable, now
        )

    async def get_cached_check(
        self, text: str, *, ttl_seconds: int = CACHE_TTL_SECONDS, now: datetime | None = None
    ) -> StoredCheck | None:
        """Most recent cacheable check of the same text younger than ttl_seconds."""
        return await asyncio.to_thread(self._sync_get_cached, text, ttl_seconds, now)

    async def get_check(self, check_id: str, *, now: datetime | None = None) -> StoredCheck | None:
        return await asyncio.to_thread(self._sync_get_check, check_id, now)
