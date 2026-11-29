"""Rate limiter, busy locks, secret redaction."""

from __future__ import annotations

import logging

from bot.main import RedactSecretsFilter
from bot.ratelimit import BusyUsers, SlidingWindowLimiter


def test_sliding_window() -> None:
    now = {"t": 0.0}
    limiter = SlidingWindowLimiter(2, 60.0, clock=lambda: now["t"])
    assert limiter.hit(1) and limiter.hit(1)
    assert not limiter.hit(1)
    assert limiter.hit(2)  # other users unaffected
    now["t"] = 61.0
    assert limiter.hit(1)


def test_limiter_prunes_idle_keys() -> None:
    now = {"t": 0.0}
    limiter = SlidingWindowLimiter(1, 10.0, clock=lambda: now["t"], max_keys=2)
    limiter.hit(1)
    limiter.hit(2)
    now["t"] = 20.0
    limiter.hit(3)
    assert set(limiter._events) == {3}


def test_busy_users() -> None:
    busy = BusyUsers()
    assert busy.try_acquire(7)
    assert not busy.try_acquire(7)
    busy.release(7)
    assert busy.try_acquire(7)
    busy.release(7)
    assert len(busy) == 0


def test_log_filter_redacts_tokens() -> None:
    record = logging.LogRecord(
        "x", logging.ERROR, "f", 1, "token %s key %s",
        ("123456789:FAKEfakeFAKEfakeFAKEfakeFAKEfake123", "AIzaFAKEfakeFAKEfakeFAKEfakeFAKEfake00"), None,
    )
    RedactSecretsFilter().filter(record)
    assert record.getMessage() == "token *** key ***"
