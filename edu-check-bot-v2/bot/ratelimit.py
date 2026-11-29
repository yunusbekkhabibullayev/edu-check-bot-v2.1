"""In-memory per-user sliding-window rate limiter and per-user busy locks."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable


class SlidingWindowLimiter:
    """Allow at most `limit` events per `window_seconds` for each key."""

    def __init__(
        self,
        limit: int,
        window_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 50_000,
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._max_keys = max_keys
        self._events: dict[int, deque[float]] = {}

    def hit(self, key: int) -> bool:
        """Record an event; return False (and record nothing) if the key is over the limit."""
        now = self._clock()
        events = self._events.get(key)
        if events is None:
            if len(self._events) >= self._max_keys:
                self._prune(now)
            events = self._events[key] = deque()
        while events and now - events[0] >= self._window:
            events.popleft()
        if len(events) >= self._limit:
            return False
        events.append(now)
        return True

    def _prune(self, now: float) -> None:
        stale = [k for k, ev in self._events.items() if not ev or now - ev[-1] >= self._window]
        for k in stale:
            del self._events[k]


class BusyUsers:
    """Tracks users with a check in progress (one check per user at a time)."""

    def __init__(self) -> None:
        self._busy: set[int] = set()

    def try_acquire(self, user_id: int) -> bool:
        if user_id in self._busy:
            return False
        self._busy.add(user_id)
        return True

    def release(self, user_id: int) -> None:
        self._busy.discard(user_id)

    def __len__(self) -> int:
        return len(self._busy)
