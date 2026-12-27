"""In-memory limits for one server process: requests per client per minute, answers per day."""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import UTC, date, datetime
from typing import Callable

from app.errors import DailyLimitReached

WINDOW_S = 60
MAX_CLIENTS = 10_000    # above this, forget clients that have been idle for a whole window


class RateLimiter:
    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self.per_minute = per_minute
        self.clock = clock
        self.hits: dict[str, deque[float]] = {}
        self.lock = threading.Lock()

    def wait_time(self, client: str) -> float:
        """0 if the request is allowed (and counted), else seconds until the next free slot."""
        if self.per_minute <= 0:
            return 0
        now = self.clock()
        with self.lock:
            if len(self.hits) > MAX_CLIENTS:
                self.hits = {c: q for c, q in self.hits.items() if now - q[-1] < WINDOW_S}
            q = self.hits.setdefault(client, deque())
            while q and now - q[0] >= WINDOW_S:
                q.popleft()
            if len(q) >= self.per_minute:
                return WINDOW_S - (now - q[0])
            q.append(now)
            return 0


class DailyLimit:
    """Caps how many times something happens per day (UTC), e.g. answers. 0 means no limit."""

    def __init__(self, per_day: int, today: Callable[[], date] = lambda: datetime.now(UTC).date(),
                 message: str = "today's live answers are used up, please try again tomorrow"):
        self.per_day = per_day
        self.message = message
        self.today = today
        self.day, self.used = today(), 0
        self.lock = threading.Lock()

    def take(self) -> None:
        if self.per_day <= 0:
            return
        with self.lock:
            if self.today() != self.day:
                self.day, self.used = self.today(), 0
            if self.used >= self.per_day:
                raise DailyLimitReached(self.message)
            self.used += 1
