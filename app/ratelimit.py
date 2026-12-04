"""In-memory limit on requests per client per minute (one server process)."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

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
