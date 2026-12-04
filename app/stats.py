"""In-memory counters and recent timings for GET /stats. They restart with the server."""
from __future__ import annotations

import threading
from collections import Counter, deque
from datetime import datetime, timezone

import numpy as np

WINDOW = 500    # requests the percentiles are based on


class Stats:
    def __init__(self):
        self.started_at = datetime.now(timezone.utc)
        self.counts: Counter[str] = Counter()
        self.timings: deque[dict[str, float]] = deque(maxlen=WINDOW)
        self.lock = threading.Lock()

    def record(self, status: int, info: dict) -> None:
        """Count one finished POST /query; `info` is what its log line says about it."""
        with self.lock:
            self.counts["questions"] += 1
            if status == 429:
                self.counts["rate_limited"] += 1
            elif status >= 400:
                self.counts["errors"] += 1
            elif info.get("saved"):
                self.counts["saved_answers"] += 1
            else:
                self.counts["cache_hits"] += info["cache_hit"]
                self.counts["refused"] += not info["answerable"]
                self.timings.append(info["latency_ms"])

    def snapshot(self) -> dict:
        with self.lock:
            counts, timings = Counter(self.counts), list(self.timings)
        latency = {}
        for stage in timings[-1] if timings else ():
            # a stage that did not run reports 0: it must not pull the numbers down
            ran = [t[stage] for t in timings if t.get(stage)]
            if ran:
                p50, p95 = np.percentile(ran, [50, 95])
                latency[stage] = {"p50": round(float(p50), 1), "p95": round(float(p95), 1),
                                  "requests": len(ran)}
        names = ("questions", "cache_hits", "refused", "saved_answers", "rate_limited", "errors")
        return {"started_at": self.started_at.isoformat(timespec="seconds"),
                **{n: counts[n] for n in names}, "latency_ms": latency}
