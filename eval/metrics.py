"""Retrieval metrics. `targets` are the labelled right answers, `found` is what came back, in
order: document ids, or (document id, section) pairs for the stricter section-level scores."""
from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np


def recall_at_k(found: Sequence[set[Hashable]], targets: set[Hashable], k: int) -> float:
    """Share of the targets covered by the first k chunks. One chunk can match several."""
    covered = set().union(*found[:k]) & targets
    return len(covered) / len(targets)


def first_rank(found: Sequence[set[Hashable]], targets: set[Hashable]) -> int | None:
    """Position (from 1) of the first chunk that matches any target."""
    return next((i for i, f in enumerate(found, start=1) if f & targets), None)


def reciprocal_rank(rank: int | None) -> float:
    return 1 / rank if rank else 0.0


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def percentile(values, q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None
