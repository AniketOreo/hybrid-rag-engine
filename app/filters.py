"""Metadata filters: {"category": "api"} -> a Qdrant filter. Only known keys are allowed."""
from __future__ import annotations

from qdrant_client import models

ALLOWED_KEYS = ("category", "source", "doc_id")
MAX_VALUES = 20

FilterValue = str | list[str]


def validate_filters(filters: dict | None) -> dict[str, FilterValue] | None:
    """Return the filters unchanged if valid; raise ValueError with a clear message if not."""
    if not filters:
        return None
    unknown = sorted(set(filters) - set(ALLOWED_KEYS))
    if unknown:
        raise ValueError(f"unknown filter key(s) {unknown}; allowed: {list(ALLOWED_KEYS)}")
    for key, value in filters.items():
        if isinstance(value, str):
            if not value:
                raise ValueError(f"filter '{key}' must not be empty")
        elif isinstance(value, list):
            if not value or len(value) > MAX_VALUES:
                raise ValueError(f"filter '{key}' needs 1 to {MAX_VALUES} values")
            if not all(isinstance(v, str) and v for v in value):
                raise ValueError(f"filter '{key}' values must be non-empty strings")
        else:
            raise ValueError(f"filter '{key}' must be a string or a list of strings")
    return filters


def build_filter(filters: dict | None) -> models.Filter | None:
    filters = validate_filters(filters)
    if not filters:
        return None
    must = []
    for key, value in filters.items():
        match = (models.MatchAny(any=value) if isinstance(value, list)
                 else models.MatchValue(value=value))
        must.append(models.FieldCondition(key=key, match=match))
    return models.Filter(must=must)
