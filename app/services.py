"""The long-lived objects the API needs, built once at startup."""
from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.llm import LLM, GeminiClient
from app.ratelimit import DailyLimit
from app.rerank import FlashRankReranker, Reranker
from app.store import make_client


@dataclass
class Services:
    settings: Settings
    qdrant: QdrantClient
    llm: LLM
    reranker: Reranker | None = None   # None: hybrid_rerank mode is unavailable
    daily: DailyLimit = field(default_factory=lambda: DailyLimit(0))


def build_services(settings: Settings | None = None, *, load_reranker: bool = True) -> Services:
    """Loads the reranker model once here, never per request (that would add seconds)."""
    settings = settings or get_settings()
    reranker = (FlashRankReranker(settings.reranker_model, settings.reranker_cache_dir,
                                  settings.reranker_max_length)
                if load_reranker and settings.reranker_enabled else None)
    return Services(settings=settings, qdrant=make_client(settings), llm=GeminiClient(settings),
                    reranker=reranker, daily=DailyLimit(settings.daily_answers))
