"""The long-lived objects the API needs, built once at startup."""
from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.llm import Embedder, GeminiClient
from app.store import make_client


@dataclass
class Services:
    settings: Settings
    qdrant: QdrantClient
    llm: Embedder
    reranker: object | None = None   # FlashRank, added in Phase 5


def build_services(settings: Settings | None = None) -> Services:
    settings = settings or get_settings()
    return Services(settings=settings, qdrant=make_client(settings), llm=GeminiClient(settings))
