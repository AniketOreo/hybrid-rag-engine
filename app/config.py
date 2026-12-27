"""All settings in one place, read from environment variables and the .env file."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Gemini
    gemini_api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_s: float = 30      # one HTTP call
    gemini_attempts: int = 3
    query_max_wait_s: float = 10      # longest pause before a retry while a user waits
    max_output_tokens: int = 2048   # includes any tokens the model spends thinking
    embed_dim: int = 768
    embed_batch_size: int = 100

    # Evaluation judge, on Groq (only the eval harness uses it)
    groq_api_key: str = ""
    judge_model: str = "openai/gpt-oss-120b"

    # Qdrant
    qdrant_mode: Literal["memory", "local", "server"] = "memory"
    qdrant_path: str = "./qdrant_data"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "knowledge_base"
    meta_collection: str = "index_meta"
    cache_collection: str = "semantic_cache"

    # Retrieval
    candidates_k: int = 25
    final_k: int = 5
    rrf_k: int = 60
    cache_threshold: float = 0.95    # checked with scripts/calibrate_cache.py
    cache_ttl_days: float = 7
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    reranker_enabled: bool = True    # off: hybrid_rerank mode is unavailable
    reranker_cache_dir: str = "models"
    reranker_max_length: int = 512   # tokens per (question, passage) pair before truncation

    # Chunking (tokens are estimated as characters / 4)
    chunk_max_tokens: int = 350
    chunk_min_tokens: int = 40

    # POST /ingest {"path": ...} may only read folders inside this directory
    ingest_root: str = "data"

    # Access
    admin_key: str = ""               # when set, POST /ingest needs it in X-Admin-Key
    public_demo: bool = False         # POST /ingest is never open, even without an admin_key
    rate_limit_per_minute: int = 30   # /query and /search, per client IP; 0 turns it off
    client_ip_header: str = ""        # set by the host's proxy, e.g. CF-Connecting-IP
    daily_answers: int = 0            # answers Gemini may write per day; 0 means no limit

    # Temporary workspaces (POST /workspaces): visitors try the engine on their own documents
    workspaces_enabled: bool = False
    workspace_ttl_minutes: float = 60
    workspace_max_active: int = 20     # workspaces that exist at the same time
    workspace_max_files: int = 5
    workspace_max_bytes: int = 100_000  # all files together, UTF-8
    workspace_max_chunks: int = 150    # each chunk is embedded, so this caps the Gemini cost
    workspaces_per_day: int = 50       # 0 means no limit
    workspace_uploads_per_minute: int = 2   # per client IP

    # A file from scripts/build_index.py, loaded at startup when the index is empty
    load_index: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
