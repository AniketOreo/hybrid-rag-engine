"""Gemini wrapper: embeddings and grounded answer generation."""
from __future__ import annotations

import logging
import random
import re
import time
from typing import Callable, Protocol, TypeVar

import httpx2
import numpy as np
from pydantic import TypeAdapter, ValidationError

from app.config import Settings
from app.conflicts import CONFLICT_PROMPT, FoundConflict
from app.errors import GenerationError, NotConfigured, UpstreamBusy, UpstreamError
from app.prompts import SYSTEM_PROMPT, build_prompt

log = logging.getLogger(__name__)
T = TypeVar("T")

RETRYABLE_STATUS = {429, 500, 503}
CONFLICTS = TypeAdapter(list[FoundConflict])


class Embedder(Protocol):
    def embed(self, texts: list[str], task_type: str) -> list[list[float]]: ...


class LLM(Embedder, Protocol):
    def generate(self, question: str, context: str) -> str: ...
    def find_conflicts(self, question: str, context: str) -> list[FoundConflict]: ...


def normalize(values) -> list[float]:
    """Scale a vector to unit length. Gemini vectors truncated to 768 dims are not unit length."""
    v = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return (v / norm).tolist() if norm > 0 else v.tolist()


def is_retryable(exc: Exception) -> bool:
    from google.genai import errors

    if isinstance(exc, errors.APIError):
        return exc.code in RETRYABLE_STATUS
    return isinstance(exc, httpx2.TransportError)


def server_retry_delay(exc: Exception) -> float | None:
    """The wait Gemini asks for on a 429 (RetryInfo.retryDelay, e.g. '12s'), if any."""
    details = getattr(exc, "details", None)
    try:
        for item in details["error"]["details"]:
            if item.get("@type", "").endswith("RetryInfo"):
                return float(str(item["retryDelay"]).rstrip("s"))
    except (TypeError, KeyError, ValueError, AttributeError):
        pass
    match = re.search(r"retry in ([\d.]+)s", str(exc))
    return float(match.group(1)) if match else None


def with_retry(fn: Callable[[], T], attempts: int = 3, base_delay: float = 1.0,
               max_delay: float = 60.0, sleep: Callable[[float], None] | None = None) -> T:
    """Call fn, retrying rate-limit and server errors.

    Waits 1 s, 2 s, ... plus jitter, or longer if Gemini says how long to wait. Gives up
    straight away if the requested wait is over max_delay (e.g. a daily quota is used up).
    """
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts - 1 or not is_retryable(exc):
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 0.25)
            asked = server_retry_delay(exc)
            if asked is not None:
                if asked > max_delay:
                    raise
                delay = max(delay, asked + random.uniform(0.5, 1.5))
            log.warning("Gemini call failed (%s); retrying in %.1fs", exc, delay)
            (sleep or time.sleep)(delay)
    raise AssertionError("unreachable")


class GeminiClient:
    def __init__(self, settings: Settings, client=None):
        self.s = settings
        self._client = client

    @property
    def client(self):
        """Created on first use, so the service can start (and tests run) without a key."""
        if self._client is None:
            if not self.s.gemini_api_key:
                raise NotConfigured("GEMINI_API_KEY is not set. Add it to .env.")
            from google import genai
            from google.genai import types
            self._client = genai.Client(api_key=self.s.gemini_api_key, http_options=
                                        types.HttpOptions(timeout=int(self.s.gemini_timeout_s * 1000)))
        return self._client

    def call(self, fn: Callable[[], T], max_delay: float) -> T:
        """Retry, then raise an error that is safe to show: Gemini's own text stays in the log."""
        from google.genai import errors

        try:
            return with_retry(fn, attempts=self.s.gemini_attempts, max_delay=max_delay)
        except (errors.APIError, httpx2.TransportError) as exc:
            log.error("Gemini call failed for good: %s", exc)
            if is_retryable(exc):
                raise UpstreamBusy("Gemini is busy or unreachable, please try again soon",
                                   retry_after=server_retry_delay(exc) or 30) from exc
            raise UpstreamError("Gemini rejected the request") from exc

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        """task_type: RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions."""
        from google.genai import types

        # ingesting can wait for the per-minute quota to reset; a user with a question can't
        max_delay = 60.0 if task_type == "RETRIEVAL_DOCUMENT" else self.s.query_max_wait_s
        config = types.EmbedContentConfig(task_type=task_type,
                                          output_dimensionality=self.s.embed_dim)
        vectors: list[list[float]] = []
        size = self.s.embed_batch_size
        for start in range(0, len(texts), size):
            batch = texts[start:start + size]
            resp = self.call(lambda: self.client.models.embed_content(
                model=self.s.embed_model, contents=batch, config=config), max_delay)
            if len(resp.embeddings) != len(batch):
                raise UpstreamError(f"asked for {len(batch)} embeddings, got {len(resp.embeddings)}")
            vectors.extend(normalize(e.values) for e in resp.embeddings)
        return vectors

    def generate(self, question: str, context: str) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT, temperature=0,
            max_output_tokens=self.s.max_output_tokens)
        resp = self.call(lambda: self.client.models.generate_content(
            model=self.s.gen_model, contents=build_prompt(question, context), config=config),
            self.s.query_max_wait_s)
        text = (resp.text or "").strip()
        reason = resp.candidates[0].finish_reason if resp.candidates else None
        if not text or reason == types.FinishReason.MAX_TOKENS:
            raise GenerationError(f"incomplete answer from {self.s.gen_model} ({reason})")
        return text

    def find_conflicts(self, question: str, context: str) -> list[FoundConflict]:
        """Sources that seem to disagree. Unchecked: see conflicts.verified."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=CONFLICT_PROMPT, temperature=0,
            max_output_tokens=self.s.max_output_tokens,
            response_mime_type="application/json", response_schema=list[FoundConflict])
        # the answer is already written, so the user shouldn't wait long for this extra
        resp = self.call(lambda: self.client.models.generate_content(
            model=self.s.gen_model, contents=build_prompt(question, context), config=config),
            max_delay=2.0)
        try:
            return CONFLICTS.validate_json(resp.text or "")
        except ValidationError as exc:
            raise GenerationError(f"unreadable conflict check from {self.s.gen_model}") from exc
