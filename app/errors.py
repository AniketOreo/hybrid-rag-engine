"""Errors whose message is safe to show to API callers. Anything else becomes a plain 500."""
from __future__ import annotations


class AppError(Exception):
    status = 500

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class BadRequest(AppError, ValueError):
    status = 400


class Forbidden(AppError):
    status = 403


class NotFound(AppError):
    status = 404


class Conflict(AppError):
    status = 409


class RateLimited(AppError):
    status = 429


class UpstreamError(AppError):
    """Gemini rejected the request or returned something unusable."""
    status = 502


class GenerationError(UpstreamError):
    """Gemini answered, but without a complete, usable text."""


class UpstreamBusy(UpstreamError):
    """Gemini is overloaded, rate-limiting us or unreachable: worth trying again later."""
    status = 503


class NotConfigured(AppError, RuntimeError):
    status = 503


class DailyLimitReached(AppError):
    status = 503


class Busy(AppError):
    """The server is at a limit that frees up by itself, e.g. too many workspaces at once."""
    status = 503
