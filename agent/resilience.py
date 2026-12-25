"""Resilience utilities: error classification, exponential backoff retries, and confidence grounding."""

from __future__ import annotations

import asyncio
import functools
import logging
import random
from typing import Any, Awaitable, Callable, TypeVar

from models.company import LLMExtractedCompany, PageContent

T = TypeVar("T")

TRANSIENT_KEYWORDS = (
    "timeout",
    "timed out",
    "rate limit",
    "429",
    "503",
    "502",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "connection reset",
    "temporarily unavailable",
    "net::err_",
)


def classify_error(exc: Exception) -> str:
    """Format an exception into a concise, readable error string."""
    exc_type = type(exc).__name__
    message = str(exc).strip()
    return f"{exc_type}: {message}" if message else exc_type


def is_transient_error(exc: Exception) -> bool:
    """Return True if the exception looks transient and safe to retry."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    lower = str(exc).lower()
    return any(keyword in lower for keyword in TRANSIENT_KEYWORDS)


def retry_async(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 8.0,
    logger: logging.Logger | None = None,
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Retry an async function with exponential backoff and jitter on transient failures."""

    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if attempt >= max_attempts or not is_transient_error(exc):
                        raise
                    delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    jitter = random.uniform(0.0, 0.35 * delay)
                    sleep_for = delay + jitter
                    if logger is not None:
                        logger.warning(
                            "Attempt %d/%d failed for %s (%s). Retrying in %.2fs...",
                            attempt,
                            max_attempts,
                            func.__name__,
                            classify_error(exc),
                            sleep_for,
                        )
                    await asyncio.sleep(sleep_for)
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator


def compute_grounded_confidence(
    extracted: LLMExtractedCompany,
    pages: list[PageContent],
) -> float:
    """
    Ground the confidence score against actual retrieved evidence completeness.

    Missing categories (especially emails or leadership) reduce the score so that
    unverified assumptions never yield inflated confidence.
    """
    if not pages:
        return 0.0

    evidence_score = 0.0
    if extracted.company_overview:
        evidence_score += 0.25
    if extracted.target_audience:
        evidence_score += 0.25
    if extracted.contact_emails:
        evidence_score += 0.20
    if extracted.leadership:
        has_rich_profile = any(
            member.role or member.linkedin_url for member in extracted.leadership
        )
        evidence_score += 0.20 if has_rich_profile else 0.12
    if len(pages) >= 2:
        evidence_score += 0.10
    else:
        evidence_score += 0.05

    llm_score = max(0.0, min(1.0, float(extracted.confidence_score)))
    blended = (0.4 * llm_score) + (0.6 * evidence_score)
    capped = min(blended, evidence_score + 0.10)
    return round(max(0.0, min(1.0, capped)), 3)
