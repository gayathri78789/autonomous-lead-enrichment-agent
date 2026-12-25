"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_TARGET_DOMAINS: list[str] = [
    "postman.com",
    "supabase.com",
    "vapi.ai",
]

DEFAULT_USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def _parse_bool(value: str | None, default: bool) -> bool:
    """Parse boolean environment variable strings safely."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, minimum: int = 1) -> int:
    """Parse positive integer environment variable strings safely."""
    if value is None:
        return default
    try:
        parsed = int(value.strip())
        return max(parsed, minimum)
    except ValueError:
        return default


def _parse_domains(value: str | None) -> list[str]:
    """Parse comma-separated target domains from environment."""
    if not value:
        return list(DEFAULT_TARGET_DOMAINS)
    domains = [item.strip() for item in value.split(",") if item.strip()]
    return domains or list(DEFAULT_TARGET_DOMAINS)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the lead enrichment pipeline."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    max_pages_per_domain: int = 6
    page_timeout_ms: int = 45000
    concurrent_domains: int = 1
    respect_robots_txt: bool = True
    max_chars_for_llm: int = 24000
    headless: bool = True
    target_domains: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_DOMAINS))
    output_dir: Path = Path("output")
    log_level: str = "INFO"
    user_agent: str = DEFAULT_USER_AGENT


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load environment variables from .env and return validated Settings."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=True)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        max_pages_per_domain=_parse_int(os.getenv("MAX_PAGES_PER_DOMAIN"), default=6, minimum=1),
        page_timeout_ms=_parse_int(os.getenv("PAGE_TIMEOUT_MS"), default=45000, minimum=1000),
        concurrent_domains=_parse_int(os.getenv("CONCURRENT_DOMAINS"), default=1, minimum=1),
        respect_robots_txt=_parse_bool(os.getenv("RESPECT_ROBOTS_TXT"), default=True),
        max_chars_for_llm=_parse_int(os.getenv("MAX_CHARS_FOR_LLM"), default=24000, minimum=2000),
        headless=_parse_bool(os.getenv("HEADLESS"), default=True),
        target_domains=_parse_domains(os.getenv("TARGET_DOMAINS")),
        output_dir=Path(os.getenv("OUTPUT_DIR", "output").strip() or "output"),
        log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
        user_agent=os.getenv("USER_AGENT", DEFAULT_USER_AGENT).strip() or DEFAULT_USER_AGENT,
    )
