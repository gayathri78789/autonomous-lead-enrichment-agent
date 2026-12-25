"""HTML cleaning, boilerplate stripping, signal extraction, and LLM context optimization."""

from __future__ import annotations

import re
from typing import Iterable, Optional
from urllib.parse import urlparse, urlunparse

from bs4 import BeautifulSoup, Tag
import trafilatura

from models.company import PageContent

EMAIL_REGEX = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")

IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "domain.com",
    "yourdomain.com",
    "sentry.io",
    "ingest.sentry.io",
    "wixpress.com",
    "test.com",
}

IGNORED_EMAIL_LOCAL_PREFIXES = (
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
    "mailer-daemon",
)

IMAGE_OR_ASSET_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
)

BOILERPLATE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "canvas",
    "template",
    "nav",
    "footer",
    "aside",
)

BOILERPLATE_SELECTORS = (
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[aria-hidden='true']",
    ".cookie-banner",
    "#cookie-banner",
    ".cookie-consent",
    "#onetrust-banner-sdk",
)


def _make_soup(html: str) -> BeautifulSoup:
    """Parse HTML with lxml when available, falling back to Python's html.parser."""
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


def _is_valid_public_email(email: str) -> bool:
    """Filter out asset filenames, noreply addresses, and placeholder domains."""
    lower = email.strip().lower()
    if not lower or "@" not in lower:
        return False
    if lower.endswith(IMAGE_OR_ASSET_SUFFIXES):
        return False
    local_part, _, domain_part = lower.partition("@")
    if not local_part or "." not in domain_part:
        return False
    if any(local_part.startswith(prefix) for prefix in IGNORED_EMAIL_LOCAL_PREFIXES):
        return False
    if domain_part in IGNORED_EMAIL_DOMAINS:
        return False
    return True


def extract_emails(html_or_text: str, soup: Optional[BeautifulSoup] = None) -> list[str]:
    """Extract deduplicated public email addresses from mailto links and visible text."""
    parsed = soup if soup is not None else _make_soup(html_or_text)
    candidates: list[str] = []

    for anchor in parsed.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if href.lower().startswith("mailto:"):
            raw_email = href[7:].split("?")[0].strip()
            candidates.append(raw_email)

    visible_text = parsed.get_text(separator=" ")
    candidates.extend(EMAIL_REGEX.findall(visible_text))

    seen: set[str] = set()
    results: list[str] = []
    for candidate in candidates:
        normalized = candidate.strip().lower().rstrip(".,;:)")
        if _is_valid_public_email(normalized) and normalized not in seen:
            seen.add(normalized)
            results.append(normalized)
    return results


def normalize_linkedin_url(raw_url: str) -> Optional[str]:
    """Normalize LinkedIn profile or company URLs; return None if not a valid LinkedIn link."""
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None
    host = parsed.netloc.lower()
    if host not in {"linkedin.com", "www.linkedin.com"} and not host.endswith(".linkedin.com"):
        return None
    path = parsed.path.rstrip("/")
    if not path or path == "/":
        return None
    if not (
        path.startswith("/in/")
        or path.startswith("/company/")
        or path.startswith("/pub/")
    ):
        return None
    return urlunparse(("https", "www.linkedin.com", path, "", "", ""))


def extract_linkedin_urls(soup: BeautifulSoup) -> list[str]:
    """Extract deduplicated LinkedIn profile and company URLs from anchor tags."""
    seen: set[str] = set()
    results: list[str] = []
    for anchor in soup.find_all("a", href=True):
        normalized = normalize_linkedin_url(str(anchor["href"]))
        if normalized and normalized not in seen:
            seen.add(normalized)
            results.append(normalized)
    return results


def deduplicate_text_blocks(text: str) -> str:
    """Remove consecutive or repeated identical text lines/blocks while preserving order."""
    seen: set[str] = set()
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        fingerprint = line.lower()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _strip_boilerplate(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove scripts, styles, SVGs, navigation, footers, and cookie banners from soup."""
    for tag_name in BOILERPLATE_TAGS:
        for element in soup.find_all(tag_name):
            element.decompose()

    for selector in BOILERPLATE_SELECTORS:
        for element in soup.select(selector):
            if isinstance(element, Tag):
                element.decompose()

    return soup


def clean_html_to_text(html: str, url: str = "") -> tuple[Optional[str], str]:
    """Convert raw HTML into clean, deduplicated text without boilerplate."""
    if not html or not html.strip():
        return None, ""

    soup = _make_soup(html)
    title: Optional[str] = None
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip() or None

    stripped_soup = _strip_boilerplate(soup)
    cleaned_html = str(stripped_soup)

    extracted = trafilatura.extract(
        cleaned_html,
        url=url or None,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        favor_recall=True,
        deduplicate=True,
    )

    if not extracted or len(extracted.strip()) < 100:
        main_container = (
            stripped_soup.find("main")
            or stripped_soup.find("article")
            or stripped_soup.body
            or stripped_soup
        )
        extracted = main_container.get_text(separator="\n")

    cleaned_text = deduplicate_text_blocks(extracted or "")
    return title, cleaned_text


def process_page_html(
    html: str,
    url: str,
    status_code: Optional[int] = None,
) -> PageContent:
    """Extract deterministic signals (emails, LinkedIn URLs) and clean body text for one page."""
    raw_soup = _make_soup(html) if html else _make_soup("")
    emails = extract_emails(html, soup=raw_soup)
    linkedin_urls = extract_linkedin_urls(raw_soup)
    title, cleaned_text = clean_html_to_text(html, url=url)

    return PageContent(
        url=url,
        title=title,
        cleaned_text=cleaned_text,
        char_count=len(cleaned_text),
        emails_found=emails,
        linkedin_urls_found=linkedin_urls,
        status_code=status_code,
    )


def build_llm_context(
    pages: Iterable[PageContent],
    max_chars: int = 24000,
) -> tuple[str, list[str]]:
    """
    Build a token-optimized Markdown context string across crawled pages.

    Returns a tuple of (context_text, included_page_urls) so callers can audit
    exactly which pages were supplied to the LLM.
    """
    sections: list[str] = []
    included_urls: list[str] = []
    seen_lines: set[str] = set()
    used_chars = 0

    for page in pages:
        if not page.cleaned_text and not page.emails_found and not page.linkedin_urls_found:
            continue

        unique_lines: list[str] = []
        for line in page.cleaned_text.splitlines():
            key = line.strip().lower()
            if key and key not in seen_lines:
                seen_lines.add(key)
                unique_lines.append(line)

        header_parts = [f"## SOURCE PAGE: {page.url}"]
        if page.title:
            header_parts.append(f"Title: {page.title}")
        if page.emails_found:
            header_parts.append(f"Emails detected on page: {', '.join(page.emails_found)}")
        if page.linkedin_urls_found:
            header_parts.append(
                f"LinkedIn URLs detected on page: {', '.join(page.linkedin_urls_found)}"
            )

        body = "\n".join(unique_lines)
        section = "\n".join(header_parts) + ("\n" + body if body else "") + "\n"

        remaining = max_chars - used_chars
        if remaining <= 200:
            break

        if len(section) > remaining:
            truncated = section[:remaining].rsplit("\n", 1)[0].strip()
            if truncated:
                sections.append(truncated + "\n[TRUNCATED FOR TOKEN BUDGET]")
                included_urls.append(page.url)
            break

        sections.append(section)
        included_urls.append(page.url)
        used_chars += len(section)

    return "\n".join(sections).strip(), included_urls
