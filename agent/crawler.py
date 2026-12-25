"""Autonomous internal page discovery, URL normalization, robots.txt checking, and crawling."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup

from agent.browser import FetchResult
from config import DEFAULT_USER_AGENT
from models.company import PageContent
from utils.text_cleaner import process_page_html

TRACKING_QUERY_PARAMS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "source",
}

NON_HTML_EXTENSIONS = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".mp3",
    ".xml",
    ".json",
    ".css",
    ".js",
    ".woff",
    ".woff2",
)

HIGH_PRIORITY_KEYWORDS = (
    "about",
    "about-us",
    "company",
    "team",
    "leadership",
    "founders",
    "people",
    "executive",
    "who-we-are",
)

MEDIUM_PRIORITY_KEYWORDS = (
    "contact",
    "contact-us",
    "pricing",
    "plans",
    "enterprise",
    "solutions",
    "customers",
    "use-cases",
    "product",
    "platform",
    "developers",
)

LOW_PRIORITY_KEYWORDS = (
    "blog",
    "changelog",
    "docs",
    "documentation",
    "api-reference",
    "careers",
    "jobs",
    "legal",
    "privacy",
    "terms",
    "cookie",
    "status",
    "login",
    "signin",
    "signup",
    "register",
)

LOCALIZED_PATH_PREFIXES = (
    "/jp/",
    "/ja/",
    "/fr/",
    "/de/",
    "/es/",
    "/pt/",
    "/zh/",
    "/ko/",
    "/it/",
    "/ru/",
    "/ar/",
    "/tr/",
    "/nl/",
    "/id/",
    "/vi/",
)

SEED_CANDIDATE_PATHS = (
    "/about",
    "/about-us",
    "/company",
    "/team",
    "/contact",
    "/pricing",
)


class PageFetcher(Protocol):
    """Protocol satisfied by PlaywrightBrowserManager and test mocks."""

    async def fetch_page(self, url: str, timeout_ms: Optional[int] = None) -> FetchResult:
        ...


@dataclass
class CrawlResult:
    """Aggregated crawl output for a single domain."""

    domain: str
    normalized_url: str
    pages: list[PageContent] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def normalize_domain(domain_or_url: str) -> str:
    """Normalize a bare domain or URL into a canonical HTTPS root URL."""
    raw = domain_or_url.strip()
    if not raw:
        raise ValueError("Domain cannot be empty.")
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    if not parsed.netloc:
        raise ValueError(f"Invalid domain or URL: {domain_or_url!r}")
    scheme = parsed.scheme.lower() if parsed.scheme.lower() in {"http", "https"} else "https"
    netloc = parsed.netloc.lower().rstrip(".")
    return f"{scheme}://{netloc}"


def _strip_www(netloc: str) -> str:
    """Strip leading www. and default port for domain equivalence checks."""
    host = netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def normalize_url(url: str) -> str:
    """Canonicalize an HTTP/HTTPS URL for duplicate detection."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]

    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    query_str = urlencode(sorted(filtered_query))
    return urlunparse((scheme, netloc, path, "", query_str, ""))


def is_internal_url(candidate_url: str, root_netloc: str) -> bool:
    """Return True if candidate_url belongs to the same domain and looks like an HTML page."""
    try:
        parsed = urlparse(candidate_url)
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc:
        return False
    if _strip_www(parsed.netloc) != _strip_www(root_netloc):
        return False

    lower_path = parsed.path.lower()
    if any(lower_path.endswith(ext) for ext in NON_HTML_EXTENSIONS):
        return False
    return True


def score_link_relevance(url: str, anchor_text: str = "") -> int:
    """Score internal URLs so company, team, contact, and pricing pages are visited first."""
    parsed = urlparse(url)
    path = parsed.path.lower()
    anchor = anchor_text.strip().lower()

    if path in {"", "/"}:
        return 10

    score = 0
    for kw in HIGH_PRIORITY_KEYWORDS:
        if f"/{kw}" in path or path.endswith(kw):
            score += 100
        elif kw in anchor:
            score += 60

    for kw in MEDIUM_PRIORITY_KEYWORDS:
        if f"/{kw}" in path or path.endswith(kw):
            score += 70
        elif kw in anchor:
            score += 40

    for kw in LOW_PRIORITY_KEYWORDS:
        if f"/{kw}" in path or kw in path:
            score -= 65

    if path.startswith(LOCALIZED_PATH_PREFIXES):
        score -= 150

    # Prefer top-level clean pages over deeply nested URLs.
    depth = len([seg for seg in path.split("/") if seg])
    score -= max(0, depth - 2) * 15
    if parsed.query:
        score -= 20

    return score


def discover_internal_links(
    html: str,
    current_url: str,
    root_netloc: str,
) -> list[tuple[str, int]]:
    """Extract, normalize, deduplicate, and rank internal links from an HTML document."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")

    best_scores: dict[str, int] = {}
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        resolved = urljoin(current_url, href)
        if not is_internal_url(resolved, root_netloc):
            continue
        canonical = normalize_url(resolved)
        score = score_link_relevance(canonical, anchor.get_text(" ", strip=True))
        if canonical not in best_scores or score > best_scores[canonical]:
            best_scores[canonical] = score

    return sorted(best_scores.items(), key=lambda item: item[1], reverse=True)


class RobotsGuard:
    """Fetches and caches robots.txt rules per origin with safe fallback on fetch errors."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, timeout_sec: float = 5.0) -> None:
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec
        self._cache: dict[str, Optional[RobotFileParser]] = {}

    def _fetch_robots_sync(self, robots_url: str) -> Optional[RobotFileParser]:
        req = Request(robots_url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            parser = RobotFileParser()
            parser.set_url(robots_url)
            parser.parse(raw.splitlines())
            return parser
        except Exception:
            return None

    async def is_allowed(self, url: str) -> bool:
        """Check whether crawling `url` is permitted by robots.txt."""
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._cache:
            robots_url = f"{origin}/robots.txt"
            self._cache[origin] = await asyncio.to_thread(self._fetch_robots_sync, robots_url)

        parser = self._cache[origin]
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)


class DomainCrawler:
    """Discovers and crawls high-value internal company pages within configurable limits."""

    def __init__(
        self,
        max_pages: int = 6,
        respect_robots_txt: bool = True,
        user_agent: str = DEFAULT_USER_AGENT,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.max_pages = max(1, max_pages)
        self.respect_robots_txt = respect_robots_txt
        self.robots_guard = RobotsGuard(user_agent=user_agent)
        self.logger = logger or logging.getLogger("lead_enrichment.crawler")

    async def crawl_domain(
        self,
        domain: str,
        fetcher: PageFetcher,
    ) -> CrawlResult:
        """Crawl homepage and top-ranked internal pages for a single domain."""
        root_url = normalize_domain(domain)
        homepage_url = normalize_url(root_url)
        root_netloc = urlparse(homepage_url).netloc

        result = CrawlResult(domain=domain.strip(), normalized_url=root_url)
        visited: set[str] = set()
        candidate_scores: dict[str, int] = {}

        if self.respect_robots_txt and not await self.robots_guard.is_allowed(homepage_url):
            msg = f"Crawling disallowed by robots.txt for {homepage_url}"
            self.logger.warning(msg)
            result.errors.append(msg)
            return result

        self.logger.info("Crawling homepage: %s", homepage_url)
        visited.add(homepage_url)
        home_fetch = await fetcher.fetch_page(homepage_url)

        if not home_fetch.ok:
            if home_fetch.error:
                result.errors.append(home_fetch.error)
            return result

        actual_home_url = normalize_url(home_fetch.final_url or homepage_url)
        visited.add(actual_home_url)
        effective_netloc = urlparse(actual_home_url).netloc or root_netloc

        home_page = process_page_html(
            home_fetch.html,
            url=actual_home_url,
            status_code=home_fetch.status_code,
        )
        result.pages.append(home_page)

        for link_url, score in discover_internal_links(
            home_fetch.html,
            actual_home_url,
            effective_netloc,
        ):
            if link_url not in visited:
                candidate_scores[link_url] = score

        # Seed standard company paths at moderate priority if not already discovered.
        base_origin = f"{urlparse(actual_home_url).scheme}://{effective_netloc}"
        for seed_path in SEED_CANDIDATE_PATHS:
            seed_url = normalize_url(urljoin(base_origin, seed_path))
            if seed_url not in visited and seed_url not in candidate_scores:
                candidate_scores[seed_url] = 25

        while candidate_scores and len(result.pages) < self.max_pages:
            next_url, score = max(candidate_scores.items(), key=lambda item: item[1])
            del candidate_scores[next_url]

            if next_url in visited:
                continue
            if score < -20 and len(result.pages) >= 1:
                continue

            if self.respect_robots_txt and not await self.robots_guard.is_allowed(next_url):
                self.logger.info("Skipping %s (disallowed by robots.txt)", next_url)
                visited.add(next_url)
                continue

            visited.add(next_url)
            self.logger.info(
                "Visiting internal page (%d/%d): %s [score=%d]",
                len(result.pages) + 1,
                self.max_pages,
                next_url,
                score,
            )
            page_fetch = await fetcher.fetch_page(next_url)
            if not page_fetch.ok:
                if page_fetch.error:
                    result.errors.append(page_fetch.error)
                continue

            canonical_final = normalize_url(page_fetch.final_url or next_url)
            if canonical_final != next_url and canonical_final in visited:
                continue
            visited.add(canonical_final)

            page_content = process_page_html(
                page_fetch.html,
                url=canonical_final,
                status_code=page_fetch.status_code,
            )
            if page_content.cleaned_text or page_content.emails_found or page_content.linkedin_urls_found:
                result.pages.append(page_content)

            for discovered_url, d_score in discover_internal_links(
                page_fetch.html,
                canonical_final,
                effective_netloc,
            ):
                if discovered_url not in visited:
                    prev = candidate_scores.get(discovered_url, -999)
                    if d_score > prev:
                        candidate_scores[discovered_url] = d_score

        return result


def deduplicate_urls(urls: Iterable[str]) -> list[str]:
    """Normalize and deduplicate a sequence of URLs preserving order."""
    seen: set[str] = set()
    output: list[str] = []
    for url in urls:
        norm = normalize_url(url)
        if norm not in seen:
            seen.add(norm)
            output.append(norm)
    return output
