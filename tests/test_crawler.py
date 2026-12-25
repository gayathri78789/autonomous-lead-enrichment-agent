"""Unit tests for URL normalization, link discovery, duplicate prevention, and crawl resilience."""

from __future__ import annotations

from typing import Optional

import pytest

from agent.browser import FetchResult, detect_bot_block
from agent.crawler import (
    DomainCrawler,
    deduplicate_urls,
    discover_internal_links,
    is_internal_url,
    normalize_domain,
    normalize_url,
)


class MockFetcher:
    """In-memory fake browser fetcher for deterministic crawler tests."""

    def __init__(self, responses: dict[str, FetchResult]) -> None:
        self.responses = responses
        self.visited_calls: list[str] = []

    async def fetch_page(self, url: str, timeout_ms: Optional[int] = None) -> FetchResult:
        self.visited_calls.append(url)
        if url in self.responses:
            return self.responses[url]
        return FetchResult(
            url=url,
            final_url=url,
            status_code=404,
            html="",
            error=f"HTTP 404 Not Found for {url}",
        )


def test_normalize_domain() -> None:
    assert normalize_domain("postman.com") == "https://postman.com"
    assert normalize_domain("  https://SUPABASE.com/  ") == "https://supabase.com"
    with pytest.raises(ValueError):
        normalize_domain("   ")


def test_normalize_url_and_deduplicate() -> None:
    u1 = "https://Example.com/about/?utm_source=x#team"
    u2 = "https://example.com/about"
    assert normalize_url(u1) == "https://example.com/about"
    assert deduplicate_urls([u1, u2, "https://example.com/contact/"]) == [
        "https://example.com/about",
        "https://example.com/contact",
    ]


def test_is_internal_url() -> None:
    assert is_internal_url("https://www.postman.com/company", "postman.com")
    assert is_internal_url("https://postman.com/pricing", "www.postman.com")
    assert not is_internal_url("https://twitter.com/postman", "postman.com")
    assert not is_internal_url("https://postman.com/whitepaper.pdf", "postman.com")
    assert not is_internal_url("mailto:support@postman.com", "postman.com")


def test_discover_internal_links_ranks_high_value_pages_first() -> None:
    html = """
    <html><body>
      <a href="/blog/new-release">Blog</a>
      <a href="/jp/about">About JP</a>
      <a href="/about">About Us</a>
      <a href="/contact?utm_campaign=footer">Contact</a>
      <a href="/team/">Leadership Team</a>
      <a href="https://external.org/partner">External</a>
    </body></html>
    """
    links = discover_internal_links(html, "https://example.com/", "example.com")
    urls = [u for u, _ in links]
    assert "https://external.org/partner" not in urls
    assert urls.index("https://example.com/about") < urls.index("https://example.com/jp/about")
    assert urls.index("https://example.com/about") < urls.index("https://example.com/blog/new-release")
    assert urls.index("https://example.com/team") < urls.index("https://example.com/blog/new-release")
    assert "https://example.com/contact" in urls


@pytest.mark.asyncio
async def test_crawler_prevents_duplicate_visits_and_handles_404s() -> None:
    home_html = """
    <html><head><title>Acme Home</title></head>
    <body>
      <main>
        <p>Acme builds automated developer APIs for cloud startups and enterprises.</p>
        <a href="/about">About</a>
        <a href="/about/">About Duplicate</a>
        <a href="/about#leadership">About Anchor</a>
        <a href="/contact">Contact</a>
        <a href="/missing-page">Broken Link</a>
      </main>
    </body></html>
    """
    about_html = """
    <html><head><title>About Acme</title></head>
    <body>
      <main>
        <p>Founded by Alice Smith (CEO) to simplify cloud API workflows.</p>
        <a href="https://www.linkedin.com/in/alicesmith">Alice LinkedIn</a>
      </main>
    </body></html>
    """
    contact_html = """
    <html><head><title>Contact Acme</title></head>
    <body>
      <main>
        <p>Reach our support team at support@acme.com or sales@acme.com.</p>
      </main>
    </body></html>
    """

    fetcher = MockFetcher(
        {
            "https://acme.com/": FetchResult("https://acme.com/", "https://acme.com/", 200, home_html),
            "https://acme.com/about": FetchResult("https://acme.com/about", "https://acme.com/about", 200, about_html),
            "https://acme.com/contact": FetchResult("https://acme.com/contact", "https://acme.com/contact", 200, contact_html),
        }
    )

    crawler = DomainCrawler(max_pages=4, respect_robots_txt=False)
    result = await crawler.crawl_domain("acme.com", fetcher)

    scraped = [p.url for p in result.pages]
    assert "https://acme.com/" in scraped
    assert "https://acme.com/about" in scraped
    assert "https://acme.com/contact" in scraped
    assert fetcher.visited_calls.count("https://acme.com/about") == 1
    assert any("404" in err for err in result.errors)


@pytest.mark.asyncio
async def test_crawler_handles_homepage_timeout_gracefully() -> None:
    fetcher = MockFetcher(
        {
            "https://slowsite.com/": FetchResult(
                url="https://slowsite.com/",
                final_url="https://slowsite.com/",
                status_code=None,
                html="",
                error="TimeoutError: Timeout loading https://slowsite.com/",
            )
        }
    )
    crawler = DomainCrawler(max_pages=3, respect_robots_txt=False)
    result = await crawler.crawl_domain("slowsite.com", fetcher)

    assert result.pages == []
    assert len(result.errors) == 1
    assert "TimeoutError" in result.errors[0]


def test_detect_bot_block() -> None:
    assert detect_bot_block(403, "<html><title>Attention Required! | Cloudflare</title></html>")
    assert not detect_bot_block(200, "<html><body><p>Welcome to Acme API platform.</p></body></html>")
