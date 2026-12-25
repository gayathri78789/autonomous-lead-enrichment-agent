"""Playwright headless browser manager with anti-bot detection and resilient page fetching."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from playwright.async_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Playwright,
    Route,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

from agent.resilience import classify_error, retry_async
from config import DEFAULT_USER_AGENT

BOT_BLOCK_MARKERS = (
    "cf-browser-verification",
    "attention required! | cloudflare",
    "checking your browser before accessing",
    "verify you are human",
    "enable javascript and cookies to continue",
    "px-captcha",
    "g-recaptcha",
    "hcaptcha",
)

BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}


@dataclass
class FetchResult:
    """Result of fetching a single webpage via Playwright."""

    url: str
    final_url: str
    status_code: Optional[int]
    html: str
    error: Optional[str] = None
    bot_blocked: bool = False

    @property
    def ok(self) -> bool:
        """Return True when page loaded cleanly without errors or bot blocks."""
        return self.error is None and not self.bot_blocked and bool(self.html.strip())


def detect_bot_block(status_code: Optional[int], html: str) -> bool:
    """Detect common anti-bot or WAF challenge responses."""
    lower_html = (html or "").lower()
    if any(marker in lower_html for marker in BOT_BLOCK_MARKERS):
        return True
    if status_code in {403, 429} and len(lower_html) < 8000:
        if "cloudflare" in lower_html or "access denied" in lower_html or "captcha" in lower_html:
            return True
    return False


class PlaywrightBrowserManager:
    """Async context manager wrapping a shared headless Chromium instance."""

    def __init__(
        self,
        headless: bool = True,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_ms: int = 25000,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.headless = headless
        self.user_agent = user_agent
        self.timeout_ms = timeout_ms
        self.logger = logger or logging.getLogger("lead_enrichment.browser")
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None

    async def __aenter__(self) -> "PlaywrightBrowserManager":
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            args=["--disable-blink-features=AutomationControlled", "--no-sandbox"],
        )
        self._context = await self._browser.new_context(
            user_agent=self.user_agent,
            viewport={"width": 1366, "height": 900},
            ignore_https_errors=True,
            locale="en-US",
        )
        await self._context.route("**/*", self._handle_route)
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._context is not None:
            await self._context.close()
        if self._browser is not None:
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()

    @staticmethod
    async def _handle_route(route: Route) -> None:
        """Skip heavy binary assets (images/media/fonts) while preserving scripts and DOM."""
        if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
            await route.abort()
        else:
            await route.continue_()

    async def _navigate_once(self, url: str, timeout_ms: int) -> FetchResult:
        """Perform a single Playwright navigation attempt; raises on transient failure."""
        if self._context is None:
            raise RuntimeError("Browser context not initialized. Use 'async with'.")

        page = await self._context.new_page()
        page.set_default_timeout(timeout_ms)
        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            status_code = response.status if response is not None else None
            final_url = page.url or url

            # Allow client-side JS frameworks (React/Next.js) a brief moment to hydrate.
            try:
                await page.wait_for_load_state("networkidle", timeout=min(4000, timeout_ms))
            except PlaywrightTimeoutError:
                pass
            await page.wait_for_timeout(600)

            html = await page.content()

            if status_code is not None and status_code == 404:
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html="",
                    error=f"HTTP 404 Not Found for {url}",
                )

            if detect_bot_block(status_code, html):
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html="",
                    error=f"Bot protection or challenge detected (HTTP {status_code}) at {url}",
                    bot_blocked=True,
                )

            if status_code is not None and status_code >= 500:
                raise ConnectionError(f"Server returned HTTP {status_code} for {url}")

            if status_code is not None and status_code >= 400:
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html="",
                    error=f"HTTP {status_code} error for {url}",
                )

            if not html or not html.strip():
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html="",
                    error=f"Empty HTML content returned for {url}",
                )

            return FetchResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                html=html,
            )
        finally:
            await page.close()

    async def fetch_page(self, url: str, timeout_ms: Optional[int] = None) -> FetchResult:
        """Fetch a webpage safely with retries on transient errors and structured failure return."""
        effective_timeout = timeout_ms or self.timeout_ms

        @retry_async(max_attempts=2, base_delay=1.0, max_delay=4.0, logger=self.logger)
        async def _attempt() -> FetchResult:
            try:
                return await self._navigate_once(url, effective_timeout)
            except PlaywrightTimeoutError as exc:
                raise TimeoutError(f"Timeout loading {url}: {exc}") from exc
            except PlaywrightError as exc:
                raise ConnectionError(f"Browser error loading {url}: {exc}") from exc

        try:
            return await _attempt()
        except Exception as exc:
            error_msg = classify_error(exc)
            self.logger.warning("Failed to fetch %s: %s", url, error_msg)
            return FetchResult(
                url=url,
                final_url=url,
                status_code=None,
                html="",
                error=error_msg,
            )
