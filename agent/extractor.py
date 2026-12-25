"""End-to-end domain enrichment orchestrator combining crawling, cleaning, and LLM extraction."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from agent.browser import PlaywrightBrowserManager
from agent.crawler import DomainCrawler, PageFetcher, normalize_domain
from agent.llm_processor import GeminiLLMProcessor
from agent.resilience import classify_error, compute_grounded_confidence
from config import Settings
from models.company import CompanyIntelligence, TokenUsage
from utils.text_cleaner import build_llm_context


class LeadEnrichmentExtractor:
    """Coordinates domain crawling, token optimization, LLM extraction, and graceful fallbacks."""

    def __init__(
        self,
        settings: Settings,
        crawler: Optional[DomainCrawler] = None,
        llm_processor: Optional[GeminiLLMProcessor] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.settings = settings
        self.logger = logger or logging.getLogger("lead_enrichment.extractor")
        self.crawler = crawler or DomainCrawler(
            max_pages=settings.max_pages_per_domain,
            respect_robots_txt=settings.respect_robots_txt,
            user_agent=settings.user_agent,
            logger=self.logger,
        )
        self.llm_processor = llm_processor or GeminiLLMProcessor(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            logger=self.logger,
        )

    async def enrich_domain(self, domain: str, fetcher: PageFetcher) -> CompanyIntelligence:
        """Process a single domain with full error isolation so batch runs never crash."""
        cleaned_domain = domain.strip()
        try:
            normalized_url = normalize_domain(cleaned_domain)
        except Exception as exc:
            msg = classify_error(exc)
            self.logger.error("Invalid domain %r: %s", domain, msg)
            return CompanyIntelligence(
                domain=cleaned_domain or str(domain),
                normalized_url="",
                processing_status="failed",
                errors=[msg],
                confidence_score=0.0,
            )

        try:
            crawl_result = await self.crawler.crawl_domain(cleaned_domain, fetcher)
        except Exception as exc:
            msg = f"Unexpected crawl failure: {classify_error(exc)}"
            self.logger.exception("Crawl failed for %s", cleaned_domain)
            return CompanyIntelligence(
                domain=cleaned_domain,
                normalized_url=normalized_url,
                processing_status="failed",
                errors=[msg],
                confidence_score=0.0,
            )

        scraped_urls = [page.url for page in crawl_result.pages]
        deterministic_emails: list[str] = []
        for page in crawl_result.pages:
            for email in page.emails_found:
                if email not in deterministic_emails:
                    deterministic_emails.append(email)

        if not crawl_result.pages:
            errors = crawl_result.errors or [f"No accessible web content retrieved for {cleaned_domain}."]
            return CompanyIntelligence(
                domain=cleaned_domain,
                normalized_url=normalized_url,
                scraped_pages=[],
                processing_status="failed",
                errors=errors,
                confidence_score=0.0,
            )

        context_text, included_urls = build_llm_context(
            crawl_result.pages,
            max_chars=self.settings.max_chars_for_llm,
        )
        if not context_text:
            errors = list(crawl_result.errors)
            errors.append("Crawled pages contained no meaningful text after cleaning.")
            return CompanyIntelligence(
                domain=cleaned_domain,
                normalized_url=normalized_url,
                contact_emails=deterministic_emails,
                scraped_pages=scraped_urls,
                evidence_urls=scraped_urls,
                processing_status="partial" if deterministic_emails else "failed",
                errors=errors,
                confidence_score=0.1 if deterministic_emails else 0.0,
            )

        self.logger.info(
            "Prepared %d chars across %d page(s) for LLM extraction (%s).",
            len(context_text),
            len(included_urls),
            cleaned_domain,
        )

        try:
            extracted, token_usage = await self.llm_processor.extract(
                domain=cleaned_domain,
                context_text=context_text,
                pages=crawl_result.pages,
                included_urls=included_urls,
            )
            grounded_confidence = compute_grounded_confidence(extracted, crawl_result.pages)
            return CompanyIntelligence(
                domain=cleaned_domain,
                normalized_url=normalized_url,
                company_overview=extracted.company_overview,
                target_audience=extracted.target_audience,
                contact_emails=extracted.contact_emails,
                leadership=extracted.leadership,
                confidence_score=grounded_confidence,
                scraped_pages=scraped_urls,
                evidence_urls=extracted.evidence_urls,
                processing_status="success",
                errors=crawl_result.errors,
                token_usage=token_usage,
            )
        except Exception as exc:
            err_msg = classify_error(exc)
            self.logger.error("LLM fallback triggered for %s: %s", cleaned_domain, err_msg)
            errors = list(crawl_result.errors) + [err_msg]
            return CompanyIntelligence(
                domain=cleaned_domain,
                normalized_url=normalized_url,
                contact_emails=deterministic_emails,
                scraped_pages=scraped_urls,
                evidence_urls=included_urls,
                processing_status="partial",
                errors=errors,
                confidence_score=0.15 if deterministic_emails else 0.05,
                token_usage=TokenUsage(),
            )

    async def enrich_domains(
        self,
        domains: list[str],
        fetcher: Optional[PageFetcher] = None,
    ) -> list[CompanyIntelligence]:
        """Enrich multiple domains concurrently while preserving input order."""
        semaphore = asyncio.Semaphore(self.settings.concurrent_domains)

        async def _run_with_limit(domain: str, active_fetcher: PageFetcher) -> CompanyIntelligence:
            async with semaphore:
                return await self.enrich_domain(domain, active_fetcher)

        if fetcher is not None:
            tasks = [_run_with_limit(domain, fetcher) for domain in domains]
            return list(await asyncio.gather(*tasks))

        async with PlaywrightBrowserManager(
            headless=self.settings.headless,
            user_agent=self.settings.user_agent,
            timeout_ms=self.settings.page_timeout_ms,
            logger=self.logger,
        ) as browser:
            tasks = [_run_with_limit(domain, browser) for domain in domains]
            return list(await asyncio.gather(*tasks))
