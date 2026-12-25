"""Unit tests for HTML cleaning, LLM extraction, error resilience, and JSON/CSV export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pandas as pd
import pytest

from agent.browser import FetchResult
from agent.crawler import DomainCrawler
from agent.extractor import LeadEnrichmentExtractor
from agent.llm_processor import GeminiLLMProcessor, LLMExtractionError
from config import Settings
from main import export_results
from models.company import LLMExtractedCompany, LeadershipMember, PageContent
from utils.text_cleaner import build_llm_context, process_page_html


class MockBatchFetcher:
    """Mock browser fetcher returning custom pages per URL for end-to-end pipeline tests."""

    def __init__(self, responses: dict[str, FetchResult]) -> None:
        self.responses = responses

    async def fetch_page(self, url: str, timeout_ms: Optional[int] = None) -> FetchResult:
        if url in self.responses:
            return self.responses[url]
        return FetchResult(url=url, final_url=url, status_code=404, html="", error=f"HTTP 404 for {url}")


class MockGeminiModels:
    """Mock Gemini models namespace supporting async generate_content."""

    def __init__(self, responses_by_prompt_token: dict[str, object]) -> None:
        self.responses_by_prompt_token = responses_by_prompt_token

    async def generate_content(self, model: str, contents: str, config: object) -> object:
        for key, resp in self.responses_by_prompt_token.items():
            if key in contents:
                if isinstance(resp, Exception):
                    raise resp
                return resp
        raise RuntimeError("Unexpected prompt in MockGeminiModels")


class MockGeminiClient:
    """Mock google-genai client matching client.aio.models.generate_content."""

    def __init__(self, responses_by_prompt_token: dict[str, object]) -> None:
        self.aio = SimpleNamespace(models=MockGeminiModels(responses_by_prompt_token))


def test_html_cleaning_strips_scripts_nav_footer_and_keeps_signals() -> None:
    html = """
    <html>
      <head>
        <title>TestCo - API Platform</title>
        <style>.hidden { display: none; }</style>
        <script>console.log("secret tracker");</script>
      </head>
      <body>
        <nav><a href="/pricing">Pricing</a><a href="/login">Sign In</a></nav>
        <main>
          <h1>Build APIs Faster</h1>
          <p>TestCo provides an automated testing platform for backend engineering teams.</p>
          <p>TestCo provides an automated testing platform for backend engineering teams.</p>
          <svg><path d="M0 0"></path></svg>
          <a href="https://www.linkedin.com/in/janefounder?trk=pub">Jane Founder</a>
        </main>
        <footer>
          <p>Copyright 2026 TestCo</p>
          <a href="mailto:contact@testco.io">Email Us</a>
        </footer>
      </body>
    </html>
    """
    page = process_page_html(html, url="https://testco.io/", status_code=200)

    assert page.title == "TestCo - API Platform"
    assert "contact@testco.io" in page.emails_found
    assert "https://www.linkedin.com/in/janefounder" in page.linkedin_urls_found
    assert "secret tracker" not in page.cleaned_text
    assert ".hidden" not in page.cleaned_text
    assert "Copyright 2026 TestCo" not in page.cleaned_text
    assert page.cleaned_text.count("automated testing platform") == 1


def test_build_llm_context_respects_char_budget() -> None:
    pages = [
        PageContent(
            url="https://a.com/",
            title="Home",
            cleaned_text="A" * 1800,
            char_count=1800,
        ),
        PageContent(
            url="https://a.com/about",
            title="About",
            cleaned_text="B" * 1800,
            char_count=1800,
        ),
    ]
    context, included = build_llm_context(pages, max_chars=2200)
    assert len(context) <= 2300
    assert "https://a.com/" in included
    assert "[TRUNCATED FOR TOKEN BUDGET]" in context or len(included) == 1


@pytest.mark.asyncio
async def test_llm_processor_strips_hallucinated_emails_and_linkedin_urls() -> None:
    page = PageContent(
        url="https://realco.com/",
        title="RealCo",
        cleaned_text="RealCo builds developer monitoring tools. Contact support@realco.com.",
        char_count=70,
        emails_found=["support@realco.com"],
        linkedin_urls_found=[],
    )
    fake_llm_payload = LLMExtractedCompany(
        company_overview="RealCo builds developer monitoring tools. Engineering teams use it to trace outages.",
        target_audience="Backend developers and SRE teams",
        contact_emails=["support@realco.com", "invented@realco.com"],
        leadership=[
            LeadershipMember(
                name="John Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/fabricated-profile",
                source_url="https://realco.com/",
            )
        ],
        confidence_score=0.9,
        evidence_urls=["https://realco.com/", "https://fake.com/nope"],
    )
    mock_resp = SimpleNamespace(
        parsed=fake_llm_payload,
        text=fake_llm_payload.model_dump_json(),
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=200,
            total_token_count=1200,
        ),
    )
    client = MockGeminiClient({"realco.com": mock_resp})
    processor = GeminiLLMProcessor(api_key="test-key", model="gemini-2.5-flash", client=client)

    context, urls = build_llm_context([page])
    extracted, usage = await processor.extract("realco.com", context, [page], urls)

    assert extracted.contact_emails == ["support@realco.com"]
    assert "invented@realco.com" not in extracted.contact_emails
    assert extracted.leadership[0].linkedin_url is None
    assert extracted.evidence_urls == ["https://realco.com/"]
    assert usage.total_tokens == 1200
    assert usage.estimated_cost_usd is not None and usage.estimated_cost_usd > 0


@pytest.mark.asyncio
async def test_llm_processor_raises_on_invalid_json_response() -> None:
    page = PageContent(url="https://badllm.com/", cleaned_text="Some valid website text.", char_count=24)
    bad_resp = SimpleNamespace(parsed=None, text="{not valid json", usage_metadata=None)
    client = MockGeminiClient({"badllm.com": bad_resp})
    processor = GeminiLLMProcessor(api_key="test-key", model="gemini-2.5-flash", client=client)

    with pytest.raises(LLMExtractionError):
        await processor.extract("badllm.com", "badllm.com text", [page], ["https://badllm.com/"])


@pytest.mark.asyncio
async def test_batch_enrichment_continues_when_one_domain_fails_and_exports_json_csv(
    tmp_path: Path,
) -> None:
    good_html = """
    <html><head><title>GoodCo</title></head>
    <body><main>
      <h1>GoodCo Cloud</h1>
      <p>GoodCo provides managed Postgres databases for software developers and startups.</p>
      <a href="/contact">Contact</a>
    </main>
    <footer><a href="mailto:hello@goodco.dev">hello@goodco.dev</a></footer>
    </body></html>
    """
    sparse_html = """
    <html><head><title>SparseCo</title></head>
    <body><main>
      <p>SparseCo builds AI voice agents for enterprise customer support teams.</p>
    </main></body></html>
    """

    fetcher = MockBatchFetcher(
        {
            "https://goodco.dev/": FetchResult("https://goodco.dev/", "https://goodco.dev/", 200, good_html),
            "https://broken.site/": FetchResult(
                "https://broken.site/",
                "https://broken.site/",
                None,
                "",
                error="TimeoutError: connection timed out",
            ),
            "https://sparse.ai/": FetchResult("https://sparse.ai/", "https://sparse.ai/", 200, sparse_html),
        }
    )

    good_llm = LLMExtractedCompany(
        company_overview="GoodCo provides managed Postgres databases. Startups and developers use it to scale apps.",
        target_audience="Software developers and startups",
        contact_emails=["hello@goodco.dev"],
        leadership=[],
        confidence_score=0.85,
        evidence_urls=["https://goodco.dev/"],
    )
    sparse_llm = LLMExtractedCompany(
        company_overview="SparseCo builds AI voice agents. Enterprises deploy them for automated support.",
        target_audience="Enterprise customer support teams",
        contact_emails=[],
        leadership=[],
        confidence_score=0.55,
        evidence_urls=["https://sparse.ai/"],
    )

    client = MockGeminiClient(
        {
            "goodco.dev": SimpleNamespace(
                parsed=good_llm,
                text=good_llm.model_dump_json(),
                usage_metadata=SimpleNamespace(prompt_token_count=300, candidates_token_count=90, total_token_count=390),
            ),
            "sparse.ai": SimpleNamespace(
                parsed=sparse_llm,
                text=sparse_llm.model_dump_json(),
                usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=70, total_token_count=270),
            ),
        }
    )

    settings = Settings(
        gemini_api_key="fake-key",
        max_pages_per_domain=2,
        respect_robots_txt=False,
        output_dir=tmp_path,
    )
    extractor = LeadEnrichmentExtractor(
        settings=settings,
        crawler=DomainCrawler(max_pages=2, respect_robots_txt=False),
        llm_processor=GeminiLLMProcessor(api_key="fake-key", client=client),
    )

    results = await extractor.enrich_domains(["goodco.dev", "broken.site", "sparse.ai"], fetcher=fetcher)
    assert len(results) == 3

    good_res, broken_res, sparse_res = results
    assert good_res.processing_status == "success"
    assert good_res.contact_emails == ["hello@goodco.dev"]
    assert 0.0 <= good_res.confidence_score <= 1.0

    assert broken_res.processing_status == "failed"
    assert broken_res.confidence_score == 0.0
    assert any("TimeoutError" in err for err in broken_res.errors)

    assert sparse_res.processing_status == "success"
    assert sparse_res.contact_emails == []
    assert sparse_res.leadership == []
    assert sparse_res.confidence_score < good_res.confidence_score

    json_path, csv_path = export_results(results, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded_json["total_domains"] == 3
    assert len(loaded_json["results"]) == 3

    df = pd.read_csv(csv_path)
    assert list(df["Domain"]) == ["goodco.dev", "broken.site", "sparse.ai"]
    assert "Company overview" in df.columns
    assert "Processing status" in df.columns


@pytest.mark.asyncio
async def test_llm_failure_triggers_graceful_partial_fallback() -> None:
    html = """
    <html><head><title>FallbackCo</title></head>
    <body>
      <main><p>FallbackCo builds developer infrastructure tools.</p></main>
      <footer><a href="mailto:team@fallback.io">team@fallback.io</a></footer>
    </body></html>
    """
    fetcher = MockBatchFetcher(
        {"https://fallback.io/": FetchResult("https://fallback.io/", "https://fallback.io/", 200, html)}
    )
    client = MockGeminiClient({"fallback.io": RuntimeError("Gemini quota exceeded")})
    settings = Settings(gemini_api_key="fake-key", max_pages_per_domain=1, respect_robots_txt=False)
    extractor = LeadEnrichmentExtractor(
        settings=settings,
        crawler=DomainCrawler(max_pages=1, respect_robots_txt=False),
        llm_processor=GeminiLLMProcessor(api_key="fake-key", client=client),
    )

    result = await extractor.enrich_domain("fallback.io", fetcher)
    assert result.processing_status == "partial"
    assert result.contact_emails == ["team@fallback.io"]
    assert result.confidence_score <= 0.2
    assert any("LLM API call failed" in err for err in result.errors)

