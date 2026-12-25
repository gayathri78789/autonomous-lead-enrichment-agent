"""Google Gemini structured output extraction with Pydantic validation and token/cost tracking."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

from google import genai
from google.genai import types
from pydantic import ValidationError

from agent.resilience import classify_error, retry_async
from models.company import (
    LLMExtractedCompany,
    LeadershipMember,
    PageContent,
    TokenUsage,
)

# Documented standard paid-tier rates in USD per 1M tokens.
GEMINI_PRICING_PER_MILLION: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}

SYSTEM_INSTRUCTION = (
    "You are an expert B2B lead enrichment analyst. "
    "Extract structured company intelligence strictly from the provided website text. "
    "Follow these rules rigorously:\n"
    "1. Never invent, guess, or extrapolate facts not present in the provided pages.\n"
    "2. Never invent email addresses or guess email patterns (e.g. do not guess contact@).\n"
    "3. Never invent leadership names, titles, or LinkedIn URLs. Only include founders, "
    "executives, or team members who work at the TARGET company itself; strictly EXCLUDE "
    "customer testimonial authors, case-study interviewees, or external partner quotes "
    "(such as quotes on /customers or /solutions pages). If unavailable, return [].\n"
    "4. Keep company_overview to a concise two-sentence summary of the company and its products/services.\n"
    "5. Base confidence_score (0.0 to 1.0) honestly on evidence completeness; missing emails or "
    "leadership must reduce confidence.\n"
    "6. Populate evidence_urls only with URLs present in the supplied source pages."
)


class LLMExtractionError(RuntimeError):
    """Raised when LLM extraction fails or returns unparseable output."""


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> Optional[float]:
    """Estimate API cost in USD from documented per-million token rates, if known."""
    normalized_model = model.strip().lower()
    rates: Optional[dict[str, float]] = None
    for prefix, model_rates in GEMINI_PRICING_PER_MILLION.items():
        if normalized_model.startswith(prefix):
            rates = model_rates
            break
    if rates is None:
        return None
    cost = (input_tokens / 1_000_000.0) * rates["input"] + (
        output_tokens / 1_000_000.0
    ) * rates["output"]
    return round(cost, 6)


def sanitize_extracted_company(
    extracted: LLMExtractedCompany,
    pages: list[PageContent],
    context_text: str,
    included_urls: list[str],
) -> LLMExtractedCompany:
    """
    Verify LLM outputs against retrieved page evidence so no fabricated emails,
    LinkedIn URLs, or fake source URLs survive validation.
    """
    lower_context = context_text.lower()
    known_emails = {email.lower() for p in pages for email in p.emails_found}
    known_linkedin = {url.lower().rstrip("/") for p in pages for url in p.linkedin_urls_found}
    allowed_urls = set(included_urls)

    verified_emails: list[str] = []
    seen_emails: set[str] = set()
    for email in extracted.contact_emails:
        norm = email.strip().lower()
        if (norm in known_emails or norm in lower_context) and norm not in seen_emails:
            seen_emails.add(norm)
            verified_emails.append(norm)

    for deterministic_email in sorted(known_emails):
        if deterministic_email not in seen_emails:
            seen_emails.add(deterministic_email)
            verified_emails.append(deterministic_email)

    verified_leadership: list[LeadershipMember] = []
    for member in extracted.leadership:
        linkedin_url = member.linkedin_url
        if linkedin_url:
            norm_li = linkedin_url.strip().rstrip("/").lower()
            if norm_li not in known_linkedin and norm_li not in lower_context:
                linkedin_url = None
        source_url = member.source_url if member.source_url in allowed_urls else None
        if source_url and ("/customers/" in source_url.lower() or "/case-studies/" in source_url.lower()):
            continue
        verified_leadership.append(
            LeadershipMember(
                name=member.name,
                role=member.role,
                linkedin_url=linkedin_url,
                source_url=source_url,
            )
        )

    verified_evidence = [u for u in extracted.evidence_urls if u in allowed_urls]
    if not verified_evidence:
        verified_evidence = list(included_urls)

    return LLMExtractedCompany(
        company_overview=extracted.company_overview,
        target_audience=extracted.target_audience,
        contact_emails=verified_emails,
        leadership=verified_leadership,
        confidence_score=extracted.confidence_score,
        evidence_urls=verified_evidence,
        missing_fields_note=extracted.missing_fields_note,
    )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional Markdown code fences around JSON responses."""
    cleaned = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else cleaned


def parse_llm_response(response: Any) -> LLMExtractedCompany:
    """Parse and strictly validate a Gemini response object into LLMExtractedCompany."""
    parsed_obj = getattr(response, "parsed", None)
    if isinstance(parsed_obj, LLMExtractedCompany):
        return parsed_obj
    if isinstance(parsed_obj, dict):
        return LLMExtractedCompany.model_validate(parsed_obj)

    raw_text = getattr(response, "text", None)
    if not raw_text or not str(raw_text).strip():
        raise LLMExtractionError("LLM returned an empty response.")

    json_payload = _strip_json_fences(str(raw_text))
    return LLMExtractedCompany.model_validate_json(json_payload)


def extract_token_usage(response: Any, model: str) -> TokenUsage:
    """Extract real token usage counts from Gemini response metadata."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return TokenUsage()

    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_token_count", input_tokens + output_tokens) or 0
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd(model, input_tokens, output_tokens),
    )


class GeminiLLMProcessor:
    """Structured information extractor powered by Google Gemini API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        client: Optional[Any] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.logger = logger or logging.getLogger("lead_enrichment.llm")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMExtractionError(
                "GEMINI_API_KEY is not configured. Set it in your .env file."
            )
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_prompt(self, domain: str, context_text: str) -> str:
        return (
            f"Target Company Domain: {domain}\n\n"
            f"Analyze the cleaned website excerpts below and extract structured lead intelligence for {domain}.\n"
            f"CRITICAL: Only include executives, founders, or employees who work directly at {domain}. "
            "Do NOT include customer testimonial authors or case-study interviewees.\n"
            "If a category has no clear evidence, use null (for text) or [] (for lists).\n\n"
            f"{context_text}"
        )

    async def extract(
        self,
        domain: str,
        context_text: str,
        pages: list[PageContent],
        included_urls: list[str],
    ) -> tuple[LLMExtractedCompany, TokenUsage]:
        """Send cleaned context to Gemini and return validated intelligence + token usage."""
        client = self._get_client()
        prompt = self._build_prompt(domain, context_text)

        @retry_async(max_attempts=3, base_delay=1.5, max_delay=10.0, logger=self.logger)
        async def _call_gemini() -> Any:
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=LLMExtractedCompany,
            )
            aio_client = getattr(client, "aio", None)
            if aio_client is not None:
                return await aio_client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
            return await asyncio.to_thread(
                client.models.generate_content,
                model=self.model,
                contents=prompt,
                config=config,
            )

        try:
            response = await _call_gemini()
            parsed = parse_llm_response(response)
            sanitized = sanitize_extracted_company(
                parsed,
                pages=pages,
                context_text=context_text,
                included_urls=included_urls,
            )
            usage = extract_token_usage(response, self.model)
            return sanitized, usage
        except (ValidationError, LLMExtractionError) as exc:
            raise LLMExtractionError(f"LLM structured validation failed: {classify_error(exc)}") from exc
        except Exception as exc:
            raise LLMExtractionError(f"LLM API call failed: {classify_error(exc)}") from exc
