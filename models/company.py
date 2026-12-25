"""Pydantic v2 models for crawled pages, LLM structured extraction, and output export."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _clean_optional_str(value: Any) -> Optional[str]:
    """Normalize empty or whitespace-only strings to None."""
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


class LeadershipMember(BaseModel):
    """Publicly listed leadership or team member discovered on company pages."""

    name: str = Field(..., min_length=1, description="Full name of the leader or team member.")
    role: Optional[str] = Field(default=None, description="Job title or role, if stated.")
    linkedin_url: Optional[str] = Field(
        default=None,
        description="Public LinkedIn profile URL if directly present on the company website.",
    )
    source_url: Optional[str] = Field(
        default=None,
        description="Company webpage URL where this person was found.",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Ensure leadership member names are non-empty after trimming."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Leadership member name cannot be empty.")
        return cleaned

    @field_validator("role", "linkedin_url", "source_url", mode="before")
    @classmethod
    def normalize_optional_fields(cls, value: Any) -> Optional[str]:
        """Convert blank optional strings to None."""
        return _clean_optional_str(value)


class PageContent(BaseModel):
    """Cleaned content and deterministic signals extracted from a single crawled page."""

    url: str
    title: Optional[str] = None
    cleaned_text: str
    char_count: int = Field(default=0, ge=0)
    emails_found: list[str] = Field(default_factory=list)
    linkedin_urls_found: list[str] = Field(default_factory=list)
    status_code: Optional[int] = None


class LLMExtractedCompany(BaseModel):
    """Strict structured output schema enforced on the Gemini LLM response."""

    company_overview: Optional[str] = Field(
        default=None,
        description=(
            "Concise 2-sentence description of the company and its primary products or services."
        ),
    )
    target_audience: Optional[str] = Field(
        default=None,
        description=(
            "Intended customers, industries, or user groups (e.g., developers, startups, enterprises) "
            "supported by evidence on the website."
        ),
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Publicly visible company email addresses found on the website.",
    )
    leadership: list[LeadershipMember] = Field(
        default_factory=list,
        description="Publicly listed executives or team members found on the website.",
    )
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 reflecting evidence quality and completeness.",
    )
    evidence_urls: list[str] = Field(
        default_factory=list,
        description="List of scraped page URLs that support the extracted fields.",
    )
    missing_fields_note: Optional[str] = Field(
        default=None,
        description="Brief note explaining which requested details were unavailable on the crawled pages.",
    )

    @field_validator("company_overview", "target_audience", "missing_fields_note", mode="before")
    @classmethod
    def normalize_text_fields(cls, value: Any) -> Optional[str]:
        """Convert blank strings to None."""
        return _clean_optional_str(value)

    @field_validator("contact_emails", mode="before")
    @classmethod
    def normalize_emails(cls, value: Any) -> list[str]:
        """Normalize email list into deduplicated lowercase strings."""
        if not value:
            return []
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in value:
            email = str(item).strip().lower()
            if email and "@" in email and email not in seen:
                seen.add(email)
                cleaned.append(email)
        return cleaned


class TokenUsage(BaseModel):
    """LLM token consumption and optional documented-rate cost estimate."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0)


class CompanyIntelligence(BaseModel):
    """Final enriched output record for a single target domain."""

    domain: str
    normalized_url: str
    company_overview: Optional[str] = None
    target_audience: Optional[str] = None
    contact_emails: list[str] = Field(default_factory=list)
    leadership: list[LeadershipMember] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    scraped_pages: list[str] = Field(default_factory=list)
    evidence_urls: list[str] = Field(default_factory=list)
    processing_status: Literal["success", "partial", "failed"] = "failed"
    errors: list[str] = Field(default_factory=list)
    token_usage: Optional[TokenUsage] = None
    extracted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize nested company intelligence into a flat CSV-ready dictionary."""
        leadership_names = [member.name for member in self.leadership]
        leadership_roles = [
            f"{member.name}: {member.role or 'Role not specified'}"
            for member in self.leadership
        ]
        linkedin_urls: list[str] = []
        for member in self.leadership:
            if member.linkedin_url and member.linkedin_url not in linkedin_urls:
                linkedin_urls.append(member.linkedin_url)

        return {
            "Domain": self.domain,
            "Company overview": self.company_overview or "",
            "Target audience": self.target_audience or "",
            "Contact emails": " | ".join(self.contact_emails),
            "Leadership names": " | ".join(leadership_names),
            "Leadership roles": " | ".join(leadership_roles),
            "LinkedIn URLs": " | ".join(linkedin_urls),
            "Confidence score": round(self.confidence_score, 3),
            "Scraped page URLs": " | ".join(self.scraped_pages),
            "Processing status": self.processing_status,
            "Errors": " | ".join(self.errors),
            "Input tokens": self.token_usage.input_tokens if self.token_usage else 0,
            "Output tokens": self.token_usage.output_tokens if self.token_usage else 0,
            "Estimated cost (USD)": (
                self.token_usage.estimated_cost_usd
                if self.token_usage and self.token_usage.estimated_cost_usd is not None
                else ""
            ),
        }
