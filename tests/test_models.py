"""Unit tests for Pydantic schemas and CSV row serialization."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models.company import (
    CompanyIntelligence,
    LLMExtractedCompany,
    LeadershipMember,
    TokenUsage,
)


def test_leadership_member_validation_and_normalization() -> None:
    member = LeadershipMember(
        name="  Jane Doe  ",
        role="  CEO & Co-Founder ",
        linkedin_url="   ",
        source_url="https://example.com/about",
    )
    assert member.name == "Jane Doe"
    assert member.role == "CEO & Co-Founder"
    assert member.linkedin_url is None
    assert member.source_url == "https://example.com/about"


def test_leadership_member_rejects_empty_name() -> None:
    with pytest.raises(ValidationError):
        LeadershipMember(name="   ")


def test_llm_extracted_company_confidence_bounds() -> None:
    valid = LLMExtractedCompany(
        company_overview="Acme builds API tools. Teams use it to test endpoints.",
        target_audience="Backend developers and QA engineers",
        contact_emails=["Support@Acme.com", "support@acme.com", "sales@acme.com"],
        leadership=[],
        confidence_score=0.75,
        evidence_urls=["https://acme.com/about"],
    )
    assert valid.contact_emails == ["support@acme.com", "sales@acme.com"]
    assert valid.confidence_score == 0.75

    with pytest.raises(ValidationError):
        LLMExtractedCompany(confidence_score=1.2)

    with pytest.raises(ValidationError):
        LLMExtractedCompany(confidence_score=-0.1)


def test_company_intelligence_to_csv_row_handles_nested_and_missing_fields() -> None:
    record = CompanyIntelligence(
        domain="acme.com",
        normalized_url="https://acme.com",
        company_overview="Acme builds cloud databases. Developers deploy globally in seconds.",
        target_audience="Software developers and startups",
        contact_emails=["support@acme.com", "sales@acme.com"],
        leadership=[
            LeadershipMember(
                name="Alice Smith",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/alicesmith",
            ),
            LeadershipMember(name="Bob Lee", role=None, linkedin_url=None),
        ],
        confidence_score=0.8234,
        scraped_pages=["https://acme.com/", "https://acme.com/about"],
        processing_status="success",
        errors=[],
        token_usage=TokenUsage(input_tokens=500, output_tokens=120, total_tokens=620, estimated_cost_usd=0.00045),
    )

    row = record.to_csv_row()
    assert row["Domain"] == "acme.com"
    assert row["Contact emails"] == "support@acme.com | sales@acme.com"
    assert row["Leadership names"] == "Alice Smith | Bob Lee"
    assert row["Leadership roles"] == "Alice Smith: CEO | Bob Lee: Role not specified"
    assert row["LinkedIn URLs"] == "https://www.linkedin.com/in/alicesmith"
    assert row["Confidence score"] == 0.823
    assert row["Scraped page URLs"] == "https://acme.com/ | https://acme.com/about"
    assert row["Processing status"] == "success"
    assert row["Errors"] == ""
    assert row["Input tokens"] == 500
    assert row["Output tokens"] == 120
    assert row["Estimated cost (USD)"] == 0.00045
