"""CLI entry point for running the Autonomous Lead Enrichment Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from agent.extractor import LeadEnrichmentExtractor
from config import Settings, load_settings
from models.company import CompanyIntelligence
from utils.logger import setup_logger


def export_results(
    results: list[CompanyIntelligence],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write enriched company intelligence records to output.json and output.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "output.json"
    csv_path = output_dir / "output.csv"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_domains": len(results),
        "results": [record.model_dump() for record in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = [record.to_csv_row() for record in results]
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return json_path, csv_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse optional CLI arguments overriding .env defaults."""
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent using Playwright and Google Gemini."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        help="Target company domains (e.g., postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        help="Maximum pages to crawl per domain.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write output.json and output.csv.",
    )
    return parser.parse_args(argv)


def _apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """Return a Settings copy with any CLI overrides applied."""
    return Settings(
        gemini_api_key=settings.gemini_api_key,
        gemini_model=settings.gemini_model,
        max_pages_per_domain=args.max_pages or settings.max_pages_per_domain,
        page_timeout_ms=settings.page_timeout_ms,
        concurrent_domains=settings.concurrent_domains,
        respect_robots_txt=settings.respect_robots_txt,
        max_chars_for_llm=settings.max_chars_for_llm,
        headless=settings.headless,
        target_domains=list(args.domains) if args.domains else settings.target_domains,
        output_dir=args.output_dir or settings.output_dir,
        log_level=settings.log_level,
        user_agent=settings.user_agent,
    )


def print_summary(results: Iterable[CompanyIntelligence], json_path: Path, csv_path: Path) -> None:
    """Display a clean execution summary in the terminal."""
    print("\n=== Autonomous Lead Enrichment Summary ===")
    for record in results:
        tokens = record.token_usage.total_tokens if record.token_usage else 0
        cost = (
            f"${record.token_usage.estimated_cost_usd:.6f}"
            if record.token_usage and record.token_usage.estimated_cost_usd is not None
            else "N/A"
        )
        print(
            f"- {record.domain} | status={record.processing_status} | "
            f"pages={len(record.scraped_pages)} | confidence={record.confidence_score:.2f} | "
            f"emails={len(record.contact_emails)} | leadership={len(record.leadership)} | "
            f"tokens={tokens} | est_cost={cost}"
        )
        if record.errors:
            print(f"  notes/errors: {'; '.join(record.errors)}")
    print(f"\nSaved JSON output -> {json_path}")
    print(f"Saved CSV output  -> {csv_path}\n")


async def run_pipeline(settings: Settings) -> tuple[list[CompanyIntelligence], Path, Path]:
    """Execute the full enrichment workflow and write JSON/CSV outputs."""
    logger = setup_logger(
        name="lead_enrichment",
        level=settings.log_level,
        log_file=Path("logs") / "enrichment.log",
    )
    logger.info(
        "Starting enrichment for %d domain(s): %s",
        len(settings.target_domains),
        ", ".join(settings.target_domains),
    )
    extractor = LeadEnrichmentExtractor(settings=settings, logger=logger)
    results = await extractor.enrich_domains(settings.target_domains)
    json_path, csv_path = export_results(results, settings.output_dir)
    logger.info("Pipeline completed. Exported %s and %s", json_path, csv_path)
    return results, json_path, csv_path


def main(argv: Optional[list[str]] = None) -> int:
    """Synchronous CLI wrapper."""
    args = parse_args(argv)
    base_settings = load_settings()
    settings = _apply_cli_overrides(base_settings, args)
    results, json_path, csv_path = asyncio.run(run_pipeline(settings))
    print_summary(results, json_path, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
