# Autonomous Lead Enrichment Agent

An AI-powered web scraping and B2B lead intelligence pipeline built with **Python**, **Playwright**, **BeautifulSoup4**, **Trafilatura**, **Google Gemini**, and **Pydantic v2**.

---

## 1. Project Overview

The **Autonomous Lead Enrichment Agent** accepts a list of company website domains, renders and crawls their public web presence using a headless Chromium browser, cleans and deduplicates the extracted DOM content to minimize LLM token usage, and outputs strictly validated structured company intelligence in both **JSON** and **CSV** formats.

---

## 2. Problem Statement

Manual lead research requires opening multiple company websites, hunting across `/about`, `/team`, `/contact`, and `/pricing` pages, reading through marketing noise, and compiling structured CRM data. Standard HTTP scrapers fail on modern JavaScript-rendered SaaS sites, while naive LLM pipelines waste tokens and hallucinate unverified contacts or leadership profiles when fed raw HTML.

---

## 3. Objectives

- Automatically browse JavaScript-rendered websites using headless Playwright.
- Discover and prioritize high-value internal pages without revisiting duplicate URLs.
- Strip HTML scripts, styles, SVGs, navigation menus, and footers before LLM inference.
- Extract five structured intelligence categories validated with Pydantic v2:
  1. **Company Overview** (concise 2-sentence summary)
  2. **Target Audience / ICP**
  3. **Contact Points** (public company emails only—never guessed)
  4. **Key Leadership / Team Members** (names, roles, LinkedIn URLs if on-site)
  5. **Data Confidence Score** (`0.0` to `1.0`, grounded in retrieved evidence)
- Guarantee resilience so failures on one domain never crash the batch.
- Track token usage and estimated API costs per domain using documented Gemini rates.

---

## 4. Features

- **Headless JS Rendering:** Async Playwright browser manager blocks heavy images/media/fonts while preserving JavaScript hydration.
- **Smart Link Prioritization:** Automatically scores internal links (`/about`, `/team`, `/company`, `/contact`, `/pricing`) ahead of low-value paths (`/blog`, `/legal`).
- **Robots & Crawl Hygiene:** Normalizes URLs, strips tracking parameters (`utm_*`), prevents duplicate visits, and checks `robots.txt`.
- **Token Optimization:** Combines BeautifulSoup boilerplate removal, Trafilatura main-content extraction, cross-page line deduplication, and strict character budgets.
- **Anti-Hallucination Guardrails:** Cross-checks LLM-extracted emails and LinkedIn URLs against actually observed page signals and computes a grounded confidence score.
- **Resilient Execution:** Exponential backoff retries for transient timeouts/rate limits, anti-bot challenge detection, and per-domain isolation.
- **Structured Exports:** Generates `output/output.json` and flattened `output/output.csv`.

---

## 5. Architecture

```text
Target Domains
     │
     ▼
PlaywrightBrowserManager (agent/browser.py)
  ├─ Headless Chromium + route filtering (blocks images/fonts/media)
  └─ Detects 404s, timeouts, HTTP errors, and anti-bot challenges
     │
     ▼
DomainCrawler (agent/crawler.py)
  ├─ Checks robots.txt via RobotsGuard
  ├─ Normalizes URLs & deduplicates visits
  └─ Scores & visits /about, /team, /company, /contact, /pricing
     │
     ▼
Content Preprocessor (utils/text_cleaner.py)
  ├─ Extracts mailto: emails & LinkedIn URLs from full DOM
  ├─ Strips <script>, <style>, <svg>, <nav>, <footer>
  └─ Extracts clean Markdown via Trafilatura + enforces token budget
     │
     ▼
GeminiLLMProcessor & Grounding (agent/llm_processor.py + agent/resilience.py)
  ├─ Enforces Pydantic JSON Schema (LLMExtractedCompany)
  ├─ Strips any unverified emails / LinkedIn URLs
  └─ Computes grounded confidence_score + token/cost metrics
     │
     ▼
Output Exporter (main.py)
  ├─ output/output.json
  └─ output/output.csv
```

---

## 6. Workflow

1. Load configuration and target domains (`postman.com`, `supabase.com`, `vapi.ai`) from `.env` or CLI flags.
2. Launch a shared headless Chromium browser context.
3. For each domain (bounded concurrency):
   - Normalize domain and inspect `robots.txt`.
   - Crawl homepage, extract internal links, rank by relevance, and visit up to `MAX_PAGES_PER_DOMAIN`.
   - Clean HTML into deduplicated Markdown within `MAX_CHARS_FOR_LLM`.
   - Call Google Gemini API with strict Pydantic schema enforcement and retry logic.
   - Verify extracted emails/LinkedIn URLs against crawled evidence and compute grounded confidence.
   - Fall back gracefully to partial deterministic signals if the LLM fails, or `failed` status if the site is unreachable.
4. Export combined results to `output/output.json` and `output/output.csv`.

---

## 7. Technologies Used

| Component | Technology |
|---|---|
| Language | Python 3.11+ (tested on Python 3.13) |
| Browser Automation | Playwright (`playwright`) |
| HTML Parsing | BeautifulSoup4 (`beautifulsoup4`), `lxml` |
| Content Extraction | Trafilatura (`trafilatura`) |
| LLM Provider | Google Gemini API (`google-genai`) |
| Validation | Pydantic v2 (`pydantic`) |
| Tabular Export | Pandas (`pandas`) |
| Config & Secrets | `python-dotenv` |
| Testing | `pytest`, `pytest-asyncio` |

---

## 8. Project Folder Structure

```text
autonomous-lead-enrichment-agent/
├── main.py                  # CLI entry point, pipeline runner, JSON/CSV exporter
├── config.py                # Environment configuration loader
├── requirements.txt         # Project dependencies
├── .env.example             # Sample environment variables (safe to commit)
├── .gitignore               # Excludes .env, .venv, logs, caches
├── agent/
│   ├── __init__.py
│   ├── browser.py           # Async Playwright browser lifecycle & anti-bot detection
│   ├── crawler.py           # Domain/URL normalization, robots.txt & link prioritization
│   ├── extractor.py         # End-to-end per-domain orchestrator & fallback logic
│   ├── llm_processor.py     # Google Gemini structured extraction & token/cost tracking
│   └── resilience.py        # Exponential backoff retries & grounded confidence scoring
├── models/
│   ├── __init__.py
│   └── company.py           # Pydantic schemas & CSV serialization
├── utils/
│   ├── __init__.py
│   ├── text_cleaner.py      # HTML stripping, Trafilatura extraction, token budget builder
│   └── logger.py            # Console and file logging setup
├── output/
│   ├── output.json          # Structured JSON enrichment results
│   └── output.csv           # Flattened CSV summary table
├── tests/
│   ├── __init__.py
│   ├── test_crawler.py      # URL normalization, link ranking, dedup & failure tests
│   ├── test_extractor.py    # Cleaning, LLM mocking, fallback & JSON/CSV export tests
│   └── test_models.py       # Pydantic schema & CSV row serialization tests
└── README.md
```

---

## 9. Prerequisites

- **Python 3.11+** installed (`python --version`)
- **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/)
- Internet access for installing packages, Playwright Chromium, and crawling live websites

---

## 10. Installation Instructions (Windows / VS Code)

1. **Clone or open the project folder in VS Code:**
   ```powershell
   cd autonomous-lead-enrichment-agent
   ```

2. **Create a virtual environment:**
   ```powershell
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   - **PowerShell:**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Command Prompt (CMD):**
     ```cmd
     .venv\Scripts\activate.bat
     ```

4. **Install Python dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

5. **Install Playwright Chromium browser binary:**
   ```powershell
   playwright install chromium
   ```

---

## 11. Environment Variable Configuration

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_PAGES_PER_DOMAIN=6
PAGE_TIMEOUT_MS=45000
CONCURRENT_DOMAINS=1
RESPECT_ROBOTS_TXT=true
MAX_CHARS_FOR_LLM=24000
HEADLESS=true
TARGET_DOMAINS=postman.com,supabase.com,vapi.ai
OUTPUT_DIR=output
LOG_LEVEL=INFO
```

> **Security Note:** `.env` is listed in `.gitignore` and must never be committed to GitHub.

---

## 12. How to Run the Application

Run with the default `.env` domains (`postman.com`, `supabase.com`, `vapi.ai`):

```powershell
python main.py
```

Or pass custom domains and page limits from the CLI:

```powershell
python main.py --domains postman.com supabase.com vapi.ai --max-pages 5
```

---

## 13. Example Input & Sample Output Structure

### Example Input
```text
["postman.com", "supabase.com", "vapi.ai"]
```

### Sample `output/output.json` Structure
```json
{
  "generated_at": "2026-12-24T17:30:00+00:00",
  "total_domains": 3,
  "results": [
    {
      "domain": "postman.com",
      "normalized_url": "https://postman.com",
      "company_overview": "Concise 2-sentence description extracted from live pages.",
      "target_audience": "API developers, QA engineers, and enterprise engineering teams.",
      "contact_emails": [],
      "leadership": [],
      "confidence_score": 0.56,
      "scraped_pages": [
        "https://www.postman.com/"
      ],
      "evidence_urls": [
        "https://www.postman.com/"
      ],
      "processing_status": "success",
      "errors": [],
      "token_usage": {
        "input_tokens": 1850,
        "output_tokens": 140,
        "total_tokens": 1990,
        "estimated_cost_usd": 0.000905
      },
      "extracted_at": "2026-12-24T17:30:05+00:00"
    }
  ]
}
```

### Sample `output/output.csv` Columns
`Domain`, `Company overview`, `Target audience`, `Contact emails`, `Leadership names`, `Leadership roles`, `LinkedIn URLs`, `Confidence score`, `Scraped page URLs`, `Processing status`, `Errors`, `Input tokens`, `Output tokens`, `Estimated cost (USD)`

---

## 14. Testing Instructions

### Automated Unit & Pipeline Tests (Mocked — No API Key or Network Required)
```powershell
pytest -v
```

### Live Integration Verification (Requires `GEMINI_API_KEY` + Network)
```powershell
python main.py --domains postman.com supabase.com vapi.ai
```
Verify `output/output.json` and `output/output.csv` are populated with real extracted data, non-empty `scraped_pages`, valid `confidence_score` values (`0.0`–`1.0`), and no fabricated contacts.

---

## 15. Error Handling & Resilience

- **404 / HTTP Errors:** Logged per page; crawler continues visiting remaining discovered internal pages.
- **Timeouts & Transient Network Errors:** Retried with exponential backoff + jitter (`agent/resilience.py`).
- **Bot Protection / WAF Challenges:** Detected via status codes and challenge markers without crashing the pipeline.
- **Invalid LLM JSON / Pydantic Failures:** Caught cleanly; falls back to deterministic extracted emails and marks status as `"partial"`.
- **Per-Domain Isolation:** A complete failure on one website is recorded in that domain's `errors` list while remaining domains continue processing.

---

## 16. Limitations

- Some companies intentionally omit executive names, LinkedIn links, or direct email addresses from public website pages (using web contact forms instead), resulting in empty lists and lower confidence scores.
- Sites behind strict Cloudflare Turnstile or interactive bot challenges cannot be bypassed programmatically.
- Cost estimates depend on standard published Gemini token rates and exclude special tier discounts.

---

## 17. Future Enhancements

- Optional external search integration (e.g., Tavily/SerpAPI) clearly separated from direct-website evidence to locate founder LinkedIn profiles.
- Optional SQLite/PostgreSQL persistence and webhook notifications for CRM syncing.
- Configurable sitemap (`/sitemap.xml`) parsing for deeper internal discovery.

---

**Prepared by:** Gayathri  
**GitHub:** [Add your GitHub Profile URL](https://github.com/gayathri78789/autonomous-lead-enrichment-agent)
