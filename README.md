# AI Resume Scoring & Ranking System

An end-to-end HR candidate screening application built with **FastAPI**, **Groq LLMs**, and **Pydantic**. Upload a Job Description (`.pdf`, `.docx`, `.txt`, or pasted text) and multiple candidate resumes to extract structured skills and CGPA, normalize scores, and rank candidates dynamically.

## Features

- **In-Memory Document Parsing:** Extracts text from `.pdf` (`pypdf`) and `.docx` (`python-docx`) uploads without writing temporary files.
- **Structured LLM Extraction:** Uses Groq (`openai/gpt-oss-20b` with rate-limit retry & fallback to `openai/gpt-oss-120b`) validated against strict Pydantic JSON schemas (`JD_Skills`, `ResumeData`).
- **Multi-Criteria Ranking & Priority Modes:**
  - **Skills Only** — Weighted JD skill match (`O(1)` dictionary lookup).
  - **CGPA Only** — Normalized to a unified `0–10` scale (supports `4.0`, `10.0`, and percentage scales).
  - **Combined (Skills + CGPA)** — Configurable priority weights (`70/30` Skills Priority, `50/50` Balanced, `30/70` CGPA Priority).
- **Instant Re-Ranking & Filtering:** Caches parsed session data in memory so HR can filter by `min_cgpa`, `min_skill_pct`, or `required_skill` without re-calling the LLM.
- **CSV Export & Swagger Docs:** Download filtered rankings as `.csv` and inspect interactive API docs at `/docs`.

## Project Structure

- `app.py` — FastAPI server (`/`, `/health`, `/api/analyze`, `/api/demo`, `/api/rank/{id}`, `/api/export/{id}`)
- `scoring.py` — Document parsing, Groq structured extraction, CGPA normalization, and ranking logic
- `static/index.html` — Single-page HR dashboard UI
- `evaluate.py` — Automated evaluation suite (accuracy, reliability, latency, faithfulness)
- `sample_resumes.json` — Ground-truth sample resumes for evaluation

## Setup & Run Locally

1. **Clone the repository and install dependencies** (with `uv`):
   ```bash
   uv sync
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```bash
   cp .env.example .env
   ```
3. **Start the FastAPI server:**
   ```bash
   uv run uvicorn app:app --reload
   ```
4. Open `http://127.0.0.1:8000` (and `http://127.0.0.1:8000/docs` for Swagger API docs).

## Evaluation

Run the evaluation benchmark:
```bash
uv run python evaluate.py --limit 10 --samples 3
```
