import csv
import io
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from scoring import (
    extract_jd_skills,
    extract_resume_info,
    extract_text_from_upload,
    get_groq_client,
    rank_and_filter_candidates,
    score_candidate,
)

app = FastAPI(
    title="AI Resume Scoring & Ranking API",
    description="Upload a Job Description and multiple resumes to rank candidates by Skills, CGPA, or weighted Combined score.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory store so HR can switch filters/priorities instantaneously without re-calling Groq
ANALYSIS_STORE: dict[str, dict] = {}


@app.get("/")
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check():
    return {"status": "ok"}


def _run_analysis(
    jd_text: str,
    resume_items: list[tuple[str, str]],
    rank_by: Literal["skills", "cgpa", "combined"],
    priority: Literal["skills", "cgpa", "balanced"],
    min_cgpa: float,
    min_skill_pct: float,
    required_skill: str,
) -> dict:
    client = get_groq_client()
    jd_skills = extract_jd_skills(jd_text, client=client)

    candidates: list[dict] = []
    for idx, (filename, text) in enumerate(resume_items, start=1):
        if not text.strip():
            continue
        parsed = extract_resume_info(text, client=client)
        candidates.append(score_candidate(str(idx), filename, parsed, jd_skills))

    analysis_id = str(uuid.uuid4())[:8]
    jd_skills_dump = [s.model_dump() for s in jd_skills.skills_with_scores]
    ANALYSIS_STORE[analysis_id] = {
        "jd_skills": jd_skills_dump,
        "candidates": candidates,
    }

    ranked = rank_and_filter_candidates(
        candidates=candidates,
        rank_by=rank_by,
        priority=priority,
        min_cgpa=min_cgpa,
        min_skill_pct=min_skill_pct,
        required_skill=required_skill,
    )

    return {
        "analysis_id": analysis_id,
        "total_resumes": len(candidates),
        "matched_count": len(ranked),
        "jd_skills": jd_skills_dump,
        "ranked_candidates": ranked,
    }


@app.post("/api/analyze")
async def analyze_resumes(
    resume_files: list[UploadFile] = File(...),
    jd_file: Optional[UploadFile] = File(None),
    jd_text: str = Form(""),
    rank_by: Literal["skills", "cgpa", "combined"] = Form("combined"),
    priority: Literal["skills", "cgpa", "balanced"] = Form("skills"),
    min_cgpa: float = Form(0.0),
    min_skill_pct: float = Form(0.0),
    required_skill: str = Form(""),
):
    resolved_jd_text = jd_text.strip()
    if jd_file and jd_file.filename:
        jd_bytes = await jd_file.read()
        if jd_bytes:
            resolved_jd_text = extract_text_from_upload(jd_file.filename, jd_bytes)

    if not resolved_jd_text:
        raise HTTPException(
            status_code=400,
            detail="Please upload a Job Description file or paste JD text.",
        )

    resume_items: list[tuple[str, str]] = []
    for rf in resume_files:
        if not rf.filename:
            continue
        raw = await rf.read()
        try:
            text = extract_text_from_upload(rf.filename, raw)
            resume_items.append((rf.filename, text))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if not resume_items:
        raise HTTPException(status_code=400, detail="Please upload at least one valid resume.")

    try:
        return _run_analysis(
            jd_text=resolved_jd_text,
            resume_items=resume_items,
            rank_by=rank_by,
            priority=priority,
            min_cgpa=min_cgpa,
            min_skill_pct=min_skill_pct,
            required_skill=required_skill,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/demo")
def run_demo(
    limit: int = Query(5, ge=1, le=15),
    rank_by: Literal["skills", "cgpa", "combined"] = Query("combined"),
    priority: Literal["skills", "cgpa", "balanced"] = Query("skills"),
):
    jd_dir = Path("JD")
    resumes_dir = Path("resumes")

    jd_files = [
        p for p in jd_dir.iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt"}
    ]
    if not jd_files:
        raise HTTPException(status_code=404, detail="No JD file found in JD/ folder.")

    jd_text = "\n".join(
        extract_text_from_upload(p.name, p.read_bytes()) for p in jd_files
    )

    resume_paths = sorted(
        p for p in resumes_dir.iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt"}
    )[:limit]
    if not resume_paths:
        raise HTTPException(status_code=404, detail="No resumes found in resumes/ folder.")

    resume_items = [
        (p.name, extract_text_from_upload(p.name, p.read_bytes())) for p in resume_paths
    ]

    try:
        return _run_analysis(
            jd_text=jd_text,
            resume_items=resume_items,
            rank_by=rank_by,
            priority=priority,
            min_cgpa=0.0,
            min_skill_pct=0.0,
            required_skill="",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/rank/{analysis_id}")
def rerank_analysis( 
    analysis_id: str,
    rank_by: Literal["skills", "cgpa", "combined"] = Query("combined"),
    priority: Literal["skills", "cgpa", "balanced"] = Query("skills"),
    min_cgpa: float = Query(0.0, ge=0.0, le=10.0),
    min_skill_pct: float = Query(0.0, ge=0.0, le=100.0),
    required_skill: str = Query(""),
):
    session = ANALYSIS_STORE.get(analysis_id)
    if not session:
        raise HTTPException(status_code=404, detail="Analysis session not found.")

    ranked = rank_and_filter_candidates(
        candidates=session["candidates"],
        rank_by=rank_by,
        priority=priority,
        min_cgpa=min_cgpa,
        min_skill_pct=min_skill_pct,
        required_skill=required_skill,
    )
    return {
        "analysis_id": analysis_id,
        "total_resumes": len(session["candidates"]),
        "matched_count": len(ranked),
        "jd_skills": session["jd_skills"],
        "ranked_candidates": ranked,
    }


@app.get("/api/export/{analysis_id}")
def export_csv(
    analysis_id: str,
    rank_by: Literal["skills", "cgpa", "combined"] = Query("combined"),
    priority: Literal["skills", "cgpa", "balanced"] = Query("skills"),
    min_cgpa: float = Query(0.0, ge=0.0, le=10.0),
    min_skill_pct: float = Query(0.0, ge=0.0, le=100.0),
    required_skill: str = Query(""),
):
    session = ANALYSIS_STORE.get(analysis_id)
    if not session:
        raise HTTPException(status_code=404, detail="Analysis session not found.")

    ranked = rank_and_filter_candidates(
        candidates=session["candidates"],
        rank_by=rank_by,
        priority=priority,
        min_cgpa=min_cgpa,
        min_skill_pct=min_skill_pct,
        required_skill=required_skill,
    )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Rank",
        "Name",
        "Email",
        "Combined Score (%)",
        "Skill Match (%)",
        "Raw Skill Score",
        "Normalized CGPA (out of 10)",
        "Matched Skills",
        "Missing Skills",
        "Resume File",
    ])
    for c in ranked:
        writer.writerow([
            c["rank"],
            c["name"],
            c["email"] or "",
            c["combined_score"],
            c["skill_match_pct"],
            c["raw_skill_score"],
            c["normalized_cgpa"],
            ", ".join(c["matched_skills"]),
            ", ".join(c["missing_skills"]),
            c["filename"],
        ])

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=ranked_resumes_{analysis_id}.csv"},
    )
