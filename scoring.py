import io
import os
import time
from typing import Literal, Optional

from dotenv import load_dotenv
from docx import Document
from groq import BadRequestError, Groq, RateLimitError
from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

load_dotenv()

PRIMARY_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment or .env file.")
    return Groq(api_key=api_key)


class Education(BaseModel):
    model_config = ConfigDict(extra="forbid")

    degree: str
    institution: str
    graduation_year: Optional[int]


class ResumeData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    email: Optional[str]
    summary: str
    cgpa: Optional[float]
    cgpa_scale: Optional[float]
    education: Optional[list[Education]]
    skills: list[str]


class Skills(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill_name: str
    skill_weight: float


class JD_Skills(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skills_with_scores: list[Skills]


def read_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            parts.append(page_text)
    return "\n".join(parts)


def read_docx_bytes(data: bytes) -> str:
    document = Document(io.BytesIO(data))
    parts: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    return "\n".join(parts)


def extract_text_from_upload(filename: str, data: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return read_pdf_bytes(data)
    if lower.endswith(".docx"):
        return read_docx_bytes(data)
    if lower.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {filename}. Upload .pdf, .docx, or .txt.")


def _call_structured_llm(
    client: Groq,
    messages: list[dict[str, str]],
    schema_name: str,
    model_cls: type[BaseModel],
) -> BaseModel:
    schema = model_cls.model_json_schema()
    last_err: Optional[Exception] = None

    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": True,
                            "schema": schema,
                        },
                    },
                )
                return model_cls.model_validate_json(
                    response.choices[0].message.content
                )
            except RateLimitError as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
            except BadRequestError as exc:
                last_err = exc
                break

    raise RuntimeError(f"Groq structured extraction failed: {last_err}")


def extract_jd_skills(jd_text: str, client: Optional[Groq] = None) -> JD_Skills:
    groq_client = client or get_groq_client()
    messages = [
        {
            "role": "system",
            "content": (
                "Extract required and preferred skills from the job description. "
                "Use concise standard skill names (e.g., 'Python', 'SQL', 'DSA', 'AWS', 'SDLC', 'OOP'). "
                "Assign higher skill_weight (e.g. 8-10) to required/core skills and lower skill_weight (e.g. 4-7) to preferred/bonus skills. "
                "Do not invent skills not present in the job description."
            ),
        },
        {
            "role": "user",
            "content": f"Extract skills and weights from this job description:\n\n{jd_text}",
        },
    ]
    return _call_structured_llm(groq_client, messages, "jd_schema", JD_Skills)  # type: ignore[return-value]


def extract_resume_info(resume_text: str, client: Optional[Groq] = None) -> ResumeData:
    groq_client = client or get_groq_client()
    messages = [
        {
            "role": "system",
            "content": (
                "Extract resume information accurately. Do not invent information. "
                "For skills, normalize long phrases into concise standard names (e.g., 'DSA' for Data Structures and Algorithms, "
                "'SDLC' for Software Development Lifecycle, 'SQL' for Database Systems SQL, 'OOP' for Object-Oriented Programming), "
                "including skills mentioned in projects or summary sections. "
                "For cgpa, extract the candidate's latest/highest degree CGPA or GPA as a float (and cgpa_scale such as 10.0 or 4.0, or 100.0 if only percentage is given). "
                "If any field is missing, use null or an empty list."
            ),
        },
        {
            "role": "user",
            "content": f"Parse this resume and extract the information:\n\n{resume_text}",
        },
    ]
    return _call_structured_llm(groq_client, messages, "resume_schema", ResumeData)  # type: ignore[return-value]


def normalize_cgpa_to_10(cgpa: Optional[float], scale: Optional[float]) -> float:
    if cgpa is None or cgpa <= 0:
        return 0.0
    if scale and scale > 0:
        return round(min((cgpa / scale) * 10.0, 10.0), 2)
    if cgpa <= 4.0:
        return round((cgpa / 4.0) * 10.0, 2)
    if cgpa <= 10.0:
        return round(cgpa, 2)
    return round(min(cgpa / 10.0, 10.0), 2)


def score_candidate(
    candidate_id: str,
    filename: str,
    resume: ResumeData,
    jd_skills: JD_Skills,
) -> dict:
    jd_skill_dict = {
        s.skill_name.strip().lower(): (s.skill_name, float(s.skill_weight))
        for s in jd_skills.skills_with_scores
    }
    total_jd_weight = sum(w for _, w in jd_skill_dict.values()) or 1.0

    matched_skills: list[str] = []
    seen_normalized: set[str] = set()
    raw_skill_score = 0.0

    for skill in resume.skills:
        norm = skill.strip().lower()
        if not norm or norm in seen_normalized:
            continue
        if norm in jd_skill_dict:
            seen_normalized.add(norm)
            canonical_name, weight = jd_skill_dict[norm]
            raw_skill_score += weight
            matched_skills.append(canonical_name)

    missing_skills = [
        canonical
        for norm, (canonical, _) in jd_skill_dict.items()
        if norm not in seen_normalized
    ]

    skill_match_pct = round((raw_skill_score / total_jd_weight) * 100.0, 1)
    norm_cgpa = normalize_cgpa_to_10(resume.cgpa, resume.cgpa_scale)
    cgpa_pct = round((norm_cgpa / 10.0) * 100.0, 1) if norm_cgpa > 0 else 0.0

    return {
        "id": candidate_id,
        "filename": filename,
        "name": resume.name,
        "email": resume.email,
        "summary": resume.summary,
        "raw_cgpa": resume.cgpa,
        "cgpa_scale": resume.cgpa_scale,
        "normalized_cgpa": norm_cgpa,
        "cgpa_pct": cgpa_pct,
        "raw_skill_score": round(raw_skill_score, 2),
        "skill_match_pct": skill_match_pct,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "all_skills": resume.skills,
        "education": [edu.model_dump() for edu in (resume.education or [])],
    }


def rank_and_filter_candidates(
    candidates: list[dict],
    rank_by: Literal["skills", "cgpa", "combined"] = "combined",
    priority: Literal["skills", "cgpa", "balanced"] = "skills",
    min_cgpa: float = 0.0,
    min_skill_pct: float = 0.0,
    required_skill: str = "",
) -> list[dict]:
    weight_map = {
        "skills": (0.7, 0.3),
        "cgpa": (0.3, 0.7),
        "balanced": (0.5, 0.5),
    }
    skill_w, cgpa_w = weight_map.get(priority, (0.7, 0.3))
    req_skill_norm = required_skill.strip().lower()

    results: list[dict] = []
    for c in candidates:
        if c["normalized_cgpa"] < min_cgpa:
            continue
        if c["skill_match_pct"] < min_skill_pct:
            continue
        if req_skill_norm:
            candidate_skills_lower = {s.strip().lower() for s in c["all_skills"]}
            if req_skill_norm not in candidate_skills_lower:
                continue

        combined_score = round(
            (skill_w * c["skill_match_pct"]) + (cgpa_w * c["cgpa_pct"]), 1
        )
        item = {**c, "combined_score": combined_score}
        results.append(item)

    if rank_by == "skills":
        results.sort(
            key=lambda x: (x["skill_match_pct"], x["normalized_cgpa"]), reverse=True
        )
    elif rank_by == "cgpa":
        results.sort(
            key=lambda x: (x["normalized_cgpa"], x["skill_match_pct"]), reverse=True
        )
    else:
        results.sort(
            key=lambda x: (
                x["combined_score"],
                x["skill_match_pct"],
                x["normalized_cgpa"],
            ),
            reverse=True,
        )

    for idx, item in enumerate(results, start=1):
        item["rank"] = idx

    return results
