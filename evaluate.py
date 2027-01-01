"""Evaluation suite for Resume Scoring:
1. Accuracy (deterministic scoring/normalization unit checks + ground-truth extraction F1 on sample_resumes.json)
2. Reliability (parse & LLM structured extraction success rates on resumes/ and JD/)
3. Latency (per-stage and percentile timings)
4. Faithfulness (groundedness of extracted name, email, CGPA, and skills against source text)
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from scoring import (
    JD_Skills,
    ResumeData,
    Skills,
    extract_jd_skills,
    extract_resume_info,
    extract_text_from_upload,
    get_groq_client,
    normalize_cgpa_to_10,
    rank_and_filter_candidates,
    score_candidate,
)

# Common canonical abbreviations used in prompts so faithfulness recognizes valid normalizations
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "dsa": ("data structure", "data structures", "algorithm"),
    "oop": ("object-oriented", "object oriented", "oops"),
    "sdlc": ("software development lifecycle", "software development life cycle"),
    "ml": ("machine learning",),
    "ai": ("artificial intelligence", "genai", "generative ai"),
    "nlp": ("natural language processing",),
    "aws": ("amazon web services",),
    "ci/cd": ("continuous integration", "jenkins", "github actions"),
    "sql": ("mysql", "postgresql", "sqlite", "database"),
    "nosql": ("mongodb", "dynamodb", "firebase"),
    "version control": ("git", "github", "gitlab"),
    "genai": ("generative ai", "llm", "rag"),
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _is_skill_grounded(skill: str, source_text_lower: str) -> bool:
    s = skill.strip().lower()
    if not s:
        return False
    if s in source_text_lower:
        return True
    for alias in SKILL_ALIASES.get(s, ()):
        if alias in source_text_lower:
            return True
    tokens = [t for t in re.split(r"[\s/(),+-]+", s) if len(t) >= 2]
    if tokens and all(t in source_text_lower for t in tokens):
        return True
    return False


def _is_cgpa_grounded(cgpa: float, source_text_lower: str) -> bool:
    candidates = {
        str(cgpa),
        f"{cgpa:.1f}",
        f"{cgpa:.2f}",
        str(int(cgpa)) if cgpa.is_integer() else "",
    }
    return any(c and c in source_text_lower for c in candidates)


def run_deterministic_unit_checks() -> tuple[int, int, list[str]]:
    """Verify normalization, scoring, and ranking math without LLM calls."""
    checks: list[tuple[str, bool]] = []

    checks.append(("normalize 4.0 scale (3.6/4.0 == 9.0)", normalize_cgpa_to_10(3.6, 4.0) == 9.0))
    checks.append(("normalize 10.0 scale (8.78/10.0 == 8.78)", normalize_cgpa_to_10(8.78, 10.0) == 8.78))
    checks.append(("normalize percentage (85/100 == 8.5)", normalize_cgpa_to_10(85.0, 100.0) == 8.5))
    checks.append(("normalize None CGPA == 0.0", normalize_cgpa_to_10(None, None) == 0.0))

    jd = JD_Skills(skills_with_scores=[
        Skills(skill_name="Python", skill_weight=10.0),
        Skills(skill_name="SQL", skill_weight=5.0),
        Skills(skill_name="AWS", skill_weight=5.0),
    ])
    r1 = ResumeData(
        name="Alice",
        email="alice@example.com",
        summary="Backend dev",
        cgpa=5.0,
        cgpa_scale=10.0,
        education=[],
        skills=["python", "Python", "SQL"],  # duplicate should count once
    )
    r2 = ResumeData(
        name="Bob",
        email="bob@example.com",
        summary="Cloud dev",
        cgpa=9.8,
        cgpa_scale=10.0,
        education=[],
        skills=["AWS"],
    )

    s1 = score_candidate("1", "alice.pdf", r1, jd)
    s2 = score_candidate("2", "bob.pdf", r2, jd)

    checks.append(("dedup & case-insensitive match (15/20 = 75.0%)", s1["skill_match_pct"] == 75.0))
    checks.append(("matched skills canonicalized", s1["matched_skills"] == ["Python", "SQL"]))
    checks.append(("missing skills tracked", s1["missing_skills"] == ["AWS"]))

    ranked_skills_prio = rank_and_filter_candidates([s1, s2], rank_by="combined", priority="skills")
    ranked_cgpa_prio = rank_and_filter_candidates([s1, s2], rank_by="combined", priority="cgpa")
    filtered_cgpa = rank_and_filter_candidates([s1, s2], min_cgpa=9.5)
    filtered_req = rank_and_filter_candidates([s1, s2], required_skill="python")

    checks.append(("skills priority ranks Alice #1", ranked_skills_prio[0]["name"] == "Alice"))
    checks.append(("cgpa priority ranks Bob #1", ranked_cgpa_prio[0]["name"] == "Bob"))
    checks.append(("min_cgpa=9.5 filters to Bob only", [c["name"] for c in filtered_cgpa] == ["Bob"]))
    checks.append(("required_skill=python filters to Alice only", [c["name"] for c in filtered_req] == ["Alice"]))

    passed = sum(1 for _, ok in checks if ok)
    failures = [name for name, ok in checks if not ok]
    return passed, len(checks), failures


def _render_sample_resume_text(item: dict) -> str:
    edu_lines = [
        f"{e['degree']} - {e['institution']} ({e.get('graduation_year', '')})"
        for e in item.get("education", [])
    ]
    exp_lines = [
        f"{e['title']} at {e['company']} ({e['duration']}): " + "; ".join(e.get("responsibilities", []))
        for e in item.get("experience", [])
    ]
    proj_lines = [
        f"{p['name']}: {p['description']}"
        for p in item.get("projects", [])
    ]
    return "\n".join([
        item["name"],
        item.get("email", ""),
        f"Summary: {item.get('summary', '')}",
        "Education:\n" + "\n".join(edu_lines),
        "Skills: " + ", ".join(item.get("skills", [])),
        "Experience:\n" + "\n".join(exp_lines),
        "Projects:\n" + "\n".join(proj_lines),
    ])


def evaluate_sample_accuracy(client, max_samples: int = 3) -> dict:
    sample_path = Path("sample_resumes.json")
    if not sample_path.exists():
        return {"skipped": True, "reason": "sample_resumes.json not found"}

    samples = json.loads(sample_path.read_text(encoding="utf-8"))[:max_samples]
    name_hits = 0
    email_hits = 0
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    latencies: list[float] = []

    for item in samples:
        text = _render_sample_resume_text(item)
        t0 = time.perf_counter()
        parsed = extract_resume_info(text, client=client)
        latencies.append(time.perf_counter() - t0)

        if parsed.name.strip().lower() == item["name"].strip().lower():
            name_hits += 1
        if (parsed.email or "").strip().lower() == (item.get("email") or "").strip().lower():
            email_hits += 1

        gt_skills = {s.strip().lower() for s in item.get("skills", [])}
        pred_skills = {s.strip().lower() for s in parsed.skills}
        tp = len(gt_skills & pred_skills)
        prec = tp / len(pred_skills) if pred_skills else 0.0
        rec = tp / len(gt_skills) if gt_skills else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    n = len(samples)
    return {
        "samples_tested": n,
        "name_accuracy": round(name_hits / n, 3),
        "email_accuracy": round(email_hits / n, 3),
        "skill_precision": round(statistics.mean(precisions), 3),
        "skill_recall": round(statistics.mean(recalls), 3),
        "skill_f1": round(statistics.mean(f1s), 3),
        "mean_latency_s": round(statistics.mean(latencies), 2),
    }


def evaluate_real_pipeline(client, limit: int, offset: int = 0) -> dict:
    jd_files = [p for p in Path("JD").iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt"}]
    if not jd_files:
        raise RuntimeError("No JD files found in JD/")

    jd_text = "\n".join(extract_text_from_upload(p.name, p.read_bytes()) for p in jd_files)
    jd_text_lower = _normalize_text(jd_text)

    t0 = time.perf_counter()
    jd_skills = extract_jd_skills(jd_text, client=client)
    jd_latency = time.perf_counter() - t0

    jd_grounded = sum(
        1 for s in jd_skills.skills_with_scores if _is_skill_grounded(s.skill_name, jd_text_lower)
    )
    jd_total = len(jd_skills.skills_with_scores)

    all_resume_paths = sorted(
        p for p in Path("resumes").iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt"}
    )
    resume_paths = all_resume_paths[offset : offset + limit] if limit > 0 else all_resume_paths[offset:]

    successes = 0
    failures: list[dict] = []
    resume_latencies: list[float] = []
    name_grounded_count = 0
    email_checked = 0
    email_grounded_count = 0
    cgpa_checked = 0
    cgpa_grounded_count = 0
    total_extracted_skills = 0
    grounded_extracted_skills = 0
    ungrounded_examples: list[dict] = []
    scored_candidates: list[dict] = []

    for idx, path in enumerate(resume_paths, start=1):
        try:
            raw_text = extract_text_from_upload(path.name, path.read_bytes())
            if not raw_text.strip():
                raise ValueError("Empty extracted text")
            source_lower = _normalize_text(raw_text)

            t_start = time.perf_counter()
            parsed = extract_resume_info(raw_text, client=client)
            resume_latencies.append(time.perf_counter() - t_start)
            successes += 1

            # Faithfulness checks
            name_tokens = [t for t in parsed.name.lower().split() if len(t) >= 2]
            if name_tokens and any(t in source_lower for t in name_tokens):
                name_grounded_count += 1

            if parsed.email:
                email_checked += 1
                if parsed.email.strip().lower() in source_lower:
                    email_grounded_count += 1

            if parsed.cgpa is not None:
                cgpa_checked += 1
                if _is_cgpa_grounded(parsed.cgpa, source_lower):
                    cgpa_grounded_count += 1

            ungrounded_for_file: list[str] = []
            for sk in parsed.skills:
                total_extracted_skills += 1
                if _is_skill_grounded(sk, source_lower):
                    grounded_extracted_skills += 1
                else:
                    ungrounded_for_file.append(sk)

            if ungrounded_for_file:
                ungrounded_examples.append({
                    "file": path.name,
                    "ungrounded_skills": ungrounded_for_file[:5],
                })

            scored_candidates.append(score_candidate(str(idx), path.name, parsed, jd_skills))
        except Exception as exc:
            failures.append({"file": path.name, "error": str(exc)})

    t_rank0 = time.perf_counter()
    ranked = rank_and_filter_candidates(scored_candidates, rank_by="combined", priority="skills")
    ranking_ms = (time.perf_counter() - t_rank0) * 1000.0

    sorted_lat = sorted(resume_latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0

    return {
        "reliability": {
            "resumes_attempted": len(resume_paths),
            "resumes_succeeded": successes,
            "success_rate": round(successes / len(resume_paths), 3) if resume_paths else 0.0,
            "failures": failures,
        },
        "latency": {
            "jd_extraction_s": round(jd_latency, 2),
            "resume_mean_s": round(statistics.mean(resume_latencies), 2) if resume_latencies else 0.0,
            "resume_median_s": round(statistics.median(resume_latencies), 2) if resume_latencies else 0.0,
            "resume_p95_s": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
            "resume_max_s": round(max(resume_latencies), 2) if resume_latencies else 0.0,
            "scoring_and_ranking_ms": round(ranking_ms, 3),
        },
        "faithfulness": {
            "jd_skill_grounded_rate": round(jd_grounded / jd_total, 3) if jd_total else 0.0,
            "resume_name_grounded_rate": round(name_grounded_count / successes, 3) if successes else 0.0,
            "resume_email_grounded_rate": round(email_grounded_count / email_checked, 3) if email_checked else None,
            "resume_cgpa_grounded_rate": round(cgpa_grounded_count / cgpa_checked, 3) if cgpa_checked else None,
            "resume_skill_grounded_rate": round(grounded_extracted_skills / total_extracted_skills, 3) if total_extracted_skills else 0.0,
            "ungrounded_skill_samples": ungrounded_examples[:5],
        },
        "top_ranked_preview": [
            {
                "rank": c["rank"],
                "name": c["name"],
                "combined_score": c["combined_score"],
                "skill_match_pct": c["skill_match_pct"],
                "normalized_cgpa": c["normalized_cgpa"],
            }
            for c in ranked[:5]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Resume Scoring reliability, latency, faithfulness, and accuracy.")
    parser.add_argument("--limit", type=int, default=5, help="Max real resumes to evaluate from resumes/ (0 for all, default: 5)")
    parser.add_argument("--offset", type=int, default=0, help="Start index in sorted resumes/ list (default: 0)")
    parser.add_argument("--samples", type=int, default=3, help="Max ground-truth resumes from sample_resumes.json (default: 3)")
    parser.add_argument("--save", type=str, default="", help="Optional path to save full JSON report")
    args = parser.parse_args()

    passed, total, unit_failures = run_deterministic_unit_checks()
    client = get_groq_client()
    sample_acc = evaluate_sample_accuracy(client, max_samples=args.samples)
    real_eval = evaluate_real_pipeline(client, limit=args.limit, offset=args.offset)

    report = {
        "accuracy": {
            "deterministic_unit_checks": {
                "passed": passed,
                "total": total,
                "failures": unit_failures,
            },
            "ground_truth_extraction": sample_acc,
        },
        **real_eval,
    }

    print(json.dumps(report, indent=2))
    if args.save:
        Path(args.save).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
