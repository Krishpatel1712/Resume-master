"""Resume extraction (PDF/DOCX), spaCy NER + regex parsing, 10-dimension rubric,
job-match gap analysis, Excel export, and tailored interview preparation."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from utils.llm_client import LLMClient, LLMError


class ResumeParseError(ValueError):
    """Raised when a resume file is unsupported, unreadable, or empty."""


# Exact 10-dimension rubric totaling 100 points
RUBRIC_WEIGHTS: Dict[str, int] = {
    "Projects": 19,
    "Experience": 16,
    "Achievements": 13,
    "Education": 12,
    "Certifications": 12,
    "Skills Breadth": 7,
    "Summary/Objective": 6,
    "Internships": 6,
    "Interests": 5,
    "Hobbies": 4,
}

# Curated technical and professional skills taxonomy
SKILL_CATALOG: Tuple[str, ...] = (
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Rust", "SQL", "R",
    "HTML", "CSS", "React", "Next.js", "Node.js", "FastAPI", "Flask", "Django", "Streamlit",
    "Spring Boot", "REST API", "GraphQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Snowflake",
    "Pandas", "NumPy", "Scikit-learn", "PyTorch", "TensorFlow", "Keras", "XGBoost", "spaCy",
    "Hugging Face", "LangChain", "LlamaIndex", "OpenAI API", "RAG", "LLM", "NLP", "Computer Vision",
    "Vector Database", "FAISS", "Chroma", "Pinecone", "Docker", "Kubernetes", "AWS", "Azure",
    "GCP", "Terraform", "CI/CD", "Git", "GitHub Actions", "Linux", "Airflow", "Spark", "Kafka",
    "Power BI", "Tableau", "Excel", "Matplotlib", "Plotly", "Unit Testing", "Pytest", "MLOps",
    "System Design", "Microservices", "Agile", "Scrum",
)

ROLE_PROFILES: Dict[str, Dict[str, List[str]]] = {
    "AI / ML Engineer": {
        "critical": ["Python", "PyTorch", "TensorFlow", "Scikit-learn", "LLM", "RAG", "NLP"],
        "core": ["Pandas", "NumPy", "FastAPI", "Docker", "Vector Database", "Hugging Face", "Git"],
        "nice_to_have": ["MLOps", "AWS", "Kubernetes", "Streamlit", "LangChain", "Pytest"],
    },
    "Full-Stack Python Developer": {
        "critical": ["Python", "FastAPI", "Django", "SQL", "REST API", "React", "Git"],
        "core": ["PostgreSQL", "Docker", "JavaScript", "TypeScript", "HTML", "CSS", "Pytest"],
        "nice_to_have": ["Streamlit", "Redis", "CI/CD", "AWS", "Next.js", "Microservices"],
    },
    "Data Scientist": {
        "critical": ["Python", "SQL", "Pandas", "NumPy", "Scikit-learn", "XGBoost"],
        "core": ["Matplotlib", "Plotly", "NLP", "Power BI", "Tableau", "Excel", "Git"],
        "nice_to_have": ["PyTorch", "Spark", "Snowflake", "AWS", "Streamlit", "Airflow"],
    },
    "Backend & Cloud Engineer": {
        "critical": ["Python", "SQL", "REST API", "Docker", "AWS", "PostgreSQL", "Git"],
        "core": ["FastAPI", "Microservices", "Kubernetes", "CI/CD", "Linux", "Redis", "System Design"],
        "nice_to_have": ["Go", "Terraform", "Kafka", "MongoDB", "Pytest", "GraphQL"],
    },
}

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,5}\)[\s.-]?|\d{3,5}[\s.-])?(?:\d{3,5}[\s.-]?){1,2}\d{3,5}(?!\d)"
)
DEGREE_REGEX = re.compile(
    r"\b(?:"
    r"Ph\.?\s?D\.?|Doctor(?:ate)?\s+of\s+[A-Za-z\s]{2,30}|"
    r"M\.?\s?Tech\.?|M\.?\s?E\.?|M\.?\s?S\.?|M\.?\s?Sc\.?|M\.?\s?B\.?\s?A\.?|M\.?\s?C\.?\s?A\.?|"
    r"B\.?\s?Tech\.?|B\.?\s?E\.?|B\.?\s?S\.?|B\.?\s?Sc\.?|B\.?\s?A\.?|B\.?\s?C\.?\s?A\.?|B\.?\s?Com\.?|"
    r"Master(?:'s)?\s+(?:of|in)\s+[A-Za-z\s,&]{2,40}|"
    r"Bachelor(?:'s)?\s+(?:of|in)\s+[A-Za-z\s,&]{2,40}|"
    r"Associate(?:'s)?\s+(?:of|in)\s+[A-Za-z\s,&]{2,40}"
    r")\b",
    re.IGNORECASE,
)

SECTION_ALIASES: Dict[str, Tuple[str, ...]] = {
    "summary": ("summary", "objective", "profile", "about me", "career objective", "professional summary"),
    "experience": ("experience", "work experience", "employment", "professional experience", "career history"),
    "internships": ("internship", "internships", "industrial training"),
    "projects": ("projects", "academic projects", "personal projects", "key projects", "selected projects"),
    "education": ("education", "academic background", "qualifications", "academics"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack"),
    "certifications": ("certifications", "certificates", "licenses", "courses", "credentials"),
    "achievements": ("achievements", "awards", "honors", "accomplishments", "publications"),
    "interests": ("interests", "areas of interest", "research interests"),
    "hobbies": ("hobbies", "extracurricular", "activities", "personal interests"),
}

ORG_FALSE_POSITIVES = {
    "python", "java", "javascript", "typescript", "sql", "nosql", "html", "css",
    "react", "docker", "kubernetes", "aws", "azure", "gcp", "git", "github", "gitlab",
    "linkedin", "pandas", "numpy", "pytorch", "tensorflow", "fastapi", "flask", "django",
    "streamlit", "excel", "power bi", "tableau", "linux", "rest", "api", "json",
    "b.tech", "m.tech", "mba", "phd", "cgpa", "gpa", "resume", "curriculum vitae",
}

NAME_BLOCKLIST = {
    "resume", "curriculum vitae", "cv", "profile", "summary", "contact",
    "email", "phone", "github", "linkedin", "portfolio", "address", "objective",
}


@dataclass
class DimensionScore:
    """Breakdown of one dimension in the 10-dimension rubric."""

    dimension: str
    weight: int
    score: float
    percentage: float
    evidence: str
    recommendation: str


@dataclass
class ParsedResume:
    """Structured extraction and rubric evaluation for one uploaded resume."""

    filename: str
    raw_text: str
    name: str
    email: str
    phone: str
    organizations: List[str] = field(default_factory=list)
    education: List[str] = field(default_factory=list)
    skills: List[str] = field(default_factory=list)
    sections: Dict[str, str] = field(default_factory=dict)
    total_score: float = 0.0
    dimension_scores: List[DimensionScore] = field(default_factory=list)
    spacy_model_used: str = "spacy"


@dataclass
class JobMatchResult:
    """Job match percentage, prioritized gaps, and evidence-cited competency report."""

    role_label: str
    match_percentage: float
    matched_skills: List[str]
    missing_skills: List[Dict[str, str]]
    competency_ratings: List[Dict[str, str]]
    markdown_report: str
    mode: str = "deterministic"


_NLP_CACHE: Dict[str, Any] = {}


def load_spacy_nlp() -> Tuple[Any, str]:
    """Load spaCy English NER model with safe fallback to blank pipeline."""
    if "nlp" in _NLP_CACHE:
        return _NLP_CACHE["nlp"], _NLP_CACHE["label"]

    try:
        import spacy

        try:
            nlp = spacy.load("en_core_web_sm")
            _NLP_CACHE["nlp"] = nlp
            _NLP_CACHE["label"] = "en_core_web_sm"
            return nlp, "en_core_web_sm"
        except OSError:
            nlp = spacy.blank("en")
            _NLP_CACHE["nlp"] = nlp
            _NLP_CACHE["label"] = "spacy_blank_en"
            return nlp, "spacy_blank_en"
    except Exception:
        _NLP_CACHE["nlp"] = None
        _NLP_CACHE["label"] = "regex_only"
        return None, "regex_only"


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract readable text from a PDF byte stream using pdfplumber."""
    if not file_bytes:
        raise ResumeParseError("Uploaded PDF file is empty.")
    try:
        import pdfplumber

        pages_text: List[str] = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            if not pdf.pages:
                raise ResumeParseError("PDF contains zero pages.")
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(text.strip())
        combined = "\n".join(pages_text).strip()
        if not combined:
            raise ResumeParseError(
                "No extractable text found in PDF (it may be a scanned image-only PDF)."
            )
        return combined
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError(f"Failed to read PDF file: {exc}") from exc


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from paragraphs and tables in a DOCX byte stream."""
    if not file_bytes:
        raise ResumeParseError("Uploaded DOCX file is empty.")
    try:
        import docx

        document = docx.Document(io.BytesIO(file_bytes))
        chunks: List[str] = []
        for para in document.paragraphs:
            if para.text.strip():
                chunks.append(para.text.strip())
        for table in document.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    chunks.append(" | ".join(dict.fromkeys(row_cells)))
        combined = "\n".join(chunks).strip()
        if not combined:
            raise ResumeParseError("DOCX document contains no readable text.")
        return combined
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError(f"Failed to read DOCX file: {exc}") from exc


def extract_text_from_upload(filename: str, file_bytes: bytes) -> str:
    """Dispatch extraction based on file extension (.pdf or .docx)."""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    if ext == ".docx":
        return extract_text_from_docx(file_bytes)
    raise ResumeParseError(f"Unsupported file format '{ext}'. Upload .pdf or .docx files.")


def split_resume_sections(text: str) -> Dict[str, str]:
    """Segment resume text into canonical sections based on heading lines."""
    sections: Dict[str, List[str]] = {"header": []}
    current = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = re.sub(r"[:\-–—|_#*]+", " ", line).strip().lower()
        matched_section: Optional[str] = None
        if len(normalized.split()) <= 5:
            for canonical, aliases in SECTION_ALIASES.items():
                if normalized in aliases or any(
                    normalized.startswith(alias + " ") for alias in aliases
                ):
                    matched_section = canonical
                    break
        if matched_section:
            current = matched_section
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)

    return {key: "\n".join(lines).strip() for key, lines in sections.items() if lines}


def extract_email(text: str) -> str:
    match = EMAIL_REGEX.search(text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    for match in PHONE_REGEX.finditer(text):
        candidate = match.group(0).strip()
        digits = re.sub(r"\D", "", candidate)
        if 10 <= len(digits) <= 15:
            return candidate
    return ""


def _looks_like_person_name(line: str) -> bool:
    clean = re.sub(r"[^A-Za-z\s.'-]", "", line).strip()
    if not clean or clean.lower() in NAME_BLOCKLIST:
        return False
    if "@" in line or any(ch.isdigit() for ch in line):
        return False
    words = clean.split()
    if not (2 <= len(words) <= 4):
        return False
    return all(w[0].isupper() for w in words if len(w) > 1)


def extract_name(text: str, doc: Any = None) -> str:
    """Extract candidate name using top-of-resume heuristics and spaCy PERSON NER."""
    top_lines = [ln.strip() for ln in text.splitlines()[:12] if ln.strip()]
    for line in top_lines[:4]:
        # Handle "Name | Email | Phone" single-line headers
        first_part = re.split(r"\s*[|•]\s*", line)[0].strip()
        if _looks_like_person_name(first_part):
            return first_part

    if doc is not None and getattr(doc, "ents", None):
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                candidate = ent.text.strip().splitlines()[0]
                if _looks_like_person_name(candidate):
                    return candidate

    for line in top_lines:
        if _looks_like_person_name(line):
            return line
    return "Unknown"


def extract_organizations(text: str, doc: Any = None, sections: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract organization names via spaCy ORG entities and experience/education cues."""
    orgs: List[str] = []
    seen_lower = set()

    def _add(org_name: str) -> None:
        cleaned = re.sub(r"\s+", " ", org_name).strip(" ,.;:-•|")
        low = cleaned.lower()
        if (
            len(cleaned) < 2
            or len(cleaned) > 65
            or low in ORG_FALSE_POSITIVES
            or low in seen_lower
            or "@" in cleaned
        ):
            return
        seen_lower.add(low)
        orgs.append(cleaned)

    if doc is not None and getattr(doc, "ents", None):
        for ent in doc.ents:
            if ent.label_ == "ORG":
                _add(ent.text)

    # Supplement with common institution/company line cues when spaCy blank is active
    cue_pattern = re.compile(
        r"\b([A-Z][A-Za-z0-9&.,\s]{2,45}?"
        r"(?:University|Institute|College|School|Technologies|Systems|Labs|Solutions|"
        r"Inc\.?|Ltd\.?|LLC|Corp\.?|Pvt\.?\s*Ltd\.?|Studio|AI|Analytics))\b"
    )
    search_pool = text
    if sections:
        search_pool = "\n".join(
            sections.get(k, "") for k in ("experience", "internships", "education")
        ) or text
    for match in cue_pattern.finditer(search_pool):
        _add(match.group(1))

    return orgs[:12]


def extract_education(text: str, sections: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract academic degrees and degree context lines."""
    edu_block = (sections or {}).get("education", "") or text
    entries: List[str] = []
    seen = set()

    for line in edu_block.splitlines():
        clean = line.strip(" •-*|")
        if not clean:
            continue
        if DEGREE_REGEX.search(clean):
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                entries.append(clean)

    if not entries:
        for match in DEGREE_REGEX.finditer(text):
            val = match.group(0).strip()
            if val.lower() not in seen:
                seen.add(val.lower())
                entries.append(val)

    return entries[:8]


def extract_skills(text: str, catalog: Sequence[str] = SKILL_CATALOG) -> List[str]:
    """Match skills from text using boundary-safe regex that supports C++, C#, .NET, etc."""
    found: List[str] = []
    for skill in catalog:
        escaped = re.escape(skill)
        pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        if re.search(pattern, text, re.IGNORECASE):
            found.append(skill)
    return found


def _score_dimension(
    dimension: str,
    weight: int,
    ratio: float,
    evidence: str,
    recommendation: str,
) -> DimensionScore:
    clamped = max(0.0, min(1.0, ratio))
    pts = round(weight * clamped, 1)
    return DimensionScore(
        dimension=dimension,
        weight=weight,
        score=pts,
        percentage=round(clamped * 100.0, 1),
        evidence=evidence,
        recommendation=recommendation,
    )


def score_resume_10_dimensions(
    raw_text: str,
    sections: Dict[str, str],
    skills: List[str],
    education: List[str],
) -> Tuple[float, List[DimensionScore]]:
    """Compute the 0-100 score across the exact 10 weighted resume dimensions."""
    lower = raw_text.lower()
    metrics_count = len(re.findall(r"\b\d+(?:\.\d+)?%|\$\d+|\b\d+x\b", raw_text))
    action_verbs = len(
        re.findall(
            r"\b(?:built|designed|developed|implemented|engineered|led|deployed|"
            r"optimized|automated|trained|evaluated|architected|reduced|improved)\b",
            lower,
        )
    )

    # 1. Projects (19)
    proj_text = sections.get("projects", "")
    proj_ratio = 0.0
    if proj_text:
        proj_lines = [l for l in proj_text.splitlines() if len(l.strip()) > 15]
        has_links = bool(re.search(r"github\.com|gitlab\.com|http|demo", proj_text, re.I))
        proj_ratio = min(1.0, 0.35 + 0.12 * min(len(proj_lines), 4) + (0.17 if has_links else 0.0))
        proj_ev = f"{len(proj_lines)} project line(s) detected" + (" with repo/demo links." if has_links else ".")
        proj_rec = "Quantify outcomes (latency, accuracy, users) for each project." if proj_ratio < 0.9 else "Strong project coverage."
    elif "project" in lower:
        proj_ratio = 0.35
        proj_ev = "Projects mentioned inline without a dedicated Projects section."
        proj_rec = "Create a dedicated Projects section with tech stack and measurable impact."
    else:
        proj_ev = "No Projects section detected."
        proj_rec = "Add 2-3 technical projects with architecture, stack, and metrics."

    # 2. Experience (16)
    exp_text = sections.get("experience", "")
    exp_ratio = 0.0
    if exp_text:
        exp_lines = [l for l in exp_text.splitlines() if len(l.strip()) > 15]
        has_dates = bool(re.search(r"\b(?:20\d{2}|19\d{2}|present|current)\b", exp_text, re.I))
        exp_ratio = min(
            1.0,
            0.35
            + 0.1 * min(len(exp_lines), 4)
            + (0.15 if has_dates else 0.0)
            + (0.1 if metrics_count >= 1 else 0.0),
        )
        exp_ev = f"{len(exp_lines)} experience detail line(s); {metrics_count} quantified metric(s) overall."
        exp_rec = "Add quantified impact metrics (%, $, time saved) to experience bullets." if metrics_count < 2 else "Well-evidenced experience section."
    else:
        exp_ev = "No formal Work Experience section detected."
        exp_rec = "Include full-time/freelance roles or highlight applied engineering work."

    # 3. Achievements (13)
    ach_text = sections.get("achievements", "")
    ach_hits = len(re.findall(r"\b(?:award|winner|finalist|rank|hackathon|scholarship|published|patent|top\s*\d+%?)\b", lower))
    if ach_text:
        ach_ratio = min(1.0, 0.55 + 0.15 * min(len(ach_text.splitlines()), 3))
        ach_ev = f"Dedicated Achievements section ({len(ach_text.splitlines())} lines)."
        ach_rec = "Highlight competition rankings, publications, or measurable recognition." if ach_ratio < 0.9 else "Strong achievements visibility."
    elif ach_hits > 0:
        ach_ratio = min(0.75, 0.25 + 0.15 * ach_hits)
        ach_ev = f"{ach_hits} achievement indicator(s) found across text."
        ach_rec = "Group awards/honors into an explicit Achievements section."
    else:
        ach_ratio = 0.0
        ach_ev = "No achievements or awards detected."
        ach_rec = "Add hackathon wins, scholarships, rankings, or impact awards."

    # 4. Education (12)
    edu_text = sections.get("education", "")
    has_gpa = bool(re.search(r"\b(?:cgpa|gpa|percentage|%)\b", edu_text or lower, re.I))
    if education and edu_text:
        edu_ratio = 1.0 if has_gpa else 0.85
        edu_ev = f"Degrees detected: {', '.join(education[:2])}."
        edu_rec = "Include GPA/CGPA and relevant coursework if recent graduate." if not has_gpa else "Complete Education section."
    elif education or edu_text:
        edu_ratio = 0.6
        edu_ev = f"Partial education info ({', '.join(education[:1]) or 'section present'})."
        edu_rec = "State full degree title, university, and graduation year clearly."
    else:
        edu_ratio = 0.0
        edu_ev = "No Education section or degree detected."
        edu_rec = "Add your degree, institution, and graduation year."

    # 5. Certifications (12)
    cert_text = sections.get("certifications", "")
    cert_hits = len(re.findall(r"\b(?:certified|certification|certificate|coursera|udemy|aws\s+certified|google|microsoft)\b", lower))
    if cert_text:
        cert_ratio = min(1.0, 0.6 + 0.15 * min(len(cert_text.splitlines()), 3))
        cert_ev = f"Certifications section with {len(cert_text.splitlines())} line(s)."
        cert_rec = "Include credential issuer and year for each certification." if cert_ratio < 0.9 else "Great credential coverage."
    elif cert_hits > 0:
        cert_ratio = 0.45
        cert_ev = "Certification keywords found outside a dedicated section."
        cert_rec = "List verified certifications in a dedicated Certifications section."
    else:
        cert_ratio = 0.0
        cert_ev = "No certifications detected."
        cert_rec = "Add relevant cloud, AI, or domain certifications."

    # 6. Skills Breadth (7)
    skill_count = len(skills)
    if skill_count >= 12:
        skill_ratio = 1.0
    elif skill_count >= 1:
        skill_ratio = min(0.95, 0.25 + (skill_count / 12.0) * 0.7)
    elif sections.get("skills"):
        skill_ratio = 0.4
    else:
        skill_ratio = 0.0
    skill_ev = f"{skill_count} recognized technical/domain skills matched."
    skill_rec = "Group skills by Languages, Frameworks, Cloud/Data, and Tools." if skill_ratio < 0.85 else "Strong technical breadth."

    # 7. Summary/Objective (6)
    sum_text = sections.get("summary", "")
    if sum_text:
        word_len = len(sum_text.split())
        sum_ratio = 1.0 if 20 <= word_len <= 90 else 0.75
        sum_ev = f"Summary/Objective present ({word_len} words)."
        sum_rec = "Aim for a crisp 2-4 sentence summary highlighting target role & top impact." if sum_ratio < 1.0 else "Concise, well-scoped summary."
    else:
        sum_ratio = 0.0
        sum_ev = "No Summary or Objective section found."
        sum_rec = "Add a 2-3 sentence career summary tailored to your target role."

    # 8. Internships (6)
    intern_text = sections.get("internships", "")
    intern_hits = len(re.findall(r"\bintern(?:ship)?\b", lower))
    if intern_text:
        intern_ratio = 1.0
        intern_ev = f"Dedicated Internships section ({len(intern_text.splitlines())} lines)."
        intern_rec = "Strong internship visibility."
    elif intern_hits > 0:
        intern_ratio = 0.85
        intern_ev = f"Internship role mentioned {intern_hits} time(s) in Experience."
        intern_rec = "Ensure internship dates, deliverables, and stack are clear."
    else:
        intern_ratio = 0.0
        intern_ev = "No internships detected."
        intern_rec = "Include internships, co-ops, or open-source fellowships if applicable."

    # 9. Interests (5)
    int_text = sections.get("interests", "")
    if int_text or re.search(r"\b(?:areas\s+of\s+interest|research\s+interests)\b", lower):
        int_ratio = 1.0
        int_ev = "Interests / Areas of Interest listed."
        int_rec = "Keep interests aligned with your target domain."
    else:
        int_ratio = 0.0
        int_ev = "No Interests section detected."
        int_rec = "Optionally list 2-4 domain interests (e.g., Applied NLP, Distributed Systems)."

    # 10. Hobbies (4)
    hob_text = sections.get("hobbies", "")
    if hob_text or re.search(r"\bhobbies\b", lower):
        hob_ratio = 1.0
        hob_ev = "Hobbies / Extracurricular section listed."
        hob_rec = "Well-rounded personal profile."
    else:
        hob_ratio = 0.0
        hob_ev = "No Hobbies section detected."
        hob_rec = "Optionally include 1-2 hobbies or extracurricular leadership roles."

    dimensions = [
        _score_dimension("Projects", RUBRIC_WEIGHTS["Projects"], proj_ratio, proj_ev, proj_rec),
        _score_dimension("Experience", RUBRIC_WEIGHTS["Experience"], exp_ratio, exp_ev, exp_rec),
        _score_dimension("Achievements", RUBRIC_WEIGHTS["Achievements"], ach_ratio, ach_ev, ach_rec),
        _score_dimension("Education", RUBRIC_WEIGHTS["Education"], edu_ratio, edu_ev, edu_rec),
        _score_dimension("Certifications", RUBRIC_WEIGHTS["Certifications"], cert_ratio, cert_ev, cert_rec),
        _score_dimension("Skills Breadth", RUBRIC_WEIGHTS["Skills Breadth"], skill_ratio, skill_ev, skill_rec),
        _score_dimension("Summary/Objective", RUBRIC_WEIGHTS["Summary/Objective"], sum_ratio, sum_ev, sum_rec),
        _score_dimension("Internships", RUBRIC_WEIGHTS["Internships"], intern_ratio, intern_ev, intern_rec),
        _score_dimension("Interests", RUBRIC_WEIGHTS["Interests"], int_ratio, int_ev, int_rec),
        _score_dimension("Hobbies", RUBRIC_WEIGHTS["Hobbies"], hob_ratio, hob_ev, hob_rec),
    ]
    # Small bonus adjustment capped within Projects/Experience if many action verbs are used? Keep exact sum of dimension scores!
    _ = action_verbs
    total = round(sum(d.score for d in dimensions), 1)
    return min(100.0, total), dimensions


def parse_resume(filename: str, file_bytes: bytes) -> ParsedResume:
    """End-to-end resume parsing from raw file bytes."""
    raw_text = extract_text_from_upload(filename, file_bytes)
    return parse_resume_text(filename=filename, raw_text=raw_text)


def parse_resume_text(filename: str, raw_text: str) -> ParsedResume:
    """Parse already-extracted resume text into structured fields and rubric scores."""
    if not raw_text or not raw_text.strip():
        raise ResumeParseError("Resume text is empty.")

    nlp, spacy_label = load_spacy_nlp()
    doc = nlp(raw_text[:100000]) if nlp is not None else None
    sections = split_resume_sections(raw_text)

    name = extract_name(raw_text, doc)
    email = extract_email(raw_text)
    phone = extract_phone(raw_text)
    organizations = extract_organizations(raw_text, doc, sections)
    education = extract_education(raw_text, sections)
    skills = extract_skills(raw_text)
    total_score, dim_scores = score_resume_10_dimensions(
        raw_text=raw_text,
        sections=sections,
        skills=skills,
        education=education,
    )

    return ParsedResume(
        filename=filename,
        raw_text=raw_text,
        name=name,
        email=email,
        phone=phone,
        organizations=organizations,
        education=education,
        skills=skills,
        sections=sections,
        total_score=total_score,
        dimension_scores=dim_scores,
        spacy_model_used=spacy_label,
    )


def candidates_to_dataframe(resumes: List[ParsedResume]) -> pd.DataFrame:
    """Convert parsed resumes into a clean summary DataFrame."""
    rows = []
    for r in resumes:
        rows.append(
            {
                "File": r.filename,
                "Name": r.name,
                "Email": r.email or "Not found",
                "Phone": r.phone or "Not found",
                "Organizations": ", ".join(r.organizations) if r.organizations else "Not found",
                "Education (Degrees)": " | ".join(r.education) if r.education else "Not found",
                "Skills Count": len(r.skills),
                "Top Skills": ", ".join(r.skills[:10]),
                "Score (0-100)": r.total_score,
            }
        )
    return pd.DataFrame(rows)


def export_candidates_to_excel(resumes: List[ParsedResume]) -> bytes:
    """Build an openpyxl-formatted multi-sheet Excel workbook in memory."""
    summary_df = candidates_to_dataframe(resumes)

    dim_rows = []
    for r in resumes:
        row: Dict[str, Any] = {"File": r.filename, "Name": r.name, "Total Score (0-100)": r.total_score}
        for d in r.dimension_scores:
            row[f"{d.dimension} (/{d.weight})"] = d.score
        dim_rows.append(row)
    scores_df = pd.DataFrame(dim_rows)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Extracted Candidates")
        scores_df.to_excel(writer, index=False, sheet_name="10-Dimension Scores")

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            for col in ws.columns:
                max_len = max((len(str(cell.value or "")) for cell in col), default=10)
                col_letter = col[0].column_letter
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 48)

    buffer.seek(0)
    return buffer.getvalue()


def _extract_jd_requirements(jd_text: str) -> Dict[str, List[str]]:
    """Extract weighted skill buckets from a pasted Job Description."""
    lines = jd_text.splitlines()
    critical: List[str] = []
    core: List[str] = []
    nice: List[str] = []

    for skill in SKILL_CATALOG:
        escaped = re.escape(skill)
        pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        matched_lines = [ln.lower() for ln in lines if re.search(pattern, ln, re.IGNORECASE)]
        if not matched_lines:
            continue
        joined = " ".join(matched_lines)
        if any(w in joined for w in ("must", "required", "mandatory", "essential", "strong")):
            critical.append(skill)
        elif any(w in joined for w in ("preferred", "nice to have", "bonus", "plus", "optional")):
            nice.append(skill)
        else:
            core.append(skill)

    # Promote first few core skills if no explicit "required" keywords appeared
    if not critical and core:
        critical = core[: min(4, len(core))]
        core = core[min(4, len(core)) :]

    return {"critical": critical, "core": core, "nice_to_have": nice}


def _find_evidence_snippet(raw_text: str, keywords: Sequence[str]) -> str:
    """Return the most relevant line from the resume citing any of the keywords."""
    for line in raw_text.splitlines():
        clean = line.strip()
        if len(clean) < 12:
            continue
        if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])", clean, re.I) for k in keywords):
            return clean[:160] + ("..." if len(clean) > 160 else "")
    return "No explicit snippet located in resume text."


def analyze_job_match(
    resume: ParsedResume,
    jd_text: str = "",
    role_name: Optional[str] = None,
    client: Optional[LLMClient] = None,
) -> JobMatchResult:
    """Compute weighted skill match %, prioritized gaps, and evidence-cited report."""
    if role_name and role_name in ROLE_PROFILES:
        req = ROLE_PROFILES[role_name]
        role_label = role_name
    elif jd_text.strip():
        req = _extract_jd_requirements(jd_text)
        role_label = "Custom Job Description"
    else:
        raise ValueError("Provide a Job Description or select a built-in role profile.")

    tier_weights = [("critical", 3, "High"), ("core", 2, "Medium"), ("nice_to_have", 1, "Low")]
    resume_skills_lower = {s.lower() for s in resume.skills}

    total_weight = 0
    earned_weight = 0
    matched: List[str] = []
    missing: List[Dict[str, str]] = []

    for bucket, w, priority_label in tier_weights:
        for skill in req.get(bucket, []):
            total_weight += w
            in_skills = skill.lower() in resume_skills_lower
            in_text = bool(
                re.search(
                    rf"(?<![A-Za-z0-9]){re.escape(skill)}(?![A-Za-z0-9])",
                    resume.raw_text,
                    re.IGNORECASE,
                )
            )
            if in_skills or in_text:
                earned_weight += w
                if skill not in matched:
                    matched.append(skill)
            else:
                missing.append(
                    {
                        "skill": skill,
                        "priority": priority_label,
                        "weight": str(w),
                        "reason": f"Listed as {bucket.replace('_', ' ')} competency for {role_label}.",
                    }
                )

    match_pct = round((earned_weight / total_weight) * 100.0, 1) if total_weight > 0 else 0.0

    # Competency ratings (Low / Medium / High) with cited evidence
    competency_ratings: List[Dict[str, str]] = []

    def _rate(ratio: float) -> str:
        if ratio >= 0.7:
            return "High"
        if ratio >= 0.35:
            return "Medium"
        return "Low"

    crit_list = req.get("critical", [])
    crit_matched = [s for s in crit_list if s in matched]
    crit_ratio = (len(crit_matched) / len(crit_list)) if crit_list else (1.0 if matched else 0.3)
    competency_ratings.append(
        {
            "competency": "Core Technical Stack",
            "rating": _rate(crit_ratio),
            "evidence": _find_evidence_snippet(resume.raw_text, crit_matched or resume.skills[:4]),
        }
    )

    proj_dim = next((d for d in resume.dimension_scores if d.dimension == "Projects"), None)
    proj_ratio = (proj_dim.percentage / 100.0) if proj_dim else 0.0
    competency_ratings.append(
        {
            "competency": "Applied Projects & Architecture",
            "rating": _rate(proj_ratio),
            "evidence": _find_evidence_snippet(
                resume.sections.get("projects", resume.raw_text),
                ["built", "designed", "implemented", "deployed", "api", "model"],
            ),
        }
    )

    exp_dim = next((d for d in resume.dimension_scores if d.dimension == "Experience"), None)
    exp_ratio = (exp_dim.percentage / 100.0) if exp_dim else 0.0
    competency_ratings.append(
        {
            "competency": "Production & Delivery Experience",
            "rating": _rate(exp_ratio),
            "evidence": _find_evidence_snippet(
                resume.sections.get("experience", resume.raw_text),
                ["developed", "engineered", "led", "reduced", "improved", "%"],
            ),
        }
    )

    edu_cert_ratio = (
        (
            next((d.percentage for d in resume.dimension_scores if d.dimension == "Education"), 0)
            + next((d.percentage for d in resume.dimension_scores if d.dimension == "Certifications"), 0)
        )
        / 200.0
    )
    competency_ratings.append(
        {
            "competency": "Education & Credentials",
            "rating": _rate(edu_cert_ratio),
            "evidence": (
                "; ".join(resume.education[:2])
                if resume.education
                else "No formal degree line extracted."
            ),
        }
    )

    # Build deterministic markdown report first
    gap_lines = (
        "\n".join(f"- **{g['priority']} Priority — {g['skill']}**: {g['reason']}" for g in missing[:8])
        or "- No major skill gaps detected against the selected profile."
    )
    comp_lines = "\n".join(
        f"| {c['competency']} | **{c['rating']}** | `{c['evidence']}` |"
        for c in competency_ratings
    )
    markdown_report = (
        f"### Evidence-Cited Assessment Report: {resume.name} vs. {role_label}\n\n"
        f"- **Weighted Skill Match:** **{match_pct}%** ({len(matched)} matched, {len(missing)} gaps)\n"
        f"- **Resume Completeness Score:** **{resume.total_score} / 100**\n\n"
        f"#### Competency Breakdown\n"
        f"| Competency | Rating | Resume Evidence |\n"
        f"|---|---|---|\n"
        f"{comp_lines}\n\n"
        f"#### Prioritized Skill Gaps\n"
        f"{gap_lines}\n"
    )
    mode = "deterministic"

    # Optionally enrich via configured LLM
    if client is not None:
        ok, _ = client.is_configured()
        if ok:
            try:
                system_prompt = (
                    "You are a senior technical recruiter. Write a concise, evidence-cited "
                    "markdown assessment report (<= 280 words). Include a Competency Table "
                    "(Low/Medium/High per competency with exact short quotes from the resume) "
                    "and Prioritized Gap Recommendations. Never invent resume facts."
                )
                user_msg = (
                    f"Candidate: {resume.name}\nTarget Role: {role_label}\n"
                    f"Computed Weighted Skill Match: {match_pct}%\n"
                    f"Matched Skills: {', '.join(matched) or 'None'}\n"
                    f"Missing Skills (Prioritized): {', '.join(g['skill'] + ' (' + g['priority'] + ')' for g in missing[:10]) or 'None'}\n"
                    f"Resume Completeness Score: {resume.total_score}/100\n\n"
                    f"Job Description Context:\n{jd_text[:1800] or role_label}\n\n"
                    f"Resume Excerpt:\n{resume.raw_text[:2800]}"
                )
                llm_md = client.chat(
                    messages=[{"role": "user", "content": user_msg}],
                    system_prompt=system_prompt,
                    temperature=0.2,
                    max_tokens=700,
                )
                if llm_md:
                    markdown_report = llm_md
                    mode = "llm"
            except LLMError:
                pass

    return JobMatchResult(
        role_label=role_label,
        match_percentage=match_pct,
        matched_skills=matched,
        missing_skills=missing,
        competency_ratings=competency_ratings,
        markdown_report=markdown_report,
        mode=mode,
    )


def generate_interview_prep(
    resume: ParsedResume,
    experience_tier: str,
    gaps: List[Dict[str, str]],
    jd_text: str = "",
    client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Generate tailored Technical, Gap-Awareness, and STAR Behavioral questions."""
    gap_names = [g["skill"] for g in gaps[:5]]
    top_skills = resume.skills[:6] or ["Python", "Problem Solving"]
    proj_snippet = resume.sections.get("projects", resume.raw_text)[:600]

    if client is not None:
        ok, _ = client.is_configured()
        if ok:
            system_prompt = (
                "You are a principal engineering interviewer. Generate tailored interview prep "
                "grounded strictly in the candidate's resume, experience tier, and JD skill gaps.\n"
                "Return ONLY valid JSON with keys:\n"
                '- "technical": list of {"question": str, "focus": str, "what_to_listen_for": str}\n'
                '- "gap_awareness": list of {"question": str, "target_gap": str, "coaching_tip": str}\n'
                '- "behavioral_star": list of {"question": str, "star_prompt": str, "resume_anchor": str}\n'
                "Provide 3 items per category."
            )
            user_prompt = (
                f"Candidate: {resume.name}\n"
                f"Experience Tier: {experience_tier}\n"
                f"Matched Skills: {', '.join(top_skills)}\n"
                f"Priority Skill Gaps: {', '.join(gap_names) or 'None identified'}\n"
                f"Projects / Experience Context:\n{proj_snippet}\n\n"
                f"Job Description Context:\n{jd_text[:1200] or 'General target role'}"
            )
            try:
                data = client.chat_json(
                    messages=[{"role": "user", "content": user_prompt}],
                    system_prompt=system_prompt,
                    temperature=0.3,
                    max_tokens=1000,
                )
                return {
                    "technical": data.get("technical", []),
                    "gap_awareness": data.get("gap_awareness", []),
                    "behavioral_star": data.get("behavioral_star", []),
                    "mode": "llm",
                }
            except LLMError:
                pass

    # Deterministic structured fallback grounded in candidate's parsed profile
    tier_depth = {
        "Fresher (0-1 yrs)": "fundamental design choices and debugging trade-offs",
        "Intermediate (2-5 yrs)": "scalability, error handling, and production trade-offs",
        "Experienced (5+ yrs)": "system architecture, cross-team alignment, and reliability SLAs",
    }.get(experience_tier, "implementation trade-offs")

    technical = [
        {
            "question": f"Walk through a project where you used {top_skills[0]}. How did you handle {tier_depth}?",
            "focus": f"{top_skills[0]} & Architecture",
            "what_to_listen_for": "Clear data flow, bottleneck awareness, and concrete validation metrics.",
        },
        {
            "question": (
                f"Compare two approaches you could take with {', '.join(top_skills[:2])} "
                "when latency or data volume increases 10x."
            ),
            "focus": "Scaling & Trade-offs",
            "what_to_listen_for": "Quantified reasoning around memory, I/O, caching, or batching.",
        },
        {
            "question": "How did you test, monitor, or verify correctness in your most complex deliverable?",
            "focus": "Quality & Reliability",
            "what_to_listen_for": "Automated tests, edge-case coverage, and failure recovery.",
        },
    ]

    gap_targets = gap_names[:3] if gap_names else ["System Observability", "Cloud Deployment"]
    gap_awareness = [
        {
            "question": (
                f"This role requires {gap}. While it isn't highlighted on your resume yet, "
                "what adjacent experience helps you ramp up quickly, and how would you learn it in week one?"
            ),
            "target_gap": gap,
            "coaching_tip": "Bridge from a known skill, acknowledge the gap honestly, and outline a concrete build plan.",
        }
        for gap in gap_targets
    ]

    behavioral_star = [
        {
            "question": "Tell me about a time a technical approach failed or produced unexpected results. How did you recover?",
            "star_prompt": "Situation -> Task -> Action (root-cause steps) -> Result (metric or lesson).",
            "resume_anchor": resume.organizations[0] if resume.organizations else "Recent project",
        },
        {
            "question": "Describe a time you had to learn a new tool or framework under a tight deadline.",
            "star_prompt": "Situation -> Task -> Action (learning strategy) -> Result (shipped outcome).",
            "resume_anchor": ", ".join(top_skills[:2]),
        },
        {
            "question": "Give an example of resolving a disagreement or ambiguity in requirements with a teammate or stakeholder.",
            "star_prompt": "Situation -> Task -> Action (communication & data) -> Result (aligned decision).",
            "resume_anchor": experience_tier,
        },
    ]

    return {
        "technical": technical,
        "gap_awareness": gap_awareness,
        "behavioral_star": behavioral_star,
        "mode": "template_fallback",
    }
