"""Unit tests for resume parsing, 10-dimension scoring, Excel export, JD match, and interview prep."""

from __future__ import annotations

import io

import docx
import openpyxl
import pytest

from utils.resume_parser import (
    RUBRIC_WEIGHTS,
    ResumeParseError,
    analyze_job_match,
    candidates_to_dataframe,
    export_candidates_to_excel,
    extract_text_from_docx,
    extract_text_from_pdf,
    extract_text_from_upload,
    generate_interview_prep,
    parse_resume,
    parse_resume_text,
)

SAMPLE_RESUME_TEXT = """Priya Nair
priya.nair@example.com | +91 98111 22334

Summary
AI Engineer with 2 years of experience building RAG systems, FastAPI backends, and NLP extraction pipelines.

Education
B.Tech in Computer Science, Indian Institute of Technology Madras, 2023 (CGPA: 9.1/10)

Experience
Machine Learning Engineer | Acme Analytics Pvt. Ltd. | 2023 - Present
- Engineered a RAG search microservice with Python, FastAPI, and FAISS, reducing search latency by 42%.
- Automated document parsing using Docker and GitHub Actions.

Internships
Data Science Intern | QuantLabs Inc. | May 2022 - Aug 2022
- Built Scikit-learn classifiers in Pandas and NumPy improving precision by 12%.

Projects
Video Semantic Search | https://github.com/priya/video-search
- Implemented hybrid BM25 + vector search in Streamlit and PyTorch.

Skills
Python, SQL, FastAPI, Streamlit, PyTorch, Scikit-learn, Pandas, NumPy, spaCy, RAG, LLM, NLP, Docker, Git

Certifications
AWS Certified Developer Associate (2024)

Achievements
Winner, National AI Hackathon 2023

Interests
Information Retrieval, LLM Evaluation

Hobbies
Badminton, Photography
"""


def test_rubric_weights_sum_to_100():
    assert len(RUBRIC_WEIGHTS) == 10
    assert sum(RUBRIC_WEIGHTS.values()) == 100
    assert RUBRIC_WEIGHTS["Projects"] == 19
    assert RUBRIC_WEIGHTS["Experience"] == 16
    assert RUBRIC_WEIGHTS["Achievements"] == 13
    assert RUBRIC_WEIGHTS["Education"] == 12
    assert RUBRIC_WEIGHTS["Certifications"] == 12
    assert RUBRIC_WEIGHTS["Skills Breadth"] == 7
    assert RUBRIC_WEIGHTS["Summary/Objective"] == 6
    assert RUBRIC_WEIGHTS["Internships"] == 6
    assert RUBRIC_WEIGHTS["Interests"] == 5
    assert RUBRIC_WEIGHTS["Hobbies"] == 4


def test_parse_resume_text_entities_and_scores():
    parsed = parse_resume_text("priya_resume.pdf", SAMPLE_RESUME_TEXT)
    assert parsed.name == "Priya Nair"
    assert parsed.email == "priya.nair@example.com"
    assert "+91 98111 22334" in parsed.phone
    assert any("B.Tech" in deg for deg in parsed.education)
    assert len(parsed.organizations) >= 1
    assert "Python" in parsed.skills
    assert "FastAPI" in parsed.skills
    assert 70.0 <= parsed.total_score <= 100.0
    assert len(parsed.dimension_scores) == 10


def test_docx_extraction_and_excel_export():
    doc = docx.Document()
    doc.add_paragraph("Rohan Verma")
    doc.add_paragraph("rohan.verma@example.com | (415) 555-0144")
    doc.add_paragraph("Education")
    doc.add_paragraph("M.S. in Data Science, Stanford University, 2024")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skills"
    table.rows[0].cells[1].text = "Python, SQL, Pandas, PyTorch, Docker"

    buf = io.BytesIO()
    doc.save(buf)
    raw_bytes = buf.getvalue()

    extracted = extract_text_from_docx(raw_bytes)
    assert "Rohan Verma" in extracted
    assert "PyTorch" in extracted

    parsed = parse_resume("rohan.docx", raw_bytes)
    assert parsed.name == "Rohan Verma"
    assert parsed.email == "rohan.verma@example.com"

    df = candidates_to_dataframe([parsed])
    assert len(df) == 1
    assert df.iloc[0]["Name"] == "Rohan Verma"

    xlsx_bytes = export_candidates_to_excel([parsed])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Extracted Candidates" in wb.sheetnames
    assert "10-Dimension Scores" in wb.sheetnames
    ws = wb["Extracted Candidates"]
    assert ws["B2"].value == "Rohan Verma"


def test_invalid_resume_inputs_raise_gracefully():
    with pytest.raises(ResumeParseError):
        extract_text_from_pdf(b"not a real pdf")
    with pytest.raises(ResumeParseError):
        extract_text_from_docx(b"not a real docx")
    with pytest.raises(ResumeParseError):
        extract_text_from_upload("resume.txt", b"plain text")


def test_job_match_and_interview_prep():
    parsed = parse_resume_text("priya_resume.pdf", SAMPLE_RESUME_TEXT)
    match = analyze_job_match(parsed, role_name="AI / ML Engineer")
    assert 0.0 <= match.match_percentage <= 100.0
    assert "Python" in match.matched_skills
    assert any(g["skill"] == "TensorFlow" for g in match.missing_skills)
    assert "Evidence-Cited Assessment Report" in match.markdown_report

    prep = generate_interview_prep(
        resume=parsed,
        experience_tier="Intermediate (2-5 yrs)",
        gaps=match.missing_skills,
    )
    assert len(prep["technical"]) == 3
    assert len(prep["gap_awareness"]) >= 1
    assert len(prep["behavioral_star"]) == 3
