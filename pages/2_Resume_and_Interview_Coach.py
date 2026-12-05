"""Page 2: Resume Analyzer, 10-Dimension Scorer, Job Match & AI Interview Coach."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import streamlit as st

from utils.resume_parser import (
    ROLE_PROFILES,
    ParsedResume,
    ResumeParseError,
    analyze_job_match,
    candidates_to_dataframe,
    export_candidates_to_excel,
    generate_interview_prep,
    parse_resume,
    parse_resume_text,
)
from utils.ui_helpers import render_sidebar_config

st.set_page_config(
    page_title="Resume & Interview Coach",
    page_icon="📄",
    layout="wide",
)

client = render_sidebar_config()

SAMPLE_RESUMES: Dict[str, str] = {
    "Aarav_Sharma_AI_Engineer.txt": """Aarav Sharma
aarav.sharma@example.com | +91 98765 43210 | Bengaluru, India

Summary
Applied AI Engineer with 2 years of experience building RAG pipelines, FastAPI microservices, and NLP analytics tools.

Education
B.Tech in Computer Science and Engineering, National Institute of Technology, 2023 (CGPA: 8.9/10)

Experience
Software & ML Engineer | NovaMind Technologies | 2023 - Present
- Built a production RAG search assistant using Python, FastAPI, FAISS, and OpenAI API, cutting ticket resolution time by 34%.
- Automated PDF document ingestion with Docker and GitHub Actions CI/CD pipelines.

Internships
Data Science Intern | FinPulse Analytics | May 2022 - Aug 2022
- Implemented scikit-learn churn classification models in Pandas and NumPy improving recall by 14%.

Projects
Semantic Video Finder | https://github.com/aarav/video-search
- Engineered hybrid BM25 + dense embedding retrieval in Streamlit and PyTorch.

Skills
Python, SQL, FastAPI, Streamlit, PyTorch, Scikit-learn, Pandas, NumPy, spaCy, RAG, LLM, NLP, Docker, Git, PostgreSQL

Certifications
AWS Certified Cloud Practitioner (2024)
DeepLearning.AI Generative AI with LLMs (Coursera)

Achievements
Winner, National Smart India Hackathon 2022

Interests
Information Retrieval, LLM Evaluation, Distributed Systems

Hobbies
Chess, Distance Running
""",
    "Maya_Lin_FullStack.txt": """Maya Lin
maya.lin@example.com | (415) 555-0192 | San Francisco, CA

Objective
Full-stack Python and React developer seeking backend-heavy product engineering roles.

Education
Master of Science in Software Engineering, San Jose State University, 2024

Experience
Full-Stack Developer | CloudBridge Systems Inc. | 2024 - Present
- Developed REST API services in Django and PostgreSQL serving 50k daily requests with 99.9% uptime.
- Built interactive dashboards in React and TypeScript.

Projects
Real-Time Resume Screening Workbench
- Created pdfplumber and spaCy NER parser with Excel export via openpyxl.

Skills
Python, JavaScript, TypeScript, React, Django, FastAPI, PostgreSQL, SQL, Docker, Git, HTML, CSS, Pytest

Certifications
Meta Front-End Developer Certificate
""",
}

if "parsed_resumes" not in st.session_state:
    st.session_state["parsed_resumes"] = []
if "job_match_results" not in st.session_state:
    st.session_state["job_match_results"] = {}
if "interview_prep_results" not in st.session_state:
    st.session_state["interview_prep_results"] = {}

st.title("📄 Resume Analyzer, Job Match & AI Interview Coach")
st.caption(
    "Bulk-parse .pdf and .docx resumes with spaCy NER + Regex, export structured Excel sheets, "
    "score across 10 weighted dimensions (0–100), run JD gap analysis, and prepare for interviews."
)

# --- Upload & Sample Controls ---
col_up, col_actions = st.columns([3, 1])
with col_up:
    uploaded_files = st.file_uploader(
        "Upload Single or Multiple Resumes (.pdf, .docx)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Supports bulk uploads. Parsed results persist across page reruns.",
    )
with col_actions:
    st.write("")
    st.write("")
    parse_clicked = st.button("⚡ Parse Uploaded Files", type="primary", use_container_width=True)
    sample_clicked = st.button("✨ Load Sample Candidates", use_container_width=True)

if parse_clicked:
    if not uploaded_files:
        st.warning("Upload at least one `.pdf` or `.docx` resume first.")
    else:
        existing_names = {r.filename for r in st.session_state["parsed_resumes"]}
        added = 0
        with st.spinner("Extracting text, running spaCy NER, and scoring resumes..."):
            for up in uploaded_files:
                try:
                    parsed = parse_resume(up.name, up.getvalue())
                    if up.name in existing_names:
                        st.session_state["parsed_resumes"] = [
                            r for r in st.session_state["parsed_resumes"] if r.filename != up.name
                        ]
                    st.session_state["parsed_resumes"].append(parsed)
                    added += 1
                except ResumeParseError as exc:
                    st.error(f"Could not parse **{up.name}**: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error parsing **{up.name}**: {exc}")
        if added:
            st.success(f"Successfully parsed {added} resume(s).")

if sample_clicked:
    with st.spinner("Parsing built-in sample resumes..."):
        existing_names = {r.filename for r in st.session_state["parsed_resumes"]}
        for fname, txt in SAMPLE_RESUMES.items():
            if fname not in existing_names:
                st.session_state["parsed_resumes"].append(parse_resume_text(fname, txt))
    st.success("Loaded sample candidates into session.")

resumes: List[ParsedResume] = st.session_state["parsed_resumes"]

if not resumes:
    st.info("Upload `.pdf` / `.docx` resumes above or click **Load Sample Candidates** to get started.")
    st.stop()

# --- Extracted NLP Summary Table & One-Click Excel Export ---
st.divider()
col_hdr, col_exp, col_clr = st.columns([3, 1.3, 0.9])
with col_hdr:
    st.subheader(f"📋 Extracted Candidate Directory ({len(resumes)})")
    st.caption(f"NLP Pipeline active: `{resumes[0].spacy_model_used}` + deterministic Regex")
with col_exp:
    excel_bytes = export_candidates_to_excel(resumes)
    st.download_button(
        label="📥 Download .xlsx Report",
        data=excel_bytes,
        file_name="parsed_resumes_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
with col_clr:
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state["parsed_resumes"] = []
        st.session_state["job_match_results"] = {}
        st.session_state["interview_prep_results"] = {}
        st.rerun()

summary_df = candidates_to_dataframe(resumes)
st.dataframe(summary_df, use_container_width=True, hide_index=True)

# --- Candidate Deep Dive ---
st.divider()
candidate_labels = [f"{r.name} ({r.filename}) — {r.total_score}/100" for r in resumes]
selected_idx = st.selectbox(
    "Select Candidate for Deep-Dive Analysis",
    options=list(range(len(resumes))),
    format_func=lambda i: candidate_labels[i],
)
active_resume = resumes[selected_idx]

tab_score, tab_match, tab_interview, tab_raw = st.tabs(
    [
        "📊 10-Dimension Resume Score",
        "🎯 Job Match & Skill Gap Analysis",
        "🎤 AI Interview Prep",
        "🧾 Extracted Profile & Raw Text",
    ]
)

with tab_score:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Resume Score", f"{active_resume.total_score} / 100")
    c2.metric("Detected Skills", len(active_resume.skills))
    c3.metric("Organizations", len(active_resume.organizations))
    c4.metric("Degrees Found", len(active_resume.education))

    dim_df = pd.DataFrame(
        [
            {
                "Dimension": d.dimension,
                "Weight": d.weight,
                "Earned": d.score,
                "Completion %": d.percentage,
                "Evidence": d.evidence,
                "Improvement Recommendation": d.recommendation,
            }
            for d in active_resume.dimension_scores
        ]
    )

    col_chart, col_tbl = st.columns([1.1, 1.4])
    with col_chart:
        st.markdown("#### Score vs. Maximum Weight")
        chart_df = dim_df.set_index("Dimension")[["Earned", "Weight"]]
        st.bar_chart(chart_df)
    with col_tbl:
        st.markdown("#### Dimension Breakdown (100-Point Rubric)")
        st.dataframe(
            dim_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Completion %": st.column_config.ProgressColumn(
                    "Completion %",
                    min_value=0,
                    max_value=100,
                    format="%.0f%%",
                )
            },
        )

with tab_match:
    jd_source = st.radio(
        "Target Role Source",
        options=["Built-in Role Profile", "Paste Custom Job Description (JD)"],
        horizontal=True,
    )
    selected_role: str | None = None
    jd_text = ""
    if jd_source == "Built-in Role Profile":
        selected_role = st.selectbox("Select Target Role Profile", options=list(ROLE_PROFILES.keys()))
        profile = ROLE_PROFILES[selected_role]
        st.caption(
            f"**Critical:** {', '.join(profile['critical'])} | "
            f"**Core:** {', '.join(profile['core'])} | "
            f"**Nice-to-have:** {', '.join(profile['nice_to_have'])}"
        )
    else:
        jd_text = st.text_area(
            "Paste Job Description (JD)",
            height=160,
            placeholder="Paste required & preferred qualifications, tools, and responsibilities...",
        )

    if st.button("🔍 Analyze Job Match & Skill Gaps", type="primary"):
        if jd_source == "Paste Custom Job Description (JD)" and not jd_text.strip():
            st.error("Please paste a Job Description before running analysis.")
        else:
            with st.spinner("Computing weighted skill match and generating evidence-cited report..."):
                try:
                    match_res = analyze_job_match(
                        resume=active_resume,
                        jd_text=jd_text,
                        role_name=selected_role,
                        client=client,
                    )
                    st.session_state["job_match_results"][active_resume.filename] = {
                        "result": match_res,
                        "jd_text": jd_text or (selected_role or ""),
                    }
                except ValueError as exc:
                    st.error(str(exc))

    cached_match = st.session_state["job_match_results"].get(active_resume.filename)
    if cached_match:
        mres = cached_match["result"]
        st.divider()
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Weighted Skill Match", f"{mres.match_percentage}%")
        mc2.metric("Matched Skills", len(mres.matched_skills))
        mc3.metric("Missing Skills (Gaps)", len(mres.missing_skills))

        col_matched, col_gaps = st.columns(2)
        with col_matched:
            st.markdown("#### ✅ Matched Skills")
            if mres.matched_skills:
                st.success(", ".join(mres.matched_skills))
            else:
                st.warning("No target skills matched directly.")
        with col_gaps:
            st.markdown("#### ⚠️ Prioritized Missing Skills (Gaps)")
            if mres.missing_skills:
                st.dataframe(pd.DataFrame(mres.missing_skills), use_container_width=True, hide_index=True)
            else:
                st.success("Zero skill gaps detected for this role profile!")

        st.markdown("#### 📝 Evidence-Cited Assessment Report")
        st.caption(f"Report engine: `{mres.mode}`")
        st.markdown(mres.markdown_report)
        st.download_button(
            "📥 Download Assessment Report (.md)",
            data=mres.markdown_report.encode("utf-8"),
            file_name=f"{active_resume.name.replace(' ', '_')}_assessment.md",
            mime="text/markdown",
        )

with tab_interview:
    col_tier, col_gen = st.columns([2, 1])
    with col_tier:
        exp_tier = st.selectbox(
            "Candidate Experience Tier",
            options=["Fresher (0-1 yrs)", "Intermediate (2-5 yrs)", "Experienced (5+ yrs)"],
        )
    with col_gen:
        st.write("")
        st.write("")
        gen_clicked = st.button("🧠 Generate Interview Prep", type="primary", use_container_width=True)

    cached_match = st.session_state["job_match_results"].get(active_resume.filename)
    current_gaps = cached_match["result"].missing_skills if cached_match else []
    current_jd = cached_match["jd_text"] if cached_match else ""
    if not cached_match:
        st.caption("Tip: Run **Job Match & Skill Gap Analysis** first to tailor Gap-Awareness questions to a specific JD.")

    if gen_clicked:
        with st.spinner("Generating Technical, Gap-Awareness & STAR Behavioral questions..."):
            prep = generate_interview_prep(
                resume=active_resume,
                experience_tier=exp_tier,
                gaps=current_gaps,
                jd_text=current_jd,
                client=client,
            )
            st.session_state["interview_prep_results"][active_resume.filename] = prep

    prep_data = st.session_state["interview_prep_results"].get(active_resume.filename)
    if prep_data:
        if prep_data.get("mode") == "template_fallback":
            st.info(
                "Generated using structured deterministic templates grounded in candidate skills/gaps. "
                "Configure an LLM API key in the sidebar for fully custom AI generation."
            )
        st.markdown("#### 🛠️ Technical Questions")
        for i, q in enumerate(prep_data.get("technical", []), start=1):
            with st.expander(f"T{i}. {q.get('question', '')}", expanded=i == 1):
                st.write(f"**Focus Area:** {q.get('focus', 'Core Engineering')}")
                st.write(f"**What to Listen For:** {q.get('what_to_listen_for', '')}")

        st.markdown("#### 🧩 Gap-Awareness Questions")
        for i, q in enumerate(prep_data.get("gap_awareness", []), start=1):
            with st.expander(f"G{i}. [{q.get('target_gap', 'Gap')}] {q.get('question', '')}", expanded=i == 1):
                st.write(f"**Coaching Tip:** {q.get('coaching_tip', '')}")

        st.markdown("#### ⭐ Behavioral Questions (STAR Framework)")
        for i, q in enumerate(prep_data.get("behavioral_star", []), start=1):
            with st.expander(f"B{i}. {q.get('question', '')}", expanded=i == 1):
                st.write(f"**STAR Guidance:** {q.get('star_prompt', '')}")
                st.write(f"**Resume Anchor:** {q.get('resume_anchor', '')}")

with tab_raw:
    st.markdown(
        f"- **Name:** {active_resume.name}\n"
        f"- **Email:** {active_resume.email or 'Not found'}\n"
        f"- **Phone:** {active_resume.phone or 'Not found'}\n"
        f"- **Organizations:** {', '.join(active_resume.organizations) or 'Not found'}\n"
        f"- **Education:** {', '.join(active_resume.education) or 'Not found'}\n"
        f"- **Skills:** {', '.join(active_resume.skills) or 'Not found'}"
    )
    st.text_area("Extracted Raw Text", value=active_resume.raw_text, height=280, disabled=True)
