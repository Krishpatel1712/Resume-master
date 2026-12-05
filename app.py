"""Main Streamlit entry point for the AI Assessment, Career & Video Search Workbench."""

from __future__ import annotations

import streamlit as st

from utils.ui_helpers import render_sidebar_config

st.set_page_config(
    page_title="AI Assessment, Career & Video Search Workbench",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

client = render_sidebar_config()
ok, status_msg = client.is_configured()

st.title("🧭 AI Assessment, Career & Video Search Workbench")
st.markdown(
    "A unified, modular workspace for **rubric-grounded educational assessment**, "
    "**NLP resume intelligence & interview prep**, and **hybrid semantic video search**."
)

# Live workspace metrics persisted via session_state
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("Active Provider", client.config.provider)
with col_m2:
    st.metric("Graded Responses", len(st.session_state.get("grader_history", [])))
with col_m3:
    st.metric("Parsed Resumes", len(st.session_state.get("parsed_resumes", [])))
with col_m4:
    video_index = st.session_state.get("video_index")
    chunk_count = len(video_index.chunks) if video_index is not None else 0
    st.metric("Indexed Video Segments", chunk_count)

st.divider()

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(
        """
        <div class="wb-card">
            <span class="wb-badge">Module 1</span>
            <h3>📝 Open-Ended Grader & Micro-Tutor</h3>
            <p>
                Configure held-out rubrics & score boundary examples (0 / 1 / 2),
                grade student responses privately, highlight span-level phrases,
                and scaffold confusion with concise analogies.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Open_Ended_Grader.py", label="Open Grader & Tutor →", use_container_width=True)

with c2:
    st.markdown(
        """
        <div class="wb-card">
            <span class="wb-badge wb-badge-green">Module 2</span>
            <h3>📄 Resume & Interview Coach</h3>
            <p>
                Bulk-parse PDF/DOCX resumes with spaCy NER & Regex, export to Excel,
                score across 10 weighted dimensions (0–100), run JD gap analysis,
                and generate STAR interview prep.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Resume_and_Interview_Coach.py", label="Open Resume Coach →", use_container_width=True)

with c3:
    st.markdown(
        """
        <div class="wb-card">
            <span class="wb-badge wb-badge-amber">Module 3</span>
            <h3>🎬 Video Semantic Search</h3>
            <p>
                Index timestamped transcripts or YouTube tutorial metadata,
                segment into coherent shots, generate vector embeddings, and run
                hybrid search with timestamped jump links.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_Video_Semantic_Search.py", label="Open Video Search →", use_container_width=True)

st.divider()

with st.expander("⚙️ Environment & Secrets Configuration", expanded=not ok):
    st.markdown(
        f"""
        - **Current LLM Status:** `{status_msg}`
        - **Local Development:** Copy `.env.example` to `.env` and set `OPENAI_API_KEY` or `GROQ_API_KEY` (or run `ollama serve` locally).
        - **Streamlit Community Cloud:** Add keys in **App Settings → Secrets** (`OPENAI_API_KEY`, `GROQ_API_KEY`).
        - **Zero-Key Exploration:** Every module includes graceful fallback/preview modes so you can test PDF/DOCX parsing, 10-dimension scoring, Excel export, and TF-IDF hybrid video search immediately.
        """
    )
