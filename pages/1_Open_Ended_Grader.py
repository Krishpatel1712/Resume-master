"""Page 1: Open-Ended Response Grader & Cognitive-Load-Aware Micro-Tutor."""

from __future__ import annotations

from datetime import datetime
from typing import List

import pandas as pd
import streamlit as st

from utils.grader import (
    BoundaryExample,
    EvaluationResult,
    evaluate_response_offline_preview,
    evaluate_response_with_llm,
    render_annotated_answer_html,
)
from utils.llm_client import LLMError
from utils.ui_helpers import render_sidebar_config

st.set_page_config(
    page_title="Open-Ended Grader & Micro-Tutor",
    page_icon="📝",
    layout="wide",
)

client = render_sidebar_config()

PRESETS = {
    "RAG & Vector Search (AI Systems)": {
        "question": (
            "Why do production RAG pipelines often combine vector similarity search "
            "with BM25 keyword search instead of relying solely on dense embeddings?"
        ),
        "rubric": (
            "Award up to 2 points:\n"
            "- 1 point: Explains that dense embeddings capture semantic meaning/paraphrases "
            "but can miss exact lexical matches (IDs, acronyms, rare entities, error codes).\n"
            "- 1 point: Explains that BM25/keyword search complements vectors via exact term "
            "matching and hybrid fusion/reranking improves both recall and precision."
        ),
        "max_score": 2.0,
        "boundaries": [
            BoundaryExample(
                score_label="Score 0",
                sample_response="Because two searches are always faster and cheaper than using one database.",
                rationale="Incorrect mechanism: hybrid search improves retrieval quality, not speed or cost.",
            ),
            BoundaryExample(
                score_label="Score 1",
                sample_response="Dense vectors understand meaning, so adding keyword search gives better results overall.",
                rationale="Identifies semantic strength of vectors but omits exact-match failure mode and fusion rationale.",
            ),
            BoundaryExample(
                score_label="Score 2",
                sample_response=(
                    "Dense embeddings capture semantic similarity but struggle with exact IDs, acronyms, "
                    "or rare terms. Combining them with BM25 lexical matching recovers exact keyword hits "
                    "and raises overall retrieval precision."
                ),
                rationale="Clearly contrasts semantic vs. exact lexical matching and explains complementary fusion.",
            ),
        ],
    },
    "Big-O & Hash Tables (CS Fundamentals)": {
        "question": (
            "Explain why hash table lookup is O(1) on average, and describe one scenario "
            "where lookup degrades to O(n)."
        ),
        "rubric": (
            "Award up to 2 points:\n"
            "- 1 point: Explains hash function maps keys directly to bucket indices with low collision rate.\n"
            "- 1 point: Identifies collision clustering / poor hash function / high load factor causing O(n) scan."
        ),
        "max_score": 2.0,
        "boundaries": [
            BoundaryExample(
                score_label="Score 0",
                sample_response="Hash tables sort keys in memory so binary search finds them in O(1).",
                rationale="Confuses hash tables with sorted arrays/binary search.",
            ),
            BoundaryExample(
                score_label="Score 1",
                sample_response="A hash function computes the index directly, giving O(1) average lookup.",
                rationale="Correct average-case mechanism, missing O(n) collision degradation scenario.",
            ),
            BoundaryExample(
                score_label="Score 2",
                sample_response=(
                    "A hash function maps a key directly to a bucket index in constant time when collisions "
                    "are rare. If many keys hash to the same bucket due to a poor hash function or high load "
                    "factor, lookup must scan that chain linearly in O(n)."
                ),
                rationale="Covers both average-case direct indexing and worst-case collision chaining.",
            ),
        ],
    },
}


def _init_grader_state() -> None:
    default_preset = PRESETS["RAG & Vector Search (AI Systems)"]
    if "grader_question" not in st.session_state:
        st.session_state["grader_question"] = default_preset["question"]
    if "grader_rubric" not in st.session_state:
        st.session_state["grader_rubric"] = default_preset["rubric"]
    if "grader_max_score" not in st.session_state:
        st.session_state["grader_max_score"] = float(default_preset["max_score"])
    if "grader_boundaries" not in st.session_state:
        st.session_state["grader_boundaries"] = default_preset["boundaries"]
    if "grader_history" not in st.session_state:
        st.session_state["grader_history"] = []
    if "grader_last_result" not in st.session_state:
        st.session_state["grader_last_result"] = None
    if "grader_last_answer" not in st.session_state:
        st.session_state["grader_last_answer"] = ""


_init_grader_state()

st.title("📝 Open-Ended Response Grader & Micro-Tutor")
st.caption(
    "Instructor criteria remain strictly held-out on the backend while students receive "
    "concise, span-bound feedback and concrete analogies when confused."
)

view_mode = st.radio(
    "Active Role View",
    options=["🎓 Student View", "👩‍🏫 Instructor Setup (Held-Out Criteria)"],
    horizontal=True,
    help="Switch to Student View to hide the rubric and boundary examples during assessment.",
)

if view_mode == "👩‍🏫 Instructor Setup (Held-Out Criteria)":
    st.info(
        "🔒 **Held-Out Backend Criteria:** Anything configured here stays hidden from Student View "
        "and is combined with the student's answer only inside the backend evaluation call."
    )

    col_preset, col_btn = st.columns([3, 1])
    with col_preset:
        chosen_preset = st.selectbox("Load Sample Assessment Preset", options=list(PRESETS.keys()))
    with col_btn:
        st.write("")
        st.write("")
        if st.button("Apply Preset", use_container_width=True):
            p = PRESETS[chosen_preset]
            st.session_state["grader_question"] = p["question"]
            st.session_state["grader_rubric"] = p["rubric"]
            st.session_state["grader_max_score"] = float(p["max_score"])
            st.session_state["grader_boundaries"] = p["boundaries"]
            st.success(f"Loaded preset: {chosen_preset}")
            st.rerun()

    st.session_state["grader_question"] = st.text_area(
        "Open-Ended Question (Visible to Student)",
        value=st.session_state["grader_question"],
        height=90,
    )

    col_r1, col_r2 = st.columns([3, 1])
    with col_r1:
        st.session_state["grader_rubric"] = st.text_area(
            "Held-Out Grading Rubric / Criteria (Never Shown to Student)",
            value=st.session_state["grader_rubric"],
            height=130,
        )
    with col_r2:
        st.session_state["grader_max_score"] = st.number_input(
            "Max Score",
            min_value=1.0,
            max_value=100.0,
            value=float(st.session_state["grader_max_score"]),
            step=0.5,
        )

    st.markdown("#### Optional Reference Boundary Examples (e.g., Score 0 vs. 1 vs. 2)")
    boundaries: List[BoundaryExample] = st.session_state["grader_boundaries"]
    updated_boundaries: List[BoundaryExample] = []
    cols = st.columns(len(boundaries))
    for idx, ex in enumerate(boundaries):
        with cols[idx]:
            st.markdown(f"**Boundary {idx + 1}**")
            lbl = st.text_input("Score Label", value=ex.score_label, key=f"b_lbl_{idx}")
            resp = st.text_area("Sample Student Response", value=ex.sample_response, height=85, key=f"b_resp_{idx}")
            rat = st.text_area("Discriminative Rationale", value=ex.rationale, height=75, key=f"b_rat_{idx}")
            updated_boundaries.append(BoundaryExample(score_label=lbl, sample_response=resp, rationale=rat))
    st.session_state["grader_boundaries"] = updated_boundaries

else:
    # STUDENT VIEW — strictly never displays held_out rubric or boundary examples
    question_text = st.session_state["grader_question"].strip()
    if not question_text:
        st.warning("No question configured yet. Switch to Instructor Setup to enter a question.")
    else:
        st.markdown(
            f"""
            <div class="wb-card">
                <span class="wb-badge">Prompt</span>
                <h4 style="margin-top:0.4rem;">{question_text}</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )

    student_answer = st.text_area(
        "Your Answer",
        value=st.session_state.get("grader_last_answer", ""),
        height=150,
        placeholder="Write a clear explanation in your own words...",
    )

    col_hint, col_note = st.columns([1, 2])
    with col_hint:
        request_hint = st.toggle(
            "Request Hint / Clarify Confusion",
            value=False,
            help="Triggers a concise analogy or short worked example in your feedback.",
        )
    with col_note:
        confusion_note = st.text_input(
            "What part feels unclear? (optional)",
            placeholder="e.g., I'm not sure how BM25 differs from embeddings...",
            disabled=not request_hint,
        )

    col_sub, col_prev = st.columns([1, 2])
    with col_sub:
        submit_clicked = st.button("🚀 Submit for Evaluation", type="primary", use_container_width=True)
    with col_prev:
        allow_offline_preview = st.checkbox(
            "Use Offline Preview if no API key is configured",
            value=True,
            help="Demonstrates span highlighting and heuristic scoring without calling a live LLM.",
        )

    if submit_clicked:
        if not student_answer.strip():
            st.error("Please enter your response before submitting.")
        elif not st.session_state["grader_rubric"].strip():
            st.error("Held-out rubric is empty. Configure it in Instructor Setup first.")
        else:
            st.session_state["grader_last_answer"] = student_answer
            ok, status_msg = client.is_configured()
            result: EvaluationResult | None = None
            try:
                if ok:
                    with st.spinner(f"Evaluating response with {client.config.provider} ({client.config.model})..."):
                        result = evaluate_response_with_llm(
                            client=client,
                            question=question_text,
                            held_out_rubric=st.session_state["grader_rubric"],
                            student_answer=student_answer,
                            max_score=float(st.session_state["grader_max_score"]),
                            boundary_examples=st.session_state["grader_boundaries"],
                            request_hint=request_hint,
                            confusion_note=confusion_note if request_hint else "",
                        )
                elif allow_offline_preview:
                    with st.spinner("Running offline preview evaluation..."):
                        result = evaluate_response_offline_preview(
                            question=question_text,
                            held_out_rubric=st.session_state["grader_rubric"],
                            student_answer=student_answer,
                            max_score=float(st.session_state["grader_max_score"]),
                            request_hint=request_hint,
                            confusion_note=confusion_note if request_hint else "",
                        )
                else:
                    st.error(status_msg)
            except (LLMError, ValueError) as exc:
                st.error(f"Evaluation error: {exc}")

            if result is not None:
                st.session_state["grader_last_result"] = result
                st.session_state["grader_history"].insert(
                    0,
                    {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "question": question_text[:70] + ("..." if len(question_text) > 70 else ""),
                        "answer": student_answer,
                        "score": f"{result.score:g} / {result.max_score:g}",
                        "mode": result.mode,
                        "confusion": result.confusion_detected,
                        "holistic": result.holistic_feedback,
                    },
                )

    last_res: EvaluationResult | None = st.session_state.get("grader_last_result")
    last_ans: str = st.session_state.get("grader_last_answer", "")
    if last_res is not None and last_ans:
        st.divider()
        st.subheader("📊 Assessment & Micro-Tutor Feedback")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Score", f"{last_res.score:g} / {last_res.max_score:g}", delta=last_res.score_label)
        with m2:
            st.metric("Span Annotations", len(last_res.span_feedback))
        with m3:
            st.metric(
                "Tutor Mode",
                "Analogy / Scaffold Active" if last_res.confusion_detected else "Concise Feedback",
            )

        if last_res.mode == "offline_preview":
            st.info(
                "Running in **Offline Preview** mode (heuristic keyword coverage). "
                "Add an OpenAI, Groq, or Ollama configuration in the sidebar for full semantic grading."
            )

        st.markdown("#### Concise Holistic Feedback")
        st.success(last_res.holistic_feedback)

        st.markdown("#### Span-Bound Feedback (Inline Highlights)")
        st.caption("Hover highlighted phrases for improvement tips. Red = Needs work, Amber = Partial, Green = Strong.")
        annotated_html = render_annotated_answer_html(last_ans, last_res.span_feedback)
        st.markdown(annotated_html, unsafe_allow_html=True)

        if last_res.span_feedback:
            span_rows = [
                {
                    "Highlighted Phrase": s.phrase,
                    "Status": s.severity.replace("_", " ").title(),
                    "Diagnosis": s.issue,
                    "Suggested Improvement": s.suggestion,
                }
                for s in last_res.span_feedback
            ]
            st.dataframe(pd.DataFrame(span_rows), use_container_width=True, hide_index=True)

        if last_res.confusion_detected and last_res.concrete_elaboration:
            st.markdown("#### 💡 Concrete Elaboration (Analogy / Worked Example)")
            st.warning(last_res.concrete_elaboration)

    if st.session_state["grader_history"]:
        with st.expander(f"🕒 Evaluation History ({len(st.session_state['grader_history'])})", expanded=False):
            hist_df = pd.DataFrame(st.session_state["grader_history"])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            if st.button("Clear History"):
                st.session_state["grader_history"] = []
                st.session_state["grader_last_result"] = None
                st.rerun()
