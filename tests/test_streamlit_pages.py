"""End-to-end Streamlit AppTest smoke tests across app.py and all three pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def test_home_app_renders_cleanly():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1


def test_page1_open_ended_grader_flow():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=20)
    at.run()
    at.switch_page("pages/1_Open_Ended_Grader.py").run()
    assert not at.exception

    # Student View is default; enter an answer and submit in offline preview mode
    at.text_area[0].set_value(
        "I am not sure, maybe dense embeddings match meaning while BM25 matches exact keywords."
    ).run()
    at.toggle[0].set_value(True).run()
    submit_btn = [b for b in at.button if "Submit for Evaluation" in b.label][0]
    submit_btn.click().run()
    assert not at.exception
    assert len(at.metric) >= 3


def test_page2_resume_and_interview_coach_flow():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=30)
    at.run()
    at.switch_page("pages/2_Resume_and_Interview_Coach.py").run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Candidates" in b.label][0]
    sample_btn.click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    match_btn = [b for b in at.button if "Analyze Job Match" in b.label][0]
    match_btn.click().run()
    assert not at.exception

    prep_btn = [b for b in at.button if "Generate Interview Prep" in b.label][0]
    prep_btn.click().run()
    assert not at.exception


def test_page3_video_semantic_search_flow():
    at = AppTest.from_file(ROOT / "app.py", default_timeout=20)
    at.run()
    at.switch_page("pages/3_Video_Semantic_Search.py").run()
    assert not at.exception

    load_btn = [b for b in at.button if "Load Sample Tutorials" in b.label][0]
    load_btn.click().run()
    assert not at.exception

    q_inputs = [ti for ti in at.text_input if "natural language question" in ti.label.lower()]
    q_inputs[0].set_value("BM25 keyword matching with embeddings").run()
    search_btn = [b for b in at.button if "Search Segments" in b.label][0]
    search_btn.click().run()
    assert not at.exception
    assert len(at.metric) >= 1
