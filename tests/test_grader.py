"""Unit tests for open-ended grader, span annotation, and confusion elaboration."""

from __future__ import annotations

import pytest

from utils.grader import (
    BoundaryExample,
    SpanFeedback,
    detect_confusion_heuristic,
    evaluate_response_offline_preview,
    evaluate_response_with_llm,
    locate_spans_in_text,
    render_annotated_answer_html,
)
from utils.llm_client import LLMClient, LLMConfig


class _FakeLLMClient(LLMClient):
    def __init__(self, payload: dict) -> None:
        super().__init__(LLMConfig(provider="OpenAI", api_key="test-key", model="gpt-4o-mini"))
        self._payload = payload

    def chat_json(self, *args, **kwargs):
        return self._payload


def test_locate_spans_and_render_html():
    text = "Dense embeddings understand meaning, but exact acronyms can fail without BM25."
    spans = [
        SpanFeedback(
            phrase="exact acronyms can fail",
            issue="Good point; specify why lexical search solves this.",
            suggestion="Mention exact term-frequency matching in BM25.",
            severity="partial",
        )
    ]
    located = locate_spans_in_text(text, spans)
    assert located[0].start > 0
    html_out = render_annotated_answer_html(text, located)
    assert "<mark " in html_out
    assert "exact acronyms can fail" in html_out


def test_confusion_detection_and_offline_preview():
    assert detect_confusion_heuristic("I'm not sure how embeddings work?") is True
    res = evaluate_response_offline_preview(
        question="Why combine vector search and BM25?",
        held_out_rubric="Dense embeddings semantic matching BM25 lexical exact match hybrid fusion",
        student_answer="I'm not sure, maybe embeddings are just faster than BM25.",
        max_score=2.0,
        request_hint=True,
    )
    assert res.confusion_detected is True
    assert res.concrete_elaboration != ""
    assert 0.0 <= res.score <= 2.0
    assert len(res.span_feedback) >= 1


def test_llm_grader_integration_with_mock():
    fake = _FakeLLMClient(
        {
            "score": 1.5,
            "score_label": "1.5 / 2 - Developing",
            "holistic_feedback": "You captured semantic matching accurately. Add why exact IDs fail in dense vectors.",
            "span_feedback": [
                {
                    "phrase": "better results overall",
                    "issue": "Too vague about the mechanism.",
                    "suggestion": "Name exact keyword/acronym matching via BM25.",
                    "severity": "needs_work",
                }
            ],
            "confusion_detected": True,
            "concrete_elaboration": "Analogy: Vectors act like a librarian who knows themes; BM25 acts like Ctrl+F for exact serial numbers.",
        }
    )
    res = evaluate_response_with_llm(
        client=fake,
        question="Why use hybrid search?",
        held_out_rubric="Mention semantic vectors + exact BM25.",
        student_answer="Dense vectors capture meaning, so adding keyword search gives better results overall.",
        max_score=2.0,
        boundary_examples=[
            BoundaryExample("Score 0", "Wrong", "Incorrect"),
            BoundaryExample("Score 2", "Exact", "Complete"),
        ],
        request_hint=True,
    )
    assert res.score == 1.5
    assert res.confusion_detected is True
    assert "librarian" in res.concrete_elaboration
    assert res.span_feedback[0].start >= 0


def test_grader_validation_errors():
    with pytest.raises(ValueError):
        evaluate_response_offline_preview("Q?", "Rubric", "   ")
