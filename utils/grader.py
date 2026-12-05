"""Open-ended response evaluation and micro-tutoring utilities."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from utils.llm_client import LLMClient, LLMError


@dataclass
class BoundaryExample:
    """Reference boundary example used by the instructor to anchor grading."""

    score_label: str
    sample_response: str
    rationale: str


@dataclass
class SpanFeedback:
    """Feedback tied to a specific phrase in the student's response."""

    phrase: str
    issue: str
    suggestion: str
    severity: str = "needs_work"  # "needs_work" | "partial" | "strong"
    start: int = -1
    end: int = -1


@dataclass
class EvaluationResult:
    """Structured output returned by the evaluation engine."""

    score: float
    max_score: float
    score_label: str
    holistic_feedback: str
    span_feedback: List[SpanFeedback] = field(default_factory=list)
    confusion_detected: bool = False
    concrete_elaboration: str = ""
    mode: str = "llm"  # "llm" or "offline_preview"


CONFUSION_PATTERNS = (
    r"\bi\s*(?:am|m)?\s*(?:not\s+sure|confused|lost|stuck|unclear)\b",
    r"\bdon'?t\s+(?:really\s+)?(?:know|understand|get)\b",
    r"\bwhat\s+does\s+.+\s+mean\b",
    r"\bmaybe\s+it'?s\b",
    r"\bguess(?:ing)?\b",
    r"\?\s*$",
)


def detect_confusion_heuristic(student_answer: str, confusion_note: str = "") -> bool:
    """Detect explicit uncertainty or confusion markers in student text."""
    combined = f"{student_answer} {confusion_note}".strip().lower()
    if not combined:
        return False
    return any(re.search(pat, combined) for pat in CONFUSION_PATTERNS)


def locate_spans_in_text(
    text: str, spans: List[SpanFeedback]
) -> List[SpanFeedback]:
    """Resolve exact character offsets for each feedback phrase in the student text."""
    resolved: List[SpanFeedback] = []
    lower_text = text.lower()
    for item in spans:
        phrase = (item.phrase or "").strip()
        if not phrase:
            continue
        start = text.find(phrase)
        if start == -1:
            start = lower_text.find(phrase.lower())
        if start != -1:
            end = start + len(phrase)
            resolved.append(
                SpanFeedback(
                    phrase=text[start:end],
                    issue=item.issue.strip(),
                    suggestion=item.suggestion.strip(),
                    severity=item.severity,
                    start=start,
                    end=end,
                )
            )
        else:
            resolved.append(
                SpanFeedback(
                    phrase=phrase,
                    issue=item.issue.strip(),
                    suggestion=item.suggestion.strip(),
                    severity=item.severity,
                    start=-1,
                    end=-1,
                )
            )
    return resolved


def render_annotated_answer_html(text: str, spans: List[SpanFeedback]) -> str:
    """Render student response HTML with non-overlapping color-coded span highlights."""
    located = [s for s in locate_spans_in_text(text, spans) if s.start >= 0]
    located.sort(key=lambda s: (s.start, -(s.end - s.start)))

    # Keep non-overlapping spans
    accepted: List[SpanFeedback] = []
    cursor = 0
    for span in located:
        if span.start >= cursor:
            accepted.append(span)
            cursor = span.end

    palette = {
        "needs_work": ("#FEE2E2", "#B91C1C", "#FCA5A5"),
        "partial": ("#FEF3C7", "#92400E", "#FCD34D"),
        "strong": ("#DCFCE7", "#166534", "#86EFAC"),
    }

    parts: List[str] = []
    pos = 0
    for span in accepted:
        if span.start > pos:
            parts.append(html.escape(text[pos:span.start]))
        bg, fg, border = palette.get(span.severity, palette["needs_work"])
        tooltip = html.escape(f"{span.issue} -> Tip: {span.suggestion}")
        segment = html.escape(text[span.start : span.end])
        parts.append(
            f'<mark title="{tooltip}" style="background:{bg};color:{fg};'
            f'border-bottom:2px solid {border};padding:1px 4px;border-radius:4px;">'
            f"{segment}</mark>"
        )
        pos = span.end
    if pos < len(text):
        parts.append(html.escape(text[pos:]))

    body = "".join(parts).replace("\n", "<br>")
    return (
        '<div style="background:#FFFFFF;border:1px solid #CBD5E1;border-radius:8px;'
        'padding:14px;line-height:1.7;font-size:0.98rem;color:#0F172A;">'
        f"{body}</div>"
    )


def _trim_words(text: str, max_words: int) -> str:
    """Enforce conciseness by capping word count cleanly at sentence boundaries when possible."""
    words = text.strip().split()
    if len(words) <= max_words:
        return text.strip()
    clipped = " ".join(words[:max_words])
    last_period = max(clipped.rfind("."), clipped.rfind("!"), clipped.rfind("?"))
    if last_period > len(clipped) * 0.55:
        return clipped[: last_period + 1].strip()
    return clipped.rstrip(",;:") + "..."


def evaluate_response_with_llm(
    client: LLMClient,
    question: str,
    held_out_rubric: str,
    student_answer: str,
    max_score: float = 2.0,
    boundary_examples: Optional[List[BoundaryExample]] = None,
    request_hint: bool = False,
    confusion_note: str = "",
) -> EvaluationResult:
    """Evaluate a student response against held-out instructor criteria using the LLM."""
    if not student_answer.strip():
        raise ValueError("Student response cannot be empty.")
    if not held_out_rubric.strip():
        raise ValueError("Held-out grading rubric cannot be empty.")

    explicit_confusion = request_hint or detect_confusion_heuristic(
        student_answer, confusion_note
    )

    boundary_block = ""
    if boundary_examples:
        lines = []
        for idx, ex in enumerate(boundary_examples, start=1):
            if ex.sample_response.strip() or ex.rationale.strip():
                lines.append(
                    f"- Example {idx} [{ex.score_label}]: "
                    f"Response: \"{ex.sample_response.strip()}\" | "
                    f"Discriminative Rationale: {ex.rationale.strip()}"
                )
        if lines:
            boundary_block = "\nREFERENCE BOUNDARY EXAMPLES (HELD-OUT):\n" + "\n".join(lines)

    system_prompt = (
        "You are an expert educational assessor and cognitive-load-aware micro-tutor. "
        "Grade the student's answer strictly against the instructor's HELD-OUT rubric and "
        "boundary examples. NEVER reveal or quote the held-out rubric verbatim or dump an answer key.\n\n"
        "STRICT OUTPUT RULES:\n"
        "1. Keep holistic_feedback very concise (2-3 crisp sentences, <= 65 words) to minimize cognitive load.\n"
        "2. Return 1 to 4 span_feedback items. Each 'phrase' MUST be an EXACT verbatim substring "
        "copied from the student's answer so it can be highlighted inline.\n"
        "3. Detect confusion if the student toggled hint/confusion OR shows uncertainty/misconceptions.\n"
        "4. If confusion is detected or requested, provide concrete_elaboration: ONE short analogy "
        "OR a tiny worked example (<= 75 words) that scaffolds understanding without giving away the full rubric.\n"
        "5. Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        '  "score": <number between 0 and max_score>,\n'
        '  "score_label": "<short rating label e.g. 1 / 2 - Developing>",\n'
        '  "holistic_feedback": "<concise 2-3 sentence assessment>",\n'
        '  "span_feedback": [\n'
        "    {\n"
        '      "phrase": "<exact verbatim substring from student answer>",\n'
        '      "issue": "<brief diagnosis <= 18 words>",\n'
        '      "suggestion": "<actionable fix <= 18 words>",\n'
        '      "severity": "needs_work" | "partial" | "strong"\n'
        "    }\n"
        "  ],\n"
        '  "confusion_detected": <boolean>,\n'
        '  "concrete_elaboration": "<analogy or worked example if confusion_detected else empty string>"\n'
        "}"
    )

    user_prompt = (
        f"OPEN-ENDED QUESTION:\n{question.strip()}\n\n"
        f"HELD-OUT GRADING RUBRIC (CONFIDENTIAL - DO NOT REVEAL VERBATIM):\n"
        f"{held_out_rubric.strip()}\n"
        f"{boundary_block}\n\n"
        f"MAXIMUM SCORE: {max_score}\n"
        f"STUDENT REQUESTED HINT/CONFUSION HELP: {request_hint}\n"
        f"STUDENT CONFUSION NOTE: {confusion_note.strip() or 'None'}\n\n"
        f"STUDENT ANSWER:\n\"\"\"\n{student_answer.strip()}\n\"\"\""
    )

    payload: Dict[str, Any] = client.chat_json(
        messages=[{"role": "user", "content": user_prompt}],
        system_prompt=system_prompt,
        temperature=0.15,
        max_tokens=900,
    )

    raw_score = payload.get("score", 0)
    try:
        numeric_score = max(0.0, min(float(max_score), float(raw_score)))
    except (TypeError, ValueError):
        numeric_score = 0.0

    raw_spans = payload.get("span_feedback", []) or []
    parsed_spans: List[SpanFeedback] = []
    for item in raw_spans:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity", "needs_work")).lower()
        if severity not in ("needs_work", "partial", "strong"):
            severity = "needs_work"
        parsed_spans.append(
            SpanFeedback(
                phrase=str(item.get("phrase", "")),
                issue=str(item.get("issue", "")),
                suggestion=str(item.get("suggestion", "")),
                severity=severity,
            )
        )

    resolved_spans = locate_spans_in_text(student_answer, parsed_spans)
    confusion_flag = bool(payload.get("confusion_detected", False)) or explicit_confusion
    elaboration = str(payload.get("concrete_elaboration", "") or "").strip()
    if confusion_flag and not elaboration:
        elaboration = (
            "Think of each concept in your answer like steps in a recipe: state what "
            "changes, why it changes, and verify with one small concrete case."
        )

    return EvaluationResult(
        score=round(numeric_score, 2),
        max_score=max_score,
        score_label=str(payload.get("score_label") or f"{numeric_score:g} / {max_score:g}"),
        holistic_feedback=_trim_words(str(payload.get("holistic_feedback", "")), 75),
        span_feedback=resolved_spans,
        confusion_detected=confusion_flag,
        concrete_elaboration=_trim_words(elaboration, 90) if elaboration else "",
        mode="llm",
    )


def evaluate_response_offline_preview(
    question: str,
    held_out_rubric: str,
    student_answer: str,
    max_score: float = 2.0,
    request_hint: bool = False,
    confusion_note: str = "",
) -> EvaluationResult:
    """Deterministic keyword/sentence fallback when no LLM provider is configured."""
    if not student_answer.strip():
        raise ValueError("Student response cannot be empty.")

    rubric_terms = [
        tok
        for tok in re.findall(r"[A-Za-z]{4,}", held_out_rubric.lower())
        if tok not in {"score", "student", "explains", "correctly", "with", "that", "this", "from", "should"}
    ]
    unique_terms = list(dict.fromkeys(rubric_terms))[:12]
    answer_lower = student_answer.lower()
    matched = [t for t in unique_terms if t in answer_lower]
    coverage = (len(matched) / len(unique_terms)) if unique_terms else 0.5
    score = round(min(max_score, max(0.0, coverage * max_score)), 1)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", student_answer.strip()) if s.strip()]
    spans: List[SpanFeedback] = []
    if sentences:
        first_sentence = sentences[0]
        if len(first_sentence.split()) < 6:
            spans.append(
                SpanFeedback(
                    phrase=first_sentence,
                    issue="Claim is too brief and lacks mechanism or justification.",
                    suggestion="Expand with the underlying cause or concrete evidence.",
                    severity="needs_work",
                )
            )
        else:
            spans.append(
                SpanFeedback(
                    phrase=first_sentence,
                    issue="Good starting point, but verify precision against key terms.",
                    suggestion="Connect this statement directly to the core mechanism.",
                    severity="partial" if coverage < 0.75 else "strong",
                )
            )

    uncertainty_match = re.search(
        r"\b(?:not sure|confused|maybe|guess|don't know)[^.!?]*",
        student_answer,
        re.IGNORECASE,
    )
    if uncertainty_match:
        spans.append(
            SpanFeedback(
                phrase=uncertainty_match.group(0).strip(),
                issue="Explicit uncertainty detected in this phrase.",
                suggestion="Replace hedging with a step-by-step check on a simple case.",
                severity="needs_work",
            )
        )

    confusion_flag = request_hint or detect_confusion_heuristic(student_answer, confusion_note)
    elaboration = ""
    if confusion_flag:
        elaboration = (
            "Worked Hint (Analogy): Imagine debugging a pipeline by testing one input "
            "at a time—state the input, the rule applied, and the resulting output in one sentence each."
        )

    holistic = (
        f"Offline preview estimate: {score:g}/{max_score:g}. "
        f"Your response touches ~{int(coverage * 100)}% of key concepts. "
        "Configure an LLM key in the sidebar for full semantic grading."
    )
    return EvaluationResult(
        score=score,
        max_score=max_score,
        score_label=f"{score:g} / {max_score:g} (Preview)",
        holistic_feedback=holistic,
        span_feedback=locate_spans_in_text(student_answer, spans),
        confusion_detected=confusion_flag,
        concrete_elaboration=elaboration,
        mode="offline_preview",
    )
