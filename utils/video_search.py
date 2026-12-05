"""Video transcript chunking, vector embeddings, hybrid search, and reranking."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.llm_client import LLMClient, LLMError


class TranscriptParseError(ValueError):
    """Raised when uploaded transcript JSON or text cannot be parsed."""


@dataclass
class VideoMetadata:
    """Metadata describing an indexed video or YouTube tutorial."""

    video_id: str
    title: str
    url: str = ""
    channel: str = "Unknown Channel"
    duration: str = "N/A"
    views: str = "N/A"
    thumbnail: str = ""

    def resolved_url(self) -> str:
        if self.url.strip():
            return self.url.strip()
        if self.video_id.strip():
            return f"https://www.youtube.com/watch?v={self.video_id.strip()}"
        return ""

    def resolved_thumbnail(self) -> str:
        if self.thumbnail.strip():
            return self.thumbnail.strip()
        yt_id = extract_youtube_id(self.resolved_url()) or self.video_id.strip()
        if yt_id and re.fullmatch(r"[A-Za-z0-9_-]{6,20}", yt_id):
            return f"https://img.youtube.com/vi/{yt_id}/hqdefault.jpg"
        return ""


@dataclass
class VideoChunk:
    """A time-stamped segment/shot of a video transcript."""

    chunk_id: str
    video_id: str
    title: str
    channel: str
    url: str
    duration: str
    views: str
    thumbnail: str
    start_sec: float
    end_sec: float
    text: str
    embedding: Optional[List[float]] = None

    @property
    def start_formatted(self) -> str:
        return format_timestamp(self.start_sec)

    @property
    def end_formatted(self) -> str:
        return format_timestamp(self.end_sec)

    @property
    def jump_url(self) -> str:
        return build_jump_url(self.url, self.video_id, self.start_sec)


@dataclass
class SearchHit:
    """Ranked search result for a natural language query."""

    chunk: VideoChunk
    hybrid_score: float
    vector_score: float
    keyword_score: float
    rerank_reason: str = ""


def extract_youtube_id(url_or_id: str) -> str:
    """Extract a YouTube video ID from standard watch, short, or embed URLs."""
    raw = (url_or_id or "").strip()
    if not raw:
        return ""
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
        return raw
    try:
        parsed = urlparse(raw)
        host = parsed.netloc.lower()
        if "youtu.be" in host:
            vid = parsed.path.strip("/").split("/")[0]
            return vid
        if "youtube.com" in host:
            qs = parse_qs(parsed.query)
            if "v" in qs and qs["v"]:
                return qs["v"][0]
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("embed", "shorts", "live"):
                return parts[1]
    except Exception:
        pass
    return ""


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def parse_timestamp_to_seconds(ts: Any) -> float:
    """Parse numeric seconds or HH:MM:SS / MM:SS strings to float seconds."""
    if isinstance(ts, (int, float)):
        return max(0.0, float(ts))
    s = str(ts).strip().replace(",", ".")
    if not s:
        return 0.0
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
        if len(nums) == 2:
            return nums[0] * 60.0 + nums[1]
        if len(nums) == 3:
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
    except ValueError:
        pass
    return 0.0


def build_jump_url(url: str, video_id: str, start_sec: float) -> str:
    """Create a timestamped deep link to the exact segment start."""
    t_int = max(0, int(start_sec))
    base = (url or "").strip()
    if not base and video_id:
        base = f"https://www.youtube.com/watch?v={video_id}"
    if not base:
        return f"#t={t_int}s"
    if "youtube.com" in base or "youtu.be" in base:
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}t={t_int}s"
    return f"{base}#t={t_int}s"


def parse_transcript_payload(
    raw_content: str,
    fallback_metadata: Optional[VideoMetadata] = None,
) -> Tuple[VideoMetadata, List[Dict[str, Any]]]:
    """Parse JSON, SRT/VTT, or timestamped plain-text transcripts into raw segments."""
    text = (raw_content or "").strip()
    if not text:
        raise TranscriptParseError("Transcript content is empty.")

    meta = fallback_metadata or VideoMetadata(
        video_id="custom_video", title="Uploaded Tutorial"
    )

    # 1. Try JSON payload (skip bracketed inline timestamps like [00:00])
    if text.startswith("{") or (text.startswith("[") and not re.match(r"^\[\d{1,2}:\d{2}", text)):
        try:
            data = json.loads(text)
            segments_raw: List[Any] = []
            if isinstance(data, list):
                segments_raw = data
            elif isinstance(data, dict):
                vid = str(
                    data.get("video_id")
                    or extract_youtube_id(str(data.get("url", "")))
                    or meta.video_id
                )
                meta = VideoMetadata(
                    video_id=vid,
                    title=str(data.get("title") or meta.title),
                    url=str(data.get("url") or meta.url),
                    channel=str(data.get("channel") or meta.channel),
                    duration=str(data.get("duration") or meta.duration),
                    views=str(data.get("views") or meta.views),
                    thumbnail=str(data.get("thumbnail") or meta.thumbnail),
                )
                segments_raw = (
                    data.get("transcript")
                    or data.get("segments")
                    or data.get("chunks")
                    or []
                )
            else:
                raise TranscriptParseError("JSON transcript must be a list or object.")

            parsed_segments: List[Dict[str, Any]] = []
            for seg in segments_raw:
                if not isinstance(seg, dict):
                    continue
                seg_text = str(seg.get("text") or seg.get("content") or "").strip()
                if not seg_text:
                    continue
                start = parse_timestamp_to_seconds(seg.get("start", 0.0))
                if "end" in seg and seg["end"] is not None:
                    end = parse_timestamp_to_seconds(seg["end"])
                elif "duration" in seg and seg["duration"] is not None:
                    end = start + parse_timestamp_to_seconds(seg["duration"])
                else:
                    end = start + 15.0
                parsed_segments.append(
                    {"start": start, "end": max(start + 1.0, end), "text": seg_text}
                )
            if not parsed_segments:
                raise TranscriptParseError("No valid transcript segments found in JSON.")
            return meta, parsed_segments
        except json.JSONDecodeError as exc:
            raise TranscriptParseError(f"Invalid JSON transcript: {exc}") from exc

    # 2. Try SRT / VTT range lines: 00:01:12,000 --> 00:01:18,000
    srt_pattern = re.compile(
        r"(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?)\s*-->\s*"
        r"(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?)"
    )
    if srt_pattern.search(text):
        blocks = re.split(r"\n\s*\n", text)
        srt_segments: List[Dict[str, Any]] = []
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            for idx, ln in enumerate(lines):
                m = srt_pattern.search(ln)
                if m:
                    start = parse_timestamp_to_seconds(m.group(1))
                    end = parse_timestamp_to_seconds(m.group(2))
                    body = " ".join(lines[idx + 1 :]).strip()
                    if body:
                        srt_segments.append(
                            {"start": start, "end": max(start + 1.0, end), "text": body}
                        )
                    break
        if srt_segments:
            return meta, srt_segments

    # 3. Try inline timestamp prefixes: [01:23] text or 01:23 - text
    ts_line_pattern = re.compile(
        r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?(?:\s*[-–—]\s*\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?)?\s*[:\-]?\s*(.+)$"
    )
    inline_segments: List[Dict[str, Any]] = []
    for ln in text.splitlines():
        clean = ln.strip()
        if not clean:
            continue
        m = ts_line_pattern.match(clean)
        if m:
            start = parse_timestamp_to_seconds(m.group(1))
            end = parse_timestamp_to_seconds(m.group(2)) if m.group(2) else start + 25.0
            body = m.group(3).strip()
            if body:
                inline_segments.append({"start": start, "end": end, "text": body})

    if inline_segments:
        # Refine end times to next segment start when missing explicit end
        for i in range(len(inline_segments) - 1):
            if inline_segments[i]["end"] <= inline_segments[i]["start"] + 25.1:
                next_start = inline_segments[i + 1]["start"]
                if next_start > inline_segments[i]["start"]:
                    inline_segments[i]["end"] = next_start
        return meta, inline_segments

    # 4. Plain text fallback: split into sentence groups with synthetic 30s pacing
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        sentences = [text]
    plain_segments: List[Dict[str, Any]] = []
    cursor = 0.0
    for sent in sentences:
        dur = max(10.0, min(40.0, len(sent.split()) * 0.6))
        plain_segments.append({"start": cursor, "end": cursor + dur, "text": sent})
        cursor += dur
    return meta, plain_segments


def chunk_transcript_segments(
    metadata: VideoMetadata,
    raw_segments: List[Dict[str, Any]],
    window_seconds: float = 45.0,
    max_words: int = 110,
) -> List[VideoChunk]:
    """Merge fine-grained captions into coherent time-stamped shot/chunks."""
    if not raw_segments:
        return []

    ordered = sorted(raw_segments, key=lambda s: float(s.get("start", 0.0)))
    chunks: List[VideoChunk] = []

    buf_texts: List[str] = []
    buf_start = float(ordered[0]["start"])
    buf_end = float(ordered[0]["end"])
    buf_words = 0

    def _flush(idx: int) -> None:
        if not buf_texts:
            return
        chunks.append(
            VideoChunk(
                chunk_id=f"{metadata.video_id}_chunk_{idx}",
                video_id=metadata.video_id,
                title=metadata.title,
                channel=metadata.channel,
                url=metadata.resolved_url(),
                duration=metadata.duration,
                views=metadata.views,
                thumbnail=metadata.resolved_thumbnail(),
                start_sec=round(buf_start, 1),
                end_sec=round(max(buf_start + 1.0, buf_end), 1),
                text=" ".join(buf_texts).strip(),
            )
        )

    for seg in ordered:
        seg_text = str(seg.get("text", "")).strip()
        if not seg_text:
            continue
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start + 10.0))
        seg_words = len(seg_text.split())

        exceeds_window = (seg_end - buf_start) > window_seconds
        exceeds_words = (buf_words + seg_words) > max_words
        if buf_texts and (exceeds_window or exceeds_words):
            _flush(len(chunks) + 1)
            buf_texts = [seg_text]
            buf_start = seg_start
            buf_end = seg_end
            buf_words = seg_words
        else:
            if not buf_texts:
                buf_start = seg_start
            buf_texts.append(seg_text)
            buf_end = max(buf_end, seg_end)
            buf_words += seg_words

    _flush(len(chunks) + 1)
    return chunks


class VideoSearchIndex:
    """Hybrid vector + keyword search index over time-stamped video segments."""

    def __init__(self) -> None:
        self.chunks: List[VideoChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Any = None
        self.neural_embeddings: Optional[np.ndarray] = None
        self.embedding_backend: str = "local_tfidf"

    def add_chunks(self, new_chunks: List[VideoChunk]) -> None:
        existing_ids = {c.chunk_id for c in self.chunks}
        for chunk in new_chunks:
            if chunk.chunk_id in existing_ids:
                # Ensure unique chunk_id when re-uploading
                chunk.chunk_id = f"{chunk.chunk_id}_{len(self.chunks) + 1}"
            self.chunks.append(chunk)
        self.neural_embeddings = None
        self.tfidf_matrix = None

    def build_embeddings(
        self,
        use_neural_embeddings: bool = False,
        client: Optional[LLMClient] = None,
    ) -> str:
        """Build local TF-IDF vectors and optionally neural API embeddings."""
        if not self.chunks:
            self.embedding_backend = "empty"
            return "empty"

        corpus = [f"{c.title}. {c.text}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.embedding_backend = "local_tfidf"

        if use_neural_embeddings and client is not None:
            vecs = client.embed_texts(corpus)
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            self.neural_embeddings = arr / norms
            for chunk, vec in zip(self.chunks, vecs):
                chunk.embedding = vec
            self.embedding_backend = f"neural_{client.config.provider.lower()}"
        else:
            # Store compact dense float list on chunks from TF-IDF for transparency/inspection
            dense = self.tfidf_matrix.toarray()
            for chunk, row in zip(self.chunks, dense):
                chunk.embedding = row[:64].tolist()

        return self.embedding_backend

    def _keyword_scores(self, query: str) -> np.ndarray:
        """Compute normalized BM25-inspired keyword overlap scores per chunk."""
        q_tokens = [t for t in re.findall(r"[A-Za-z0-9_+#.]+", query.lower()) if len(t) > 1]
        if not q_tokens or not self.chunks:
            return np.zeros(len(self.chunks), dtype=np.float32)

        n_docs = len(self.chunks)
        doc_tokens_list = [
            re.findall(r"[A-Za-z0-9_+#.]+", f"{c.title} {c.text}".lower())
            for c in self.chunks
        ]
        avg_dl = sum(len(dt) for dt in doc_tokens_list) / max(1, n_docs)

        # Document frequency for IDF weighting
        df: Dict[str, int] = {}
        for tok in set(q_tokens):
            df[tok] = sum(1 for dt in doc_tokens_list if tok in dt)

        k1, b = 1.5, 0.75
        scores = np.zeros(n_docs, dtype=np.float32)
        phrase_lower = query.strip().lower()

        for i, dt in enumerate(doc_tokens_list):
            dl = len(dt)
            score = 0.0
            for tok in q_tokens:
                tf = dt.count(tok)
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
            if len(phrase_lower) >= 4 and phrase_lower in self.chunks[i].text.lower():
                score *= 1.25
            scores[i] = score

        max_s = float(scores.max())
        if max_s > 0:
            scores = scores / max_s
        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.65,
        client: Optional[LLMClient] = None,
        use_llm_rerank: bool = False,
    ) -> List[SearchHit]:
        """Run hybrid vector + keyword search with optional LLM reranking."""
        if not query.strip():
            raise ValueError("Search query cannot be empty.")
        if not self.chunks:
            return []
        if self.tfidf_matrix is None or self.vectorizer is None:
            self.build_embeddings(use_neural_embeddings=False)

        # Vector similarity scores
        if (
            self.neural_embeddings is not None
            and client is not None
            and self.embedding_backend.startswith("neural_")
        ):
            q_vec = np.asarray(client.embed_texts([query])[0], dtype=np.float32)
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
            vec_scores = np.clip(self.neural_embeddings @ q_vec, 0.0, 1.0)
        else:
            q_tfidf = self.vectorizer.transform([query])
            vec_scores = cosine_similarity(self.tfidf_matrix, q_tfidf).ravel()
            vec_scores = np.clip(vec_scores, 0.0, 1.0)

        kw_scores = self._keyword_scores(query)
        hybrid = alpha * vec_scores + (1.0 - alpha) * kw_scores

        ranked_indices = np.argsort(-hybrid)[: max(top_k * 2, top_k)]
        hits: List[SearchHit] = []
        for idx in ranked_indices:
            i = int(idx)
            if hybrid[i] <= 0.001 and len(hits) >= 1:
                continue
            hits.append(
                SearchHit(
                    chunk=self.chunks[i],
                    hybrid_score=round(float(hybrid[i]), 4),
                    vector_score=round(float(vec_scores[i]), 4),
                    keyword_score=round(float(kw_scores[i]), 4),
                )
            )

        if use_llm_rerank and client is not None and len(hits) > 1:
            ok, _ = client.is_configured()
            if ok:
                hits = self._rerank_with_llm(query, hits[:10], client)

        return hits[:top_k]

    def _rerank_with_llm(
        self, query: str, candidates: List[SearchHit], client: LLMClient
    ) -> List[SearchHit]:
        """Use configured LLM to rerank top candidate video segments."""
        cand_block = "\n".join(
            f"- ID={h.chunk.chunk_id} | Title={h.chunk.title} | "
            f"Time={h.chunk.start_formatted}-{h.chunk.end_formatted} | "
            f"Text={h.chunk.text[:260]}"
            for h in candidates
        )
        system_prompt = (
            "You rerank video transcript segments for a search query. "
            "Return ONLY valid JSON: "
            '{"ranked": [{"chunk_id": "<id>", "reason": "<short 10-word relevance reason>"}]} '
            "ordered from most relevant to least relevant."
        )
        try:
            res = client.chat_json(
                messages=[
                    {
                        "role": "user",
                        "content": f"Query: {query}\n\nCandidate Segments:\n{cand_block}",
                    }
                ],
                system_prompt=system_prompt,
                temperature=0.1,
                max_tokens=500,
            )
            by_id = {h.chunk.chunk_id: h for h in candidates}
            ordered: List[SearchHit] = []
            seen = set()
            for item in res.get("ranked", []):
                cid = str(item.get("chunk_id", ""))
                if cid in by_id and cid not in seen:
                    hit = by_id[cid]
                    hit.rerank_reason = str(item.get("reason", "")).strip()
                    ordered.append(hit)
                    seen.add(cid)
            for hit in candidates:
                if hit.chunk.chunk_id not in seen:
                    ordered.append(hit)
            return ordered
        except LLMError:
            return candidates


def get_sample_video_tutorials() -> List[Tuple[VideoMetadata, List[Dict[str, Any]]]]:
    """Return built-in timestamped tutorial transcripts for immediate demo/testing."""
    return [
        (
            VideoMetadata(
                video_id="aircAruvnKk",
                title="Building Production RAG Pipelines with Hybrid Search & Reranking",
                url="https://www.youtube.com/watch?v=aircAruvnKk",
                channel="Applied AI Engineering",
                duration="18:42",
                views="245K",
            ),
            [
                {
                    "start": 0,
                    "end": 42,
                    "text": "Welcome to production RAG architecture. Pure dense vector search often misses exact product codes, acronyms, and rare domain terms.",
                },
                {
                    "start": 42,
                    "end": 95,
                    "text": "To fix recall issues, combine BM25 sparse keyword scoring with cosine similarity over dense embeddings using Reciprocal Rank Fusion or weighted linear blending.",
                },
                {
                    "start": 95,
                    "end": 152,
                    "text": "Next we cover semantic chunking with sliding window overlap. Keeping 40 to 60 second segments preserves context across sentence boundaries.",
                },
                {
                    "start": 152,
                    "end": 215,
                    "text": "Finally, add a cross-encoder or LLM reranker on the top 10 retrieved chunks to boost precision before passing context into the generator prompt.",
                },
            ],
        ),
        (
            VideoMetadata(
                video_id="kCc8FmEb1nY",
                title="FastAPI + Streamlit Microservices: Async APIs & Session State",
                url="https://www.youtube.com/watch?v=kCc8FmEb1nY",
                channel="Python Full-Stack Lab",
                duration="24:10",
                views="182K",
            ),
            [
                {
                    "start": 0,
                    "end": 48,
                    "text": "In Streamlit, every widget interaction triggers a top-to-bottom script rerun. Use st.session_state to persist parsed files, DataFrames, and chat history.",
                },
                {
                    "start": 48,
                    "end": 105,
                    "text": "When calling external LLM APIs or embedding endpoints, wrap calls with st.spinner and graceful try-except handling for missing API keys or timeouts.",
                },
                {
                    "start": 105,
                    "end": 168,
                    "text": "Never commit secrets to Git. Read keys from st.secrets in Streamlit Community Cloud and fall back to environment variables via python-dotenv locally.",
                },
            ],
        ),
        (
            VideoMetadata(
                video_id="7xTGNNLPyMI",
                title="Resume Parsing with spaCy NER, pdfplumber & Rubric Scoring",
                url="https://www.youtube.com/watch?v=7xTGNNLPyMI",
                channel="NLP Practicals",
                duration="15:30",
                views="94K",
            ),
            [
                {
                    "start": 0,
                    "end": 45,
                    "text": "Extracting clean text from PDFs starts with pdfplumber, while python-docx lets us iterate through both paragraphs and resume layout tables.",
                },
                {
                    "start": 45,
                    "end": 100,
                    "text": "Combine spaCy en_core_web_sm named entity recognition for PERSON and ORG tags with deterministic regex patterns for emails, phones, and university degrees.",
                },
                {
                    "start": 100,
                    "end": 160,
                    "text": "For structured candidate export, write normalized records and weighted rubric scores to a multi-sheet Excel workbook using pandas and openpyxl.",
                },
            ],
        ),
    ]
