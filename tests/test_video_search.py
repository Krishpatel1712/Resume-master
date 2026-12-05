"""Unit tests for transcript parsing, chunking, and hybrid video semantic search."""

from __future__ import annotations

import json

from utils.video_search import (
    VideoMetadata,
    VideoSearchIndex,
    build_jump_url,
    chunk_transcript_segments,
    extract_youtube_id,
    get_sample_video_tutorials,
    parse_transcript_payload,
)


def test_youtube_id_and_jump_url():
    assert extract_youtube_id("https://www.youtube.com/watch?v=aircAruvnKk") == "aircAruvnKk"
    assert extract_youtube_id("https://youtu.be/kCc8FmEb1nY?si=abc") == "kCc8FmEb1nY"
    assert build_jump_url("https://www.youtube.com/watch?v=aircAruvnKk", "aircAruvnKk", 95.4) == (
        "https://www.youtube.com/watch?v=aircAruvnKk&t=95s"
    )


def test_parse_json_and_inline_transcripts():
    payload = json.dumps(
        {
            "video_id": "abc123xyz99",
            "title": "Hybrid Search Deep Dive",
            "transcript": [
                {"start": 0, "duration": 20, "text": "Introduction to BM25."},
                {"start": 20, "duration": 25, "text": "Combining cosine similarity and keyword scores."},
            ],
        }
    )
    meta, segs = parse_transcript_payload(payload)
    assert meta.video_id == "abc123xyz99"
    assert len(segs) == 2

    inline = "[00:00] Intro to FastAPI.\n[00:35] Managing Streamlit session state."
    meta2, segs2 = parse_transcript_payload(
        inline, VideoMetadata(video_id="vid2", title="FastAPI Tutorial")
    )
    assert len(segs2) == 2
    assert segs2[1]["start"] == 35.0
    assert meta2.title == "FastAPI Tutorial"


def test_chunking_and_hybrid_search():
    index = VideoSearchIndex()
    for meta, segs in get_sample_video_tutorials():
        chunks = chunk_transcript_segments(meta, segs, window_seconds=45.0)
        index.add_chunks(chunks)

    backend = index.build_embeddings(use_neural_embeddings=False)
    assert backend == "local_tfidf"
    assert len(index.chunks) >= 6

    hits = index.search("BM25 keyword scoring with dense embeddings and reranking", top_k=3)
    assert len(hits) >= 1
    assert hits[0].chunk.video_id == "aircAruvnKk"
    assert "&t=" in hits[0].chunk.jump_url
