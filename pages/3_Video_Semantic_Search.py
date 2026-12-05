"""Page 3: Video Semantic Search, Timestamped Chunking & Tutorial Finder."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.llm_client import LLMError
from utils.ui_helpers import render_sidebar_config
from utils.video_search import (
    TranscriptParseError,
    VideoMetadata,
    VideoSearchIndex,
    chunk_transcript_segments,
    extract_youtube_id,
    get_sample_video_tutorials,
    parse_transcript_payload,
)

st.set_page_config(
    page_title="Video Semantic Search",
    page_icon="🎬",
    layout="wide",
)

client = render_sidebar_config()

if "video_index" not in st.session_state:
    st.session_state["video_index"] = VideoSearchIndex()
if "video_search_hits" not in st.session_state:
    st.session_state["video_search_hits"] = []
if "last_video_query" not in st.session_state:
    st.session_state["last_video_query"] = ""

index: VideoSearchIndex = st.session_state["video_index"]

st.title("🎬 Video Semantic Search & Tutorial Finder")
st.caption(
    "Index timestamped video transcripts or YouTube tutorial metadata, segment into coherent shots, "
    "build vector embeddings, and run hybrid semantic + keyword search with direct timestamp jump links."
)

# --- Section 1: Video Indexing ---
with st.expander("📥 Index Video Transcripts & Tutorial Metadata", expanded=len(index.chunks) == 0):
    col_cfg1, col_cfg2, col_cfg3 = st.columns([1.2, 1.4, 1.0])
    with col_cfg1:
        chunk_window = st.slider(
            "Segment Window (seconds)",
            min_value=15,
            max_value=120,
            value=45,
            step=5,
        )
    with col_cfg2:
        embedding_mode = st.selectbox(
            "Embedding Backend",
            options=[
                "Local TF-IDF Vector Embeddings (Zero-Key)",
                "Neural Embeddings (OpenAI / Ollama)",
            ],
        )
    with col_cfg3:
        st.write("")
        st.write("")
        if st.button("✨ Load Sample Tutorials", use_container_width=True):
            with st.spinner("Chunking sample tutorials & generating embeddings..."):
                fresh_index = VideoSearchIndex()
                for meta, segs in get_sample_video_tutorials():
                    chunks = chunk_transcript_segments(meta, segs, window_seconds=float(chunk_window))
                    fresh_index.add_chunks(chunks)
                use_neural = embedding_mode.startswith("Neural")
                try:
                    fresh_index.build_embeddings(use_neural_embeddings=use_neural, client=client)
                    st.session_state["video_index"] = fresh_index
                    st.success(f"Indexed {len(fresh_index.chunks)} segments across 3 sample tutorials.")
                    st.rerun()
                except LLMError as exc:
                    fresh_index.build_embeddings(use_neural_embeddings=False)
                    st.session_state["video_index"] = fresh_index
                    st.warning(f"Fell back to local embeddings ({exc})")
                    st.rerun()

    tab_upload, tab_paste = st.tabs(["📁 Upload Transcript JSON / SRT / TXT", "🔗 Paste YouTube Metadata & Transcript"])

    with tab_upload:
        up_file = st.file_uploader(
            "Upload Transcript File (.json, .srt, .vtt, .txt)",
            type=["json", "srt", "vtt", "txt"],
        )
        col_u1, col_u2 = st.columns(2)
        with col_u1:
            up_title = st.text_input("Title Override (optional)", key="up_title")
            up_url = st.text_input("Video URL Override (optional)", key="up_url", placeholder="https://www.youtube.com/watch?v=...")
        with col_u2:
            up_channel = st.text_input("Channel Override (optional)", key="up_channel")
            up_duration = st.text_input("Duration Override (optional)", key="up_dur", placeholder="14:20")

        if st.button("Index Uploaded Transcript", type="primary"):
            if up_file is None:
                st.error("Please upload a transcript file first.")
            else:
                try:
                    raw_str = up_file.getvalue().decode("utf-8", errors="replace")
                    vid_id = extract_youtube_id(up_url) or up_file.name.rsplit(".", 1)[0]
                    fallback_meta = VideoMetadata(
                        video_id=vid_id,
                        title=up_title.strip() or up_file.name,
                        url=up_url.strip(),
                        channel=up_channel.strip() or "Uploaded Channel",
                        duration=up_duration.strip() or "N/A",
                    )
                    meta, segs = parse_transcript_payload(raw_str, fallback_metadata=fallback_meta)
                    chunks = chunk_transcript_segments(meta, segs, window_seconds=float(chunk_window))
                    with st.spinner("Building vector embeddings..."):
                        index.add_chunks(chunks)
                        index.build_embeddings(
                            use_neural_embeddings=embedding_mode.startswith("Neural"),
                            client=client,
                        )
                    st.success(f"Indexed {len(chunks)} timestamped segments from **{meta.title}**.")
                    st.rerun()
                except (TranscriptParseError, LLMError) as exc:
                    st.error(f"Indexing failed: {exc}")

    with tab_paste:
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            p_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            p_vid = st.text_input("Video ID (auto-detected if URL provided)", placeholder="aircAruvnKk")
        with col_m2:
            p_title = st.text_input("Video Title", placeholder="Understanding Attention Mechanisms")
            p_channel = st.text_input("Channel Name", placeholder="Deep Learning Lab")
        with col_m3:
            p_duration = st.text_input("Duration", placeholder="18:45")
            p_views = st.text_input("Views", placeholder="120K")
        p_thumb = st.text_input("Thumbnail URL (optional — auto-derived for YouTube)", placeholder="https://img.youtube.com/vi/.../hqdefault.jpg")
        p_transcript = st.text_area(
            "Timestamped Transcript (JSON, SRT, `[MM:SS] text`, or plain text)",
            height=150,
            placeholder="[00:00] Introduction to hybrid search.\n[00:45] Combining dense vectors with BM25 keywords.",
        )

        if st.button("Index Pasted Tutorial", type="primary"):
            if not p_transcript.strip():
                st.error("Please paste transcript text or JSON.")
            else:
                resolved_vid = p_vid.strip() or extract_youtube_id(p_url) or "custom_tutorial"
                meta = VideoMetadata(
                    video_id=resolved_vid,
                    title=p_title.strip() or f"Tutorial ({resolved_vid})",
                    url=p_url.strip(),
                    channel=p_channel.strip() or "YouTube Creator",
                    duration=p_duration.strip() or "N/A",
                    views=p_views.strip() or "N/A",
                    thumbnail=p_thumb.strip(),
                )
                try:
                    meta, segs = parse_transcript_payload(p_transcript, fallback_metadata=meta)
                    chunks = chunk_transcript_segments(meta, segs, window_seconds=float(chunk_window))
                    with st.spinner("Segmenting and embedding tutorial..."):
                        index.add_chunks(chunks)
                        index.build_embeddings(
                            use_neural_embeddings=embedding_mode.startswith("Neural"),
                            client=client,
                        )
                    st.success(f"Indexed {len(chunks)} segments for **{meta.title}**.")
                    st.rerun()
                except (TranscriptParseError, LLMError) as exc:
                    st.error(f"Indexing failed: {exc}")

# --- Index Overview Bar ---
if index.chunks:
    unique_videos = {}
    for ch in index.chunks:
        unique_videos.setdefault(
            ch.video_id,
            {
                "Video ID": ch.video_id,
                "Title": ch.title,
                "Channel": ch.channel,
                "Duration": ch.duration,
                "Views": ch.views,
                "Chunks": 0,
            },
        )
        unique_videos[ch.video_id]["Chunks"] += 1

    col_stat, col_reset = st.columns([4, 1])
    with col_stat:
        st.caption(
            f"📦 **{len(unique_videos)}** video(s) indexed | "
            f"**{len(index.chunks)}** timestamped segment(s) | "
            f"Embedding backend: `{index.embedding_backend}`"
        )
    with col_reset:
        if st.button("🗑️ Clear Index", use_container_width=True):
            st.session_state["video_index"] = VideoSearchIndex()
            st.session_state["video_search_hits"] = []
            st.rerun()

    with st.expander("View Indexed Videos & Segments", expanded=False):
        st.dataframe(pd.DataFrame(list(unique_videos.values())), use_container_width=True, hide_index=True)

# --- Section 2: Hybrid Search & Reranking ---
st.divider()
st.subheader("🔎 Hybrid Semantic + Keyword Search")

if not index.chunks:
    st.info("No videos indexed yet. Expand the indexing panel above or click **Load Sample Tutorials**.")
    st.stop()

col_q, col_go = st.columns([4, 1])
with col_q:
    query = st.text_input(
        "Ask a natural language question or search a tutorial topic",
        value=st.session_state.get("last_video_query", ""),
        placeholder="e.g., how to combine BM25 keyword search with vector embeddings and reranking",
    )
with col_go:
    st.write("")
    st.write("")
    search_clicked = st.button("Search Segments", type="primary", use_container_width=True)

col_s1, col_s2, col_s3 = st.columns([1.5, 1, 1.5])
with col_s1:
    alpha = st.slider(
        "Vector vs. Keyword Blend (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.65,
        step=0.05,
        help="1.0 = pure vector similarity, 0.0 = pure BM25 keyword match.",
    )
with col_s2:
    top_k = st.slider("Max Results", min_value=1, max_value=10, value=5)
with col_s3:
    use_rerank = st.toggle(
        "LLM Rerank Top Candidates",
        value=False,
        help="Uses your configured sidebar LLM to rerank top matches and explain relevance.",
    )

sample_queries = [
    "BM25 keyword matching with dense embeddings and reranking",
    "Streamlit session_state and st.secrets configuration",
    "spaCy NER resume parsing and openpyxl Excel export",
]
q_cols = st.columns(len(sample_queries))
for i, sq in enumerate(sample_queries):
    if q_cols[i].button(f"Try: {sq[:38]}...", use_container_width=True):
        query = sq
        search_clicked = True

if search_clicked:
    if not query.strip():
        st.warning("Enter a search query first.")
    else:
        st.session_state["last_video_query"] = query
        with st.spinner("Searching video embeddings & reranking segments..."):
            try:
                hits = index.search(
                    query=query,
                    top_k=top_k,
                    alpha=alpha,
                    client=client,
                    use_llm_rerank=use_rerank,
                )
                st.session_state["video_search_hits"] = hits
            except (ValueError, LLMError) as exc:
                st.error(f"Search failed: {exc}")

hits = st.session_state.get("video_search_hits", [])
if hits:
    st.markdown(f"#### Ranked Tutorial Segments ({len(hits)} found)")
    for rank, hit in enumerate(hits, start=1):
        ch = hit.chunk
        with st.container(border=True):
            col_thumb, col_body, col_scores = st.columns([1.1, 2.8, 1.1])
            with col_thumb:
                if ch.thumbnail:
                    st.image(ch.thumbnail, use_container_width=True)
                else:
                    st.markdown("🎞️ *No thumbnail*")
            with col_body:
                st.markdown(
                    f"**#{rank} · {ch.title}**  \n"
                    f"📺 {ch.channel} · ⏱️ `{ch.start_formatted} – {ch.end_formatted}` · "
                    f"Duration: `{ch.duration}` · Views: `{ch.views}`"
                )
                st.write(ch.text)
                if hit.rerank_reason:
                    st.caption(f"✨ **LLM Rerank Note:** {hit.rerank_reason}")
                st.link_button("▶ Jump to Timestamp", url=ch.jump_url)
            with col_scores:
                st.metric("Hybrid Score", f"{hit.hybrid_score:.3f}")
                st.caption(f"Vector: `{hit.vector_score:.3f}`")
                st.caption(f"Keyword: `{hit.keyword_score:.3f}`")
elif st.session_state.get("last_video_query"):
    st.info("No matching video segments exceeded the relevance threshold. Try broader keywords.")
