"""Shared Streamlit session state, styling, and sidebar configuration helpers."""

from __future__ import annotations

import streamlit as st

from utils.llm_client import (
    DEFAULT_MODELS,
    SUPPORTED_PROVIDERS,
    LLMClient,
    LLMConfig,
    get_secret_or_env,
    list_ollama_models,
    resolve_provider_credentials,
)


def inject_custom_css() -> None:
    """Apply clean, cohesive workbench styling across all pages."""
    st.markdown(
        """
        <style>
        .wb-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .wb-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #DBEAFE;
            color: #1D4ED8;
            margin-right: 0.35rem;
        }
        .wb-badge-green {
            background: #DCFCE7;
            color: #15803D;
        }
        .wb-badge-amber {
            background: #FEF3C7;
            color: #B45309;
        }
        .wb-badge-red {
            background: #FEE2E2;
            color: #B91C1C;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_shared_state() -> None:
    """Initialize shared session keys across reruns and page switches."""
    defaults = {
        "llm_provider": get_secret_or_env("DEFAULT_LLM_PROVIDER", "OpenAI"),
        "llm_model": "",
        "openai_api_key_input": "",
        "groq_api_key_input": "",
        "ollama_base_url_input": get_secret_or_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        "llm_temperature": 0.2,
        "llm_max_tokens": 1200,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state["llm_provider"] not in SUPPORTED_PROVIDERS:
        st.session_state["llm_provider"] = "OpenAI"


def render_sidebar_config() -> LLMClient:
    """Render shared sidebar LLM & API key configuration and return an LLMClient."""
    init_shared_state()
    inject_custom_css()

    with st.sidebar:
        st.markdown("## 🧭 AI Workbench")
        st.caption("Configure your model provider once; settings persist across all pages.")

        provider = st.selectbox(
            "LLM Provider",
            options=list(SUPPORTED_PROVIDERS),
            index=list(SUPPORTED_PROVIDERS).index(st.session_state["llm_provider"]),
            key="sidebar_provider_select",
        )
        st.session_state["llm_provider"] = provider

        model_choices = list(DEFAULT_MODELS[provider])
        if provider == "Ollama":
            pulled = list_ollama_models(st.session_state["ollama_base_url_input"])
            if pulled:
                model_choices = list(dict.fromkeys(pulled + model_choices))

        model_choices_with_custom = model_choices + ["Custom..."]
        current_model = st.session_state.get("llm_model", "")
        default_idx = (
            model_choices_with_custom.index(current_model)
            if current_model in model_choices_with_custom
            else 0
        )
        selected_model = st.selectbox(
            "Model",
            options=model_choices_with_custom,
            index=default_idx,
            key="sidebar_model_select",
        )
        if selected_model == "Custom...":
            model_name = st.text_input(
                "Custom Model ID",
                value=current_model if current_model not in model_choices else model_choices[0],
                key="sidebar_custom_model_input",
            ).strip() or model_choices[0]
        else:
            model_name = selected_model
        st.session_state["llm_model"] = model_name

        override_key = ""
        override_url = ""
        if provider == "OpenAI":
            has_env_secret = bool(get_secret_or_env("OPENAI_API_KEY"))
            override_key = st.text_input(
                "OpenAI API Key",
                value=st.session_state["openai_api_key_input"],
                type="password",
                placeholder="Loaded from secrets/.env" if has_env_secret else "sk-...",
                help="Overrides OPENAI_API_KEY from .env or st.secrets for this session only.",
            )
            st.session_state["openai_api_key_input"] = override_key
        elif provider == "Groq":
            has_env_secret = bool(get_secret_or_env("GROQ_API_KEY"))
            override_key = st.text_input(
                "Groq API Key",
                value=st.session_state["groq_api_key_input"],
                type="password",
                placeholder="Loaded from secrets/.env" if has_env_secret else "gsk_...",
                help="Overrides GROQ_API_KEY from .env or st.secrets for this session only.",
            )
            st.session_state["groq_api_key_input"] = override_key
        elif provider == "Ollama":
            override_url = st.text_input(
                "Ollama Base URL",
                value=st.session_state["ollama_base_url_input"],
                placeholder="http://localhost:11434",
            )
            st.session_state["ollama_base_url_input"] = override_url

        with st.expander("Generation Parameters", expanded=False):
            st.session_state["llm_temperature"] = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state["llm_temperature"]),
                step=0.05,
            )
            st.session_state["llm_max_tokens"] = st.slider(
                "Max Tokens",
                min_value=256,
                max_value=4096,
                value=int(st.session_state["llm_max_tokens"]),
                step=128,
            )

        resolved_key, resolved_url = resolve_provider_credentials(
            provider=provider,
            override_api_key=override_key,
            override_base_url=override_url,
        )
        config = LLMConfig(
            provider=provider,
            model=model_name,
            api_key=resolved_key,
            base_url=resolved_url,
            temperature=float(st.session_state["llm_temperature"]),
            max_tokens=int(st.session_state["llm_max_tokens"]),
        )
        client = LLMClient(config)
        ok, status_msg = client.is_configured()
        if ok:
            st.success(status_msg)
        else:
            st.warning(status_msg)
            st.caption("Offline / deterministic modes remain available across modules.")

        st.divider()
        st.caption("Modules")
        st.page_link("app.py", label="🏠 Workbench Home")
        st.page_link("pages/1_Open_Ended_Grader.py", label="📝 Open-Ended Grader & Tutor")
        st.page_link("pages/2_Resume_and_Interview_Coach.py", label="📄 Resume & Interview Coach")
        st.page_link("pages/3_Video_Semantic_Search.py", label="🎬 Video Semantic Search")

    return client
