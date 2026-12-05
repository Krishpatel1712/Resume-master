"""Unit tests for the model-agnostic LLM client wrapper."""

from __future__ import annotations

import pytest

from utils.llm_client import (
    LLMClient,
    LLMConfig,
    LLMError,
    _extract_json_payload,
    resolve_provider_credentials,
)


def test_missing_api_key_reports_clear_error():
    client = LLMClient(LLMConfig(provider="OpenAI", api_key=""))
    ok, msg = client.is_configured()
    assert ok is False
    assert "OPENAI_API_KEY" in msg

    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "Hello"}])


def test_groq_embed_raises_helpful_error():
    client = LLMClient(LLMConfig(provider="Groq", api_key="dummy-key"))
    with pytest.raises(LLMError, match="Local TF-IDF"):
        client.embed_texts(["sample segment"])


def test_json_extraction_from_markdown_fence():
    raw = 'Here is the result:\n```json\n{"score": 2, "ok": true}\n```'
    parsed = _extract_json_payload(raw)
    assert parsed["score"] == 2
    assert parsed["ok"] is True


def test_resolve_provider_credentials_overrides():
    key, url = resolve_provider_credentials("OpenAI", override_api_key="sk-override")
    assert key == "sk-override"
    assert "openai.com" in url

    _, ollama_url = resolve_provider_credentials("Ollama", override_base_url="http://127.0.0.1:11434/")
    assert ollama_url == "http://127.0.0.1:11434"
