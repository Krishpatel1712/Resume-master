"""Model-agnostic LLM and embedding client supporting OpenAI, Groq, and local Ollama."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

SUPPORTED_PROVIDERS = ("OpenAI", "Groq", "Ollama")

DEFAULT_MODELS: Dict[str, List[str]] = {
    "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"],
    "Groq": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ],
    "Ollama": ["llama3.2", "llama3.1", "qwen2.5", "mistral", "phi3"],
}

DEFAULT_EMBEDDING_MODELS: Dict[str, str] = {
    "OpenAI": "text-embedding-3-small",
    "Ollama": "nomic-embed-text",
}


class LLMError(RuntimeError):
    """Raised when an LLM or embedding request cannot be completed."""


@dataclass
class LLMConfig:
    """Configuration for connecting to an LLM provider."""

    provider: str = "OpenAI"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    base_url: str = "http://localhost:11434"
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout: int = 60


def get_secret_or_env(key: str, default: str = "") -> str:
    """Read a secret from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st  # Local import keeps module testable outside Streamlit

        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(key, "")
    return env_val.strip() if env_val else default


def resolve_provider_credentials(
    provider: str,
    override_api_key: str = "",
    override_base_url: str = "",
) -> Tuple[str, str]:
    """Resolve API key and base URL from UI overrides, st.secrets, or environment."""
    provider_norm = provider.strip()
    if provider_norm == "OpenAI":
        api_key = override_api_key.strip() or get_secret_or_env("OPENAI_API_KEY")
        base_url = override_base_url.strip() or get_secret_or_env(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        return api_key, base_url
    if provider_norm == "Groq":
        api_key = override_api_key.strip() or get_secret_or_env("GROQ_API_KEY")
        return api_key, ""
    if provider_norm == "Ollama":
        base_url = (
            override_base_url.strip()
            or get_secret_or_env("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        return "", base_url
    raise LLMError(f"Unsupported LLM provider: {provider}")


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from LLM output, tolerating fenced markdown blocks."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"data": parsed}
    except json.JSONDecodeError:
        brace_match = re.search(r"\{[\s\S]*\}", cleaned)
        if brace_match:
            try:
                parsed = json.loads(brace_match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                raise LLMError(f"Model returned malformed JSON: {exc}") from exc
        raise LLMError("Model response did not contain valid JSON.")


def list_ollama_models(base_url: str = "http://localhost:11434", timeout: int = 3) -> List[str]:
    """Return locally pulled Ollama model names if the daemon is reachable."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return models
    except Exception:
        return []


class LLMClient:
    """Unified chat and embedding wrapper for OpenAI, Groq, and local Ollama."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        if config.provider not in SUPPORTED_PROVIDERS:
            raise LLMError(
                f"Unsupported provider '{config.provider}'. Choose from {SUPPORTED_PROVIDERS}."
            )

    def is_configured(self) -> Tuple[bool, str]:
        """Validate whether the active provider has credentials or a reachable endpoint."""
        if self.config.provider in ("OpenAI", "Groq"):
            if not self.config.api_key.strip():
                env_name = "OPENAI_API_KEY" if self.config.provider == "OpenAI" else "GROQ_API_KEY"
                return (
                    False,
                    f"Missing {self.config.provider} API key. Add it in the sidebar, "
                    f".env ({env_name}), or Streamlit Secrets.",
                )
            return True, f"{self.config.provider} configured ({self.config.model})."
        if self.config.provider == "Ollama":
            if not self.config.base_url.strip():
                return False, "Missing Ollama base URL (e.g., http://localhost:11434)."
            return True, f"Ollama endpoint: {self.config.base_url} ({self.config.model})."
        return False, "Unknown provider."

    def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request to the configured provider."""
        ok, status_msg = self.is_configured()
        if not ok:
            raise LLMError(status_msg)

        full_messages: List[Dict[str, str]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        temp = self.config.temperature if temperature is None else temperature
        tokens = self.config.max_tokens if max_tokens is None else max_tokens

        if self.config.provider == "OpenAI":
            return self._chat_openai(full_messages, temp, tokens, json_mode)
        if self.config.provider == "Groq":
            return self._chat_groq(full_messages, temp, tokens, json_mode)
        return self._chat_ollama(full_messages, temp, tokens, json_mode)

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Request a JSON object from the configured provider and parse it safely."""
        raw = self.chat(
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return _extract_json_payload(raw)

    def embed_texts(
        self,
        texts: List[str],
        embedding_model: Optional[str] = None,
    ) -> List[List[float]]:
        """Generate vector embeddings via OpenAI or local Ollama."""
        if not texts:
            return []
        ok, status_msg = self.is_configured()
        if not ok:
            raise LLMError(status_msg)

        if self.config.provider == "OpenAI":
            model = embedding_model or DEFAULT_EMBEDDING_MODELS["OpenAI"]
            try:
                from openai import OpenAI

                client = OpenAI(
                    api_key=self.config.api_key,
                    base_url=self.config.base_url or None,
                    timeout=self.config.timeout,
                )
                response = client.embeddings.create(model=model, input=texts)
                return [item.embedding for item in response.data]
            except Exception as exc:
                raise LLMError(f"OpenAI embedding failed: {exc}") from exc

        if self.config.provider == "Ollama":
            model = embedding_model or DEFAULT_EMBEDDING_MODELS["Ollama"]
            url = f"{self.config.base_url.rstrip('/')}/api/embed"
            try:
                resp = requests.post(
                    url,
                    json={"model": model, "input": texts},
                    timeout=self.config.timeout,
                )
                if resp.status_code == 404:
                    # Fallback for older Ollama servers supporting /api/embeddings per text
                    vectors: List[List[float]] = []
                    legacy_url = f"{self.config.base_url.rstrip('/')}/api/embeddings"
                    for item in texts:
                        legacy_resp = requests.post(
                            legacy_url,
                            json={"model": model, "prompt": item},
                            timeout=self.config.timeout,
                        )
                        legacy_resp.raise_for_status()
                        vectors.append(legacy_resp.json()["embedding"])
                    return vectors
                resp.raise_for_status()
                payload = resp.json()
                return payload["embeddings"]
            except Exception as exc:
                raise LLMError(
                    f"Ollama embedding failed (ensure '{model}' is pulled at {self.config.base_url}): {exc}"
                ) from exc

        raise LLMError(
            "Groq does not offer a native embeddings endpoint. "
            "Switch to Local TF-IDF Hybrid Embeddings or OpenAI/Ollama for neural embeddings."
        )

    def _chat_openai(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url or None,
                timeout=self.config.timeout,
            )
            kwargs: Dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

    def _chat_groq(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        try:
            from groq import Groq

            client = Groq(api_key=self.config.api_key, timeout=self.config.timeout)
            kwargs: Dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            raise LLMError(f"Groq request failed: {exc}") from exc

    def _chat_ollama(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        url = f"{self.config.base_url.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        try:
            resp = requests.post(url, json=payload, timeout=self.config.timeout)
            resp.raise_for_status()
            data = resp.json()
            return (data.get("message", {}).get("content", "") or "").strip()
        except requests.ConnectionError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.config.base_url}. "
                "Start Ollama locally (e.g., `ollama serve`) or choose OpenAI/Groq."
            ) from exc
        except Exception as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
