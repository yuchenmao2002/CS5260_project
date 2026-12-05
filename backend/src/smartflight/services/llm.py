"""Shared DeepSeek (OpenAI-compatible) client for all agent LLM calls."""

from __future__ import annotations

from openai import OpenAI

from smartflight.config import settings


def get_llm_client() -> OpenAI:
    """Return an OpenAI SDK client pointed at DeepSeek (or configured base URL)."""
    api_key = settings.llm_api_key
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY (or OPENAI_API_KEY) is not set")
    kwargs: dict = {"api_key": api_key}
    base_url = (settings.LLM_BASE_URL or "").strip()
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def chat_model() -> str:
    return settings.LLM_MODEL


def fast_model() -> str:
    return settings.LLM_FAST_MODEL
