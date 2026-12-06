"""Shared DeepSeek client for all agent LLM calls.

Uses the OpenAI Python SDK only as an HTTP client; requests go to
``LLM_BASE_URL`` (default ``https://api.deepseek.com``), never api.openai.com.
"""

from __future__ import annotations

from openai import OpenAI

from smartflight.config import settings

_DEFAULT_DEEPSEEK_BASE = "https://api.deepseek.com"


def get_llm_client() -> OpenAI:
    """Return an SDK client pointed at DeepSeek."""
    api_key = settings.llm_api_key
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is not set")
    base_url = (settings.LLM_BASE_URL or "").strip() or _DEFAULT_DEEPSEEK_BASE
    # Refuse accidental OpenAI host even if someone sets LLM_BASE_URL wrong.
    if "api.openai.com" in base_url.lower():
        raise ValueError(
            "LLM_BASE_URL points at api.openai.com; SmartFlight uses DeepSeek only. "
            "Set LLM_BASE_URL=https://api.deepseek.com"
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def chat_model() -> str:
    return settings.LLM_MODEL


def fast_model() -> str:
    return settings.LLM_FAST_MODEL
