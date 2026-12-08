"""Configuration and environment variables."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from dotenv import load_dotenv


BACKEND_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(BACKEND_ENV_FILE)


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return float(raw)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    """Application settings."""

    def __init__(self) -> None:
        project_root = Path(__file__).resolve().parents[3]
        flights_search_repo = project_root / "flights-search"

        self.API_PREFIX: str = "/api"
        self.CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
        # DeepSeek is the only configured LLM provider (OpenAI-compatible HTTP SDK).
        self.DEEPSEEK_API_KEY: str | None = os.getenv("DEEPSEEK_API_KEY")
        # Legacy attribute kept so tests can monkeypatch; runtime LLM uses DEEPSEEK only.
        self.OPENAI_API_KEY: str | None = None
        self.LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
        self.LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-chat")
        self.LLM_FAST_MODEL: str = os.getenv("LLM_FAST_MODEL", "deepseek-chat")
        self.PROJECT_ROOT: Path = project_root
        self.FLIGHTS_SEARCH_REPO: Path = Path(
            os.getenv("FLIGHTS_SEARCH_REPO", str(flights_search_repo))
        ).resolve()
        self.FLIGHTS_SEARCH_SRC: Path = self.FLIGHTS_SEARCH_REPO / "src"
        self.FLIGHTS_SEARCH_SERVER_PYTHON: str = os.getenv(
            "FLIGHTS_SEARCH_SERVER_PYTHON",
            sys.executable,
        )
        self.FLIGHTS_SEARCH_SERVER_MODULE: str = os.getenv(
            "FLIGHTS_SEARCH_SERVER_MODULE",
            "flights_search_mcp.server",
        )

        self.SMTP_HOST: str = os.getenv("SMTP_HOST", "")
        self.SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
        self.SMTP_USERNAME: str = os.getenv("SMTP_USERNAME", "")
        self.SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
        self.SMTP_FROM_EMAIL: str = os.getenv("SMTP_FROM_EMAIL", "")
        self.ALERT_CHECK_INTERVAL_SECONDS: int = int(os.getenv("ALERT_CHECK_INTERVAL_SECONDS", "300"))
        self.ALERT_TTL_HOURS: int = int(os.getenv("ALERT_TTL_HOURS", "24"))
        self.ENABLE_EMAIL_TEST_ENDPOINT: bool = _bool_env("ENABLE_EMAIL_TEST_ENDPOINT", False)

        # primp Google Flights fetch timeouts (seconds)
        self.FLIGHTS_HTTP_CONNECT_TIMEOUT_S: float = _float_env(
            "FLIGHTS_HTTP_CONNECT_TIMEOUT_S",
            8.0,
        )
        self.FLIGHTS_HTTP_READ_TIMEOUT_S: float = _float_env(
            "FLIGHTS_HTTP_READ_TIMEOUT_S",
            30.0,
        )
        # Hard ceiling for the entire search_one_way / search_round_trip call.
        # If the deadline is exceeded, remaining routes are skipped and
        # already-collected results are returned.
        self.FLIGHTS_SEARCH_DEADLINE_S: float = _float_env(
            "FLIGHTS_SEARCH_DEADLINE_S",
            90.0,
        )
        # Live Google Flights API only when departure is within this many days
        # (inclusive). Beyond the horizon, return a dated Google Flights search entry.
        # Ignored when QUOTE_PROVIDER=mock (mock has no live collection window).
        self.FLIGHT_LIVE_SEARCH_HORIZON_DAYS: int = int(
            os.getenv("FLIGHT_LIVE_SEARCH_HORIZON_DAYS", "30")
        )
        # Verified quote SQLite path (override in tests to avoid polluting production DB).
        quote_db = os.getenv("QUOTE_DB_PATH")
        self.QUOTE_DB_PATH: str | None = quote_db if quote_db else None
        # Local persistence (checkpointer + profiles/conversations/trace). Not production auth.
        data_dir = os.getenv("SMARTFLIGHT_DATA_DIR")
        self.DATA_DIR: Path | None = Path(data_dir) if data_dir else (self.PROJECT_ROOT / "backend" / "data")
        checkpoint_db = os.getenv("CHECKPOINT_DB_PATH")
        self.CHECKPOINT_DB_PATH: str | None = checkpoint_db if checkpoint_db else None
        app_db = os.getenv("APP_DB_PATH")
        self.APP_DB_PATH: str | None = app_db if app_db else None

        # Browser Quote Service (Playwright) — opt-in wiring after validation.
        self.BROWSER_QUOTE_ENABLED: bool = _bool_env("BROWSER_QUOTE_ENABLED", True)
        self.BROWSER_QUOTE_HOTELS_ENABLED: bool = _bool_env(
            "BROWSER_QUOTE_HOTELS_ENABLED", True
        )
        # Flights: keep existing API as primary; Playwright optional shadow compare.
        # Default off to avoid extra latency / rate-limit pressure; enable for audits.
        self.BROWSER_QUOTE_FLIGHTS_COMPARE: bool = _bool_env(
            "BROWSER_QUOTE_FLIGHTS_COMPARE", False
        )
        self.BROWSER_QUOTE_HEADLESS: bool = _bool_env("BROWSER_QUOTE_HEADLESS", True)
        self.BROWSER_QUOTE_MAX_CONCURRENCY: int = int(
            os.getenv("BROWSER_QUOTE_MAX_CONCURRENCY", "1")
        )
        self.BROWSER_QUOTE_TIMEOUT_MS: int = int(
            os.getenv("BROWSER_QUOTE_TIMEOUT_MS", "45000")
        )
        self.BROWSER_QUOTE_MAX_RETRIES: int = int(
            os.getenv("BROWSER_QUOTE_MAX_RETRIES", "1")
        )
        storage = os.getenv("BROWSER_QUOTE_STORAGE_STATE")
        self.BROWSER_QUOTE_STORAGE_STATE: str | None = storage if storage else None
        self.BROWSER_QUOTE_BREAKER_FAILURES: int = int(
            os.getenv("BROWSER_QUOTE_BREAKER_FAILURES", "2")
        )
        self.BROWSER_QUOTE_BREAKER_COOLDOWN_S: float = _float_env(
            "BROWSER_QUOTE_BREAKER_COOLDOWN_S", 180.0
        )
        self.BROWSER_QUOTE_CACHE_TTL_S: float = _float_env(
            "BROWSER_QUOTE_CACHE_TTL_S", 120.0
        )
        # Quote data source. Default mock while live Google Flights/Hotels scraping is unstable.
        # Set QUOTE_PROVIDER=live to restore real collection. Mock is never a live-failure fallback.
        provider = (os.getenv("QUOTE_PROVIDER") or "mock").strip().lower()
        self.QUOTE_PROVIDER: str = provider if provider in {"live", "replay", "mock"} else "mock"
        self.QUOTE_MOCK_SEED: int = int(os.getenv("QUOTE_MOCK_SEED", "0"))
        self.QUOTE_MOCK_SCENARIO: str = (os.getenv("QUOTE_MOCK_SCENARIO") or "success").strip().lower()
        # Fair Vanilla ReAct ablation: keep fuller tool payloads in the prompt, no compact stubs.
        self.VANILLA_REACT: bool = _bool_env("VANILLA_REACT", False)
        # V4 joint-opt stage: E0 baseline, E1 prompt/schema, E2 context, E3 multiturn. Default E3.
        self.V4_STAGE: str = (os.getenv("SMARTFLIGHT_V4_STAGE") or "SELECTED").strip().upper() or "SELECTED"
        replay_dir = os.getenv("QUOTE_REPLAY_DIR")
        self.QUOTE_REPLAY_DIR: str | None = replay_dir if replay_dir else None
        self.QUOTE_REPLAY_RECORD: bool = _bool_env("QUOTE_REPLAY_RECORD", False)
        # Application timezone for relative date resolution when the client omits one.
        self.APP_TIMEZONE: str = (os.getenv("APP_TIMEZONE") or "Asia/Singapore").strip() or "Asia/Singapore"

    def v4_level(self) -> int:
        stage = (os.getenv("SMARTFLIGHT_V4_STAGE") or self.V4_STAGE or "SELECTED").strip().upper()
        # SELECTED locks E1 (prompt/schema slim); E2/E3 rolled back on Pareto.
        return {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "SELECTED": 1}.get(stage, 1)

    @property
    def smtp_enabled(self) -> bool:
        return bool(self.SMTP_HOST and self.SMTP_USERNAME and self.SMTP_PASSWORD and self.SMTP_FROM_EMAIL)

    @property
    def llm_api_key(self) -> str | None:
        """DeepSeek API key only."""
        return self.DEEPSEEK_API_KEY or os.getenv("DEEPSEEK_API_KEY")

    @property
    def llm_enabled(self) -> bool:
        """Whether DeepSeek-backed LLM features are configured."""
        return bool(self.llm_api_key)

    # Legacy aliases — do not reintroduce OpenAI as a provider.
    @property
    def openai_api_key(self) -> str | None:
        return self.llm_api_key

    @property
    def openai_enabled(self) -> bool:
        return self.llm_enabled


settings = Settings()
