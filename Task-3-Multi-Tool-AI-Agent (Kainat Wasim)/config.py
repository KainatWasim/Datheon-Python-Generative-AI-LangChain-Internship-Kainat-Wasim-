"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Runtime settings. The API key is hidden from repr() output."""

    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    timeout: float = 60.0
    max_retries: int = 2
    max_steps: int = 25


def load_settings() -> Settings:
    """Load settings from the project's .env file and the environment."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ConfigError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env "
            "and paste your key into it."
        )
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    return Settings(api_key=api_key, model=model)
