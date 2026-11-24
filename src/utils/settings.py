"""Runtime settings & secrets (Stage A.2).

Behaviour/thresholds live in config/settings.yaml (committed).
Environment-specific values and SECRETS come from environment variables or a
local `.env` file (never committed). See `.env.example`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.utils.helpers import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    database_url: str = Field(default=f"sqlite:///{PROJECT_ROOT / 'data' / 'db' / 'stocksense.db'}")
    log_format: Literal["text", "json"] = "text"
    log_level: str = "INFO"
    backup_dir: str = str(PROJECT_ROOT / "backups")
    backup_retention_days: int = 14

    # API (Stage E): if set, every request except /health must send header X-API-Key
    api_key: SecretStr | None = None

    # Secrets — used from Stage E onwards; optional until then
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    smtp_password: SecretStr | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    email_to: str | None = None

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
