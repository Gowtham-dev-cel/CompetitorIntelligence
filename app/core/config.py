import logging
import os
import sys

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    db_host: str
    db_port: int = 5432
    db_user: str
    db_password: str
    db_name: str
    db_ssl_mode: str = "require"
    redis_url: str = "redis://localhost:6379/0"
    gemini_api_key: str
    gemini_model: str = "gemini-2.0-flash"
    app_env: str = "development"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


def _validate_required_env_vars():
    """Check that critical environment variables are present before startup.
    Exits with a clear error if anything is missing.
    """
    required = {
        "DB_HOST": os.getenv("DB_HOST"),
        "DB_USER": os.getenv("DB_USER"),
        "DB_PASSWORD": os.getenv("DB_PASSWORD"),
        "DB_NAME": os.getenv("DB_NAME"),
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        logger.error("❌ Server cannot start. Missing required environment variables: %s", ", ".join(missing))
        sys.exit(1)


try:
    _validate_required_env_vars()
    settings = Settings()
except Exception as exc:
    logger.error("❌ Failed to load application settings: %s", exc)
    sys.exit(1)
