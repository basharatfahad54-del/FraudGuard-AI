"""Application configuration.

Values are loaded from environment variables / .env where present.
Do not store secrets in source control.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "FraudGuard AI API"
    app_version: str = "0.1.0"
    env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173"
    model_artifact_path: str = "artifacts/model_pipeline.joblib"
    model_metadata_path: str = "artifacts/model_metadata.json"
    metrics_path: str = "artifacts/evaluation_metrics.json"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
