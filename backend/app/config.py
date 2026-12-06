"""Central configuration. All secrets come from environment variables."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    google_safe_browsing_api_key: str = ""
    phishtank_api_key: str = ""
    urlhaus_auth_key: str = ""

    database_url: str = "sqlite:///./cognisafe.db"
    allowed_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    models_dir: Path = PROJECT_ROOT / "models"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


settings = Settings()

# Filenames the training scripts will produce (Phases 4-5)
URL_MODEL_FILE = "url_model.joblib"
TEXT_MODEL_FILE = "text_model.joblib"