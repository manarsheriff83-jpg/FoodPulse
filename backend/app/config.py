from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # PostgreSQL example: postgresql+psycopg2://foodpulse:foodpulse@localhost:5432/foodpulse
    # Falls back to a local SQLite file so the app runs with zero setup.
    database_url: str = f"sqlite:///{(ROOT_DIR / 'data' / 'foodpulse.db').as_posix()}"
    data_dir: Path = ROOT_DIR / "data" / "processed"
    models_dir: Path = ROOT_DIR / "ml_models"
    cors_origins: list[str] = ["*"]

settings = Settings()
