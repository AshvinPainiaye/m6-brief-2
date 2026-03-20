from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env.example", extra="ignore")

    model_path: str = "app/models/best_model.keras"
    model_metadata_path: str = "app/models/model_metadata.json"
    database_url: str = "sqlite:///app/data/feedback.db"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "mnist-feedback-loop"
    error_rate_threshold: float = 0.20
    class_failure_threshold: int = 5
    drift_threshold: float = 0.25
    prefect_analysis_interval_seconds: int = 3600
    api_base_url: str = "http://localhost:8000"
    prediction_source: str = "streamlit-ui"

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def raw_feedback_dir(self) -> Path:
        return self.project_root / "app" / "data" / "raw_feedback"

    @property
    def processed_data_dir(self) -> Path:
        return self.project_root / "app" / "data" / "processed"

    @property
    def sqlite_path(self) -> Path:
        raw = self.database_url.replace("sqlite:///", "")
        return self.project_root / raw if not raw.startswith("/") else Path(raw)


settings = Settings()
