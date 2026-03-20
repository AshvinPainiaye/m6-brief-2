import json
from pathlib import Path
import mlflow
from app.core.config import settings


mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
mlflow.set_experiment(settings.mlflow_experiment_name)


def log_training_run(params: dict, metrics: dict, metadata_path: str | None = None, model_path: str | None = None) -> None:
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if metadata_path and Path(metadata_path).exists():
            mlflow.log_artifact(metadata_path, artifact_path="metadata")
        if model_path and Path(model_path).exists():
            mlflow.log_artifact(model_path, artifact_path="model")


def write_model_metadata(payload: dict, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
