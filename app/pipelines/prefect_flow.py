from __future__ import annotations

from prefect import flow, task
from app.core.config import settings
from app.core.data import build_feedback_dataframe
from app.core.drift import compute_drift_score, compute_error_metrics, should_retrain
from app.pipelines.retrain import train_model


@task
def collect_feedback_metrics() -> dict:
    df = build_feedback_dataframe()
    metrics = compute_error_metrics(df)
    drift_score = compute_drift_score(df)
    metrics["drift_score"] = drift_score
    return metrics


@task
def evaluate_need_for_retraining(metrics: dict) -> bool:
    return should_retrain(
        metrics=metrics,
        drift_score=metrics["drift_score"],
        error_rate_threshold=settings.error_rate_threshold,
        class_failure_threshold=settings.class_failure_threshold,
        drift_threshold=settings.drift_threshold,
    )


@task
def execute_retraining() -> dict:
    return train_model(baseline_only=False)


@flow(name="mnist-feedback-monitoring")
def feedback_monitoring_flow() -> dict:
    metrics = collect_feedback_metrics()
    retrain = evaluate_need_for_retraining(metrics)
    result = {"metrics": metrics, "retrained": False}
    if retrain:
        training_result = execute_retraining()
        result["retrained"] = True
        result["training_result"] = training_result
    return result


if __name__ == "__main__":
    feedback_monitoring_flow.serve(
        name="feedback-analysis-hourly",
        interval=settings.prefect_analysis_interval_seconds,
    )
