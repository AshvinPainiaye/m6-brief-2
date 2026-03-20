import pandas as pd
from app.core.drift import compute_drift_score, compute_error_metrics, should_retrain


def test_compute_error_metrics():
    df = pd.DataFrame(
        [
            {"predicted_label": 1, "corrected_label": 1},
            {"predicted_label": 2, "corrected_label": 3},
            {"predicted_label": 4, "corrected_label": 4},
        ]
    )
    metrics = compute_error_metrics(df)
    assert metrics["total_feedback"] == 3
    assert metrics["total_errors"] == 1
    assert round(metrics["error_rate"], 2) == 0.33


def test_should_retrain_by_error_rate():
    metrics = {
        "error_rate": 0.5,
        "class_breakdown": {str(i): {"errors": 0} for i in range(10)},
    }
    assert should_retrain(metrics, drift_score=0.1, error_rate_threshold=0.2, class_failure_threshold=5, drift_threshold=0.3)


def test_drift_non_negative():
    df = pd.DataFrame([{"corrected_label": i % 10} for i in range(50)])
    assert compute_drift_score(df) >= 0.0
