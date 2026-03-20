from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


BASELINE_DISTRIBUTION = np.array([0.1] * 10)


def compute_error_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "total_feedback": 0,
            "total_errors": 0,
            "error_rate": 0.0,
            "class_breakdown": {},
        }

    errors = df[df["predicted_label"] != df["corrected_label"]].copy()
    total_feedback = int(len(df))
    total_errors = int(len(errors))
    error_rate = float(total_errors / total_feedback) if total_feedback else 0.0

    class_breakdown = {}
    for cls in range(10):
        cls_df = df[df["corrected_label"] == cls]
        cls_errors = cls_df[cls_df["predicted_label"] != cls_df["corrected_label"]]
        class_breakdown[str(cls)] = {
            "count": int(len(cls_df)),
            "errors": int(len(cls_errors)),
            "error_rate": float(len(cls_errors) / len(cls_df)) if len(cls_df) else 0.0,
        }

    return {
        "total_feedback": total_feedback,
        "total_errors": total_errors,
        "error_rate": error_rate,
        "class_breakdown": class_breakdown,
    }


def compute_drift_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    counts = df["corrected_label"].value_counts().reindex(range(10), fill_value=0).sort_index()
    distribution = counts.to_numpy(dtype="float64")
    distribution = distribution / distribution.sum() if distribution.sum() else BASELINE_DISTRIBUTION
    return float(jensenshannon(distribution, BASELINE_DISTRIBUTION))


def should_retrain(metrics: dict, drift_score: float, error_rate_threshold: float, class_failure_threshold: int, drift_threshold: float) -> bool:
    if metrics["error_rate"] > error_rate_threshold:
        return True
    if drift_score > drift_threshold:
        return True
    for cls_stats in metrics["class_breakdown"].values():
        if cls_stats["errors"] >= class_failure_threshold:
            return True
    return False
