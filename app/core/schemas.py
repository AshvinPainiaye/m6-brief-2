from typing import Any
from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    predicted_label: int
    confidence: float
    probabilities: list[float]


class CorrectionRequest(BaseModel):
    predicted_label: int = Field(ge=0, le=9)
    corrected_label: int = Field(ge=0, le=9)
    confidence: float = Field(ge=0.0, le=1.0)
    image_base64: str
    source: str = "streamlit-ui"
    metadata: dict[str, Any] = Field(default_factory=dict)


class CorrectionResponse(BaseModel):
    status: str
    sample_id: int
    image_path: str


class MetricsSummaryResponse(BaseModel):
    total_feedback: int
    total_errors: int
    error_rate: float
    class_breakdown: dict[str, Any]
    drift_score: float
    retrain_recommended: bool
