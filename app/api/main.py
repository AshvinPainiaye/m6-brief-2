from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.data import preprocess_image_bytes, build_feedback_dataframe
from app.core.db import init_db
from app.core.drift import compute_drift_score, compute_error_metrics, should_retrain
from app.core.model import model_service
from app.core.schemas import CorrectionRequest, CorrectionResponse, MetricsSummaryResponse, PredictionResponse
from app.core.storage import DuplicateSampleError, store_feedback


app = FastAPI(title="MNIST Feedback Loop API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    content = await file.read()
    try:
        image_array = preprocess_image_bytes(content)
        label, confidence, probabilities = model_service.predict(image_array)
        return PredictionResponse(predicted_label=label, confidence=confidence, probabilities=probabilities)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@app.post("/correct", response_model=CorrectionResponse)
def correct(payload: CorrectionRequest) -> CorrectionResponse:
    try:
        row = store_feedback(
            image_base64=payload.image_base64,
            predicted_label=payload.predicted_label,
            corrected_label=payload.corrected_label,
            confidence=payload.confidence,
            source=payload.source,
            metadata=payload.metadata,
        )
        return CorrectionResponse(status="saved", sample_id=row.id, image_path=row.image_path)
    except DuplicateSampleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Correction failed: {exc}") from exc


@app.get("/metrics/summary", response_model=MetricsSummaryResponse)
def metrics_summary() -> MetricsSummaryResponse:
    df = build_feedback_dataframe()
    metrics = compute_error_metrics(df)
    drift_score = compute_drift_score(df)
    retrain_recommended = should_retrain(
        metrics=metrics,
        drift_score=drift_score,
        error_rate_threshold=settings.error_rate_threshold,
        class_failure_threshold=settings.class_failure_threshold,
        drift_threshold=settings.drift_threshold,
    )
    return MetricsSummaryResponse(
        total_feedback=metrics["total_feedback"],
        total_errors=metrics["total_errors"],
        error_rate=metrics["error_rate"],
        class_breakdown=metrics["class_breakdown"],
        drift_score=drift_score,
        retrain_recommended=retrain_recommended,
    )
