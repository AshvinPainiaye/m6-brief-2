from __future__ import annotations

from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tensorflow.keras.datasets import mnist
from app.core.db import FeedbackSample, SessionLocal


TARGET_SIZE = (28, 28)


def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    image = image.convert("L")
    image = ImageOps.invert(image)
    image = image.resize(TARGET_SIZE)
    arr = np.asarray(image).astype("float32") / 255.0
    if arr.mean() < 0.05:
        arr = 1.0 - arr
    arr = np.expand_dims(arr, axis=-1)
    return arr


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    image = Image.open(BytesIO(image_bytes))
    return preprocess_pil_image(image)


def load_baseline_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    return x_train, y_train, x_test, y_test


def load_feedback_samples(only_not_integrated: bool = False) -> tuple[np.ndarray, np.ndarray, list[int]]:
    with SessionLocal() as session:
        query = session.query(FeedbackSample)
        if only_not_integrated:
            query = query.filter(FeedbackSample.is_integrated.is_(False))
        rows = query.all()

    images: list[np.ndarray] = []
    labels: list[int] = []
    ids: list[int] = []

    for row in rows:
        path = Path(row.image_path)
        if not path.exists():
            continue
        img = Image.open(path)
        images.append(preprocess_pil_image(img))
        labels.append(row.corrected_label)
        ids.append(row.id)

    if not images:
        return np.empty((0, 28, 28, 1), dtype="float32"), np.array([], dtype="int64"), []

    return np.stack(images), np.array(labels), ids


def build_feedback_dataframe() -> pd.DataFrame:
    with SessionLocal() as session:
        rows = session.query(FeedbackSample).all()

    records = [
        {
            "id": row.id,
            "predicted_label": row.predicted_label,
            "corrected_label": row.corrected_label,
            "confidence": row.confidence,
            "source": row.source,
            "is_integrated": row.is_integrated,
            "created_at": row.created_at,
        }
        for row in rows
    ]
    return pd.DataFrame(records)
