from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from app.core.config import settings


class ModelService:
    def __init__(self) -> None:
        self.model = None
        self.load_or_initialize()

    def load_or_initialize(self) -> None:
        model_path = Path(settings.model_path)
        if model_path.exists():
            self.model = tf.keras.models.load_model(model_path)
        else:
            self.model = build_model()

    def predict(self, image_array: np.ndarray) -> tuple[int, float, list[float]]:
        batch = np.expand_dims(image_array, axis=0)
        preds = self.model.predict(batch, verbose=0)[0]
        label = int(np.argmax(preds))
        confidence = float(np.max(preds))
        return label, confidence, [float(x) for x in preds.tolist()]


model_service = ModelService()


def build_model(lr: float = 1e-3, dropout: float = 0.3) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
