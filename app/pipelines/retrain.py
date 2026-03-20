from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import optuna
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from app.core.config import settings
from app.core.data import load_baseline_mnist, load_feedback_samples
from app.core.db import FeedbackSample, SessionLocal, init_db
from app.core.mlflow_utils import log_training_run, write_model_metadata
from app.core.model import build_model


def make_augmented_generator():
    return ImageDataGenerator(rotation_range=10)


def prepare_training_data(include_feedback: bool = True):
    x_train, y_train, x_test, y_test = load_baseline_mnist()
    feedback_count = 0
    feedback_ids: list[int] = []

    if include_feedback:
        feedback_x, feedback_y, feedback_ids = load_feedback_samples(only_not_integrated=False)
        feedback_count = int(len(feedback_y))
        if feedback_count > 0:
            x_train = np.concatenate([x_train, feedback_x], axis=0)
            y_train = np.concatenate([y_train, feedback_y], axis=0)

    return x_train, y_train, x_test, y_test, feedback_count, feedback_ids


def objective_factory(x_train, y_train, x_valid, y_valid):
    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

        model = build_model(lr=lr, dropout=dropout)
        aug = make_augmented_generator()
        train_flow = aug.flow(x_train, y_train, batch_size=batch_size)

        history = model.fit(
            train_flow,
            validation_data=(x_valid, y_valid),
            epochs=3,
            verbose=0,
            callbacks=[EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)],
        )
        best_acc = max(history.history.get("val_accuracy", [0.0]))
        return float(best_acc)

    return objective


def mark_feedback_as_integrated(sample_ids: list[int]) -> None:
    if not sample_ids:
        return
    with SessionLocal() as session:
        rows = session.query(FeedbackSample).filter(FeedbackSample.id.in_(sample_ids)).all()
        for row in rows:
            row.is_integrated = True
        session.commit()


def train_model(baseline_only: bool = False) -> dict:
    init_db()
    x_train, y_train, x_test, y_test, feedback_count, feedback_ids = prepare_training_data(include_feedback=not baseline_only)
    x_train_sub, x_valid, y_train_sub, y_valid = train_test_split(
        x_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    study = optuna.create_study(direction="maximize")
    study.optimize(objective_factory(x_train_sub, y_train_sub, x_valid, y_valid), n_trials=5)
    best_params = study.best_params

    model = build_model(lr=best_params["lr"], dropout=best_params["dropout"])
    aug = make_augmented_generator()
    model.fit(
        aug.flow(x_train, y_train, batch_size=best_params["batch_size"]),
        validation_data=(x_test, y_test),
        epochs=5,
        verbose=1,
        callbacks=[EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)],
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    Path(settings.model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(settings.model_path)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "baseline_only": baseline_only,
        "feedback_count": feedback_count,
        "dataset_size": int(len(y_train)),
        "test_accuracy": float(accuracy),
        "test_loss": float(loss),
        "best_params": best_params,
        "model_path": settings.model_path,
    }
    write_model_metadata(metadata, settings.model_metadata_path)

    log_training_run(
        params={**best_params, "baseline_only": baseline_only, "feedback_count": feedback_count},
        metrics={"test_accuracy": float(accuracy), "test_loss": float(loss), "dataset_size": int(len(y_train))},
        metadata_path=settings.model_metadata_path,
        model_path=settings.model_path,
    )

    if not baseline_only:
        mark_feedback_as_integrated(feedback_ids)

    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    result = train_model(baseline_only=args.baseline_only)
    print(result)
