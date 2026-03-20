import base64
import hashlib
from io import BytesIO
from pathlib import Path
from PIL import Image
from sqlalchemy import select
from app.core.config import settings
from app.core.db import FeedbackSample, SessionLocal


class DuplicateSampleError(Exception):
    pass


def decode_base64_image(image_base64: str) -> bytes:
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]
    return base64.b64decode(image_base64)


def save_feedback_image(image_bytes: bytes) -> tuple[str, str]:
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    image = Image.open(BytesIO(image_bytes)).convert("L")
    file_path = settings.raw_feedback_dir / f"{image_hash}.png"
    image.save(file_path)
    return str(file_path), image_hash


def store_feedback(*, image_base64: str, predicted_label: int, corrected_label: int, confidence: float, source: str, metadata: dict) -> FeedbackSample:
    image_bytes = decode_base64_image(image_base64)
    image_path, image_hash = save_feedback_image(image_bytes)

    with SessionLocal() as session:
        existing = session.execute(select(FeedbackSample).where(FeedbackSample.image_hash == image_hash)).scalar_one_or_none()
        if existing:
            raise DuplicateSampleError(f"Feedback already stored for hash={image_hash}")

        sample = FeedbackSample(
            image_path=image_path,
            image_hash=image_hash,
            predicted_label=predicted_label,
            corrected_label=corrected_label,
            confidence=confidence,
            source=source,
            meta=metadata,
        )
        session.add(sample)
        session.commit()
        session.refresh(sample)
        return sample
