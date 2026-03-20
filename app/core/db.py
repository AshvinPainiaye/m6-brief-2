from datetime import datetime
from sqlalchemy import create_engine, String, Integer, Float, DateTime, Boolean, JSON
from sqlalchemy.orm import declarative_base, Mapped, mapped_column, sessionmaker
from app.core.config import settings


Base = declarative_base()
engine = create_engine(settings.database_url, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class FeedbackSample(Base):
    __tablename__ = "feedback_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    image_path: Mapped[str] = mapped_column(String, nullable=False)
    image_hash: Mapped[str] = mapped_column(String, nullable=False, index=True)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    corrected_label: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    source: Mapped[str] = mapped_column(String, nullable=False, default="streamlit-ui")
    meta: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    is_integrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


def init_db() -> None:
    settings.raw_feedback_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
