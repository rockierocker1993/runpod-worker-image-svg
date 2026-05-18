from datetime import datetime, timezone
from sqlalchemy import Integer, String, DateTime, Float
from sqlalchemy.orm import Mapped, mapped_column
from db.database import Base


class GeneratedSvg(Base):
    __tablename__ = "runpod_worker_generated_svgs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str | None] = mapped_column(String, nullable=True)
    processing_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    original_url: Mapped[str] = mapped_column(String, nullable=False)
    output_url: Mapped[str] = mapped_column(String, nullable=False)
    model_size: Mapped[str] = mapped_column(String, nullable=False)
    num_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    path_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    original_width: Mapped[int] = mapped_column(Integer, nullable=False)
    original_height: Mapped[int] = mapped_column(Integer, nullable=False)
    target_size: Mapped[int] = mapped_column(Integer, nullable=False)
    svg_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
