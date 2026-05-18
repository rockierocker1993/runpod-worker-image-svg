from db.database import SessionLocal
from db.models import GeneratedSvg


def save_generated_svg(
    job_id: str | None,
    processing_time: float,
    original_url: str,
    output_url: str,
    model_size: str,
    num_candidates: int,
    path_count: int,
    original_size: tuple[int, int],
    target_size: int,
    svg_bytes: int,
) -> GeneratedSvg:
    """Insert a new generated-SVG record and return it."""
    record = GeneratedSvg(
        job_id=job_id,
        processing_time=processing_time,
        original_url=original_url,
        output_url=output_url,
        model_size=model_size,
        num_candidates=num_candidates,
        path_count=path_count,
        original_width=original_size[0],
        original_height=original_size[1],
        target_size=target_size,
        svg_bytes=svg_bytes,
    )

    with SessionLocal() as session:
        session.add(record)
        session.commit()
        session.refresh(record)

    return record
