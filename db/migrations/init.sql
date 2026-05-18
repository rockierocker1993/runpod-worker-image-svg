-- Schema for generated SVG records produced by the OmniSVG RunPod worker.
CREATE TABLE IF NOT EXISTS runpod_worker_generated_svgs (
    id              SERIAL PRIMARY KEY,
    job_id          VARCHAR(255),
    processing_time DOUBLE PRECISION,
    original_url    TEXT        NOT NULL,
    output_url      TEXT        NOT NULL,
    model_size      VARCHAR(8)  NOT NULL,
    num_candidates  INTEGER     NOT NULL DEFAULT 1,
    path_count      INTEGER     NOT NULL DEFAULT 0,
    original_width  INTEGER     NOT NULL,
    original_height INTEGER     NOT NULL,
    target_size     INTEGER     NOT NULL,
    svg_bytes       INTEGER     NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_runpod_worker_generated_svgs_job_id
    ON runpod_worker_generated_svgs (job_id);

CREATE INDEX IF NOT EXISTS idx_runpod_worker_generated_svgs_created_at
    ON runpod_worker_generated_svgs (created_at DESC);
