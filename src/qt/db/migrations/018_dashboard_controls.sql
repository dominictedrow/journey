-- Dashboard maintenance toggles and scheduler control commands.
-- Append-only raw/model/fill tables are untouched; these two tables hold
-- operator maintenance state and asynchronous scheduler commands.

CREATE TABLE IF NOT EXISTS pipeline_controls (
    component   TEXT PRIMARY KEY,
    enabled     BOOLEAN NOT NULL DEFAULT TRUE,
    reason      TEXT,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS pipeline_commands (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    command         TEXT NOT NULL CHECK (command IN ('pause_all', 'resume_all', 'stop_scheduler')),
    issued_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    acknowledged_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_pipeline_commands_pending
    ON pipeline_commands (issued_at)
    WHERE acknowledged_at IS NULL;
