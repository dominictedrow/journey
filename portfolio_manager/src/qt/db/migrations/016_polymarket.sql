-- 016: Polymarket prediction markets & append-only probability ticks (Phase 9d, D-083, D-085).
-- polymarket_markets stores contract metadata (allows upsert when an open market resolves without
-- mutating historical ticks). raw_polymarket_ticks is strictly append-only with released_at = ts
-- (UTC) and TimescaleDB hypertable compression.

CREATE TABLE polymarket_markets (
    market_id    text             PRIMARY KEY,
    question     text             NOT NULL,
    bucket       text             NOT NULL,
    yes_token_id text             NOT NULL,
    created_at   timestamptz,
    end_date     timestamptz,
    resolved_at  timestamptz,
    volume_usd   double precision,
    metadata     jsonb            NOT NULL DEFAULT '{}'::jsonb,
    updated_at   timestamptz      NOT NULL DEFAULT now()
);

CREATE INDEX polymarket_markets_bucket_idx
    ON polymarket_markets (bucket, created_at, resolved_at);
CREATE INDEX polymarket_markets_token_idx
    ON polymarket_markets (yes_token_id);

CREATE TABLE raw_polymarket_ticks (
    yes_token_id text             NOT NULL,
    ts           timestamptz      NOT NULL,
    prob         double precision NOT NULL CHECK (prob >= 0 AND prob <= 1),
    volume       double precision,
    released_at  timestamptz      NOT NULL,
    ingested_at  timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (yes_token_id, ts)
);

SELECT create_hypertable('raw_polymarket_ticks', by_range('ts', INTERVAL '90 days'));

ALTER TABLE raw_polymarket_ticks SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'yes_token_id',
    timescaledb.compress_orderby   = 'ts DESC'
);
SELECT add_compression_policy('raw_polymarket_ticks', INTERVAL '180 days');

CREATE TRIGGER raw_polymarket_ticks_append_only BEFORE UPDATE OR DELETE ON raw_polymarket_ticks
    FOR EACH ROW EXECUTE FUNCTION qt_block_mutation();
CREATE TRIGGER raw_polymarket_ticks_no_truncate BEFORE TRUNCATE ON raw_polymarket_ticks
    FOR EACH STATEMENT EXECUTE FUNCTION qt_block_mutation();
