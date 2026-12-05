-- 017: Append-only crypto L2 orderbook snapshots for Phase 10b Market Transformer (D-084, D-087).
-- Each snapshot records top-N bids/asks, spread_bps, and depth imbalance with released_at = ts (UTC).

CREATE TABLE raw_crypto_l2 (
    asset_id    bigint           NOT NULL REFERENCES assets (asset_id),
    ts          timestamptz      NOT NULL,
    bids        jsonb            NOT NULL,
    asks        jsonb            NOT NULL,
    spread_bps  double precision,
    imbalance   double precision,
    released_at timestamptz      NOT NULL,
    ingested_at timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (asset_id, ts)
);

SELECT create_hypertable('raw_crypto_l2', by_range('ts', INTERVAL '30 days'));

ALTER TABLE raw_crypto_l2 SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'asset_id',
    timescaledb.compress_orderby   = 'ts DESC'
);
SELECT add_compression_policy('raw_crypto_l2', INTERVAL '90 days');

CREATE TRIGGER raw_crypto_l2_append_only BEFORE UPDATE OR DELETE ON raw_crypto_l2
    FOR EACH ROW EXECUTE FUNCTION qt_block_mutation();
CREATE TRIGGER raw_crypto_l2_no_truncate BEFORE TRUNCATE ON raw_crypto_l2
    FOR EACH STATEMENT EXECUTE FUNCTION qt_block_mutation();
