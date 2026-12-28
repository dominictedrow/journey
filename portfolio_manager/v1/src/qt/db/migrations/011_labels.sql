-- 011: Phase 4 labels (docs/components/04_labels_validation.md §4, D-050).

-- A (label_name, version) row pins the label config it was built with. A config change must
-- arrive as a new version (labels.version), never as an edit of these rows.
CREATE TABLE label_registry (
    label_name  text        NOT NULL,
    version     int         NOT NULL,
    params      jsonb       NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (label_name, version)
);
CREATE TRIGGER label_registry_append_only BEFORE UPDATE OR DELETE ON label_registry
    FOR EACH ROW EXECUTE FUNCTION qt_block_mutation();

-- One row per (asset, decision time). decision_at is the feature grid time at which the label's
-- start bar is the newest bar known; known_at is when the last bar of the horizon was released.
-- A row exists only once its horizon has elapsed, so rows are written once and never revised.
CREATE TABLE labels (
    decision_at  timestamptz      NOT NULL,
    asset_id     bigint           NOT NULL REFERENCES assets,
    label_name   text             NOT NULL,
    version      int              NOT NULL,
    label        smallint         NOT NULL CHECK (label IN (-1, 0, 1)),
    meta_target  double precision NOT NULL,
    excess_ret   double precision NOT NULL,
    sigma        double precision NOT NULL,
    known_at     timestamptz      NOT NULL,
    computed_at  timestamptz      NOT NULL DEFAULT now(),
    run_id       text,
    FOREIGN KEY (label_name, version) REFERENCES label_registry,
    CHECK (known_at > decision_at)
);
SELECT create_hypertable('labels', by_range('decision_at', INTERVAL '365 days'));
CREATE UNIQUE INDEX labels_key_idx ON labels (asset_id, decision_at, label_name, version);
CREATE TRIGGER labels_append_only BEFORE UPDATE OR DELETE ON labels
    FOR EACH ROW EXECUTE FUNCTION qt_block_mutation();
CREATE TRIGGER labels_no_truncate BEFORE TRUNCATE ON labels
    FOR EACH STATEMENT EXECUTE FUNCTION qt_block_mutation();
