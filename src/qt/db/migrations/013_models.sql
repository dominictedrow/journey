-- 013: Phase 7 model scaffolding (docs/components/07_model_scaffolding.md section 8).
-- Every table here is append-only. The active version per slot is the latest model_activation row.

CREATE TABLE model_registry (
    name        text        NOT NULL,
    version     int         NOT NULL,
    slot        text        NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    git_sha     text,
    config      jsonb       NOT NULL,
    metrics     jsonb,
    pins        jsonb       NOT NULL,
    PRIMARY KEY (name, version)
);

CREATE TABLE model_activation (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slot        text        NOT NULL,
    name        text,
    version     int,
    created_at  timestamptz NOT NULL DEFAULT now(),
    note        text,
    FOREIGN KEY (name, version) REFERENCES model_registry
);
CREATE INDEX model_activation_slot_idx ON model_activation (slot, id DESC);

-- asof is the 18:00 ET feature-grid time. 'live' rows belong to a run, 'oof' rows to a CV fold.
CREATE TABLE model_votes (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind        text             NOT NULL CHECK (kind IN ('live', 'oof')),
    run_id      text,
    fold_id     int,
    asof        timestamptz      NOT NULL,
    model       text             NOT NULL,
    version     int              NOT NULL,
    market      text             NOT NULL CHECK (market IN ('equity', 'crypto')),
    p_up        double precision NOT NULL CHECK (p_up BETWEEN 0 AND 1),
    p_flat      double precision NOT NULL CHECK (p_flat BETWEEN 0 AND 1),
    p_down      double precision NOT NULL CHECK (p_down BETWEEN 0 AND 1),
    vote        double precision NOT NULL CHECK (vote BETWEEN 0 AND 1),
    created_at  timestamptz      NOT NULL DEFAULT now(),
    FOREIGN KEY (model, version) REFERENCES model_registry,
    CHECK (kind <> 'live' OR run_id IS NOT NULL),
    CHECK (kind <> 'oof' OR fold_id IS NOT NULL)
);
CREATE UNIQUE INDEX model_votes_live_idx ON model_votes (run_id, model, version, market)
    WHERE kind = 'live';
CREATE UNIQUE INDEX model_votes_oof_idx ON model_votes (model, version, market, asof, fold_id)
    WHERE kind = 'oof';

-- meta_scores was never written before Phase 7, so the new key columns can be NOT NULL.
-- market_risk stays as is (D-069).
ALTER TABLE meta_scores
    ADD COLUMN model   text NOT NULL,
    ADD COLUMN version int  NOT NULL,
    DROP CONSTRAINT meta_scores_pkey,
    ADD PRIMARY KEY (run_id, asset_id, model, version);

CREATE TABLE article_relevance (
    article_id  bigint           NOT NULL REFERENCES articles,
    model       text             NOT NULL,
    version     int              NOT NULL,
    p_relevant  double precision NOT NULL CHECK (p_relevant BETWEEN 0 AND 1),
    scored_at   timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (article_id, model, version)
);

DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['model_registry', 'model_activation', 'model_votes', 'meta_scores',
                             'article_relevance']
    LOOP
        EXECUTE format(
            'CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON %I FOR EACH ROW EXECUTE FUNCTION qt_block_mutation()',
            t || '_append_only', t);
        EXECUTE format(
            'CREATE TRIGGER %I BEFORE TRUNCATE ON %I FOR EACH STATEMENT EXECUTE FUNCTION qt_block_mutation()',
            t || '_no_truncate', t);
    END LOOP;
END;
$$;
