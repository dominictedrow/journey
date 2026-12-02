-- 015: the LLM's per-article digest (Phase 8, doc 08 §8; D-071, D-072). One row per article × model ×
-- version, insert-only like article_relevance. Keywords come only from the closed n-gram vocab and the
-- event type from the config list; both are checked in code, since those lists are versioned config.
-- The legacy llm_outputs table (002) has no model/version or tickers and stays unused.
CREATE TABLE article_digest (
    article_id  bigint           NOT NULL REFERENCES articles,
    model       text             NOT NULL,
    version     int              NOT NULL,
    tickers     text[]           NOT NULL DEFAULT '{}',
    keywords    text[]           NOT NULL DEFAULT '{}',
    sentiment   double precision NOT NULL CHECK (sentiment BETWEEN -1 AND 1),
    event_type  text             NOT NULL,
    scored_at   timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (article_id, model, version),
    FOREIGN KEY (model, version) REFERENCES model_registry (name, version)
);

CREATE TRIGGER article_digest_append_only BEFORE UPDATE OR DELETE ON article_digest
    FOR EACH ROW EXECUTE FUNCTION qt_block_mutation();
CREATE TRIGGER article_digest_no_truncate BEFORE TRUNCATE ON article_digest
    FOR EACH STATEMENT EXECUTE FUNCTION qt_block_mutation();
