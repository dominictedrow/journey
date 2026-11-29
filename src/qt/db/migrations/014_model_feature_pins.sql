-- 014: the feature pins of the active models (Phase 7, doc 07 §7). features/registry.py reads
-- model_feature_pins to keep computing an older feature version an active model still pins.
-- Active = the newest model_activation row per slot; pins come from model_registry.pins.
CREATE VIEW model_feature_pins AS
WITH act AS (
    SELECT DISTINCT ON (slot) slot, name, version
    FROM model_activation ORDER BY slot, id DESC
)
SELECT p.key AS feature_name, p.value::int AS feature_version, true AS active
FROM act
JOIN model_registry r USING (name, version)
CROSS JOIN LATERAL jsonb_each_text(r.pins) AS p;
