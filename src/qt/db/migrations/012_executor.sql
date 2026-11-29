-- 012: executor (Phase 6) state, orders, fills. See docs/components/06_executor.md section 6.
ALTER TABLE positions
    ADD COLUMN ticker         text,
    ADD COLUMN asset_class    text,
    ADD COLUMN entry_price    numeric,
    ADD COLUMN entry_atr      numeric,
    ADD COLUMN entry_date     date,
    ADD COLUMN sessions_held  int     NOT NULL DEFAULT 0,
    ADD COLUMN days_held      int     NOT NULL DEFAULT 0,
    ADD COLUMN partial_taken  boolean NOT NULL DEFAULT false,
    ADD COLUMN low_c_runs     int     NOT NULL DEFAULT 0;

CREATE TABLE engine_state (
    id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session              date        NOT NULL,
    run_id               text        NOT NULL,
    state                jsonb       NOT NULL,
    bought_this_session  bigint[]    NOT NULL DEFAULT '{}',
    created_at           timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX engine_state_session_idx ON engine_state (session DESC, id DESC);

ALTER TABLE orders
    ADD COLUMN client_order_id        text UNIQUE,
    ADD COLUMN kind                   text CHECK (kind IN ('entry', 'exit', 'stop', 'partial', 'sweep')),
    ADD COLUMN order_type             text CHECK (order_type IN ('market', 'limit', 'stop', 'stop_limit')),
    ADD COLUMN tif                    text CHECK (tif IN ('day', 'gtc', 'ioc')),
    ADD COLUMN stop_price             numeric,
    ADD COLUMN decision_price         numeric,
    ADD COLUMN arrival_price          numeric,
    ADD COLUMN slippage_arrival_bps   double precision,
    ADD COLUMN filled_at              timestamptz,
    ADD COLUMN run_id                 text,
    ADD COLUMN reject_reason          text;
ALTER TABLE orders ADD CONSTRAINT orders_status_check CHECK (status IN (
    'new', 'accepted', 'pending_new', 'partially_filled', 'filled', 'canceled', 'expired',
    'rejected', 'replaced', 'pending_cancel', 'pending_replace', 'done_for_day', 'stopped',
    'suspended', 'calculated', 'held'));
COMMENT ON COLUMN orders.slippage_bps IS 'slippage vs the decision price (slippage_arrival_bps is vs arrival)';

CREATE TABLE fills (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    alpaca_activity_id  text        NOT NULL UNIQUE,
    order_id            bigint REFERENCES orders,
    asset_id            bigint REFERENCES assets,
    ts                  timestamptz NOT NULL,
    side                text        NOT NULL CHECK (side IN ('buy', 'sell')),
    qty                 numeric     NOT NULL,
    price               numeric     NOT NULL,
    ingested_at         timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX fills_ts_idx ON fills (ts);

ALTER TABLE proposed_orders ADD CONSTRAINT proposed_orders_status_check
    CHECK (status IN ('proposed', 'superseded', 'submitted', 'rejected', 'skipped', 'done'));

DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['engine_state', 'fills']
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
