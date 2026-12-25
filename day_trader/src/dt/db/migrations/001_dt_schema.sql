-- 001_dt_schema.sql: isolated schema for day_trader (dt.*) with strict append-only
-- raw market data and paper-only order/fill ledger tables. All timestamps are UTC timestamptz.

CREATE SCHEMA IF NOT EXISTS dt;

CREATE TABLE IF NOT EXISTS dt.schema_migrations (
    version    text        PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION dt.block_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'append-only table "%.%": % is not allowed', TG_TABLE_SCHEMA, TG_TABLE_NAME, TG_OP
        USING ERRCODE = 'insufficient_privilege';
END;
$$;

-- ------------------------------------------------------------------ raw append-only tables
CREATE TABLE IF NOT EXISTS dt.raw_futures_1m (
    symbol           text             NOT NULL,
    ts               timestamptz      NOT NULL,
    open             double precision NOT NULL,
    high             double precision NOT NULL,
    low              double precision NOT NULL,
    close            double precision NOT NULL,
    volume           double precision NOT NULL,
    vwap             double precision,
    source           text             NOT NULL,
    is_roll_adjusted boolean          NOT NULL DEFAULT false,
    released_at      timestamptz      NOT NULL,
    ingested_at      timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, ts, source, is_roll_adjusted)
);
CREATE INDEX IF NOT EXISTS raw_futures_1m_released_idx
    ON dt.raw_futures_1m (symbol, released_at);

CREATE TABLE IF NOT EXISTS dt.raw_equity_1m (
    ticker       text             NOT NULL,
    ts           timestamptz      NOT NULL,
    open         double precision NOT NULL,
    high         double precision NOT NULL,
    low          double precision NOT NULL,
    close        double precision NOT NULL,
    volume       double precision NOT NULL,
    vwap         double precision,
    trade_count  bigint,
    source       text             NOT NULL,
    released_at  timestamptz      NOT NULL,
    ingested_at  timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, ts, source)
);
CREATE INDEX IF NOT EXISTS raw_equity_1m_released_idx
    ON dt.raw_equity_1m (ticker, released_at);

CREATE TABLE IF NOT EXISTS dt.raw_l1_ticks (
    tick_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    symbol         text             NOT NULL,
    ts             timestamptz      NOT NULL,
    kind           text             NOT NULL CHECK (kind IN ('quote', 'trade')),
    bid_px         double precision,
    bid_sz         double precision,
    ask_px         double precision,
    ask_sz         double precision,
    trade_px       double precision,
    trade_sz       double precision,
    aggressor_side smallint         CHECK (aggressor_side IN (-1, 0, 1)),
    source         text             NOT NULL,
    released_at    timestamptz      NOT NULL,
    ingested_at    timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS raw_l1_ticks_symbol_ts_idx
    ON dt.raw_l1_ticks (symbol, ts);
CREATE INDEX IF NOT EXISTS raw_l1_ticks_released_idx
    ON dt.raw_l1_ticks (symbol, released_at);

CREATE TABLE IF NOT EXISTS dt.raw_databento_mbo (
    event_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    symbol      text             NOT NULL,
    ts_event    timestamptz      NOT NULL,
    order_id    bigint           NOT NULL,
    action      text             NOT NULL,
    side        text             NOT NULL,
    price       double precision NOT NULL,
    size        double precision NOT NULL,
    released_at timestamptz      NOT NULL,
    ingested_at timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS raw_databento_mbo_symbol_ts_idx
    ON dt.raw_databento_mbo (symbol, ts_event);
CREATE INDEX IF NOT EXISTS raw_databento_mbo_released_idx
    ON dt.raw_databento_mbo (symbol, released_at);

-- ------------------------------------------------------------------ specialist OOF cache
CREATE TABLE IF NOT EXISTS dt.specialist_oof (
    specialist_name text             NOT NULL,
    fold_id         int              NOT NULL,
    decision_ts     timestamptz      NOT NULL,
    is_oof          boolean          NOT NULL DEFAULT true,
    scalars         jsonb            NOT NULL DEFAULT '{}'::jsonb,
    latent          real[]           NOT NULL,
    created_at      timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (specialist_name, fold_id, decision_ts, is_oof)
);
CREATE INDEX IF NOT EXISTS specialist_oof_ts_idx
    ON dt.specialist_oof (decision_ts, specialist_name);

-- ------------------------------------------------------------------ paper-only append-only ledger
CREATE TABLE IF NOT EXISTS dt.paper_orders (
    order_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    client_order_id text             NOT NULL UNIQUE,
    decision_ts     timestamptz      NOT NULL,
    symbol          text             NOT NULL,
    mode            text             NOT NULL,
    side            text             NOT NULL CHECK (side IN ('buy', 'sell', 'flat')),
    contracts       int              NOT NULL CHECK (contracts >= 0),
    limit_price     double precision,
    stop_ticks      int,
    target_ticks    int,
    execution_mode  text             NOT NULL DEFAULT 'PAPER_SIM_ONLY'
        CHECK (execution_mode = 'PAPER_SIM_ONLY'),
    status          text             NOT NULL,
    reason          text,
    created_at      timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS paper_orders_decision_ts_idx
    ON dt.paper_orders (decision_ts, symbol);

CREATE TABLE IF NOT EXISTS dt.paper_fills (
    fill_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id       bigint           NOT NULL REFERENCES dt.paper_orders (order_id),
    fill_ts        timestamptz      NOT NULL,
    symbol         text             NOT NULL,
    side           text             NOT NULL CHECK (side IN ('buy', 'sell')),
    contracts      int              NOT NULL CHECK (contracts > 0),
    fill_price     double precision NOT NULL,
    fee_usd        double precision NOT NULL DEFAULT 0.0,
    slippage_ticks double precision NOT NULL DEFAULT 0.0,
    execution_mode text             NOT NULL DEFAULT 'PAPER_SIM_ONLY'
        CHECK (execution_mode = 'PAPER_SIM_ONLY'),
    created_at     timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS paper_fills_ts_idx
    ON dt.paper_fills (fill_ts, symbol);

-- ------------------------------------------------------------------ append-only triggers
DO $$
DECLARE
    t text;
    trig_mut text;
    trig_trunc text;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'raw_futures_1m',
        'raw_equity_1m',
        'raw_l1_ticks',
        'raw_databento_mbo',
        'paper_orders',
        'paper_fills'
    ]
    LOOP
        trig_mut := t || '_append_only';
        trig_trunc := t || '_no_truncate';
        IF NOT EXISTS (
            SELECT 1 FROM pg_trigger
            WHERE tgname = trig_mut
              AND tgrelid = format('dt.%I', t)::regclass
        ) THEN
            EXECUTE format(
                'CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON dt.%I '
                'FOR EACH ROW EXECUTE FUNCTION dt.block_mutation()',
                trig_mut, t
            );
        END IF;
        IF NOT EXISTS (
            SELECT 1 FROM pg_trigger
            WHERE tgname = trig_trunc
              AND tgrelid = format('dt.%I', t)::regclass
        ) THEN
            EXECUTE format(
                'CREATE TRIGGER %I BEFORE TRUNCATE ON dt.%I '
                'FOR EACH STATEMENT EXECUTE FUNCTION dt.block_mutation()',
                trig_trunc, t
            );
        END IF;
    END LOOP;
END;
$$;
