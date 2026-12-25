export type TabId = "home" | "portfolio" | "health" | "models";
export type TradingMode = "portfolio" | "day_trading";

export interface HoldingSlice {
  asset_id: number;
  ticker: string;
  name: string;
  asset_type: string;
  portfolio_role: string;
  market_value: number;
  pnl_usd: number;
  sector: string;
  weight: number;
}

export interface SectorSlice {
  sector: string;
  value: number;
  weight: number;
}

export interface PortfolioSummary {
  asof: string | null;
  nav: number;
  cash: number;
  positions_value: number;
  unrealized_pnl: number;
  day_pnl: number;
  day_pnl_pct: number;
  drawdown: number;
  mode: string;
  profile: string;
  position_count: number;
  holdings_pie: HoldingSlice[];
  sector_pie: SectorSlice[];
}

export interface PnlPoint {
  date: string;
  nav: number;
  cash: number;
  drawdown: number;
  portfolio_return_pct: number;
  benchmark_value: number | null;
  benchmark_return_pct: number | null;
}

export interface PortfolioPnlResponse {
  range: string;
  benchmark: string;
  start_nav?: number;
  series: PnlPoint[];
}

export interface PositionRow {
  asset_id: number;
  ticker: string;
  name: string;
  asset_type: string;
  portfolio_role: string;
  sector: string;
  num_shares: number;
  avg_cost: number;
  current_price: number;
  market_value: number;
  pnl_usd: number;
  pnl_pct: number;
  day_bought: string | null;
  stop_price: number | null;
  peak_price: number | null;
  days_held: number;
  sessions_held: number;
}

export interface PositionHistoryResponse {
  asset_id: number;
  ticker: string;
  name: string;
  asset_type: string;
  portfolio_role: string;
  day_bought: string | null;
  entry_price: number;
  stop_price: number | null;
  num_shares: number;
  bars: {
    time: string;
    open: number;
    high: number;
    low: number;
    close: number;
    volume: number;
  }[];
}

export interface OrderTile {
  order_id: string;
  asset_id: number | null;
  ticker: string;
  name: string;
  asset_type: string;
  portfolio_role: string;
  side: string;
  num_shares: number;
  fill_price: number;
  pnl_usd: number;
  status: string;
  day_bought: string | null;
  timestamp: string | null;
}

export interface HealthSummary {
  status: "ALL_GOOD" | "WARNING" | "ACTION_NEEDED";
  headline: string;
  db_ok: boolean;
  schema_ok: boolean;
  scheduler: {
    alive: boolean;
    ts: string | null;
    pid: number | null;
    age_s: number | null;
  };
  paused_all: boolean;
  counts: {
    failed_runs_24h: number;
    critical_alerts_24h: number;
    failed_collectors: number;
  };
  issues: { severity: string; message: string }[];
  checked_at: string;
}

export interface LogEntry {
  ts?: string;
  level?: string;
  logger?: string;
  event?: string;
  msg?: string;
  stage?: string;
  exc?: string;
  [key: string]: unknown;
}

export interface AlertItem {
  id: number;
  ts: string | null;
  severity: string;
  event: string;
  title: string;
  body: string | null;
  run_id: string | null;
}

export interface DbHealthResponse {
  database: string;
  connected: boolean;
  size_mb: number;
  active_connections: number;
  total_connections: number;
  last_backup: {
    ts: string | null;
    status: string;
    size_mb: number;
    error: string | null;
  } | null;
  schema: {
    compatible: boolean;
    applied_migrations: number;
    total_migrations: number;
    unapplied_migrations: string[];
    missing_tables: string[];
    missing_columns: string[];
    summary: string;
  };
  tables: {
    table: string;
    live_rows: number;
    reads: number;
    writes: number;
    last_maintenance: string | null;
  }[];
  recent_access: {
    source: string;
    kind: string;
    ts: string | null;
    status: string;
    ok: boolean;
    rows: number | null;
    error: string | null;
  }[];
}

export interface ModelRunSlot {
  slot: string;
  active_name: string;
  active_version: number | null;
  mode: "LIVE" | "OOF";
  enabled: boolean;
  latest_trained: {
    name: string;
    version: number;
    trained_at: string | null;
    metrics: Record<string, unknown>;
  } | null;
  votes: Record<string, { last_at: string | null; count: number }>;
  configured: boolean;
  status: "ok" | "paused" | "idle";
}

export interface DagNodeData {
  id: string;
  label: string;
  group: "collector" | "pipeline" | "model" | "execution";
  col: number;
  row: number;
  status: "running" | "ok" | "failed" | "paused" | "idle";
  last_run?: string | null;
  rows?: number;
  detail?: string;
}

export interface PipelineDagResponse {
  nodes: DagNodeData[];
  edges: { source: string; target: string }[];
  updated_at: string;
}

export interface ControlItem {
  component: string;
  enabled: boolean;
  reason: string | null;
  updated_at: string | null;
}

export interface ControlsResponse {
  controls: ControlItem[];
  paused_all: boolean;
  pending_command: { id: number; command: string; issued_at: string | null } | null;
}

export interface Point3D {
  x: number;
  y: number;
  z: number;
  val: number;
  label: string;
}

export interface Model3DItem {
  id: string;
  title: string;
  subtitle: string;
  badge: "LIVE" | "OOF";
  kind:
    | "scatter_plane"
    | "constellation"
    | "surface_points"
    | "ribbon"
    | "bars_3d"
    | "trajectory"
    | "cube"
    | "terrain";
  axes: [string, string, string];
  points?: Point3D[];
  surface?: number[][];
  count: number;
}
