import type {
  ControlsResponse,
  DbHealthResponse,
  HealthSummary,
  LogEntry,
  Model3DItem,
  ModelRunSlot,
  OrderTile,
  PipelineDagResponse,
  PortfolioPnlResponse,
  PortfolioSummary,
  PositionHistoryResponse,
  PositionRow,
  AlertItem,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  portfolioSummary: () => fetchJson<PortfolioSummary>("/api/portfolio/summary"),
  portfolioPnl: (range: string) =>
    fetchJson<PortfolioPnlResponse>(`/api/portfolio/pnl?range=${encodeURIComponent(range)}`),
  portfolioPositions: () => fetchJson<{ positions: PositionRow[] }>("/api/portfolio/positions"),
  positionHistory: (assetId: number) =>
    fetchJson<PositionHistoryResponse>(`/api/portfolio/position/${assetId}/history`),
  portfolioOrders: (limit = 40) =>
    fetchJson<{ orders: OrderTile[] }>(`/api/portfolio/orders?limit=${limit}`),

  healthSummary: () => fetchJson<HealthSummary>("/api/health/summary"),
  healthLogs: (limit = 250, level?: string) =>
    fetchJson<{ logs: LogEntry[]; alerts: AlertItem[] }>(
      `/api/health/logs?limit=${limit}${level ? `&level=${encodeURIComponent(level)}` : ""}`,
    ),
  healthDb: () => fetchJson<DbHealthResponse>("/api/health/db"),
  healthModels: () => fetchJson<{ models: ModelRunSlot[] }>("/api/health/models"),
  pipelineDag: () => fetchJson<PipelineDagResponse>("/api/pipeline/dag"),

  controls: () => fetchJson<ControlsResponse>("/api/controls"),
  toggleControl: (component: string, enabled: boolean, reason?: string) =>
    fetchJson(`/api/controls/${encodeURIComponent(component)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled, reason: reason ?? null }),
    }),
  sendCommand: (command: "pause_all" | "resume_all" | "stop_scheduler") =>
    fetchJson("/api/controls/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command }),
    }),

  models3d: () => fetchJson<{ models: Model3DItem[] }>("/api/models/3d"),
};

export function fmtUsd(v: number | null | undefined, signed = false): string {
  if (v == null || Number.isNaN(v)) return "$0.00";
  const sign = signed && v > 0 ? "+" : v < 0 ? "-" : "";
  return `${sign}$${Math.abs(v).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function fmtPct(v: number | null | undefined, signed = true): string {
  if (v == null || Number.isNaN(v)) return "0.00%";
  const sign = signed && v > 0 ? "+" : "";
  return `${sign}${v.toFixed(2)}%`;
}
