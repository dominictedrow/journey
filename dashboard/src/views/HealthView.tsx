import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  PauseCircle,
  PlayCircle,
  Power,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  XCircle,
} from "lucide-react";
import { Panel, PanelGroup } from "react-resizable-panels";
import { api } from "../api";
import { LogSidebar } from "../components/LogSidebar";
import { ResizeHandle } from "../components/ResizeHandle";
import type {
  AlertItem,
  ControlItem,
  ControlsResponse,
  DbHealthResponse,
  HealthSummary,
  LogEntry,
  ModelRunSlot,
} from "../types";

export interface HealthViewProps {
  logs: LogEntry[];
  connected: boolean;
  health: HealthSummary | null;
  onRefreshHealth: () => void;
}

const COLLECTOR_COMPONENTS = new Set([
  "news_loop",
  "fed_rss",
  "crypto_l2",
  "stock_daily",
  "crypto_daily",
  "congress_daily",
  "earnings_daily",
  "weekly",
]);

const MODEL_SLOT_ORDER = [
  "svm",
  "llm",
  "delta_mlp",
  "mlp",
  "cnn1",
  "cnn2",
  "transformer",
  "polymarket",
  "meta",
  "market_transformer",
];

function fmtShortTs(ts: string | null | undefined): string {
  if (!ts) return "—";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts.slice(0, 19);
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${mm}-${dd} ${hh}:${mi}:${ss}`;
}

function fmtAge(ageSec: number | null | undefined): string {
  if (ageSec == null || Number.isNaN(ageSec)) return "no heartbeat";
  if (ageSec < 60) return `${Math.round(ageSec)}s ago`;
  if (ageSec < 3600) return `${Math.round(ageSec / 60)}m ago`;
  return `${(ageSec / 3600).toFixed(1)}h ago`;
}

function fmtInt(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toLocaleString("en-US");
}

function fmtLabel(component: string): string {
  const clean = component.startsWith("model:") ? component.slice(6) : component;
  return clean.replace(/_/g, " ");
}

export function HealthView({ logs, connected, health, onRefreshHealth }: HealthViewProps) {
  const [db, setDb] = useState<DbHealthResponse | null>(null);
  const [models, setModels] = useState<ModelRunSlot[]>([]);
  const [controlsData, setControlsData] = useState<ControlsResponse | null>(null);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [dbTab, setDbTab] = useState<"access" | "tables">("access");
  const [busyKeys, setBusyKeys] = useState<Set<string>>(() => new Set());
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmStopOpen, setConfirmStopOpen] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const mountedRef = useRef(true);
  const controlsSeqRef = useRef(0);

  const setBusy = (key: string, busy: boolean) => {
    setBusyKeys((prev) => {
      const next = new Set(prev);
      if (busy) next.add(key);
      else next.delete(key);
      return next;
    });
  };

  const loadAll = useCallback(async () => {
    const seq = ++controlsSeqRef.current;
    const [dbRes, modelsRes, controlsRes, logsRes] = await Promise.allSettled([
      api.healthDb(),
      api.healthModels(),
      api.controls(),
      api.healthLogs(),
    ]);
    if (!mountedRef.current) return;
    if (dbRes.status === "fulfilled") setDb(dbRes.value);
    if (logsRes.status === "fulfilled") setAlerts(logsRes.value.alerts ?? []);
    if (seq === controlsSeqRef.current) {
      if (modelsRes.status === "fulfilled") setModels(modelsRes.value.models ?? []);
      if (controlsRes.status === "fulfilled") setControlsData(controlsRes.value);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadAll();
    const timer = window.setInterval(() => {
      void loadAll();
    }, 15_000);
    return () => {
      mountedRef.current = false;
      window.clearInterval(timer);
    };
  }, [loadAll]);

  const handleManualRefresh = async () => {
    setRefreshing(true);
    try {
      await loadAll();
      onRefreshHealth();
    } finally {
      if (mountedRef.current) setRefreshing(false);
    }
  };

  const handleToggle = async (item: ControlItem) => {
    setBusy(item.component, true);
    setActionError(null);
    const seq = ++controlsSeqRef.current;
    try {
      await api.toggleControl(item.component, !item.enabled);
      const [ctrl, mdl] = await Promise.allSettled([api.controls(), api.healthModels()]);
      if (!mountedRef.current) return;
      if (seq === controlsSeqRef.current) {
        if (ctrl.status === "fulfilled") setControlsData(ctrl.value);
        if (mdl.status === "fulfilled") setModels(mdl.value.models ?? []);
      }
      onRefreshHealth();
    } catch (err) {
      if (mountedRef.current) {
        setActionError(err instanceof Error ? err.message : "Failed to toggle component");
      }
    } finally {
      if (mountedRef.current) setBusy(item.component, false);
    }
  };

  const handleCommand = async (command: "pause_all" | "resume_all" | "stop_scheduler") => {
    setBusy(command, true);
    setActionError(null);
    const seq = ++controlsSeqRef.current;
    try {
      await api.sendCommand(command);
      if (mountedRef.current && command === "stop_scheduler") setConfirmStopOpen(false);
      const [ctrl, mdl] = await Promise.allSettled([api.controls(), api.healthModels()]);
      if (!mountedRef.current) return;
      if (seq === controlsSeqRef.current) {
        if (ctrl.status === "fulfilled") setControlsData(ctrl.value);
        if (mdl.status === "fulfilled") setModels(mdl.value.models ?? []);
      }
      onRefreshHealth();
    } catch (err) {
      if (mountedRef.current) {
        setActionError(err instanceof Error ? err.message : `Failed to send ${command}`);
      }
    } finally {
      if (mountedRef.current) setBusy(command, false);
    }
  };

  const orderedModels = useMemo(() => {
    const bySlot = new Map(models.map((m) => [m.slot, m]));
    const ordered: ModelRunSlot[] = [];
    for (const slot of MODEL_SLOT_ORDER) {
      const found = bySlot.get(slot);
      if (found) {
        ordered.push(found);
        bySlot.delete(slot);
      }
    }
    for (const remaining of bySlot.values()) {
      ordered.push(remaining);
    }
    return ordered;
  }, [models]);

  const groupedControls = useMemo(() => {
    const items = (controlsData?.controls ?? []).filter((c) => c.component !== "__all__");
    const collectors: ControlItem[] = [];
    const jobs: ControlItem[] = [];
    const modelControls: ControlItem[] = [];
    for (const item of items) {
      if (item.component.startsWith("model:")) {
        modelControls.push(item);
      } else if (COLLECTOR_COMPONENTS.has(item.component)) {
        collectors.push(item);
      } else {
        jobs.push(item);
      }
    }
    return { collectors, jobs, modelControls };
  }, [controlsData]);

  // Banner styling by overall health status
  const status = health?.status ?? "WARNING";
  const bannerTone =
    status === "ALL_GOOD"
      ? {
          wrap: "border-[#22C55E]/40 bg-[#07140D]",
          accent: "bg-[#22C55E]",
          badge: "text-[#4ADE80] bg-[#22C55E]/15 border-[#22C55E]/40",
          label: "ALL GOOD",
          Icon: CheckCircle2,
          iconColor: "text-[#22C55E]",
        }
      : status === "ACTION_NEEDED"
        ? {
            wrap: "border-[#EF4444]/50 bg-[#18080A]",
            accent: "bg-[#EF4444]",
            badge: "text-[#F87171] bg-[#EF4444]/15 border-[#EF4444]/40",
            label: "ACTION NEEDED",
            Icon: XCircle,
            iconColor: "text-[#EF4444]",
          }
        : {
            wrap: "border-[#FACC15]/45 bg-[#151105]",
            accent: "bg-[#FACC15]",
            badge: "text-[#FACC15] bg-[#FACC15]/15 border-[#FACC15]/40",
            label: health ? "WARNING" : "CHECKING",
            Icon: AlertTriangle,
            iconColor: "text-[#FACC15]",
          };
  const BannerIcon = bannerTone.Icon;
  const pausedAll = controlsData?.paused_all ?? health?.paused_all ?? false;

  return (
    <div className="h-full flex flex-col gap-2 p-2 min-h-0 overflow-hidden bg-[#030508]">
      {/* TOP STRIP: Plain-English Health Banner */}
      <div
        className={`shrink-0 rounded-[2px] border px-3 py-2 flex flex-col gap-1.5 relative overflow-hidden ${bannerTone.wrap}`}
      >
        <div className={`absolute left-0 top-0 bottom-0 w-1 ${bannerTone.accent}`} />
        <div className="flex flex-wrap items-center justify-between gap-2 pl-1">
          <div className="flex items-center gap-2.5 min-w-0">
            <BannerIcon className={`w-4 h-4 shrink-0 ${bannerTone.iconColor}`} />
            <span
              className={`font-mono-num text-[10px] font-semibold px-1.5 py-0.5 rounded-[2px] border tracking-wider ${bannerTone.badge}`}
            >
              {bannerTone.label}
            </span>
            <span className="text-[13px] font-semibold text-[#F1F5F9] truncate">
              {health?.headline ?? "Checking system health..."}
            </span>
            {pausedAll && (
              <span className="font-mono-num text-[9.5px] font-semibold px-1.5 py-0.5 rounded-[2px] border border-[#F59E0B]/50 bg-[#F59E0B]/15 text-[#FACC15]">
                PIPELINE PAUSED
              </span>
            )}
          </div>

          {/* Scheduler Heartbeat + Manual Refresh */}
          <div className="flex items-center gap-2 font-mono-num text-[10.5px]">
            <div className="flex items-center gap-1.5 px-2 py-0.5 rounded-[2px] border border-[#1A2436] bg-[#080C14]/90">
              <Activity
                className={`w-3 h-3 ${
                  health?.scheduler.alive ? "text-[#22C55E]" : "text-[#EF4444]"
                }`}
              />
              <span className="text-[#94A3B8]">SCHEDULER:</span>
              <span
                className={
                  health?.scheduler.alive
                    ? "text-[#4ADE80] font-semibold"
                    : "text-[#F87171] font-semibold"
                }
              >
                {health?.scheduler.alive ? "ALIVE" : "OFFLINE"}
              </span>
              {health?.scheduler.pid != null && (
                <span className="text-[#64748B]">PID {health.scheduler.pid}</span>
              )}
              <span className="text-[#64748B]">· {fmtAge(health?.scheduler.age_s)}</span>
            </div>

            <button
              onClick={handleManualRefresh}
              disabled={refreshing}
              className="flex items-center gap-1 px-2 py-0.5 rounded-[2px] border border-[#1A2436] bg-[#0B121E] text-[#CBD5E1] hover:border-[#2C3E5E] hover:text-[#F59E0B] cursor-pointer disabled:opacity-50"
              title="Refresh health data"
            >
              <RefreshCw className={`w-3 h-3 ${refreshing ? "animate-spin" : ""}`} />
              <span>REFRESH</span>
            </button>
          </div>
        </div>

        {/* Plain-English Issues List */}
        <div className="pl-7 text-[11.5px]">
          {health && health.issues.length > 0 ? (
            <ul className="space-y-0.5">
              {health.issues.map((issue, i) => {
                const sev = issue.severity.toUpperCase();
                const dotColor =
                  sev === "CRITICAL" || sev === "ERROR"
                    ? "bg-[#EF4444]"
                    : sev === "WARNING" || sev === "WARN"
                      ? "bg-[#FACC15]"
                      : "bg-[#06B6D4]";
                return (
                  <li key={i} className="flex items-start gap-2 text-[#E2E8F0]">
                    <span className={`w-1.5 h-1.5 rounded-full mt-1.5 shrink-0 ${dotColor}`} />
                    <span>{issue.message}</span>
                  </li>
                );
              })}
            </ul>
          ) : (
            <div className="text-[#94A3B8]">
              {health
                ? "Everything is running normally. No action needed."
                : "Connecting to health monitor..."}
            </div>
          )}
        </div>
      </div>

      {/* MAIN 2-COLUMN RESIZABLE SPLIT (50% / 50%) */}
      <div className="flex-1 min-h-0 overflow-hidden">
        <PanelGroup direction="horizontal" autoSaveId="qt-layout-health-main" className="h-full min-h-0">
          {/* LEFT 50%: Pinned Critical Alerts + Live Log Stream */}
          <Panel defaultSize={50} minSize={24} className="min-h-0 min-w-0">
            <div className="h-full flex flex-col gap-2 min-h-0">
          {/* Pinned Critical Errors & Alerts Strip */}
          {alerts.length === 0 ? (
            <div className="term-panel shrink-0">
              <div className="term-header">
                <div className="flex items-center gap-1.5">
                  <ShieldCheck className="w-3.5 h-3.5 text-[#22C55E]" />
                  <span>CRITICAL ERRORS & ALERTS</span>
                </div>
                <span className="text-[9.5px] text-[#4ADE80] font-normal">
                  0 ACTIVE ALERTS
                </span>
              </div>
            </div>
          ) : (
            <div className="term-panel shrink-0 max-h-[170px]">
              <div className="term-header">
                <div className="flex items-center gap-1.5">
                  <ShieldAlert className="w-3.5 h-3.5 text-[#EF4444]" />
                  <span>CRITICAL ERRORS & ALERTS</span>
                </div>
                <span className="text-[9.5px] px-1.5 py-0.5 rounded-[2px] bg-[#EF4444]/15 border border-[#EF4444]/40 text-[#F87171]">
                  {alerts.length} {alerts.length === 1 ? "ALERT" : "ALERTS"}
                </span>
              </div>
              <div className="overflow-y-auto divide-y divide-[#1A2436] bg-[#060910]">
                {alerts.map((al) => {
                  const sev = (al.severity || "INFO").toUpperCase();
                  const sevCls =
                    sev === "CRITICAL" || sev === "ERROR"
                      ? "text-[#F87171] bg-[#EF4444]/15 border-[#EF4444]/40"
                      : sev === "WARNING" || sev === "WARN"
                        ? "text-[#FACC15] bg-[#FACC15]/10 border-[#FACC15]/35"
                        : "text-[#38BDF8] bg-[#06B6D4]/10 border-[#06B6D4]/30";
                  return (
                    <div key={al.id} className="px-2.5 py-1.5 text-[11px]">
                      <div className="flex items-center gap-2">
                        <span
                          className={`font-mono-num text-[8.5px] px-1 py-0.25 rounded-[2px] border uppercase ${sevCls}`}
                        >
                          {sev}
                        </span>
                        <span className="font-semibold text-[#F1F5F9] truncate">{al.title}</span>
                        <span className="ml-auto font-mono-num text-[9.5px] text-[#64748B] shrink-0">
                          {fmtShortTs(al.ts)}
                        </span>
                      </div>
                      {al.body && (
                        <div className="mt-0.5 text-[10.5px] text-[#94A3B8] line-clamp-2">
                          {al.body}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Live Log Stream filling remaining height */}
          <div className="flex-1 min-h-0">
            <LogSidebar logs={logs} connected={connected} title="SYSTEM LOG STREAM (LIVE)" />
          </div>
            </div>
          </Panel>

          <ResizeHandle orientation="horizontal" />

          {/* RIGHT 50%: Scrollable stack of 3 dense terminal panels */}
          <Panel defaultSize={50} minSize={26} className="min-h-0 min-w-0">
            <div className="h-full flex flex-col gap-2 min-h-0 overflow-y-auto pr-0.5">
          {/* PANEL 1: DB HEALTH, SCHEMA COMPATIBILITY & ACCESS MONITOR */}
          <div className="term-panel shrink-0">
            <div className="term-header">
              <div className="flex items-center gap-1.5">
                <Database className="w-3.5 h-3.5 text-[#F59E0B]" />
                <span>DB HEALTH, SCHEMA COMPATIBILITY & ACCESS MONITOR</span>
              </div>
              <span className="text-[9.5px] text-[#94A3B8] font-normal">
                {db?.database ?? "postgres"}
              </span>
            </div>

            <div className="p-2 space-y-2 bg-[#060910]">
              {/* Compact Status Tiles */}
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-1.5 font-mono-num">
                {/* Connection */}
                <div className="bg-[#0B121E] border border-[#1A2436] rounded-[2px] px-2 py-1.5">
                  <div className="text-[9px] text-[#64748B] uppercase">Connection</div>
                  <div
                    className={`text-[12px] font-semibold mt-0.5 ${
                      db?.connected ? "text-[#22C55E]" : "text-[#EF4444]"
                    }`}
                  >
                    {db ? (db.connected ? "ONLINE" : "OFFLINE") : "—"}
                  </div>
                </div>

                {/* DB Size */}
                <div className="bg-[#0B121E] border border-[#1A2436] rounded-[2px] px-2 py-1.5">
                  <div className="text-[9px] text-[#64748B] uppercase">DB Size</div>
                  <div className="text-[12px] font-semibold text-[#E2E8F0] mt-0.5">
                    {db && Number.isFinite(db.size_mb) ? `${db.size_mb.toFixed(1)} MB` : "—"}
                  </div>
                </div>

                {/* Connections */}
                <div className="bg-[#0B121E] border border-[#1A2436] rounded-[2px] px-2 py-1.5">
                  <div className="text-[9px] text-[#64748B] uppercase">Connections</div>
                  <div className="text-[12px] font-semibold text-[#E2E8F0] mt-0.5">
                    {db ? `${db.active_connections} / ${db.total_connections}` : "—"}
                  </div>
                </div>

                {/* Last Backup */}
                <div className="bg-[#0B121E] border border-[#1A2436] rounded-[2px] px-2 py-1.5">
                  <div className="text-[9px] text-[#64748B] uppercase">Last Backup</div>
                  {db?.last_backup ? (
                    <div className="mt-0.5">
                      <span
                        className={`text-[11px] font-semibold uppercase ${
                          db.last_backup.status === "ok"
                            ? "text-[#22C55E]"
                            : "text-[#EF4444]"
                        }`}
                      >
                        {db.last_backup.status}
                      </span>
                      <span className="text-[10px] text-[#94A3B8] ml-1">
                        {Number.isFinite(db.last_backup.size_mb)
                          ? `${db.last_backup.size_mb.toFixed(1)}M`
                          : "—"}
                      </span>
                    </div>
                  ) : (
                    <div className="text-[11px] text-[#64748B] mt-0.5">NONE</div>
                  )}
                </div>

                {/* Schema Compatibility */}
                <div
                  className={`border rounded-[2px] px-2 py-1.5 ${
                    db?.schema.compatible
                      ? "bg-[#07140D] border-[#22C55E]/40"
                      : db
                        ? "bg-[#1A080A] border-[#EF4444]/50"
                        : "bg-[#0B121E] border-[#1A2436]"
                  }`}
                >
                  <div className="text-[9px] text-[#64748B] uppercase">Schema</div>
                  <div
                    className={`text-[11px] font-semibold mt-0.5 ${
                      db?.schema.compatible
                        ? "text-[#22C55E]"
                        : db
                          ? "text-[#EF4444]"
                          : "text-[#64748B]"
                    }`}
                  >
                    {db ? (db.schema.compatible ? "COMPATIBLE" : "DRIFT DETECTED") : "—"}
                  </div>
                  {db && (
                    <div className="text-[9px] text-[#94A3B8]">
                      {db.schema.applied_migrations}/{db.schema.total_migrations} mig
                    </div>
                  )}
                </div>
              </div>

              {/* Schema Drift Details (only shown when drift detected) */}
              {db && !db.schema.compatible && (
                <div className="p-2 rounded-[2px] border border-[#EF4444]/40 bg-[#1B090C] font-mono-num text-[10px] text-[#FCA5A5] space-y-1">
                  <div className="font-semibold text-[#F87171]">{db.schema.summary}</div>
                  {db.schema.unapplied_migrations.length > 0 && (
                    <div>
                      <span className="text-[#94A3B8]">Unapplied migrations: </span>
                      {db.schema.unapplied_migrations.join(", ")}
                    </div>
                  )}
                  {db.schema.missing_tables.length > 0 && (
                    <div>
                      <span className="text-[#94A3B8]">Missing tables: </span>
                      {db.schema.missing_tables.join(", ")}
                    </div>
                  )}
                  {db.schema.missing_columns.length > 0 && (
                    <div>
                      <span className="text-[#94A3B8]">Missing columns: </span>
                      {db.schema.missing_columns.join(", ")}
                    </div>
                  )}
                </div>
              )}

              {/* Toggle between Recent Access & Table Activity */}
              <div className="flex items-center justify-between border-b border-[#1A2436] pb-1">
                <div className="flex items-center gap-1">
                  <button
                    onClick={() => setDbTab("access")}
                    className={`px-2 py-0.5 text-[9.5px] font-mono-num rounded-[2px] border cursor-pointer ${
                      dbTab === "access"
                        ? "bg-[#F59E0B]/20 border-[#F59E0B]/60 text-[#FACC15]"
                        : "bg-[#0B121E] border-[#1A2436] text-[#64748B] hover:text-[#CBD5E1]"
                    }`}
                  >
                    RECENT ACCESS ({db?.recent_access.length ?? 0})
                  </button>
                  <button
                    onClick={() => setDbTab("tables")}
                    className={`px-2 py-0.5 text-[9.5px] font-mono-num rounded-[2px] border cursor-pointer ${
                      dbTab === "tables"
                        ? "bg-[#F59E0B]/20 border-[#F59E0B]/60 text-[#FACC15]"
                        : "bg-[#0B121E] border-[#1A2436] text-[#64748B] hover:text-[#CBD5E1]"
                    }`}
                  >
                    TABLE ACTIVITY ({db?.tables.length ?? 0})
                  </button>
                </div>
              </div>

              {/* Table body */}
              <div className="max-h-[165px] overflow-y-auto border border-[#1A2436] rounded-[2px] bg-[#04070D]">
                {dbTab === "access" ? (
                  <table className="w-full text-left font-mono-num text-[10px] border-collapse">
                    <thead className="sticky top-0 bg-[#0C121E] text-[#94A3B8] border-b border-[#1A2436]">
                      <tr>
                        <th className="py-1 px-2 font-medium">SOURCE</th>
                        <th className="py-1 px-2 font-medium">KIND</th>
                        <th className="py-1 px-2 font-medium">STATUS</th>
                        <th className="py-1 px-2 font-medium text-right">ROWS</th>
                        <th className="py-1 px-2 font-medium text-right">TIME</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#111927]">
                      {(db?.recent_access ?? []).length === 0 ? (
                        <tr>
                          <td colSpan={5} className="py-4 text-center text-[#475569]">
                            No recent DB access events recorded.
                          </td>
                        </tr>
                      ) : (
                        db!.recent_access.map((row, idx) => (
                          <tr
                            key={`${row.source}-${row.ts}-${idx}`}
                            className="hover:bg-[#0B121E]/70"
                            title={row.error ?? undefined}
                          >
                            <td className="py-1 px-2 text-[#E2E8F0] truncate max-w-[140px]">
                              {row.source}
                            </td>
                            <td className="py-1 px-2 text-[#94A3B8]">{row.kind}</td>
                            <td className="py-1 px-2">
                              <span
                                className={`px-1 py-0.25 text-[8.5px] rounded-[2px] border ${
                                  row.ok
                                    ? "text-[#4ADE80] bg-[#22C55E]/15 border-[#22C55E]/40"
                                    : "text-[#F87171] bg-[#EF4444]/15 border-[#EF4444]/40"
                                }`}
                              >
                                {row.ok ? "OK" : "FAIL"}
                              </span>
                            </td>
                            <td className="py-1 px-2 text-right text-[#CBD5E1]">
                              {row.rows != null ? fmtInt(row.rows) : "—"}
                            </td>
                            <td className="py-1 px-2 text-right text-[#64748B]">
                              {fmtShortTs(row.ts)}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                ) : (
                  <table className="w-full text-left font-mono-num text-[10px] border-collapse">
                    <thead className="sticky top-0 bg-[#0C121E] text-[#94A3B8] border-b border-[#1A2436]">
                      <tr>
                        <th className="py-1 px-2 font-medium">TABLE</th>
                        <th className="py-1 px-2 font-medium text-right">LIVE ROWS</th>
                        <th className="py-1 px-2 font-medium text-right">READS</th>
                        <th className="py-1 px-2 font-medium text-right">WRITES</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#111927]">
                      {(db?.tables ?? []).length === 0 ? (
                        <tr>
                          <td colSpan={4} className="py-4 text-center text-[#475569]">
                            No table statistics available.
                          </td>
                        </tr>
                      ) : (
                        db!.tables.map((t) => (
                          <tr key={t.table} className="hover:bg-[#0B121E]/70">
                            <td className="py-1 px-2 text-[#E2E8F0]">{t.table}</td>
                            <td className="py-1 px-2 text-right text-[#CBD5E1]">
                              {fmtInt(t.live_rows)}
                            </td>
                            <td className="py-1 px-2 text-right text-[#94A3B8]">
                              {fmtInt(t.reads)}
                            </td>
                            <td className="py-1 px-2 text-right text-[#94A3B8]">
                              {fmtInt(t.writes)}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
          </div>

          {/* PANEL 2: MODEL RUNS MATRIX */}
          <div className="term-panel shrink-0">
            <div className="term-header">
              <div className="flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-[#F59E0B]" />
                <span>MODEL RUNS MATRIX ({orderedModels.length || MODEL_SLOT_ORDER.length} SLOTS)</span>
              </div>
              <span className="text-[9.5px] text-[#94A3B8] font-normal">
                {orderedModels.filter((m) => m.status === "ok").length}/
                {orderedModels.length || MODEL_SLOT_ORDER.length} ACTIVE
              </span>
            </div>

            <div className="p-2 bg-[#060910]">
              {orderedModels.length === 0 ? (
                <div className="font-mono-num text-[10.5px] text-[#475569] text-center py-4">
                  Loading model slots...
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 font-mono-num">
                  {orderedModels.map((m) => {
                    const statusBadge =
                      m.status === "ok"
                        ? "text-[#4ADE80] bg-[#22C55E]/15 border-[#22C55E]/40"
                        : m.status === "paused"
                          ? "text-[#FACC15] bg-[#FACC15]/15 border-[#FACC15]/40"
                          : "text-[#94A3B8] bg-[#1E293B]/60 border-[#334155]";
                    const modeBadge =
                      m.mode === "LIVE"
                        ? "text-[#4ADE80] bg-[#22C55E]/15 border-[#22C55E]/40"
                        : "text-[#22D3EE] bg-[#06B6D4]/15 border-[#06B6D4]/40";

                    const voteEntries = Object.entries(m.votes ?? {});
                    const totalVotes = voteEntries.reduce((acc, [, v]) => acc + (v?.count ?? 0), 0);

                    return (
                      <div
                        key={m.slot}
                        className="bg-[#0B121E] border border-[#1A2436] rounded-[2px] p-2 flex flex-col gap-1"
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-[10.5px] font-semibold text-[#F59E0B] uppercase truncate">
                            {m.slot}
                          </span>
                          <div className="flex items-center gap-1 shrink-0">
                            <span
                              className={`px-1 text-[8.5px] rounded-[2px] border ${modeBadge}`}
                            >
                              {m.mode}
                            </span>
                            <span
                              className={`px-1 text-[8.5px] rounded-[2px] border uppercase ${statusBadge}`}
                            >
                              {m.status}
                            </span>
                          </div>
                        </div>

                        <div className="text-[10px] text-[#E2E8F0] truncate">
                          {m.active_name || "unassigned"}
                          {m.active_version != null && (
                            <span className="text-[#64748B] ml-1">v{m.active_version}</span>
                          )}
                        </div>

                        <div className="flex items-center justify-between text-[9px] text-[#64748B] pt-0.5 border-t border-[#141E30]">
                          <span title="Latest trained timestamp">
                            {m.latest_trained?.trained_at
                              ? fmtShortTs(m.latest_trained.trained_at)
                              : "untrained"}
                          </span>
                          <span
                            className="text-[#94A3B8]"
                            title={
                              voteEntries.length > 0
                                ? voteEntries.map(([k, v]) => `${k}: ${v.count}`).join(", ")
                                : "No votes"
                            }
                          >
                            {fmtInt(totalVotes)} votes
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* PANEL 3: PIPELINE MAINTENANCE & SCHEDULER CONTROLS */}
          <div className="term-panel shrink-0">
            <div className="term-header">
              <div className="flex items-center gap-1.5">
                <Sliders className="w-3.5 h-3.5 text-[#F59E0B]" />
                <span>PIPELINE MAINTENANCE & SCHEDULER CONTROLS</span>
              </div>
              {controlsData?.pending_command && (
                <span className="text-[9px] px-1.5 py-0.5 rounded-[2px] border border-[#FACC15]/40 bg-[#FACC15]/15 text-[#FACC15]">
                  PENDING: {controlsData.pending_command.command}
                </span>
              )}
            </div>

            <div className="p-2 space-y-2.5 bg-[#060910]">
              {/* Top Action Bar */}
              <div className="flex flex-wrap items-center gap-2 pb-2 border-b border-[#1A2436]">
                <button
                  onClick={() => handleCommand(pausedAll ? "resume_all" : "pause_all")}
                  disabled={busyKeys.has("pause_all") || busyKeys.has("resume_all")}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-[2px] border font-mono-num text-[10.5px] font-semibold cursor-pointer disabled:opacity-50 ${
                    pausedAll
                      ? "bg-[#22C55E]/15 border-[#22C55E]/50 text-[#4ADE80] hover:bg-[#22C55E]/25"
                      : "bg-[#F59E0B]/15 border-[#F59E0B]/50 text-[#FACC15] hover:bg-[#F59E0B]/25"
                  }`}
                >
                  {pausedAll ? (
                    <>
                      <PlayCircle className="w-3.5 h-3.5" />
                      <span>RESUME ALL</span>
                    </>
                  ) : (
                    <>
                      <PauseCircle className="w-3.5 h-3.5" />
                      <span>PAUSE ALL</span>
                    </>
                  )}
                </button>

                <button
                  onClick={() => setConfirmStopOpen(true)}
                  disabled={busyKeys.has("stop_scheduler")}
                  className="flex items-center gap-1.5 px-2.5 py-1 rounded-[2px] border border-[#EF4444]/50 bg-[#EF4444]/15 text-[#F87171] hover:bg-[#EF4444]/25 font-mono-num text-[10.5px] font-semibold cursor-pointer disabled:opacity-50"
                >
                  <Power className="w-3.5 h-3.5" />
                  <span>STOP SCHEDULER</span>
                </button>

                {actionError && (
                  <span className="font-mono-num text-[10px] text-[#F87171] ml-auto">
                    {actionError}
                  </span>
                )}
              </div>

              {/* Grouped Toggle Switches */}
              <div className="space-y-2.5">
                <ControlGroup
                  title="COLLECTORS"
                  items={groupedControls.collectors}
                  busyKeys={busyKeys}
                  pausedAll={pausedAll}
                  onToggle={handleToggle}
                />
                <ControlGroup
                  title="FEATURE, LABEL & EXECUTION JOBS"
                  items={groupedControls.jobs}
                  busyKeys={busyKeys}
                  pausedAll={pausedAll}
                  onToggle={handleToggle}
                />
                <ControlGroup
                  title="MODEL SLOTS"
                  items={groupedControls.modelControls}
                  busyKeys={busyKeys}
                  pausedAll={pausedAll}
                  onToggle={handleToggle}
                />
              </div>
            </div>
          </div>
            </div>
          </Panel>
        </PanelGroup>
      </div>

      {/* Inline Confirmation Modal for Stop Scheduler */}
      {confirmStopOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-md rounded-[2px] border border-[#EF4444]/60 bg-[#080C14] shadow-2xl overflow-hidden">
            <div className="px-3 py-2 bg-[#1A090C] border-b border-[#EF4444]/40 flex items-center gap-2 font-mono-num text-[11px] font-semibold text-[#F87171] uppercase tracking-wider">
              <Power className="w-3.5 h-3.5" />
              <span>CONFIRM SCHEDULER SHUTDOWN</span>
            </div>
            <div className="p-4 space-y-3">
              <p className="text-[12.5px] text-[#E2E8F0] leading-relaxed">
                This sends a graceful shutdown command to the scheduler process. No open positions
                will be liquidated.
              </p>
              <div className="flex items-center justify-end gap-2 pt-1 font-mono-num text-[10.5px]">
                <button
                  onClick={() => setConfirmStopOpen(false)}
                  disabled={busyKeys.has("stop_scheduler")}
                  className="px-3 py-1 rounded-[2px] border border-[#1A2436] bg-[#0B121E] text-[#CBD5E1] hover:border-[#2C3E5E] cursor-pointer"
                >
                  CANCEL
                </button>
                <button
                  onClick={() => handleCommand("stop_scheduler")}
                  disabled={busyKeys.has("stop_scheduler")}
                  className="px-3 py-1 rounded-[2px] border border-[#EF4444]/60 bg-[#EF4444]/20 text-[#FCA5A5] hover:bg-[#EF4444]/35 font-semibold cursor-pointer disabled:opacity-50"
                >
                  {busyKeys.has("stop_scheduler") ? "SENDING..." : "STOP SCHEDULER"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

interface ControlGroupProps {
  title: string;
  items: ControlItem[];
  busyKeys: Set<string>;
  pausedAll: boolean;
  onToggle: (item: ControlItem) => void;
}

function ControlGroup({ title, items, busyKeys, pausedAll, onToggle }: ControlGroupProps) {
  if (items.length === 0) return null;
  return (
    <div>
      <div className="font-mono-num text-[9.5px] font-semibold text-[#94A3B8] tracking-wider uppercase mb-1">
        {title}
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
        {items.map((item) => {
          const isBusy = busyKeys.has(item.component);
          const active = item.enabled && !pausedAll;
          return (
            <button
              key={item.component}
              type="button"
              onClick={() => onToggle(item)}
              disabled={isBusy}
              title={item.reason ?? `${item.component}: ${item.enabled ? "enabled" : "disabled"}`}
              className={`flex items-center justify-between gap-2 px-2 py-1 rounded-[2px] border font-mono-num text-[10px] cursor-pointer transition-colors disabled:opacity-50 ${
                item.enabled
                  ? "bg-[#0B121E] border-[#1A2436] hover:border-[#2C3E5E] text-[#E2E8F0]"
                  : "bg-[#140B0E] border-[#EF4444]/35 hover:border-[#EF4444]/60 text-[#94A3B8]"
              }`}
            >
              <span className="truncate capitalize">{fmtLabel(item.component)}</span>
              <span
                className={`relative inline-flex h-3.5 w-6 shrink-0 items-center rounded-full border transition-colors ${
                  active
                    ? "bg-[#22C55E]/30 border-[#22C55E]/70"
                    : item.enabled
                      ? "bg-[#FACC15]/20 border-[#FACC15]/50"
                      : "bg-[#1E293B] border-[#334155]"
                }`}
              >
                <span
                  className={`inline-block h-2 w-2 rounded-full transition-transform ${
                    item.enabled
                      ? active
                        ? "translate-x-3 bg-[#22C55E]"
                        : "translate-x-3 bg-[#FACC15]"
                      : "translate-x-0.5 bg-[#64748B]"
                  }`}
                />
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
