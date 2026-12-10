import { useEffect, useState } from "react";
import { Activity, Box, Briefcase, LayoutDashboard, RotateCcw, ShieldAlert, ShieldCheck, AlertTriangle } from "lucide-react";
import type { HealthSummary, TabId, TradingMode } from "../types";

interface TopBarProps {
  activeTab: TabId;
  onSelectTab: (tab: TabId) => void;
  mode: TradingMode;
  onToggleMode: (mode: TradingMode) => void;
  health: HealthSummary | null;
  profile: string;
  onResetLayout: () => void;
}

const TABS: { id: TabId; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "home", label: "HOME", icon: LayoutDashboard },
  { id: "portfolio", label: "PORTFOLIO", icon: Briefcase },
  { id: "health", label: "HEALTH", icon: Activity },
  { id: "models", label: "QUANT MODELS", icon: Box },
];

export function TopBar({
  activeTab,
  onSelectTab,
  mode,
  onToggleMode,
  health,
  profile,
  onResetLayout,
}: TopBarProps) {
  const [nyTime, setNyTime] = useState("");

  useEffect(() => {
    const tick = () => {
      const now = new Date();
      const fmt = new Intl.DateTimeFormat("en-US", {
        timeZone: "America/New_York",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      });
      setNyTime(`${fmt.format(now)} ET`);
    };
    tick();
    const id = window.setInterval(tick, 1000);
    return () => window.clearInterval(id);
  }, []);

  const statusColor =
    !health || health.status === "ALL_GOOD"
      ? "border-[#22C55E]/50 bg-[#22C55E]/10 text-[#4ADE80]"
      : health.status === "WARNING"
        ? "border-[#FACC15]/50 bg-[#FACC15]/10 text-[#FACC15]"
        : "border-[#EF4444]/60 bg-[#EF4444]/15 text-[#F87171]";

  const StatusIcon =
    !health || health.status === "ALL_GOOD"
      ? ShieldCheck
      : health.status === "WARNING"
        ? AlertTriangle
        : ShieldAlert;

  return (
    <header className="h-11 shrink-0 bg-[#05080F] border-b border-[#1A2436] px-3 flex items-center justify-between gap-3 select-none">
      {/* Left: Brand + Nav Tabs */}
      <div className="flex items-center gap-4 min-w-0">
        <div className="flex items-center gap-2 pr-3 border-r border-[#1A2436]">
          <span className="inline-block w-2 h-2 rounded-full bg-[#F59E0B] shadow-[0_0_8px_#F59E0B]" />
          <span className="font-mono-num text-xs font-bold tracking-widest text-[#F8FAFC]">
            QT<span className="text-[#F59E0B]">//</span>TERMINAL
          </span>
          <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded-[2px] bg-[#0F172A] border border-[#1E293B] text-[#38BDF8] uppercase">
            {profile}
          </span>
        </div>

        <nav className="flex items-center gap-1">
          {TABS.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                onClick={() => onSelectTab(t.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 text-[11px] font-mono-num font-semibold tracking-wider transition-colors rounded-[2px] border cursor-pointer ${
                  active
                    ? "bg-[#F59E0B]/15 border-[#F59E0B]/60 text-[#FACC15]"
                    : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#E2E8F0] hover:bg-[#0D1422]"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {t.label}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Right: Mode Toggle + Plain-English Health Pill + NY Market Clock */}
      <div className="flex items-center gap-3 shrink-0">
        {/* Portfolio vs Day Trading Mode Toggle */}
        <div className="flex items-center bg-[#0A101D] border border-[#1A2436] rounded-[2px] p-0.5 font-mono-num text-[10px]">
          <button
            onClick={() => onToggleMode("portfolio")}
            className={`px-2 py-0.5 rounded-[1px] transition-colors cursor-pointer ${
              mode === "portfolio"
                ? "bg-[#1D4ED8]/40 text-[#93C5FD] border border-[#3B82F6]/50"
                : "text-[#64748B] hover:text-[#CBD5E1] border border-transparent"
            }`}
          >
            PORTFOLIO
          </button>
          <button
            onClick={() => onToggleMode("day_trading")}
            className={`px-2 py-0.5 rounded-[1px] transition-colors cursor-pointer ${
              mode === "day_trading"
                ? "bg-[#F59E0B]/25 text-[#FACC15] border border-[#F59E0B]/60"
                : "text-[#64748B] hover:text-[#CBD5E1] border border-transparent"
            }`}
          >
            DAY TRADING
          </button>
        </div>

        {/* Plain-English Health Status Pill */}
        <button
          onClick={() => onSelectTab("health")}
          title={health?.headline ?? "Checking system health..."}
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-[2px] border text-[11px] font-medium cursor-pointer transition-opacity hover:opacity-90 ${statusColor}`}
        >
          <StatusIcon className="w-3.5 h-3.5 shrink-0" />
          <span className="max-w-[220px] truncate">
            {health
              ? health.status === "ALL_GOOD"
                ? "All Systems Good"
                : health.status === "WARNING"
                  ? "Minor Warnings"
                  : "Action Needed"
              : "Connecting..."}
          </span>
        </button>

        {/* Reset Layout button */}
        <button
          onClick={onResetLayout}
          title="Reset all custom panel sizes to default"
          className="flex items-center gap-1 px-2 py-1 rounded-[2px] border border-[#1A2436] bg-[#0A101D] text-[10px] font-mono-num text-[#94A3B8] hover:text-[#FACC15] hover:border-[#F59E0B]/50 transition-colors cursor-pointer"
        >
          <RotateCcw className="w-3 h-3" />
          <span className="hidden xl:inline">RESET LAYOUT</span>
        </button>

        {/* NY Market Clock */}
        <div className="font-mono-num text-[11px] text-[#94A3B8] bg-[#0A101D] border border-[#1A2436] px-2.5 py-1 rounded-[2px]">
          {nyTime}
        </div>
      </div>
    </header>
  );
}
