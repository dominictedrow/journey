import { useMemo, useState } from "react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import type { HoldingSlice, SectorSlice } from "../types";
import { fmtUsd } from "../api";

interface PortfolioPieProps {
  holdings: HoldingSlice[];
  sectors: SectorSlice[];
  compact?: boolean;
}

const COLORS = [
  "#06B6D4",
  "#22C55E",
  "#F59E0B",
  "#3B82F6",
  "#A855F7",
  "#EC4899",
  "#14B8A6",
  "#EAB308",
  "#6366F1",
  "#F97316",
  "#64748B",
];

export function PortfolioPie({ holdings, sectors, compact = false }: PortfolioPieProps) {
  const [view, setView] = useState<"holdings" | "sector">("holdings");

  const data = useMemo(() => {
    const safePos = (v: number) => (Number.isFinite(v) ? Math.max(v, 0) : 0);
    if (view === "sector") {
      return sectors.map((s) => ({
        name: s.sector,
        value: safePos(s.value),
        weight: Number.isFinite(s.weight) ? s.weight : 0,
      }));
    }
    return holdings.map((h) => ({
      name: h.ticker,
      value: safePos(h.market_value),
      weight: Number.isFinite(h.weight) ? h.weight : 0,
    }));
  }, [view, holdings, sectors]);

  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center justify-between px-2.5 py-1.5 border-b border-[#1A2436] bg-[#070B12] shrink-0">
        <span className="font-mono-num text-[10px] text-[#94A3B8] uppercase">
          {view === "holdings" ? "Allocation by Asset" : "Sector Diversification"}
        </span>
        <div className="flex items-center gap-1 font-mono-num text-[9px]">
          <button
            onClick={() => setView("holdings")}
            className={`px-1.5 py-0.5 rounded-[2px] border cursor-pointer ${
              view === "holdings"
                ? "bg-[#F59E0B]/20 border-[#F59E0B]/60 text-[#FACC15]"
                : "border-[#1A2436] text-[#64748B] hover:text-[#CBD5E1]"
            }`}
          >
            ASSETS
          </button>
          <button
            onClick={() => setView("sector")}
            className={`px-1.5 py-0.5 rounded-[2px] border cursor-pointer ${
              view === "sector"
                ? "bg-[#06B6D4]/20 border-[#06B6D4]/60 text-[#22D3EE]"
                : "border-[#1A2436] text-[#64748B] hover:text-[#CBD5E1]"
            }`}
          >
            SECTORS
          </button>
        </div>
      </div>

      {data.length === 0 ? (
        <div className="flex-1 flex items-center justify-center text-xs font-mono-num text-[#475569]">
          No open positions / cash data yet
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-row items-center p-2 gap-2">
          <div className="w-1/2 h-full min-h-[120px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={data}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius="48%"
                  outerRadius="84%"
                  stroke="#05080F"
                  strokeWidth={1.5}
                  isAnimationActive={false}
                >
                  {data.map((entry, idx) => (
                    <Cell key={entry.name} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#090E17",
                    border: "1px solid #1E293B",
                    borderRadius: "2px",
                    fontFamily: "JetBrains Mono, monospace",
                    fontSize: "11px",
                    color: "#E2E8F0",
                  }}
                  formatter={(val: number, name: string) => [fmtUsd(val), name]}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="w-1/2 h-full overflow-y-auto space-y-1 pr-1 font-mono-num text-[10.5px]">
            {data.slice(0, 10).map((item, idx) => (
              <div key={item.name} className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span
                    className="w-2 h-2 rounded-[1px] shrink-0"
                    style={{ backgroundColor: COLORS[idx % COLORS.length] }}
                  />
                  <span className="truncate text-[#CBD5E1]">{item.name}</span>
                </div>
                <span className="text-[#94A3B8] shrink-0">{(item.weight * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
