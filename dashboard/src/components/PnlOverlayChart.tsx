import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { PnlPoint } from "../types";
import { fmtPct, fmtUsd } from "../api";

interface PnlOverlayChartProps {
  series: PnlPoint[];
  benchmark: string;
  range: string;
  onChangeRange: (r: string) => void;
  showPct?: boolean;
}

const RANGES = ["1W", "1M", "3M", "YTD", "ALL"] as const;

export function PnlOverlayChart({
  series,
  benchmark,
  range,
  onChangeRange,
  showPct = false,
}: PnlOverlayChartProps) {
  const latest = series.length > 0 ? series[series.length - 1] : null;

  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center justify-between px-2.5 py-1.5 border-b border-[#1A2436] bg-[#070B12] shrink-0 gap-2">
        <div className="flex items-center gap-3 font-mono-num text-[10px]">
          <span className="flex items-center gap-1 text-[#22D3EE]">
            <span className="w-2.5 h-0.5 bg-[#06B6D4] inline-block" />
            PORTFOLIO {latest ? fmtPct(latest.portfolio_return_pct) : ""}
          </span>
          <span className="flex items-center gap-1 text-[#FACC15]">
            <span className="w-2.5 h-0.5 bg-[#F59E0B] inline-block border-t border-dashed border-[#FACC15]" />
            S&amp;P 500 ({benchmark}){" "}
            {latest?.benchmark_return_pct != null ? fmtPct(latest.benchmark_return_pct) : ""}
          </span>
        </div>

        <div className="flex items-center gap-1 font-mono-num text-[9px]">
          {RANGES.map((r) => (
            <button
              key={r}
              onClick={() => onChangeRange(r)}
              className={`px-1.5 py-0.5 rounded-[2px] border cursor-pointer ${
                range === r
                  ? "bg-[#F59E0B]/20 border-[#F59E0B]/60 text-[#FACC15]"
                  : "border-[#1A2436] text-[#64748B] hover:text-[#CBD5E1]"
              }`}
            >
              {r}
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 min-h-0 p-2">
        {series.length === 0 ? (
          <div className="h-full flex items-center justify-center font-mono-num text-xs text-[#475569]">
            No daily portfolio NAV history recorded yet
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={series} margin={{ top: 6, right: 10, left: 0, bottom: 10 }}>
              <defs>
                <linearGradient id="portGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#06B6D4" stopOpacity={0.32} />
                  <stop offset="100%" stopColor="#06B6D4" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="#131C2B" strokeDasharray="2 3" vertical={false} />
              <XAxis
                dataKey="date"
                tick={{ fill: "#64748B", fontSize: 10, fontFamily: "JetBrains Mono" }}
                tickLine={false}
                axisLine={{ stroke: "#1A2436" }}
                minTickGap={28}
              />
              <YAxis
                tick={{ fill: "#64748B", fontSize: 10, fontFamily: "JetBrains Mono" }}
                tickLine={false}
                axisLine={false}
                width={64}
                domain={["auto", "auto"]}
                tickFormatter={(v: number) =>
                  showPct ? `${v.toFixed(1)}%` : `$${(v / 1000).toFixed(1)}k`
                }
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#090E17",
                  border: "1px solid #1E293B",
                  borderRadius: "2px",
                  fontFamily: "JetBrains Mono, monospace",
                  fontSize: "11px",
                  color: "#E2E8F0",
                }}
                formatter={(val: number, name: string) => {
                  if (showPct) return [fmtPct(val), name];
                  return [fmtUsd(val), name];
                }}
              />
              <Area
                type="monotone"
                dataKey={showPct ? "portfolio_return_pct" : "nav"}
                name="Portfolio"
                stroke="#06B6D4"
                strokeWidth={2}
                fill="url(#portGrad)"
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey={showPct ? "benchmark_return_pct" : "benchmark_value"}
                name={`S&P 500 (${benchmark})`}
                stroke="#F59E0B"
                strokeWidth={1.6}
                strokeDasharray="4 3"
                dot={false}
                connectNulls
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
