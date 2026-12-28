import { useEffect, useMemo, useRef, useState } from "react";
import { Radio, Search } from "lucide-react";
import type { LogEntry } from "../types";

interface LogSidebarProps {
  logs: LogEntry[];
  connected: boolean;
  title?: string;
}

const LEVELS = ["ALL", "INFO", "WARNING", "ERROR"] as const;

export function LogSidebar({ logs, connected, title = "LIVE SYSTEM LOGS" }: LogSidebarProps) {
  const [level, setLevel] = useState<(typeof LEVELS)[number]>("ALL");
  const [query, setQuery] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return logs.filter((rec) => {
      const lv = String(rec.level ?? "INFO").toUpperCase();
      if (level !== "ALL") {
        if (level === "WARNING" && lv !== "WARNING" && lv !== "WARN") return false;
        if (level !== "WARNING" && lv !== level) return false;
      }
      if (!q) return true;
      const hay = `${rec.logger ?? ""} ${rec.event ?? ""} ${rec.msg ?? ""} ${rec.stage ?? ""}`.toLowerCase();
      return hay.includes(q);
    });
  }, [logs, level, query]);

  useEffect(() => {
    if (autoScroll && bottomRef.current) {
      bottomRef.current.scrollIntoView({ behavior: "auto" });
    }
  }, [filtered, autoScroll]);

  return (
    <div className="term-panel h-full">
      <div className="term-header">
        <div className="flex items-center gap-2">
          <Radio className={`w-3.5 h-3.5 ${connected ? "text-[#22C55E]" : "text-[#EF4444]"}`} />
          <span>{title}</span>
        </div>
        <div className="flex items-center gap-2 text-[9px]">
          <span className={connected ? "text-[#22C55E]" : "text-[#EF4444]"}>
            {connected ? "WS LIVE" : "RECONNECTING"}
          </span>
          <button
            onClick={() => setAutoScroll((v) => !v)}
            className={`px-1.5 py-0.5 rounded-[2px] border cursor-pointer ${
              autoScroll
                ? "border-[#22C55E]/40 text-[#4ADE80] bg-[#22C55E]/10"
                : "border-[#334155] text-[#64748B]"
            }`}
          >
            {autoScroll ? "FOLLOW" : "PAUSED"}
          </button>
        </div>
      </div>

      {/* Filter bar */}
      <div className="p-2 border-b border-[#1A2436] bg-[#070B12] flex flex-col gap-1.5 shrink-0">
        <div className="flex items-center gap-1 bg-[#04070C] border border-[#1E293B] rounded-[2px] px-2 py-1">
          <Search className="w-3 h-3 text-[#64748B]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter logs (stage, event, ticker)..."
            className="bg-transparent text-[11px] font-mono-num text-[#E2E8F0] placeholder-[#475569] outline-none w-full"
          />
        </div>
        <div className="flex items-center gap-1">
          {LEVELS.map((lv) => (
            <button
              key={lv}
              onClick={() => setLevel(lv)}
              className={`px-1.5 py-0.5 text-[9px] font-mono-num rounded-[2px] border cursor-pointer ${
                level === lv
                  ? "bg-[#F59E0B]/20 border-[#F59E0B]/60 text-[#FACC15]"
                  : "bg-[#0B121E] border-[#1A2436] text-[#64748B] hover:text-[#CBD5E1]"
              }`}
            >
              {lv}
            </button>
          ))}
          <span className="ml-auto font-mono-num text-[9px] text-[#64748B]">
            {filtered.length} lines
          </span>
        </div>
      </div>

      {/* Scrolling log stream */}
      <div className="flex-1 overflow-y-auto p-2 space-y-1 font-mono-num text-[10.5px] leading-snug bg-[#04070D]">
        {filtered.length === 0 ? (
          <div className="text-[#475569] text-center py-8">No matching log events yet.</div>
        ) : (
          filtered.map((rec, idx) => {
            const lv = String(rec.level ?? "INFO").toUpperCase();
            const lvColor =
              lv === "ERROR" || lv === "CRITICAL"
                ? "text-[#F87171] bg-[#EF4444]/15 border-[#EF4444]/40"
                : lv === "WARNING" || lv === "WARN"
                  ? "text-[#FACC15] bg-[#FACC15]/10 border-[#FACC15]/30"
                  : "text-[#38BDF8] bg-[#0EA5E9]/10 border-[#0EA5E9]/25";
            const tsRaw = String(rec.ts ?? "");
            const tsShort = tsRaw.length >= 19 ? tsRaw.slice(11, 19) : tsRaw;
            const text = String(rec.msg ?? rec.event ?? JSON.stringify(rec));
            return (
              <div
                key={`${tsRaw}-${idx}`}
                className="px-1.5 py-1 rounded-[2px] border border-transparent hover:border-[#1E293B] hover:bg-[#0B121E]/80 break-words"
              >
                <div className="flex items-center gap-1.5 mb-0.5">
                  <span className="text-[#64748B] text-[9.5px]">{tsShort || "--:--:--"}</span>
                  <span className={`px-1 text-[8.5px] border rounded-[2px] ${lvColor}`}>{lv}</span>
                  {rec.logger && (
                    <span className="text-[#94A3B8] text-[9.5px] truncate">{String(rec.logger)}</span>
                  )}
                </div>
                <div className="text-[#CBD5E1]">{text}</div>
                {rec.exc && (
                  <pre className="mt-1 text-[9.5px] text-[#FCA5A5] bg-[#1F0B0E] p-1.5 rounded-[2px] overflow-x-auto whitespace-pre-wrap">
                    {String(rec.exc).slice(0, 600)}
                  </pre>
                )}
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
