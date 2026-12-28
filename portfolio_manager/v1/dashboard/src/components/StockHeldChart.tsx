import { useEffect, useRef } from "react";
import { ColorType, createChart, LineStyle } from "lightweight-charts";
import type { PositionHistoryResponse } from "../types";
import { fmtUsd } from "../api";

interface StockHeldChartProps {
  history: PositionHistoryResponse | null;
  loading: boolean;
}

export function StockHeldChart({ history, loading }: StockHeldChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || loading || !history || history.bars.length === 0) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#05080F" },
        textColor: "#94A3B8",
        fontFamily: "JetBrains Mono, monospace",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: "#111A29" },
        horzLines: { color: "#111A29" },
      },
      crosshair: {
        vertLine: { color: "#334155", style: LineStyle.Dashed },
        horzLine: { color: "#334155", style: LineStyle.Dashed },
      },
      rightPriceScale: { borderColor: "#1A2436" },
      timeScale: { borderColor: "#1A2436", timeVisible: true },
      width: Math.max(el.clientWidth, 1),
      height: Math.max(el.clientHeight, 1),
    });

    const series = chart.addCandlestickSeries({
      upColor: "#22C55E",
      downColor: "#EF4444",
      borderUpColor: "#22C55E",
      borderDownColor: "#EF4444",
      wickUpColor: "#22C55E",
      wickDownColor: "#EF4444",
    });

    // Deduplicate by time, filter finite OHLC, and sort strictly ascending
    const byTime = new Map<string, (typeof history.bars)[number]>();
    for (const b of history.bars) {
      if (
        b.time &&
        Number.isFinite(b.open) &&
        Number.isFinite(b.high) &&
        Number.isFinite(b.low) &&
        Number.isFinite(b.close)
      ) {
        byTime.set(b.time, b);
      }
    }
    const cleanBars = Array.from(byTime.values()).sort((a, b) => a.time.localeCompare(b.time));

    if (cleanBars.length > 0) {
      series.setData(
        cleanBars.map((b) => ({
          time: b.time,
          open: b.open,
          high: b.high,
          low: b.low,
          close: b.close,
        })),
      );
    }

    if (Number.isFinite(history.entry_price) && history.entry_price > 0) {
      series.createPriceLine({
        price: history.entry_price,
        color: "#06B6D4",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "ENTRY",
      });
    }
    if (
      history.stop_price != null &&
      Number.isFinite(history.stop_price) &&
      history.stop_price > 0
    ) {
      series.createPriceLine({
        price: history.stop_price,
        color: "#EF4444",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: true,
        title: "STOP",
      });
    }

    chart.timeScale().fitContent();

    let rafId = 0;
    const ro = new ResizeObserver(() => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        if (el.clientWidth > 0 && el.clientHeight > 0) {
          chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
        }
      });
    });
    ro.observe(el);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      chart.remove();
    };
  }, [history, loading]);

  return (
    <div className="term-panel h-full">
      <div className="term-header">
        <span>
          {history
            ? `${history.ticker} · HELD SINCE ${history.day_bought ?? "ENTRY"}`
            : "PER-STOCK HELD WINDOW CHART"}
        </span>
        {history && (
          <div className="flex items-center gap-3 text-[9.5px] font-normal">
            <span className="text-[#22D3EE]">ENTRY {fmtUsd(history.entry_price)}</span>
            {history.stop_price != null && (
              <span className="text-[#F87171]">STOP {fmtUsd(history.stop_price)}</span>
            )}
            <span className="text-[#94A3B8]">{history.num_shares} SH</span>
          </div>
        )}
      </div>

      <div className="flex-1 min-h-[160px] relative bg-[#05080F]">
        {loading ? (
          <div className="h-full flex items-center justify-center font-mono-num text-xs text-[#64748B]">
            Loading held price history...
          </div>
        ) : !history || history.bars.length === 0 ? (
          <div className="h-full flex items-center justify-center font-mono-num text-xs text-[#475569] px-4 text-center">
            Select any stock in the Positions list to inspect its price chart over the window it has been held.
          </div>
        ) : (
          <div ref={containerRef} className="w-full h-full" />
        )}
      </div>
    </div>
  );
}
