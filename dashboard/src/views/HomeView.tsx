import { useEffect, useState } from "react";
import { Panel, PanelGroup } from "react-resizable-panels";
import { api, fmtPct, fmtUsd } from "../api";
import type {
  LogEntry,
  OrderTile,
  PipelineDagResponse,
  PortfolioPnlResponse,
  PortfolioSummary,
} from "../types";
import { LogSidebar } from "../components/LogSidebar";
import { OrderHistoryTiles } from "../components/OrderHistoryTiles";
import { PipelineDag } from "../components/PipelineDag";
import { PnlOverlayChart } from "../components/PnlOverlayChart";
import { PortfolioPie } from "../components/PortfolioPie";
import { ResizeHandle } from "../components/ResizeHandle";

interface HomeViewProps {
  logs: LogEntry[];
  wsConnected: boolean;
}

export function HomeView({ logs, wsConnected }: HomeViewProps) {
  const [summary, setSummary] = useState<PortfolioSummary | null>(null);
  const [pnl, setPnl] = useState<PortfolioPnlResponse | null>(null);
  const [range, setRange] = useState("ALL");
  const [dag, setDag] = useState<PipelineDagResponse | null>(null);
  const [orders, setOrders] = useState<OrderTile[]>([]);

  useEffect(() => {
    let active = true;
    const load = async () => {
      const [sRes, dRes, oRes] = await Promise.allSettled([
        api.portfolioSummary(),
        api.pipelineDag(),
        api.portfolioOrders(20),
      ]);
      if (!active) return;
      if (sRes.status === "fulfilled") setSummary(sRes.value);
      if (dRes.status === "fulfilled") setDag(dRes.value);
      if (oRes.status === "fulfilled") setOrders(oRes.value.orders);
    };
    void load();
    const id = window.setInterval(() => {
      void load();
    }, 10000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, []);

  useEffect(() => {
    let active = true;
    api
      .portfolioPnl(range)
      .then((res) => {
        if (active) setPnl(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [range]);

  return (
    <div className="h-full p-2 min-h-0 overflow-hidden">
      <PanelGroup direction="horizontal" autoSaveId="qt-layout-home-main" className="h-full min-h-0">
        {/* Main Left Workspace */}
        <Panel defaultSize={74} minSize={40} className="min-h-0 min-w-0">
          <PanelGroup direction="vertical" autoSaveId="qt-layout-home-rows" className="h-full min-h-0">
            {/* Top Window: Portfolio Pie + P&L Graph */}
            <Panel defaultSize={48} minSize={22} className="min-h-0">
              <div className="term-panel h-full">
                <div className="term-header">
                  <span>PORTFOLIO OVERVIEW · ALLOCATION &amp; P&amp;L VS S&amp;P 500</span>
                  <div className="flex items-center gap-4 text-[10px] font-normal">
                    <span className="text-[#E2E8F0]">
                      NAV <strong className="text-[#F8FAFC]">{fmtUsd(summary?.nav)}</strong>
                    </span>
                    <span className="text-[#94A3B8]">
                      CASH <strong className="text-[#CBD5E1]">{fmtUsd(summary?.cash)}</strong>
                    </span>
                    <span className={(summary?.unrealized_pnl ?? 0) >= 0 ? "text-[#4ADE80]" : "text-[#F87171]"}>
                      UNREALIZED <strong>{fmtUsd(summary?.unrealized_pnl, true)}</strong>
                    </span>
                    <span className={(summary?.day_pnl ?? 0) >= 0 ? "text-[#4ADE80]" : "text-[#F87171]"}>
                      DAY <strong>{fmtUsd(summary?.day_pnl, true)}</strong>{" "}
                      ({fmtPct((summary?.day_pnl_pct ?? 0) * 100)})
                    </span>
                  </div>
                </div>

                <div className="flex-1 min-h-0">
                  <PanelGroup direction="horizontal" autoSaveId="qt-layout-home-top" className="h-full min-h-0">
                    <Panel defaultSize={40} minSize={20} className="min-h-0 min-w-0">
                      <PortfolioPie
                        holdings={summary?.holdings_pie ?? []}
                        sectors={summary?.sector_pie ?? []}
                        compact
                      />
                    </Panel>
                    <ResizeHandle orientation="horizontal" />
                    <Panel defaultSize={60} minSize={25} className="min-h-0 min-w-0">
                      <PnlOverlayChart
                        series={pnl?.series ?? []}
                        benchmark={pnl?.benchmark ?? "SPY"}
                        range={range}
                        onChangeRange={setRange}
                      />
                    </Panel>
                  </PanelGroup>
                </div>
              </div>
            </Panel>

            <ResizeHandle orientation="vertical" />

            {/* Bottom Row: Pipeline Flowchart (left) + Order History Tiles (right) */}
            <Panel defaultSize={52} minSize={22} className="min-h-0">
              <PanelGroup direction="horizontal" autoSaveId="qt-layout-home-bottom" className="h-full min-h-0">
                <Panel defaultSize={58} minSize={25} className="min-h-0 min-w-0">
                  <PipelineDag dag={dag} />
                </Panel>
                <ResizeHandle orientation="horizontal" />
                <Panel defaultSize={42} minSize={20} className="min-h-0 min-w-0">
                  <OrderHistoryTiles orders={orders} title="RECENT ORDER HISTORY" compact />
                </Panel>
              </PanelGroup>
            </Panel>
          </PanelGroup>
        </Panel>

        <ResizeHandle orientation="horizontal" />

        {/* Right Full-Height Log Sidebar */}
        <Panel defaultSize={26} minSize={16} className="min-h-0 min-w-0">
          <LogSidebar logs={logs} connected={wsConnected} />
        </Panel>
      </PanelGroup>
    </div>
  );
}
