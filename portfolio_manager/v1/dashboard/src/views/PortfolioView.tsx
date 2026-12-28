import { useEffect, useState } from "react";
import { Panel, PanelGroup } from "react-resizable-panels";
import { api, fmtPct, fmtUsd } from "../api";
import type {
  OrderTile,
  PortfolioPnlResponse,
  PortfolioSummary,
  PositionHistoryResponse,
  PositionRow,
  TradingMode,
} from "../types";
import { OrderHistoryTiles } from "../components/OrderHistoryTiles";
import { PnlOverlayChart } from "../components/PnlOverlayChart";
import { PortfolioPie } from "../components/PortfolioPie";
import { ResizeHandle } from "../components/ResizeHandle";
import { StockHeldChart } from "../components/StockHeldChart";

interface PortfolioViewProps {
  mode: TradingMode;
}

export function PortfolioView({ mode }: PortfolioViewProps) {
  const [summary, setSummary] = useState<PortfolioSummary | null>(null);
  const [pnl, setPnl] = useState<PortfolioPnlResponse | null>(null);
  const [range, setRange] = useState("ALL");
  const [positions, setPositions] = useState<PositionRow[]>([]);
  const [orders, setOrders] = useState<OrderTile[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [history, setHistory] = useState<PositionHistoryResponse | null>(null);
  const [histLoading, setHistLoading] = useState(false);

  useEffect(() => {
    let active = true;
    const load = async () => {
      const [sRes, posRes, ordRes] = await Promise.allSettled([
        api.portfolioSummary(),
        api.portfolioPositions(),
        api.portfolioOrders(60),
      ]);
      if (!active) return;
      if (sRes.status === "fulfilled") setSummary(sRes.value);
      if (ordRes.status === "fulfilled") setOrders(ordRes.value.orders);
      if (posRes.status === "fulfilled") {
        const list = posRes.value.positions;
        setPositions(list);
        setSelectedId((prev) => {
          if (list.length === 0) return null;
          if (prev != null && list.some((p) => p.asset_id === prev)) return prev;
          return list[0].asset_id;
        });
      }
    };
    void load();
    const id = window.setInterval(() => {
      void load();
    }, 15000);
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

  useEffect(() => {
    if (selectedId == null) {
      setHistory(null);
      return;
    }
    let active = true;
    setHistLoading(true);
    api
      .positionHistory(selectedId)
      .then((res) => {
        if (active) setHistory(res);
      })
      .catch(() => {
        if (active) setHistory(null);
      })
      .finally(() => {
        if (active) setHistLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedId]);

  // Day Trading simplified layout: P&L Chart + Trade History only
  if (mode === "day_trading") {
    return (
      <div className="h-full p-2 min-h-0 overflow-hidden">
        <PanelGroup direction="vertical" autoSaveId="qt-layout-daytrade-rows" className="h-full min-h-0">
          <Panel defaultSize={46} minSize={22} className="min-h-0">
            <div className="term-panel h-full">
              <div className="term-header">
                <span>DAY TRADING · P&amp;L CURVE &amp; S&amp;P 500 OVERLAY</span>
                <div className="flex items-center gap-4 text-[10px] font-normal">
                  <span className="text-[#E2E8F0]">NAV {fmtUsd(summary?.nav)}</span>
                  <span className={(summary?.day_pnl ?? 0) >= 0 ? "text-[#4ADE80]" : "text-[#F87171]"}>
                    DAY P&amp;L {fmtUsd(summary?.day_pnl, true)}
                  </span>
                </div>
              </div>
              <div className="flex-1 min-h-0">
                <PnlOverlayChart
                  series={pnl?.series ?? []}
                  benchmark={pnl?.benchmark ?? "SPY"}
                  range={range}
                  onChangeRange={setRange}
                />
              </div>
            </div>
          </Panel>

          <ResizeHandle orientation="vertical" />

          <Panel defaultSize={54} minSize={22} className="min-h-0">
            <OrderHistoryTiles orders={orders} title="DAY TRADING EXECUTION HISTORY" />
          </Panel>
        </PanelGroup>
      </div>
    );
  }

  // Full Portfolio layout: Pie Panel + P&L Panel + Big Positions Panel with per-stock held chart
  return (
    <div className="h-full p-2 min-h-0 overflow-hidden">
      <PanelGroup direction="vertical" autoSaveId="qt-layout-portfolio-rows" className="h-full min-h-0">
        {/* Top Row: Pie Chart Panel + P&L Chart Panel */}
        <Panel defaultSize={44} minSize={22} className="min-h-0">
          <PanelGroup direction="horizontal" autoSaveId="qt-layout-portfolio-top" className="h-full min-h-0">
            <Panel defaultSize={35} minSize={20} className="min-h-0 min-w-0">
              <div className="term-panel h-full">
                <div className="term-header">
                  <span>ALLOCATION &amp; SECTOR DIVERSIFICATION</span>
                  <span className="text-[#64748B] font-normal">
                    {summary?.position_count ?? 0} POSITIONS
                  </span>
                </div>
                <div className="flex-1 min-h-0">
                  <PortfolioPie
                    holdings={summary?.holdings_pie ?? []}
                    sectors={summary?.sector_pie ?? []}
                  />
                </div>
              </div>
            </Panel>

            <ResizeHandle orientation="horizontal" />

            <Panel defaultSize={65} minSize={25} className="min-h-0 min-w-0">
              <div className="term-panel h-full">
                <div className="term-header">
                  <span>PORTFOLIO VALUE &amp; P&amp;L · S&amp;P 500 OVERLAY</span>
                  <div className="flex items-center gap-4 text-[10px] font-normal">
                    <span className="text-[#E2E8F0]">NAV {fmtUsd(summary?.nav)}</span>
                    <span className="text-[#94A3B8]">CASH {fmtUsd(summary?.cash)}</span>
                    <span className={(summary?.drawdown ?? 0) < 0 ? "text-[#F87171]" : "text-[#94A3B8]"}>
                      DD {fmtPct((summary?.drawdown ?? 0) * 100)}
                    </span>
                  </div>
                </div>
                <div className="flex-1 min-h-0">
                  <PnlOverlayChart
                    series={pnl?.series ?? []}
                    benchmark={pnl?.benchmark ?? "SPY"}
                    range={range}
                    onChangeRange={setRange}
                  />
                </div>
              </div>
            </Panel>
          </PanelGroup>
        </Panel>

        <ResizeHandle orientation="vertical" />

        {/* Bottom Big Panel: Positions Table + Per-Stock Held Price Chart */}
        <Panel defaultSize={56} minSize={25} className="min-h-0">
          <PanelGroup direction="horizontal" autoSaveId="qt-layout-portfolio-bottom" className="h-full min-h-0">
            <Panel defaultSize={58} minSize={28} className="min-h-0 min-w-0">
              <div className="term-panel h-full">
                <div className="term-header">
                  <span>PORTFOLIO POSITIONS (CLICK ROW FOR HELD-WINDOW CHART)</span>
                  <span className="text-[#64748B] font-normal">{positions.length} ACTIVE</span>
                </div>

                <div className="flex-1 overflow-auto bg-[#04070D]">
                  {positions.length === 0 ? (
                    <div className="h-full flex items-center justify-center font-mono-num text-xs text-[#475569]">
                      No open positions in portfolio
                    </div>
                  ) : (
                    <table className="w-full text-left border-collapse font-mono-num text-[11px]">
                      <thead className="sticky top-0 bg-[#0A101D] border-b border-[#1A2436] text-[9.5px] text-[#94A3B8] uppercase">
                        <tr>
                          <th className="py-1.5 px-2.5">Asset / Name</th>
                          <th className="py-1.5 px-2">Type</th>
                          <th className="py-1.5 px-2">Portfolio Role</th>
                          <th className="py-1.5 px-2 text-right">Shares</th>
                          <th className="py-1.5 px-2 text-right">Avg / Last</th>
                          <th className="py-1.5 px-2 text-right">P&amp;L</th>
                          <th className="py-1.5 px-2.5 text-right">Day Bought</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#111A29]">
                        {positions.map((p) => {
                          const selected = p.asset_id === selectedId;
                          const pos = p.pnl_usd >= 0;
                          return (
                            <tr
                              key={p.asset_id}
                              onClick={() => setSelectedId(p.asset_id)}
                              className={`cursor-pointer transition-colors ${
                                selected
                                  ? "bg-[#1D4ED8]/20 border-l-2 border-l-[#38BDF8]"
                                  : "hover:bg-[#0B121E]"
                              }`}
                            >
                              <td className="py-1.5 px-2.5">
                                <div className="font-bold text-[#F8FAFC]">{p.ticker}</div>
                                <div className="text-[10px] text-[#64748B] truncate max-w-[160px]">
                                  {p.name}
                                </div>
                              </td>
                              <td className="py-1.5 px-2 uppercase text-[10px] text-[#38BDF8]">
                                {p.asset_type}
                              </td>
                              <td className="py-1.5 px-2 text-[#CBD5E1] text-[10.5px]">
                                {p.portfolio_role}
                              </td>
                              <td className="py-1.5 px-2 text-right text-[#E2E8F0]">{p.num_shares}</td>
                              <td className="py-1.5 px-2 text-right">
                                <div className="text-[#E2E8F0]">{fmtUsd(p.current_price)}</div>
                                <div className="text-[9.5px] text-[#64748B]">{fmtUsd(p.avg_cost)}</div>
                              </td>
                              <td
                                className={`py-1.5 px-2 text-right font-semibold ${
                                  pos ? "text-[#4ADE80]" : "text-[#F87171]"
                                }`}
                              >
                                <div>{fmtUsd(p.pnl_usd, true)}</div>
                                <div className="text-[9.5px]">{fmtPct(p.pnl_pct)}</div>
                              </td>
                              <td className="py-1.5 px-2.5 text-right text-[#94A3B8]">
                                {p.day_bought ?? "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            </Panel>

            <ResizeHandle orientation="horizontal" />

            <Panel defaultSize={42} minSize={24} className="min-h-0 min-w-0">
              <StockHeldChart history={history} loading={histLoading} />
            </Panel>
          </PanelGroup>
        </Panel>
      </PanelGroup>
    </div>
  );
}
