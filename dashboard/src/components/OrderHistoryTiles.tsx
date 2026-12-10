import type { OrderTile } from "../types";
import { fmtUsd } from "../api";

interface OrderHistoryTilesProps {
  orders: OrderTile[];
  title?: string;
  compact?: boolean;
}

export function OrderHistoryTiles({
  orders,
  title = "ORDER HISTORY TILES",
  compact = false,
}: OrderHistoryTilesProps) {
  return (
    <div className="term-panel h-full">
      <div className="term-header">
        <span>{title}</span>
        <span className="text-[#64748B] font-normal">{orders.length} RECENT</span>
      </div>

      <div className="flex-1 overflow-y-auto p-2 bg-[#04070D]">
        {orders.length === 0 ? (
          <div className="h-full flex items-center justify-center font-mono-num text-xs text-[#475569]">
            No executed orders yet
          </div>
        ) : (
          <div
            className={`grid gap-1.5 ${
              compact ? "grid-cols-1 xl:grid-cols-2" : "grid-cols-1 md:grid-cols-2 xl:grid-cols-3"
            }`}
          >
            {orders.map((o) => {
              const pnlPos = o.pnl_usd >= 0;
              return (
                <div
                  key={o.order_id}
                  className="bg-[#090F1A] border border-[#1A2436] hover:border-[#2C3E5E] rounded-[2px] p-2 transition-colors"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono-num text-xs font-bold text-[#F8FAFC]">
                          {o.ticker}
                        </span>
                        <span
                          className={`font-mono-num text-[9px] px-1 py-0.2 rounded-[2px] border ${
                            o.side === "BUY"
                              ? "border-[#22C55E]/40 text-[#4ADE80] bg-[#22C55E]/10"
                              : "border-[#EF4444]/40 text-[#F87171] bg-[#EF4444]/10"
                          }`}
                        >
                          {o.side || "ORD"}
                        </span>
                        <span className="font-mono-num text-[9px] uppercase text-[#38BDF8] bg-[#0EA5E9]/10 border border-[#0EA5E9]/25 px-1 rounded-[2px]">
                          {o.asset_type}
                        </span>
                      </div>
                      <div className="text-[10.5px] text-[#94A3B8] truncate mt-0.5">{o.name}</div>
                    </div>

                    <div className="text-right shrink-0 font-mono-num">
                      <div
                        className={`text-xs font-semibold ${
                          pnlPos ? "text-[#4ADE80]" : "text-[#F87171]"
                        }`}
                      >
                        {fmtUsd(o.pnl_usd, true)}
                      </div>
                      <div className="text-[9px] text-[#64748B] uppercase">{o.status}</div>
                    </div>
                  </div>

                  <div className="mt-2 pt-1.5 border-t border-[#141E30] grid grid-cols-3 gap-1 font-mono-num text-[9.5px]">
                    <div>
                      <div className="text-[#475569] uppercase text-[8.5px]">Role</div>
                      <div className="text-[#CBD5E1] truncate">{o.portfolio_role}</div>
                    </div>
                    <div>
                      <div className="text-[#475569] uppercase text-[8.5px]">Day Bought</div>
                      <div className="text-[#CBD5E1]">{o.day_bought ?? "—"}</div>
                    </div>
                    <div className="text-right">
                      <div className="text-[#475569] uppercase text-[8.5px]">Shares</div>
                      <div className="text-[#CBD5E1]">{o.num_shares}</div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
