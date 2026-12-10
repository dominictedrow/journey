import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { Box, Maximize2, RefreshCw, X } from "lucide-react";
import { Panel, PanelGroup } from "react-resizable-panels";
import { api } from "../api";
import { Model3DViewport } from "../components/Model3DViewport";
import { ResizeHandle } from "../components/ResizeHandle";
import type { Model3DItem } from "../types";

function ModeBadge({ badge }: { badge: "LIVE" | "OOF" }) {
  const isLive = badge === "LIVE";
  return (
    <span
      className="font-mono-num inline-flex items-center gap-1 rounded-[2px] border px-1.5 py-[1px] text-[9px] font-bold tracking-wider"
      style={{
        color: isLive ? "#22C55E" : "#06B6D4",
        borderColor: isLive ? "rgba(34, 197, 94, 0.45)" : "rgba(6, 182, 212, 0.45)",
        backgroundColor: isLive ? "rgba(34, 197, 94, 0.1)" : "rgba(6, 182, 212, 0.1)",
      }}
    >
      <span
        className="h-1.5 w-1.5 rounded-full"
        style={{
          backgroundColor: isLive ? "#22C55E" : "#06B6D4",
          boxShadow: isLive
            ? "0 0 6px rgba(34, 197, 94, 0.9)"
            : "0 0 6px rgba(6, 182, 212, 0.9)",
        }}
      />
      {badge}
    </span>
  );
}

function AxisLegend({ axes }: { axes: [string, string, string] }) {
  return (
    <div className="font-mono-num flex items-center justify-between gap-2 border-t border-[#1A2436] bg-[#070B13] px-2.5 py-1 text-[9px] tracking-wide text-slate-400">
      <div className="flex min-w-0 items-center gap-1 truncate">
        <span className="font-bold text-[#06B6D4]">X</span>
        <span className="truncate text-slate-300">{axes[0]}</span>
      </div>
      <span className="text-slate-600">/</span>
      <div className="flex min-w-0 items-center gap-1 truncate">
        <span className="font-bold text-[#22C55E]">Y</span>
        <span className="truncate text-slate-300">{axes[1]}</span>
      </div>
      <span className="text-slate-600">/</span>
      <div className="flex min-w-0 items-center gap-1 truncate">
        <span className="font-bold text-[#F59E0B]">Z</span>
        <span className="truncate text-slate-300">{axes[2]}</span>
      </div>
    </div>
  );
}

export function QuantModelsView() {
  const [models, setModels] = useState<Model3DItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const reqSeqRef = useRef(0);

  const loadModels = useCallback(async (isRefresh = false) => {
    const seq = ++reqSeqRef.current;
    if (isRefresh) {
      setRefreshing(true);
    } else {
      setLoading(true);
    }
    try {
      const res = await api.models3d();
      if (!mountedRef.current || seq !== reqSeqRef.current) return;
      setModels(res.models ?? []);
      setError(null);
    } catch (err) {
      if (!mountedRef.current || seq !== reqSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Failed to load 3D model telemetry");
    } finally {
      if (mountedRef.current && seq === reqSeqRef.current) {
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadModels(false);
    const id = window.setInterval(() => {
      void loadModels(true);
    }, 30_000);
    return () => {
      mountedRef.current = false;
      window.clearInterval(id);
    };
  }, [loadModels]);

  useEffect(() => {
    if (!expandedId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpandedId(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [expandedId]);

  const expandedModel = expandedId
    ? models.find((m) => m.id === expandedId) ?? null
    : null;

  const liveCount = models.filter((m) => m.badge === "LIVE").length;
  const totalPts = models.reduce((acc, m) => acc + (m.count ?? 0), 0);

  return (
    <div className="flex h-full min-h-0 flex-col gap-2 overflow-hidden p-2">
      {/* Compact Observatory Status Strip */}
      <div className="flex shrink-0 items-center justify-between rounded-[2px] border border-[#1A2436] bg-[#080C14] px-3 py-1.5">
        <div className="flex items-center gap-2.5">
          <Box className="h-3.5 w-3.5 text-[#06B6D4]" />
          <span className="font-mono-num text-[11px] font-semibold uppercase tracking-[0.1em] text-[#F59E0B]">
            3D Quant Models Observatory
          </span>
          <span className="hidden text-[11px] text-slate-500 sm:inline">
            Interactive WebGL manifolds · drag to orbit · scroll to zoom
          </span>
        </div>

        <div className="font-mono-num flex items-center gap-3 text-[10px] text-slate-400">
          <span>
            MODELS <span className="text-slate-200">{models.length}</span>
          </span>
          <span>
            LIVE <span className="text-[#22C55E]">{liveCount}</span>
          </span>
          <span className="hidden sm:inline">
            SAMPLES <span className="text-[#06B6D4]">{totalPts.toLocaleString()}</span>
          </span>
          <button
            type="button"
            onClick={() => void loadModels(true)}
            disabled={refreshing}
            className="inline-flex items-center gap-1 rounded-[2px] border border-[#1A2436] bg-[#0B121E] px-2 py-0.5 text-[10px] uppercase tracking-wider text-slate-300 transition-colors hover:border-[#2C3E5E] hover:text-white disabled:opacity-50"
            title="Refresh 3D model telemetry"
          >
            <RefreshCw className={`h-3 w-3 ${refreshing ? "animate-spin text-[#06B6D4]" : ""}`} />
            Sync
          </button>
        </div>
      </div>

      {/* Main Content */}
      {loading && models.length === 0 ? (
        <div className="term-panel flex-1 items-center justify-center">
          <div className="font-mono-num flex flex-col items-center gap-2 text-xs text-slate-400">
            <RefreshCw className="h-5 w-5 animate-spin text-[#06B6D4]" />
            <span>LOADING 3D QUANT MANIFOLDS...</span>
          </div>
        </div>
      ) : error && models.length === 0 ? (
        <div className="term-panel flex-1 items-center justify-center p-6">
          <div className="font-mono-num flex max-w-md flex-col items-center gap-3 text-center">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#EF4444]">
              Telemetry Feed Unavailable
            </span>
            <p className="text-[11px] text-slate-400">{error}</p>
            <button
              type="button"
              onClick={() => void loadModels(false)}
              className="rounded-[2px] border border-[#2C3E5E] bg-[#0B121E] px-3 py-1 text-[11px] uppercase tracking-wider text-slate-200 hover:bg-[#132036]"
            >
              Retry
            </button>
          </div>
        </div>
      ) : models.length === 0 ? (
        <div className="term-panel flex-1 items-center justify-center p-6">
          <div className="font-mono-num text-xs text-slate-400">
            No 3D model telemetry available yet.
          </div>
        </div>
      ) : (
        <div className="flex-1 min-h-0 overflow-hidden">
          {(() => {
            const rows: Model3DItem[][] = [];
            for (let i = 0; i < models.length; i += 4) {
              rows.push(models.slice(i, i + 4));
            }
            const rowSize = 100 / rows.length;
            return (
              <PanelGroup direction="vertical" autoSaveId="qt-layout-models-rows" className="h-full min-h-0">
                {rows.map((rowModels, rowIdx) => {
                  const colSize = 100 / rowModels.length;
                  return (
                    <Fragment key={rowIdx}>
                      {rowIdx > 0 && <ResizeHandle orientation="vertical" />}
                      <Panel id={`models-row-${rowIdx}`} order={rowIdx} defaultSize={rowSize} minSize={20} className="min-h-0">
                        <PanelGroup
                          direction="horizontal"
                          autoSaveId={`qt-layout-models-row-${rowIdx}`}
                          className="h-full min-h-0"
                        >
                          {rowModels.map((model, colIdx) => {
                            const hasSurf = Boolean(
                              model.surface && model.surface.length > 1 && model.surface[0]?.length > 1,
                            );
                            const ptsLen = model.points?.length ?? 0;
                            const isSynthetic =
                              model.kind === "terrain"
                                ? !hasSurf
                                : model.kind === "trajectory" || model.kind === "ribbon"
                                  ? ptsLen < 2
                                  : ptsLen === 0;

                            return (
                              <Fragment key={model.id}>
                                {colIdx > 0 && <ResizeHandle orientation="horizontal" />}
                                <Panel id={model.id} order={colIdx} defaultSize={colSize} minSize={14} className="min-h-0 min-w-0">
                                  <div className="term-panel h-full transition-colors hover:border-[#2C3E5E]">
                                    {/* Card Header */}
                                    <div className="term-header gap-1.5">
                                      <span className="min-w-0 truncate" title={model.title}>
                                        {model.title}
                                      </span>
                                      <div className="flex shrink-0 items-center gap-1.5">
                                        <ModeBadge badge={model.badge} />
                                        <span
                                          className="font-mono-num text-[9px] font-medium text-slate-400"
                                          title={
                                            isSynthetic
                                              ? "Awaiting first live run — displaying subtle CAD baseline"
                                              : `${model.count} data points`
                                          }
                                        >
                                          {model.count} PTS
                                        </span>
                                        <button
                                          type="button"
                                          onClick={() => setExpandedId(model.id)}
                                          className="rounded-[2px] border border-transparent p-0.5 text-slate-400 transition-colors hover:border-[#2C3E5E] hover:bg-[#111B2E] hover:text-[#06B6D4] cursor-pointer"
                                          title={`Expand ${model.title} fullscreen`}
                                          aria-label={`Expand ${model.title} fullscreen`}
                                        >
                                          <Maximize2 className="h-3 w-3" />
                                        </button>
                                      </div>
                                    </div>

                                    {/* 3D Interactive Canvas */}
                                    <div className="relative min-h-0 flex-1 bg-[#060B14]">
                                      {expandedModel ? (
                                        <div className="font-mono-num flex h-full w-full items-center justify-center bg-[#060B14] text-[10px] uppercase tracking-widest text-slate-600">
                                          {expandedModel.id === model.id ? "EXPANDED IN MODAL" : "PAUSED"}
                                        </div>
                                      ) : (
                                        <Model3DViewport model={model} />
                                      )}

                                      {isSynthetic && !expandedModel && (
                                        <div className="pointer-events-none absolute right-2 top-1.5 rounded-[2px] border border-[#1E3A5F]/60 bg-[#060B14]/80 px-1.5 py-0.5 font-mono-num text-[8px] uppercase tracking-widest text-slate-400">
                                          CAD Preview
                                        </div>
                                      )}
                                    </div>

                                    {/* Compact Axis Legend Strip */}
                                    <AxisLegend axes={model.axes} />
                                  </div>
                                </Panel>
                              </Fragment>
                            );
                          })}
                        </PanelGroup>
                      </Panel>
                    </Fragment>
                  );
                })}
              </PanelGroup>
            );
          })()}
        </div>
      )}

      {/* Fullscreen Interactive 3D Modal */}
      {expandedModel && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#030508]/92 p-4 backdrop-blur-sm"
          onClick={() => setExpandedId(null)}
        >
          <div
            className="term-panel h-[90vh] w-[94vw] max-w-[1600px] border-[#2C3E5E] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="term-header py-2">
              <div className="flex min-w-0 items-center gap-3">
                <span className="truncate text-xs">{expandedModel.title}</span>
                <span className="hidden truncate font-sans text-[11px] font-normal normal-case tracking-normal text-slate-400 md:inline">
                  {expandedModel.subtitle}
                </span>
              </div>
              <div className="flex shrink-0 items-center gap-2.5">
                <ModeBadge badge={expandedModel.badge} />
                <span className="font-mono-num text-[10px] text-slate-300">
                  {expandedModel.count} PTS
                </span>
                <button
                  type="button"
                  onClick={() => setExpandedId(null)}
                  className="inline-flex items-center gap-1 rounded-[2px] border border-[#2C3E5E] bg-[#0B121E] px-2 py-0.5 text-[10px] text-slate-200 transition-colors hover:border-[#EF4444]/60 hover:text-white"
                  title="Close fullscreen (Esc)"
                  aria-label="Close fullscreen modal"
                >
                  <X className="h-3.5 w-3.5" />
                  ESC
                </button>
              </div>
            </div>

            <div className="relative min-h-0 flex-1 bg-[#060B14]">
              <Model3DViewport model={expandedModel} expanded />
              <div className="pointer-events-none absolute bottom-3 left-3 rounded-[2px] border border-[#1E3A5F]/70 bg-[#060B14]/80 px-2.5 py-1 font-mono-num text-[10px] text-slate-400">
                LEFT-DRAG: ORBIT · RIGHT-DRAG: PAN · SCROLL: ZOOM
              </div>
            </div>

            <AxisLegend axes={expandedModel.axes} />
          </div>
        </div>
      )}
    </div>
  );
}
