import { useEffect, useMemo, useRef } from "react";
import {
  Background,
  BackgroundVariant,
  Handle,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { DagNodeData, PipelineDagResponse } from "../types";

interface PipelineDagProps {
  dag: PipelineDagResponse | null;
}

const STATUS_STYLE: Record<
  DagNodeData["status"],
  { border: string; bg: string; dot: string; text: string; badge: string }
> = {
  running: {
    border: "border-[#FACC15]",
    bg: "bg-[#FACC15]/12",
    dot: "bg-[#FACC15]",
    text: "text-[#FEF08A]",
    badge: "RUNNING",
  },
  ok: {
    border: "border-[#22C55E]/70",
    bg: "bg-[#22C55E]/10",
    dot: "bg-[#22C55E]",
    text: "text-[#86EFAC]",
    badge: "DONE",
  },
  failed: {
    border: "border-[#EF4444]",
    bg: "bg-[#EF4444]/15",
    dot: "bg-[#EF4444]",
    text: "text-[#FCA5A5]",
    badge: "FAILED",
  },
  paused: {
    border: "border-[#475569]",
    bg: "bg-[#1E293B]/40",
    dot: "bg-[#64748B]",
    text: "text-[#94A3B8]",
    badge: "PAUSED",
  },
  idle: {
    border: "border-[#1E293B]",
    bg: "bg-[#0B121E]",
    dot: "bg-[#38BDF8]",
    text: "text-[#CBD5E1]",
    badge: "IDLE",
  },
};

function StageNode({ data }: NodeProps) {
  const item = data as unknown as DagNodeData;
  const st = STATUS_STYLE[item.status] ?? STATUS_STYLE.idle;
  return (
    <div
      className={`px-2.5 py-1.5 rounded-[2px] border min-w-[148px] ${st.border} ${st.bg} ${
        item.status === "running" ? "node-running" : ""
      }`}
    >
      <Handle type="target" position={Position.Left} className="!w-1.5 !h-1.5 !bg-[#334155] !border-0" />
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10.5px] font-semibold text-[#F1F5F9] truncate">{item.label}</span>
        <span className={`w-2 h-2 rounded-full shrink-0 ${st.dot}`} />
      </div>
      <div className="flex items-center justify-between gap-2 mt-0.5 text-[8.5px]">
        <span className={`font-semibold ${st.text}`}>{st.badge}</span>
        <span className="text-[#64748B] truncate max-w-[84px]">
          {item.detail
            ? item.detail
            : item.rows != null && item.rows > 0
              ? `${item.rows} rows`
              : item.group}
        </span>
      </div>
      <Handle type="source" position={Position.Right} className="!w-1.5 !h-1.5 !bg-[#334155] !border-0" />
    </div>
  );
}

const nodeTypes = { stage: StageNode };

export function PipelineDag({ dag }: PipelineDagProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const rfInstance = useRef<ReactFlowInstance | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    let rafId = 0;
    const ro = new ResizeObserver(() => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        rfInstance.current?.fitView({ padding: 0.08, includeHiddenNodes: true, duration: 0 });
      });
    });
    ro.observe(el);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  const { nodes, edges } = useMemo(() => {
    if (!dag) return { nodes: [] as Node[], edges: [] as Edge[] };

    const statusById = new Map(dag.nodes.map((n) => [n.id, n.status]));
    const rfNodes: Node[] = dag.nodes.map((n) => ({
      id: n.id,
      type: "stage",
      position: { x: n.col * 172 + 8, y: n.row * 66 + 8 },
      data: n as unknown as Record<string, unknown>,
      draggable: false,
      selectable: false,
    }));

    const rfEdges: Edge[] = dag.edges.map((e, i) => {
      const srcStatus = statusById.get(e.source);
      const tgtStatus = statusById.get(e.target);
      const isRunning = srcStatus === "running" || tgtStatus === "running";
      const isFailed = srcStatus === "failed" || tgtStatus === "failed";
      const stroke = isFailed ? "#EF4444" : isRunning ? "#FACC15" : srcStatus === "ok" ? "#22C55E" : "#334155";
      return {
        id: `e-${i}`,
        source: e.source,
        target: e.target,
        animated: isRunning,
        style: { stroke, strokeWidth: isRunning ? 2 : 1.3, opacity: 0.85 },
      };
    });

    return { nodes: rfNodes, edges: rfEdges };
  }, [dag]);

  return (
    <div className="term-panel h-full">
      <div className="term-header">
        <span>DATA COLLECTOR &amp; ML PIPELINE FLOW</span>
        <div className="flex items-center gap-3 text-[9px] font-normal">
          <span className="flex items-center gap-1 text-[#FACC15]">
            <span className="w-2 h-2 rounded-full bg-[#FACC15]" /> RUNNING
          </span>
          <span className="flex items-center gap-1 text-[#4ADE80]">
            <span className="w-2 h-2 rounded-full bg-[#22C55E]" /> FINISHED
          </span>
          <span className="flex items-center gap-1 text-[#F87171]">
            <span className="w-2 h-2 rounded-full bg-[#EF4444]" /> FAILED
          </span>
          <span className="flex items-center gap-1 text-[#94A3B8]">
            <span className="w-2 h-2 rounded-full bg-[#64748B]" /> PAUSED
          </span>
        </div>
      </div>

      <div ref={wrapRef} className="flex-1 min-h-0 bg-[#05080F]">
        <ReactFlow
          key={dag ? `dag-${dag.nodes.length}` : "dag-empty"}
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          onInit={(inst) => {
            rfInstance.current = inst;
          }}
          fitView
          fitViewOptions={{ padding: 0.08, includeHiddenNodes: true }}
          proOptions={{ hideAttribution: true }}
          panOnDrag
          zoomOnScroll={false}
          minZoom={0.25}
          maxZoom={1.3}
        >
          <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="#162133" />
        </ReactFlow>
      </div>
    </div>
  );
}
