import { PanelResizeHandle } from "react-resizable-panels";

interface ResizeHandleProps {
  orientation?: "horizontal" | "vertical";
  className?: string;
}

/**
 * Institutional terminal drag handle: crisp 1px hairline that glows amber (#F59E0B)
 * on hover or active drag, with a comfortable grab target.
 */
export function ResizeHandle({ orientation = "horizontal", className = "" }: ResizeHandleProps) {
  const isHoriz = orientation === "horizontal";
  return (
    <PanelResizeHandle
      className={`group relative flex items-center justify-center shrink-0 transition-colors select-none outline-none ${
        isHoriz ? "w-1.5 cursor-col-resize" : "h-1.5 cursor-row-resize"
      } ${className}`}
    >
      <div
        className={`transition-colors duration-150 bg-[#1A2436] group-hover:bg-[#F59E0B] group-data-[resize-handle-active]:bg-[#FACC15] ${
          isHoriz ? "w-px h-full group-hover:w-[2px]" : "h-px w-full group-hover:h-[2px]"
        }`}
      />
      <div
        className={`absolute rounded-full bg-[#334155] group-hover:bg-[#FACC15] group-data-[resize-handle-active]:bg-[#FACC15] transition-colors ${
          isHoriz ? "w-[3px] h-6" : "h-[3px] w-6"
        }`}
      />
    </PanelResizeHandle>
  );
}
