import type { DragEvent } from "react";
import { layerConfigs } from "../data/layerConfigs";
import type { NetworkNode, Shape } from "../types";

function formatShape(shape: Shape | null): string {
  if (!shape) return "?";
  return `[${shape.join(", ")}]`;
}

const layerStyles: Record<
  string,
  { icon: string; accent: string; surface: string; badgeBg: string }
> = {
  Conv2d: {
    icon: "卷",
    accent: "#00f5ff",
    surface: "linear-gradient(135deg, rgba(0,245,255,0.18), rgba(0,102,255,0.14))",
    badgeBg: "rgba(0,245,255,0.12)",
  },
  Linear: {
    icon: "连",
    accent: "#d46bff",
    surface: "linear-gradient(135deg, rgba(191,0,255,0.18), rgba(255,0,170,0.14))",
    badgeBg: "rgba(212,107,255,0.12)",
  },
  MaxPool2d: {
    icon: "池",
    accent: "#5ee38d",
    surface: "linear-gradient(135deg, rgba(34,197,94,0.18), rgba(16,185,129,0.14))",
    badgeBg: "rgba(94,227,141,0.12)",
  },
  AdaptiveAvgPool2d: {
    icon: "均",
    accent: "#3ed7c6",
    surface: "linear-gradient(135deg, rgba(16,185,129,0.18), rgba(56,189,248,0.14))",
    badgeBg: "rgba(62,215,198,0.12)",
  },
  BatchNorm2d: {
    icon: "归",
    accent: "#ffd35d",
    surface: "linear-gradient(135deg, rgba(234,179,8,0.2), rgba(249,115,22,0.12))",
    badgeBg: "rgba(255,211,93,0.12)",
  },
  Flatten: {
    icon: "展",
    accent: "#ff7ec6",
    surface: "linear-gradient(135deg, rgba(236,72,153,0.18), rgba(244,114,182,0.12))",
    badgeBg: "rgba(255,126,198,0.12)",
  },
  Reshape: {
    icon: "形",
    accent: "#8c8cff",
    surface: "linear-gradient(135deg, rgba(99,102,241,0.18), rgba(168,85,247,0.12))",
    badgeBg: "rgba(140,140,255,0.12)",
  },
  MultiHeadAttention: {
    icon: "注",
    accent: "#ffb547",
    surface: "linear-gradient(135deg, rgba(245,158,11,0.18), rgba(251,191,36,0.12))",
    badgeBg: "rgba(255,181,71,0.12)",
  },
  ReLU: {
    icon: "激",
    accent: "#a6eb3a",
    surface: "linear-gradient(135deg, rgba(132,204,22,0.18), rgba(34,197,94,0.12))",
    badgeBg: "rgba(166,235,58,0.12)",
  },
  Dropout: {
    icon: "失",
    accent: "#b8c0d8",
    surface: "linear-gradient(135deg, rgba(148,163,184,0.18), rgba(100,116,139,0.12))",
    badgeBg: "rgba(184,192,216,0.12)",
  },
  Split: {
    icon: "分",
    accent: "#ff9b47",
    surface: "linear-gradient(135deg, rgba(249,115,22,0.18), rgba(245,158,11,0.12))",
    badgeBg: "rgba(255,155,71,0.12)",
  },
  Merge: {
    icon: "合",
    accent: "#ffa65c",
    surface: "linear-gradient(135deg, rgba(251,146,60,0.18), rgba(249,115,22,0.12))",
    badgeBg: "rgba(255,166,92,0.12)",
  },
};

interface LayerNodeProps {
  node: NetworkNode;
  index: number;
  isSelected: boolean;
  hasError: boolean;
  isDragging?: boolean;
  shiftDirection?: -1 | 0 | 1;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onDragStart?: (event: DragEvent<HTMLDivElement>) => void;
  onDragEnd?: (event: DragEvent<HTMLDivElement>) => void;
}

export default function LayerNode({
  node,
  index,
  isSelected,
  hasError,
  isDragging = false,
  shiftDirection = 0,
  onSelect,
  onDelete,
  onDragStart,
  onDragEnd,
}: LayerNodeProps) {
  const config = layerConfigs[node.type];
  const style = layerStyles[node.type] ?? layerStyles.Conv2d;
  const translateY =
    shiftDirection === -1 ? -26 : shiftDirection === 1 ? 26 : 0;

  return (
    <div
      className={`node-stack-item flex flex-col items-center ${shiftDirection === -1 ? "shift-up" : ""} ${
        shiftDirection === 1 ? "shift-down" : ""
      }`}
      style={{ transform: `translateY(${translateY}px)` }}
    >
      {index > 0 && <div className="connection-line w-0.5 h-7" />}

      <div
        draggable
        onDragStart={onDragStart}
        onDragEnd={onDragEnd}
        onClick={() => onSelect(node.id)}
        className={`node-card group relative w-72 rounded-2xl cursor-pointer border border-white/10 backdrop-blur-md ${
          isDragging ? "dragging opacity-55" : ""
        } ${hasError ? "error" : isSelected ? "selected" : ""}`}
        style={{
          background: style.surface,
          boxShadow: isSelected
            ? `0 0 0 1px ${style.accent}, 0 0 28px ${style.badgeBg}`
            : undefined,
        }}
      >
        <div className="absolute inset-0 rounded-2xl bg-[radial-gradient(circle_at_top,rgba(255,255,255,0.12),transparent_55%)] pointer-events-none" />

        <div className="px-4 py-3 relative">
          <div className="flex items-center gap-3 mb-2">
            <div
              className="w-8 h-8 rounded-xl flex items-center justify-center border text-sm font-bold"
              style={{
                color: style.accent,
                borderColor: `${style.accent}55`,
                background: style.badgeBg,
              }}
            >
              {style.icon}
            </div>

            <div className="flex-1 min-w-0">
              <div className="text-sm font-semibold text-white/90 truncate">
                {config.displayName}
              </div>
              <div className="text-xs text-white/40">第 {index + 1} 层</div>
            </div>

            <span
              className="text-gray-500 cursor-grab text-xs mr-1 opacity-40 group-hover:opacity-100 transition-opacity"
              title="拖拽重排"
            >
              排序
            </span>

            <button
              onClick={(event) => {
                event.stopPropagation();
                onDelete(node.id);
              }}
              className="w-7 h-7 rounded-full flex items-center justify-center
                         bg-red-500/14 hover:bg-red-500/30 border border-red-500/30
                         text-red-300 text-xs transition-all duration-200
                         opacity-0 group-hover:opacity-100"
              title="删除节点"
            >
              删
            </button>
          </div>

          <div className="px-3 py-2 rounded-xl bg-black/20 border border-white/5 font-mono text-xs flex items-center gap-2">
            <span className={hasError ? "text-red-300" : "text-cyan-300/80"}>
              {formatShape(node.inputShape)}
            </span>
            <span className="text-white/30">→</span>
            <span className={hasError ? "text-red-300" : "text-purple-300/80"}>
              {formatShape(node.outputShape)}
            </span>
          </div>
        </div>

        <div
          className="h-[2px] rounded-b-2xl"
          style={{
            background: `linear-gradient(90deg, transparent, ${style.accent}, transparent)`,
          }}
        />

        {hasError && (
          <div className="absolute -top-1 -right-1 w-3 h-3 rounded-full bg-red-500 animate-pulse" />
        )}

        {isSelected && !hasError && (
          <div className="absolute -top-1 -right-1 w-3 h-3 rounded-full bg-cyan-400 pulse-glow" />
        )}
      </div>
    </div>
  );
}
