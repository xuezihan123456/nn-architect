import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent, WheelEvent } from "react";
import type { NetworkNode, NetworkEdge, Shape } from "../types";
import {
  buildBridgeHudPanels,
  getBridgeLayerVisualMeta,
} from "../utils/bridgeVisualizer";
import { DAG_TEXT } from "../utils/uiText";

interface NetworkVisualizerProps {
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  inputShape: Shape;
  selectedNodeId: string | null;
  onSelectNode: (id: string | null) => void;
  onAddEdge: (sourceId: string, targetId: string) => void;
  onDeleteEdge: (edgeId: string) => void;
  onClearEdges: () => void;
}

interface TransformState {
  scale: number;
  tx: number;
  ty: number;
}

const MODULE_WIDTH = 120;
const MODULE_HEIGHT = 74;
const MODULE_DEPTH = 18;
const PLATFORM_CENTER_X = 780;
const PLATFORM_CENTER_Y = 470;
const STAGE_WIDTH = 1560;
const STAGE_HEIGHT = 860;

function formatShape(shape: Shape | null): string {
  if (!shape) return "?";
  return `[${shape.join(", ")}]`;
}

function getNodePosition(index: number, total: number) {
  const spread = Math.max(total - 1, 1);
  const offsetRatio = (index - spread / 2) / spread;
  const x = PLATFORM_CENTER_X + offsetRatio * 760;
  const y = 240 + Math.abs(offsetRatio) * 64;
  return { x, y };
}

function renderParticle(x1: number, y1: number, x2: number, y2: number, offset: number) {
  const t = offset / 100;
  const px = x1 + (x2 - x1) * t;
  const py = y1 + (y2 - y1) * t;

  return (
    <g>
      <circle cx={px} cy={py} r={3} fill="#5af6ff" fillOpacity={0.9}>
        <animate attributeName="fillOpacity" values="0.9;0.3;0.9" dur="1.2s" repeatCount="indefinite" />
      </circle>
      <circle cx={px} cy={py} r={8} fill="none" stroke="#5af6ff" strokeWidth={0.6} strokeOpacity={0.28}>
        <animate attributeName="r" values="5;10;5" dur="1.2s" repeatCount="indefinite" />
        <animate attributeName="strokeOpacity" values="0.28;0;0.28" dur="1.2s" repeatCount="indefinite" />
      </circle>
    </g>
  );
}

function renderBridgeModule(
  node: NetworkNode,
  position: { x: number; y: number },
  selected: boolean,
  hasError: boolean
) {
  const style = getBridgeLayerVisualMeta(node.type);
  const left = position.x - MODULE_WIDTH / 2;
  const right = position.x + MODULE_WIDTH / 2;
  const top = position.y - MODULE_HEIGHT / 2;
  const bottom = position.y + MODULE_HEIGHT / 2;
  const shellStroke = selected ? 2.4 : 1.5;

  const front = `M${left},${top} L${right},${top} L${right},${bottom} L${left},${bottom} Z`;
  const topFace = `M${left},${top} L${left + MODULE_DEPTH},${top - MODULE_DEPTH} L${right + MODULE_DEPTH},${top - MODULE_DEPTH} L${right},${top} Z`;
  const sideFace = `M${right},${top} L${right + MODULE_DEPTH},${top - MODULE_DEPTH} L${right + MODULE_DEPTH},${bottom - MODULE_DEPTH} L${right},${bottom} Z`;

  return (
    <g>
      <line
        x1={position.x}
        y1={PLATFORM_CENTER_Y - 18}
        x2={position.x}
        y2={bottom + 10}
        stroke="url(#beam-gradient)"
        strokeWidth={2.4}
        strokeOpacity={selected ? 0.95 : 0.72}
      />
      <ellipse
        cx={position.x}
        cy={PLATFORM_CENTER_Y - 18}
        rx={24}
        ry={7}
        fill={style.primary}
        fillOpacity={0.12}
        filter="url(#bridge-soft-glow)"
      />

      <g filter={selected ? "url(#bridge-focus-glow)" : "url(#bridge-soft-glow)"}>
        <path d={topFace} fill={style.primary} fillOpacity={0.1} stroke={style.primary} strokeOpacity={0.6} strokeWidth={shellStroke} />
        <path d={sideFace} fill={style.secondary} fillOpacity={0.12} stroke={style.secondary} strokeOpacity={0.42} strokeWidth={shellStroke} />
        <path d={front} fill={style.primary} fillOpacity={0.14} stroke={style.primary} strokeOpacity={0.9} strokeWidth={shellStroke} />

        <rect
          x={left + 10}
          y={top + 10}
          width={MODULE_WIDTH - 20}
          height={MODULE_HEIGHT - 20}
          rx={16}
          fill="rgba(255,255,255,0.03)"
          stroke="rgba(255,255,255,0.12)"
          strokeWidth={0.8}
        />

        <rect
          x={left + 16}
          y={top + 16}
          width={MODULE_WIDTH - 32}
          height={8}
          rx={4}
          fill={style.primary}
          fillOpacity={0.28}
        />

        <path
          d={`M${left + 18},${bottom - 16} L${right - 18},${bottom - 16}`}
          stroke={style.secondary}
          strokeOpacity={0.38}
          strokeWidth={1.2}
          strokeDasharray="8 4"
        />
      </g>

      <text
        x={position.x}
        y={top - 16}
        textAnchor="middle"
        fill={hasError ? "#ff7f7f" : "#8ea0bb"}
        fontSize={10}
        fontFamily="monospace"
      >
        {formatShape(node.outputShape)}
      </text>

      <rect
        x={position.x - 56}
        y={bottom + 18}
        width={112}
        height={30}
        rx={15}
        fill="rgba(5,10,20,0.82)"
        stroke={style.primary}
        strokeOpacity={0.24}
      />
      <text
        x={position.x}
        y={bottom + 37}
        textAnchor="middle"
        fill={hasError ? "#ff7f7f" : style.primary}
        fontSize={11}
        fontWeight="700"
      >
        {style.label}
      </text>

      {hasError && (
        <g>
          <circle cx={right + 14} cy={top + 6} r={8} fill="#ff4b4b" />
          <text x={right + 14} y={top + 10} textAnchor="middle" fill="#fff" fontSize={10} fontWeight="bold">
            !
          </text>
        </g>
      )}
    </g>
  );
}

function renderModuleCore(node: NetworkNode, position: { x: number; y: number }) {
  const style = getBridgeLayerVisualMeta(node.type);

  switch (node.type) {
    case "Conv2d":
    case "ConvTranspose2d":
    case "Conv1d":
    case "ConvTranspose1d":
    case "DepthwiseConv2d":
    case "SeparableConv2d":
      return (
        <g>
          {[0, 1, 2].map((row) => (
            <line
              key={`conv-row-${row}`}
              x1={position.x - 26}
              y1={position.y - 14 + row * 14}
              x2={position.x + 26}
              y2={position.y - 14 + row * 14}
              stroke={style.primary}
              strokeOpacity={0.24}
              strokeWidth={1}
            />
          ))}
          {[0, 1, 2].map((column) => (
            <line
              key={`conv-col-${column}`}
              x1={position.x - 26 + column * 18}
              y1={position.y - 18}
              x2={position.x - 26 + column * 18}
              y2={position.y + 18}
              stroke={style.primary}
              strokeOpacity={0.24}
              strokeWidth={1}
            />
          ))}
        </g>
      );
    case "Linear":
    case "Embedding":
    case "LSTM":
    case "GRU":
    case "RNN":
      return (
        <g>
          {Array.from({ length: 5 }).map((_, index) => (
            <circle
              key={index}
              cx={position.x}
              cy={position.y - 20 + index * 10}
              r={3.8}
              fill={style.primary}
              fillOpacity={0.78}
            />
          ))}
        </g>
      );
    case "MultiHeadAttention":
      return (
        <g>
          {[-24, -8, 8, 24].map((offset) => (
            <g key={offset}>
              <line
                x1={position.x}
                y1={position.y - 14}
                x2={position.x + offset / 1.8}
                y2={position.y + 12}
                stroke={style.primary}
                strokeOpacity={0.45}
                strokeWidth={1.2}
              />
              <rect
                x={position.x + offset - 7}
                y={position.y + 8}
                width={14}
                height={10}
                rx={4}
                fill={style.secondary}
                fillOpacity={0.32}
                stroke={style.secondary}
                strokeOpacity={0.5}
              />
            </g>
          ))}
        </g>
      );
    case "BatchNorm2d":
    case "GroupNorm":
    case "LayerNorm":
      return (
        <path
          d={`M${position.x - 18},${position.y + 10} Q${position.x},${position.y - 18} ${position.x + 18},${position.y + 10}`}
          fill="none"
          stroke={style.primary}
          strokeOpacity={0.85}
          strokeWidth={1.6}
        />
      );
    case "MaxPool2d":
    case "AvgPool2d":
    case "AdaptiveAvgPool2d":
    case "GlobalAvgPool2d":
      return (
        <path
          d={`M${position.x - 16},${position.y - 6} L${position.x},${position.y + 12} L${position.x + 16},${position.y - 6}`}
          fill="none"
          stroke={style.primary}
          strokeOpacity={0.9}
          strokeWidth={2}
        />
      );
    case "Flatten":
      return (
        <g>
          <line x1={position.x - 22} y1={position.y} x2={position.x + 16} y2={position.y} stroke={style.primary} strokeOpacity={0.75} strokeWidth={1.6} />
          <rect x={position.x + 12} y={position.y - 8} width={16} height={16} rx={7} fill={style.secondary} fillOpacity={0.35} />
        </g>
      );
    case "Reshape":
      return (
        <g>
          <line x1={position.x - 16} y1={position.y} x2={position.x + 10} y2={position.y} stroke={style.primary} strokeOpacity={0.8} strokeWidth={1.8} />
          <polygon points={`${position.x + 8},${position.y - 4} ${position.x + 16},${position.y} ${position.x + 8},${position.y + 4}`} fill={style.primary} />
        </g>
      );
    case "ReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
      return (
        <polyline
          points={`${position.x - 18},${position.y + 8} ${position.x - 2},${position.y + 8} ${position.x + 16},${position.y - 12}`}
          fill="none"
          stroke={style.primary}
          strokeOpacity={0.88}
          strokeWidth={2}
        />
      );
    case "Dropout":
    case "PositionalEncoding":
      return (
        <g>
          <circle cx={position.x} cy={position.y} r={18} fill="transparent" stroke={style.primary} strokeOpacity={0.72} strokeWidth={1.4} strokeDasharray="6 4" />
          <line x1={position.x - 8} y1={position.y - 8} x2={position.x + 8} y2={position.y + 8} stroke={style.primary} strokeOpacity={0.7} strokeWidth={1.4} />
          <line x1={position.x + 8} y1={position.y - 8} x2={position.x - 8} y2={position.y + 8} stroke={style.primary} strokeOpacity={0.7} strokeWidth={1.4} />
        </g>
      );
    case "Split":
      return (
        <path
          d={`M${position.x},${position.y - 12} L${position.x - 12},${position.y + 12} M${position.x},${position.y - 12} L${position.x + 12},${position.y + 12}`}
          fill="none"
          stroke={style.primary}
          strokeOpacity={0.82}
          strokeWidth={2}
        />
      );
    case "Merge":
    case "ResidualAdd":
      return (
        <path
          d={`M${position.x - 12},${position.y - 10} L${position.x},${position.y + 12} M${position.x + 12},${position.y - 10} L${position.x},${position.y + 12}`}
          fill="none"
          stroke={style.primary}
          strokeOpacity={0.82}
          strokeWidth={2}
        />
      );
  }
}

export default function NetworkVisualizer({
  nodes,
  edges,
  inputShape,
  selectedNodeId,
  onSelectNode,
  onAddEdge,
  onDeleteEdge,
  onClearEdges,
}: NetworkVisualizerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [transform, setTransform] = useState<TransformState>({
    scale: 1,
    tx: 0,
    ty: 0,
  });
  const [isPanning, setIsPanning] = useState(false);
  const [particleOffset, setParticleOffset] = useState(0);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [edgeMode, setEdgeMode] = useState(false);
  const [edgeSource, setEdgeSource] = useState<string | null>(null);
  const panStart = useRef({ x: 0, y: 0, tx: 0, ty: 0 });

  const selectedOrHoveredNodeId = hoveredNodeId ?? selectedNodeId;
  const hudPanels = useMemo(
    () =>
      buildBridgeHudPanels({
        nodes,
        inputShape,
        selectedNodeId: selectedOrHoveredNodeId,
        scale: transform.scale,
      }),
    [inputShape, nodes, selectedOrHoveredNodeId, transform.scale]
  );

  const nodePositions = useMemo(
    () => nodes.map((_, index) => getNodePosition(index, nodes.length)),
    [nodes]
  );

  const handleWheel = useCallback((event: WheelEvent<SVGSVGElement>) => {
    event.preventDefault();
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;

    const mouseX = event.clientX - rect.left;
    const mouseY = event.clientY - rect.top;
    const direction = event.deltaY < 0 ? 1 : -1;
    const factor = 1 + direction * 0.1;

    setTransform((previous) => {
      const nextScale = Math.max(0.4, Math.min(2.4, previous.scale * factor));
      const ratio = nextScale / previous.scale;
      return {
        scale: nextScale,
        tx: mouseX - ratio * (mouseX - previous.tx),
        ty: mouseY - ratio * (mouseY - previous.ty),
      };
    });
  }, []);

  const handleMouseDown = useCallback(
    (event: MouseEvent<SVGSVGElement>) => {
      if (event.button !== 0) return;
      const target = event.target as SVGElement;
      if (target.dataset.interactive) return;
      setIsPanning(true);
      panStart.current = {
        x: event.clientX,
        y: event.clientY,
        tx: transform.tx,
        ty: transform.ty,
      };
    },
    [transform.tx, transform.ty]
  );

  const handleMouseMove = useCallback(
    (event: MouseEvent<SVGSVGElement>) => {
      if (!isPanning) return;
      const dx = event.clientX - panStart.current.x;
      const dy = event.clientY - panStart.current.y;
      setTransform((previous) => ({
        ...previous,
        tx: panStart.current.tx + dx,
        ty: panStart.current.ty + dy,
      }));
    },
    [isPanning]
  );

  const handleMouseUp = useCallback(() => {
    setIsPanning(false);
  }, []);

  useEffect(() => {
    const handleGlobalUp = () => setIsPanning(false);
    window.addEventListener("mouseup", handleGlobalUp);
    return () => window.removeEventListener("mouseup", handleGlobalUp);
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setEdgeMode(false);
        setEdgeSource(null);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  const handleNodeClickInEdgeMode = useCallback(
    (nodeId: string) => {
      if (!edgeMode) {
        onSelectNode(nodeId);
        return;
      }
      if (!edgeSource) {
        setEdgeSource(nodeId);
      } else if (edgeSource !== nodeId) {
        onAddEdge(edgeSource, nodeId);
        setEdgeSource(null);
        setEdgeMode(false);
      }
    },
    [edgeMode, edgeSource, onAddEdge, onSelectNode]
  );

  useEffect(() => {
    let frame = 0;
    const animate = () => {
      setParticleOffset((previous) => (previous + 1) % 100);
      frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, []);

  const selectedNodeIndex = nodes.findIndex((node) => node.id === selectedOrHoveredNodeId);
  const currentNode = nodes.find((node) => node.id === selectedOrHoveredNodeId) ?? null;

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full overflow-hidden bg-[radial-gradient(circle_at_top,rgba(18,34,56,0.9),rgba(7,9,16,1)_58%)]"
      style={{ cursor: isPanning ? "grabbing" : "grab" }}
    >
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_0%,rgba(90,246,255,0.18),transparent_42%),radial-gradient(circle_at_50%_100%,rgba(191,0,255,0.08),transparent_34%)] pointer-events-none" />
      <div className="absolute inset-x-0 top-0 h-24 bg-gradient-to-b from-cyan-500/10 to-transparent pointer-events-none" />

      <div className="absolute left-6 top-6 w-80 glass border border-cyan-500/20 rounded-2xl p-4 z-10">
        <div className="text-[11px] uppercase tracking-[0.22em] text-cyan-300 mb-3">舰桥概览</div>
        {hudPanels[0].rows.map(([label, value]) => (
          <div key={label} className="flex items-center justify-between py-1.5 border-b border-white/5 last:border-b-0">
            <span className="text-xs text-gray-400">{label}</span>
            <span className="text-xs font-mono text-cyan-200">{value}</span>
          </div>
        ))}
      </div>

      <div className="absolute right-6 top-6 w-88 glass border border-purple-500/20 rounded-2xl p-4 z-10">
        <div className="text-[11px] uppercase tracking-[0.22em] text-purple-300 mb-3">当前层详情</div>
        {hudPanels[1].rows.map(([label, value]) => (
          <div key={label} className="py-1.5 border-b border-white/5 last:border-b-0">
            <div className="text-[11px] text-gray-500 mb-0.5">{label}</div>
            <div className="text-xs text-gray-200 break-words">{value}</div>
          </div>
        ))}
      </div>

      <div className="absolute left-6 bottom-6 w-96 glass border border-cyan-500/20 rounded-2xl p-4 z-10">
        <div className="text-[11px] uppercase tracking-[0.22em] text-cyan-300 mb-3">形状流转</div>
        {hudPanels[2].rows.map(([label, value]) => (
          <div key={label} className="flex items-center justify-between py-2 border-b border-white/5 last:border-b-0">
            <span className="text-xs text-gray-400">{label}</span>
            <span className="text-xs font-mono text-cyan-100">{value}</span>
          </div>
        ))}
      </div>

      <div className="absolute right-6 bottom-6 w-72 glass border border-purple-500/20 rounded-2xl p-4 z-10">
        <div className="text-[11px] uppercase tracking-[0.22em] text-purple-300 mb-3">系统状态</div>
        {hudPanels[3].rows.map(([label, value]) => (
          <div key={label} className="flex items-center justify-between py-2 border-b border-white/5 last:border-b-0">
            <span className="text-xs text-gray-400">{label}</span>
            <span className="text-xs text-purple-100">{value}</span>
          </div>
        ))}
        <div className="mt-3 flex items-center gap-2">
          <button
            onClick={() => { setEdgeMode(!edgeMode); setEdgeSource(null); }}
            className={`px-3 py-2 text-xs font-medium rounded-lg transition-all flex items-center gap-1.5 ${
              edgeMode
                ? "bg-cyan-500/30 text-cyan-200 border border-cyan-400/40 shadow-[0_0_10px_rgba(0,245,255,0.2)]"
                : "glass-dark text-gray-400 hover:text-gray-200"
            }`}
          >
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 11l5-5m0 0l5 5m-5-5v12" />
            </svg>
            {edgeMode ? DAG_TEXT.edgeModeExit : DAG_TEXT.edgeMode}
          </button>
          {edges.length > 0 && (
            <button
              onClick={onClearEdges}
              className="px-2 py-2 text-xs text-red-400 hover:text-red-300 hover:bg-red-500/10 rounded-lg transition-all"
              title="清除所有连线"
            >
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          )}
        </div>
        {edgeMode && (
          <p className="text-xs text-cyan-400/70 mt-2">
            {edgeSource ? DAG_TEXT.selectTarget : DAG_TEXT.selectSource}
          </p>
        )}
        <div className="text-xs text-gray-500 mt-1">
          {DAG_TEXT.edgeCount}: {edges.length}
        </div>
      </div>

      <svg
        className="absolute inset-0 w-full h-full"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onClick={(event) => {
          const target = event.target as SVGElement;
          if (!target.dataset.interactive) {
            onSelectNode(null);
          }
        }}
      >
        <defs>
          <pattern id="bridge-grid" x="0" y="0" width="72" height="72" patternUnits="userSpaceOnUse">
            <path d="M 72 0 L 0 0 0 72" fill="none" stroke="rgba(90,246,255,0.05)" strokeWidth="0.9" />
          </pattern>
          <linearGradient id="beam-gradient" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#5af6ff" stopOpacity="0.92" />
            <stop offset="100%" stopColor="#b046ff" stopOpacity="0.1" />
          </linearGradient>
          <linearGradient id="data-link-gradient" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#5af6ff" stopOpacity="0.12" />
            <stop offset="50%" stopColor="#ff73ea" stopOpacity="0.86" />
            <stop offset="100%" stopColor="#5af6ff" stopOpacity="0.12" />
          </linearGradient>
          <filter id="bridge-soft-glow" x="-80%" y="-80%" width="260%" height="260%">
            <feGaussianBlur in="SourceGraphic" stdDeviation="4.6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <filter id="bridge-focus-glow" x="-120%" y="-120%" width="340%" height="340%">
            <feGaussianBlur in="SourceGraphic" stdDeviation="9" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <g transform={`translate(${transform.tx},${transform.ty}) scale(${transform.scale})`}>
          <rect width={STAGE_WIDTH} height={STAGE_HEIGHT} fill="url(#bridge-grid)" opacity={0.55} />

          <ellipse
            cx={PLATFORM_CENTER_X}
            cy={PLATFORM_CENTER_Y + 52}
            rx={430}
            ry={64}
            fill="rgba(7,12,22,0.9)"
            stroke="rgba(90,246,255,0.1)"
            strokeWidth={1.3}
          />
          <ellipse
            cx={PLATFORM_CENTER_X}
            cy={PLATFORM_CENTER_Y + 32}
            rx={372}
            ry={46}
            fill="rgba(90,246,255,0.05)"
            stroke="rgba(90,246,255,0.22)"
            strokeWidth={1.2}
          />
          <ellipse
            cx={PLATFORM_CENTER_X}
            cy={PLATFORM_CENTER_Y + 18}
            rx={320}
            ry={28}
            fill="rgba(191,0,255,0.03)"
            stroke="rgba(191,0,255,0.2)"
            strokeWidth={1.1}
          />
          <ellipse
            cx={PLATFORM_CENTER_X}
            cy={PLATFORM_CENTER_Y}
            rx={274}
            ry={14}
            fill="rgba(255,255,255,0.02)"
            stroke="rgba(90,246,255,0.28)"
            strokeWidth={1}
          />

          {Array.from({ length: 18 }).map((_, index) => {
            const angle = (Math.PI * 2 * index) / 18;
            const innerX = PLATFORM_CENTER_X + Math.cos(angle) * 292;
            const innerY = PLATFORM_CENTER_Y + 10 + Math.sin(angle) * 15;
            const outerX = PLATFORM_CENTER_X + Math.cos(angle) * 312;
            const outerY = PLATFORM_CENTER_Y + 16 + Math.sin(angle) * 22;

            return (
              <line
                key={`tick-${index}`}
                x1={innerX}
                y1={innerY}
                x2={outerX}
                y2={outerY}
                stroke="rgba(90,246,255,0.18)"
                strokeWidth={1}
              />
            );
          })}

          <path
            d={`M${PLATFORM_CENTER_X - 520},${PLATFORM_CENTER_Y + 90} Q${PLATFORM_CENTER_X},${PLATFORM_CENTER_Y - 60} ${PLATFORM_CENTER_X + 520},${PLATFORM_CENTER_Y + 90}`}
            fill="none"
            stroke="rgba(255,255,255,0.04)"
            strokeWidth={1}
          />

          {nodes.length > 0 && (
            <g>
              <rect
                x={90}
                y={244}
                width={112}
                height={42}
                rx={21}
                fill="rgba(90,246,255,0.08)"
                stroke="rgba(90,246,255,0.35)"
              />
              <text x={146} y={262} textAnchor="middle" fill="#5af6ff" fontSize={12} fontWeight="bold">
                输入张量
              </text>
              <text x={146} y={278} textAnchor="middle" fill="#5af6ff" fontSize={10} fontFamily="monospace" opacity={0.75}>
                {formatShape(inputShape)}
              </text>
            </g>
          )}

          {nodePositions.map((position, index) => {
            const next = nodePositions[index + 1];
            if (!next) return null;

            const startX = position.x + MODULE_WIDTH / 2 + MODULE_DEPTH;
            const endX = next.x - MODULE_WIDTH / 2;
            const curveHeight = Math.min(position.y, next.y) - 42;

            return (
              <g key={`link-${index}`}>
                <path
                  d={`M${startX},${position.y} C${startX + 40},${curveHeight} ${endX - 40},${curveHeight} ${endX},${next.y}`}
                  fill="none"
                  stroke="url(#data-link-gradient)"
                  strokeWidth={2.2}
                  strokeLinecap="round"
                />
                {renderParticle(startX, position.y, endX, next.y, (particleOffset + index * 18) % 100)}
              </g>
            );
          })}

          {nodes.length > 0 && (
            <>
              <path
                d={`M202,264 C252,214 ${getNodePosition(0, nodes.length).x - MODULE_WIDTH / 2 - 50},${getNodePosition(0, nodes.length).y - 36} ${getNodePosition(0, nodes.length).x - MODULE_WIDTH / 2},${getNodePosition(0, nodes.length).y}`}
                fill="none"
                stroke="url(#data-link-gradient)"
                strokeWidth={2}
                strokeLinecap="round"
              />
              {renderParticle(202, 264, getNodePosition(0, nodes.length).x - MODULE_WIDTH / 2, getNodePosition(0, nodes.length).y, particleOffset)}
            </>
          )}

          {edges.map((edge) => {
            const srcIdx = nodes.findIndex((n) => n.id === edge.sourceId);
            const tgtIdx = nodes.findIndex((n) => n.id === edge.targetId);
            if (srcIdx < 0 || tgtIdx < 0) return null;
            const srcPos = nodePositions[srcIdx];
            const tgtPos = nodePositions[tgtIdx];
            const srcBottom = srcPos.y + MODULE_HEIGHT / 2 + 8;
            const tgtTop = tgtPos.y - MODULE_HEIGHT / 2 - 8;
            const midX = (srcPos.x + tgtPos.x) / 2;
            const midY = (srcBottom + tgtTop) / 2;
            const curveOffset = Math.abs(srcPos.x - tgtPos.x) * 0.3 + 40;
            const hasError = nodes[srcIdx]?.outputShape === null;

            return (
              <g key={edge.id}>
                <path
                  d={`M${srcPos.x},${srcBottom} C${srcPos.x},${srcBottom + curveOffset} ${tgtPos.x},${tgtTop - curveOffset} ${tgtPos.x},${tgtTop}`}
                  fill="none"
                  stroke={hasError ? "#ff4b4b" : "#5af6ff"}
                  strokeOpacity={0.6}
                  strokeWidth={1.8}
                  strokeDasharray={hasError ? "6 3" : "none"}
                />
                <circle cx={midX} cy={midY} r={5} fill="#1a1a2e" stroke={hasError ? "#ff4b4b" : "#5af6ff"} strokeWidth={1} />
                <g
                  style={{ cursor: "pointer" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteEdge(edge.id);
                  }}
                >
                  <circle cx={midX + 16} cy={midY - 14} r={9} fill="rgba(255,75,75,0.15)" stroke="#ff4b4b" strokeWidth={0.8} />
                  <text x={midX + 16} y={midY - 10} textAnchor="middle" fill="#ff4b4b" fontSize={10} fontWeight="bold">×</text>
                </g>
              </g>
            );
          })}

          {nodes.map((node, index) => {
            const position = nodePositions[index];
            const isSelected = node.id === selectedOrHoveredNodeId;
            const hasError = node.outputShape === null && node.inputShape !== null;

            return (
              <g
                key={node.id}
                data-interactive="true"
                style={{ cursor: edgeMode ? "crosshair" : "pointer" }}
                onClick={(event) => {
                  event.stopPropagation();
                  handleNodeClickInEdgeMode(node.id);
                }}
                onMouseEnter={() => setHoveredNodeId(node.id)}
                onMouseLeave={() => setHoveredNodeId(null)}
              >
                {renderBridgeModule(node, position, isSelected, hasError)}
                <g filter={isSelected ? "url(#bridge-focus-glow)" : undefined}>
                  {renderModuleCore(node, position)}
                </g>
              </g>
            );
          })}

          {nodes.length > 0 && (() => {
            const last = nodePositions[nodes.length - 1];
            const startX = last.x + MODULE_WIDTH / 2 + MODULE_DEPTH;
            const endX = startX + 112;

            return (
              <g>
                <path
                  d={`M${startX},${last.y} C${startX + 50},${last.y - 44} ${endX - 40},220 ${endX},264`}
                  fill="none"
                  stroke="url(#data-link-gradient)"
                  strokeWidth={2}
                  strokeLinecap="round"
                />
                {renderParticle(startX, last.y, endX, 264, (particleOffset + nodes.length * 18) % 100)}
                <rect
                  x={endX + 8}
                  y={244}
                  width={112}
                  height={42}
                  rx={21}
                  fill="rgba(210,107,255,0.08)"
                  stroke="rgba(210,107,255,0.35)"
                />
                <text x={endX + 64} y={262} textAnchor="middle" fill="#d26bff" fontSize={12} fontWeight="bold">
                  输出张量
                </text>
                <text x={endX + 64} y={278} textAnchor="middle" fill="#d26bff" fontSize={10} fontFamily="monospace" opacity={0.75}>
                  {formatShape(nodes[nodes.length - 1].outputShape)}
                </text>
              </g>
            );
          })()}

          {selectedNodeIndex >= 0 && currentNode && (
            <g>
              <path
                d={`M${nodePositions[selectedNodeIndex].x},${nodePositions[selectedNodeIndex].y - 54} C${nodePositions[selectedNodeIndex].x},170 1190,118 1272,118`}
                fill="none"
                stroke={getBridgeLayerVisualMeta(currentNode.type).primary}
                strokeOpacity={0.22}
                strokeWidth={1.4}
                strokeDasharray="6 6"
              />
            </g>
          )}

          {nodes.length === 0 && (
            <g>
              <ellipse
                cx={PLATFORM_CENTER_X}
                cy={PLATFORM_CENTER_Y + 28}
                rx={330}
                ry={44}
                fill="rgba(90,246,255,0.04)"
                stroke="rgba(90,246,255,0.16)"
              />
              <text x={PLATFORM_CENTER_X} y={PLATFORM_CENTER_Y - 20} textAnchor="middle" fill="#6f84a7" fontSize={20}>
                舰桥主投影台待命中
              </text>
              <text x={PLATFORM_CENTER_X} y={PLATFORM_CENTER_Y + 10} textAnchor="middle" fill="#475771" fontSize={12}>
                先在列表视图中添加层，主投影与 HUD 将自动联动展开
              </text>
            </g>
          )}
        </g>
      </svg>

      <div className="absolute top-4 left-4 w-10 h-10 border-l-2 border-t-2 border-cyan-500/22 pointer-events-none" />
      <div className="absolute top-4 right-4 w-10 h-10 border-r-2 border-t-2 border-cyan-500/22 pointer-events-none" />
      <div className="absolute bottom-4 left-4 w-10 h-10 border-l-2 border-b-2 border-purple-500/22 pointer-events-none" />
      <div className="absolute bottom-4 right-4 w-10 h-10 border-r-2 border-b-2 border-purple-500/22 pointer-events-none" />
    </div>
  );
}
