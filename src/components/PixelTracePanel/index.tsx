import { useMemo, useState } from "react";
import {
  traceInputPixelToOutputRange,
  traceOutputPixelToInputRect,
  type PixelRect,
  type PixelTraceGraph,
} from "../../analysis/pixel-trace";
import type { NetworkGraph } from "../../types";

interface PixelTracePanelProps {
  graph: NetworkGraph;
  initialLayerId?: string | null;
}

interface TraceViewModel {
  trace: ReturnType<typeof traceOutputPixelToInputRect> | null;
  reverse: ReturnType<typeof traceInputPixelToOutputRange> | null;
  error: string | null;
}

export function PixelTracePanel({ graph, initialLayerId }: PixelTracePanelProps) {
  const [layerId, setLayerId] = useState(initialLayerId ?? graph.nodes[0]?.id ?? "");
  const [x, setX] = useState(0);
  const [y, setY] = useState(0);

  const preferredLayerId =
    initialLayerId && graph.nodes.some((node) => node.id === initialLayerId)
      ? initialLayerId
      : graph.nodes[0]?.id ?? "";
  const effectiveLayerId = graph.nodes.some((node) => node.id === layerId)
    ? layerId
    : preferredLayerId;
  const selectedNode = graph.nodes.find((node) => node.id === effectiveLayerId) ?? graph.nodes[0] ?? null;
  const outputSize = getSpatialSize(selectedNode?.outputShape);
  const maxX = Math.max(0, (outputSize?.width ?? 1) - 1);
  const maxY = Math.max(0, (outputSize?.height ?? 1) - 1);
  const effectiveX = clamp(x, 0, maxX);
  const effectiveY = clamp(y, 0, maxY);

  const traceModel = useMemo<TraceViewModel>(() => {
    if (!selectedNode) {
      return { trace: null, reverse: null, error: "当前网络没有可溯源层。" };
    }

    try {
      const traceGraph = graph as unknown as PixelTraceGraph;
      const trace = traceOutputPixelToInputRect(traceGraph, selectedNode.id, {
        x: effectiveX,
        y: effectiveY,
      });
      const center = {
        x: Math.floor((trace.inputRect.xStart + trace.inputRect.xEnd) / 2),
        y: Math.floor((trace.inputRect.yStart + trace.inputRect.yEnd) / 2),
      };
      const reverse = traceInputPixelToOutputRange(traceGraph, selectedNode.id, center);
      return { trace, reverse, error: null };
    } catch (error) {
      return {
        trace: null,
        reverse: null,
        error: error instanceof Error ? error.message : "像素溯源计算失败。",
      };
    }
  }, [effectiveX, effectiveY, graph, selectedNode]);

  return (
    <aside className="rounded-lg border border-cyan-500/20 bg-[#07111f]/95 p-4 text-gray-100 shadow-2xl shadow-cyan-950/30">
      <div className="mb-4 flex items-start justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold tracking-[0.16em] text-cyan-200">
            PIXEL TRACE
          </h2>
          <p className="mt-1 text-xs text-gray-400">
            输出坐标反推到输入图上的感受野矩形。
          </p>
        </div>
        <div className="rounded border border-cyan-500/20 bg-cyan-500/10 px-2 py-1 text-[11px] text-cyan-200">
          MVP
        </div>
      </div>

      <div className="grid gap-3 md:grid-cols-[1.1fr_0.9fr]">
        <section className="space-y-3">
          <label className="block text-xs text-gray-400">
            目标层
            <select
              value={selectedNode?.id ?? ""}
              onChange={(event) => {
                setLayerId(event.target.value);
                setX(0);
                setY(0);
              }}
              className="mt-1 w-full rounded border border-white/10 bg-black/30 px-3 py-2 text-sm text-gray-100 outline-none focus:border-cyan-400"
            >
              {graph.nodes.map((node, index) => (
                <option key={node.id} value={node.id}>
                  {index + 1}. {node.type} ({node.id})
                </option>
              ))}
            </select>
          </label>

          <div className="grid grid-cols-2 gap-3">
            <NumberInput
              label="输出 X"
              value={effectiveX}
              max={maxX}
              onChange={setX}
            />
            <NumberInput
              label="输出 Y"
              value={effectiveY}
              max={maxY}
              onChange={setY}
            />
          </div>

          <div className="rounded border border-white/10 bg-black/25 p-3">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="text-gray-400">目标输出尺寸</span>
              <span className="font-mono text-cyan-200">
                {outputSize ? `${outputSize.width} x ${outputSize.height}` : "未知"}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-gray-400">输入尺寸</span>
              <span className="font-mono text-cyan-200">
                {formatSpatialShape(graph.inputShape)}
              </span>
            </div>
          </div>

          {traceModel.trace && (
            <TraceStats
              rect={traceModel.trace.inputRect}
              effectiveStride={traceModel.trace.effectiveStride}
              receptiveField={traceModel.trace.receptiveField}
              reverseRange={traceModel.reverse?.outputRange ?? null}
            />
          )}

          {traceModel.error && (
            <div className="rounded border border-red-400/30 bg-red-500/10 p-3 text-xs text-red-200">
              {traceModel.error}
            </div>
          )}
        </section>

        <section className="space-y-3">
          <InputGridPreview
            inputShape={graph.inputShape}
            rect={traceModel.trace?.inputRect ?? null}
          />

          <div className="rounded border border-white/10 bg-black/25 p-3">
            <div className="mb-2 text-xs font-semibold text-gray-200">当前限制</div>
            <ul className="space-y-1 text-xs text-gray-400">
              {(traceModel.trace?.limitations ?? [
                "非空间层按 pass-through 处理。",
                "暂不建模 dilation、resize、attention 与动态 padding。",
              ]).map((item) => (
                <li key={item}>- {translateLimitation(item)}</li>
              ))}
            </ul>
          </div>
        </section>
      </div>
    </aside>
  );
}

function NumberInput({
  label,
  value,
  max,
  onChange,
}: {
  label: string;
  value: number;
  max: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block text-xs text-gray-400">
      {label}
      <input
        type="number"
        min={0}
        max={max}
        value={value}
        onChange={(event) => onChange(clamp(Number(event.target.value), 0, max))}
        className="mt-1 w-full rounded border border-white/10 bg-black/30 px-3 py-2 font-mono text-sm text-gray-100 outline-none focus:border-cyan-400"
      />
      <span className="mt-1 block text-[11px] text-gray-500">0 - {max}</span>
    </label>
  );
}

function TraceStats({
  rect,
  effectiveStride,
  receptiveField,
  reverseRange,
}: {
  rect: PixelRect;
  effectiveStride: { x: number; y: number };
  receptiveField: { width: number; height: number };
  reverseRange: PixelRect | null;
}) {
  return (
    <div className="grid gap-2 rounded border border-white/10 bg-black/25 p-3 text-xs">
      <StatRow label="输入 X 范围" value={`${rect.xStart} - ${rect.xEnd}`} />
      <StatRow label="输入 Y 范围" value={`${rect.yStart} - ${rect.yEnd}`} />
      <StatRow label="感受野大小" value={`${receptiveField.width} x ${receptiveField.height}`} />
      <StatRow label="有效步幅" value={`${effectiveStride.x} x ${effectiveStride.y}`} />
      {reverseRange && (
        <StatRow
          label="中心像素影响输出"
          value={`X ${reverseRange.xStart}-${reverseRange.xEnd}, Y ${reverseRange.yStart}-${reverseRange.yEnd}`}
        />
      )}
    </div>
  );
}

function StatRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-gray-400">{label}</span>
      <span className="font-mono text-cyan-100">{value}</span>
    </div>
  );
}

function InputGridPreview({
  inputShape,
  rect,
}: {
  inputShape: number[];
  rect: PixelRect | null;
}) {
  const spatial = getSpatialSize(inputShape);
  const cols = 12;
  const rows = 12;

  return (
    <div className="rounded border border-white/10 bg-black/25 p-3">
      <div className="mb-3 flex items-center justify-between text-xs">
        <span className="text-gray-300">输入网格预览</span>
        <span className="font-mono text-gray-500">{spatial ? `${spatial.width} x ${spatial.height}` : "未知"}</span>
      </div>
      <div
        className="grid aspect-square overflow-hidden rounded border border-cyan-500/20 bg-slate-950"
        style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: rows * cols }, (_, index) => {
          const col = index % cols;
          const row = Math.floor(index / cols);
          const highlighted = spatial && rect ? intersectsCell(rect, spatial, col, row, cols, rows) : false;
          return (
            <div
              key={index}
              className={`min-h-0 border border-white/[0.04] ${
                highlighted ? "bg-cyan-400/70 shadow-[0_0_12px_rgba(34,211,238,0.35)]" : "bg-white/[0.03]"
              }`}
            />
          );
        })}
      </div>
      <div className="mt-2 flex items-center gap-2 text-[11px] text-gray-500">
        <span className="inline-block h-2.5 w-2.5 rounded-sm bg-cyan-400/70" />
        高亮区域为输入感受野的近似遮罩
      </div>
    </div>
  );
}

function intersectsCell(
  rect: PixelRect,
  spatial: { width: number; height: number },
  col: number,
  row: number,
  cols: number,
  rows: number
): boolean {
  const xStart = Math.floor((col * spatial.width) / cols);
  const xEnd = Math.max(xStart, Math.floor(((col + 1) * spatial.width) / cols) - 1);
  const yStart = Math.floor((row * spatial.height) / rows);
  const yEnd = Math.max(yStart, Math.floor(((row + 1) * spatial.height) / rows) - 1);

  return rect.xStart <= xEnd && rect.xEnd >= xStart && rect.yStart <= yEnd && rect.yEnd >= yStart;
}

function getSpatialSize(shape: number[] | null | undefined): { width: number; height: number } | null {
  if (!shape || shape.length < 2) return null;
  const height = shape[shape.length - 2];
  const width = shape[shape.length - 1];
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

function formatSpatialShape(shape: number[]): string {
  const spatial = getSpatialSize(shape);
  return spatial ? `${spatial.width} x ${spatial.height}` : "未知";
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, Math.trunc(value)));
}

function translateLimitation(value: string): string {
  if (value.includes("Non-spatial")) return "非空间层按 pass-through 处理。";
  if (value.includes("Dilation")) return "暂不建模 dilation、resize、attention 与动态 padding。";
  if (value.includes("DAG")) return "DAG 分支只沿目标层第一条上游路径计算。";
  return value;
}

export default PixelTracePanel;
