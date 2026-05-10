export interface PixelTraceNode {
  id: string;
  type: string;
  params?: unknown;
  inputShape?: number[] | null;
  outputShape?: number[] | null;
}

export interface PixelTraceEdge {
  id?: string;
  sourceId: string;
  targetId: string;
}

export interface PixelTraceGraph {
  nodes: PixelTraceNode[];
  edges?: PixelTraceEdge[];
  inputShape: number[];
}

export interface PixelCoord {
  x: number;
  y: number;
}

export interface PixelRect {
  xStart: number;
  xEnd: number;
  yStart: number;
  yEnd: number;
}

export interface PixelTraceStep {
  layerId: string;
  layerType: string;
  mode: "spatial-window" | "pass-through";
  rect: PixelRect;
}

export interface OutputToInputTrace {
  targetLayerId: string;
  targetOutput: PixelCoord;
  inputRect: PixelRect;
  unclippedInputRect: PixelRect;
  effectiveStride: PixelCoord;
  receptiveField: {
    width: number;
    height: number;
  };
  path: PixelTraceNode[];
  steps: PixelTraceStep[];
  limitations: string[];
}

export interface InputToOutputTrace {
  targetLayerId: string;
  inputPixel: PixelCoord;
  outputRange: PixelRect;
  path: PixelTraceNode[];
  steps: PixelTraceStep[];
  isEmpty: boolean;
  limitations: string[];
}

interface Pair {
  x: number;
  y: number;
}

interface SpatialWindow {
  kernel: Pair;
  stride: Pair;
  padding: Pair;
}

export function traceOutputPixelToInputRect(
  graph: PixelTraceGraph,
  targetLayerId: string,
  output: PixelCoord
): OutputToInputTrace {
  const path = resolveTracePath(graph, targetLayerId);
  const limitations = buildLimitations(graph);
  const steps: PixelTraceStep[] = [];
  let rect: PixelRect = pointToRect(output);
  const effectiveStride: PixelCoord = { x: 1, y: 1 };

  for (const node of [...path].reverse()) {
    const window = getSpatialWindow(node);
    if (window) {
      rect = traceRectThroughWindowBackward(rect, window);
      effectiveStride.x *= window.stride.x;
      effectiveStride.y *= window.stride.y;
      steps.push({
        layerId: node.id,
        layerType: node.type,
        mode: "spatial-window",
        rect: { ...rect },
      });
      continue;
    }

    steps.push({
      layerId: node.id,
      layerType: node.type,
      mode: "pass-through",
      rect: { ...rect },
    });
  }

  const unclippedInputRect = { ...rect };
  const inputRect = clipRectToShape(rect, graph.inputShape);

  return {
    targetLayerId,
    targetOutput: { ...output },
    inputRect,
    unclippedInputRect,
    effectiveStride,
    receptiveField: {
      width: Math.max(0, inputRect.xEnd - inputRect.xStart + 1),
      height: Math.max(0, inputRect.yEnd - inputRect.yStart + 1),
    },
    path,
    steps,
    limitations,
  };
}

export function traceInputPixelToOutputRange(
  graph: PixelTraceGraph,
  targetLayerId: string,
  inputPixel: PixelCoord
): InputToOutputTrace {
  const path = resolveTracePath(graph, targetLayerId);
  const limitations = buildLimitations(graph);
  const steps: PixelTraceStep[] = [];
  let range: PixelRect = pointToRect(inputPixel);
  let isEmpty = false;

  for (const node of path) {
    const window = getSpatialWindow(node);
    if (window) {
      range = traceRectThroughWindowForward(range, window);
      range = clipRectToShape(range, node.outputShape ?? null);
      isEmpty ||= isEmptyRect(range);
      steps.push({
        layerId: node.id,
        layerType: node.type,
        mode: "spatial-window",
        rect: { ...range },
      });
      continue;
    }

    range = clipRectToShape(range, node.outputShape ?? node.inputShape ?? null);
    isEmpty ||= isEmptyRect(range);
    steps.push({
      layerId: node.id,
      layerType: node.type,
      mode: "pass-through",
      rect: { ...range },
    });
  }

  return {
    targetLayerId,
    inputPixel: { ...inputPixel },
    outputRange: range,
    path,
    steps,
    isEmpty,
    limitations,
  };
}

export function resolveTracePath(
  graph: PixelTraceGraph,
  targetLayerId: string
): PixelTraceNode[] {
  const targetIndex = graph.nodes.findIndex((node) => node.id === targetLayerId);
  if (targetIndex === -1) {
    throw new Error(`Pixel trace target layer not found: ${targetLayerId}`);
  }

  const edges = graph.edges ?? [];
  if (edges.length === 0) {
    return graph.nodes.slice(0, targetIndex + 1);
  }

  const byId = new Map(graph.nodes.map((node) => [node.id, node]));
  const incoming = new Map<string, string[]>();
  for (const edge of edges) {
    const sources = incoming.get(edge.targetId) ?? [];
    sources.push(edge.sourceId);
    incoming.set(edge.targetId, sources);
  }

  const path: PixelTraceNode[] = [];
  const seen = new Set<string>();
  let currentId: string | undefined = targetLayerId;

  while (currentId && !seen.has(currentId)) {
    seen.add(currentId);
    const node = byId.get(currentId);
    if (!node) break;
    path.unshift(node);
    currentId = incoming.get(currentId)?.[0];
  }

  return path.length > 0 ? path : [graph.nodes[targetIndex]];
}

function traceRectThroughWindowBackward(rect: PixelRect, window: SpatialWindow): PixelRect {
  return {
    xStart: rect.xStart * window.stride.x - window.padding.x,
    xEnd: rect.xEnd * window.stride.x - window.padding.x + window.kernel.x - 1,
    yStart: rect.yStart * window.stride.y - window.padding.y,
    yEnd: rect.yEnd * window.stride.y - window.padding.y + window.kernel.y - 1,
  };
}

function traceRectThroughWindowForward(rect: PixelRect, window: SpatialWindow): PixelRect {
  return {
    xStart: Math.ceil((rect.xStart + window.padding.x - window.kernel.x + 1) / window.stride.x),
    xEnd: Math.floor((rect.xEnd + window.padding.x) / window.stride.x),
    yStart: Math.ceil((rect.yStart + window.padding.y - window.kernel.y + 1) / window.stride.y),
    yEnd: Math.floor((rect.yEnd + window.padding.y) / window.stride.y),
  };
}

function getSpatialWindow(node: PixelTraceNode): SpatialWindow | null {
  const type = node.type.toLowerCase();
  const isConv =
    type === "conv2d" || type === "depthwiseconv2d" || type === "separableconv2d";
  const isPool = type.endsWith("pool2d") && type !== "adaptiveavgpool2d";
  if (!isConv && !isPool) return null;

  const params = isRecord(node.params) ? node.params : {};
  const kernelValue =
    pickParam(params, "kernel_size") ?? pickParam(params, "kernelSize") ?? pickParam(params, "kernel");
  if (kernelValue == null) return null;

  const kernel = toPair(kernelValue, 1, 1);
  const strideValue = pickParam(params, "stride") ?? (isPool ? kernelValue : 1);
  const stride = toPair(strideValue, 1, 1);
  const padding = toPair(pickParam(params, "padding") ?? 0, 0, 0);

  return {
    kernel,
    stride,
    padding,
  };
}

function pickParam(params: Record<string, unknown>, key: string): unknown {
  return Object.prototype.hasOwnProperty.call(params, key) ? params[key] : undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toPair(value: unknown, fallback: number, min: number): Pair {
  if (typeof value === "number" && Number.isFinite(value)) {
    return { x: Math.max(min, Math.trunc(value)), y: Math.max(min, Math.trunc(value)) };
  }

  if (Array.isArray(value) && value.length > 0) {
    const y = typeof value[0] === "number" && Number.isFinite(value[0]) ? value[0] : fallback;
    const x =
      typeof value[1] === "number" && Number.isFinite(value[1])
        ? value[1]
        : y;
    return { x: Math.max(min, Math.trunc(x)), y: Math.max(min, Math.trunc(y)) };
  }

  return { x: fallback, y: fallback };
}

function clipRectToShape(rect: PixelRect, shape: number[] | null | undefined): PixelRect {
  const spatial = getSpatialSize(shape);
  if (!spatial) return { ...rect };

  return {
    xStart: clamp(rect.xStart, 0, spatial.width - 1),
    xEnd: clamp(rect.xEnd, 0, spatial.width - 1),
    yStart: clamp(rect.yStart, 0, spatial.height - 1),
    yEnd: clamp(rect.yEnd, 0, spatial.height - 1),
  };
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

function pointToRect(point: PixelCoord): PixelRect {
  return {
    xStart: Math.trunc(point.x),
    xEnd: Math.trunc(point.x),
    yStart: Math.trunc(point.y),
    yEnd: Math.trunc(point.y),
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function isEmptyRect(rect: PixelRect): boolean {
  return rect.xStart > rect.xEnd || rect.yStart > rect.yEnd;
}

function buildLimitations(graph: PixelTraceGraph): string[] {
  const limitations = [
    "Non-spatial layers are treated as pass-through.",
    "Dilation, resize, attention, and dynamic padding are not modeled in this MVP.",
  ];

  if ((graph.edges ?? []).length > 0) {
    limitations.push("DAG tracing follows the first upstream path for a selected target.");
  }

  return limitations;
}
