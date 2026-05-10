import type { LayerType, NetworkGraph, NetworkNode } from "../../types";

export type WebGPUBackend = "wasm" | "webgpu";
export type OpSupportStatus = "full" | "partial" | "missing" | "unknown";

export interface OpSupportInfo {
  status: OpSupportStatus;
  note: string;
}

export interface OpSupportRow {
  layerType: string;
  onnxOp: string;
  support: OpSupportStatus;
  nodeIds: string[];
  note: string;
}

export interface WebGPUSupportReport {
  canUseWebGPU: boolean;
  recommendedBackend: WebGPUBackend;
  rows: OpSupportRow[];
  unsupportedOps: string[];
  partialOps: string[];
  unknownOps: string[];
}

interface WebGPUAdapterLike {
  features?: Iterable<string>;
  limits?: Record<string, unknown>;
  requestAdapterInfo?: () => Promise<{ description?: string; vendor?: string; architecture?: string }>;
}

interface NavigatorWithGpu extends Navigator {
  gpu?: {
    requestAdapter?: () => Promise<WebGPUAdapterLike | null>;
  };
}

export interface WebGPUCapability {
  available: boolean;
  adapter?: string;
  features: string[];
  limits: Record<string, unknown> | null;
  reason?: string;
}

export const WEBGPU_OP_SUPPORT: Record<string, OpSupportInfo> = {
  Add: { status: "full", note: "Elementwise add is covered by onnxruntime-web WebGPU EP." },
  AveragePool: { status: "full", note: "Average pooling is supported for common 2D layouts." },
  BatchNormalization: { status: "full", note: "BatchNorm inference is supported after ONNX export folding." },
  Concat: { status: "full", note: "Concat is supported for common tensor axes." },
  Conv: { status: "full", note: "Conv is a primary WebGPU accelerated op." },
  ConvTranspose: { status: "full", note: "Transposed convolution is supported for standard cases." },
  Dropout: { status: "full", note: "Dropout exports as Identity for inference." },
  Erf: { status: "full", note: "Required by GELU decompositions." },
  Flatten: { status: "full", note: "Shape-only op." },
  Gelu: { status: "full", note: "Supported in recent onnxruntime-web builds." },
  Gemm: { status: "full", note: "Dense/Linear lowers to Gemm." },
  Gather: { status: "partial", note: "Embedding lowers to Gather; large vocab tables may run on WASM." },
  GlobalAveragePool: { status: "full", note: "Global average pooling is supported." },
  Identity: { status: "full", note: "Pass-through op." },
  MatMul: { status: "full", note: "MatMul is accelerated by WebGPU." },
  MaxPool: { status: "full", note: "Max pooling is supported for common 2D layouts." },
  Mul: { status: "full", note: "Elementwise multiply is supported." },
  Relu: { status: "full", note: "ReLU is supported." },
  Reshape: { status: "full", note: "Shape-only op." },
  Sigmoid: { status: "full", note: "Sigmoid is supported." },
  Softmax: { status: "full", note: "Softmax is supported for transformer heads." },
  Split: { status: "partial", note: "Supported in common cases; dynamic shapes may fall back." },
  Tanh: { status: "full", note: "Tanh is supported." },
  Transpose: { status: "full", note: "Shape/layout op used around attention and images." },
  LayerNormalization: { status: "partial", note: "Depends on the onnxruntime-web version and export form." },
  MultiHeadAttention: { status: "partial", note: "Coverage depends on whether export emits fused attention or primitive ops." },
  GroupNormalization: { status: "partial", note: "Not consistently accelerated across browser builds." },
  LSTM: { status: "missing", note: "Recurrent kernels should use WASM fallback for now." },
  GRU: { status: "missing", note: "Recurrent kernels should use WASM fallback for now." },
  RNN: { status: "missing", note: "Recurrent kernels should use WASM fallback for now." },
};

export const WEBGPU_MEMORY_LIMITS_MB: Record<WebGPUBackend, number> = {
  wasm: 1500,
  webgpu: 4000,
};

export function mapLayerToOnnxOp(nodeOrType: NetworkNode | LayerType | string): string {
  const node =
    typeof nodeOrType === "string"
      ? null
      : nodeOrType;
  const type = typeof nodeOrType === "string" ? nodeOrType : nodeOrType.type;

  switch (type) {
    case "Conv2d":
    case "Conv1d":
    case "DepthwiseConv2d":
    case "SeparableConv2d":
      return "Conv";
    case "ConvTranspose2d":
    case "ConvTranspose1d":
      return "ConvTranspose";
    case "Linear":
      return "Gemm";
    case "MaxPool2d":
      return "MaxPool";
    case "AvgPool2d":
      return "AveragePool";
    case "AdaptiveAvgPool2d":
    case "GlobalAvgPool2d":
      return "GlobalAveragePool";
    case "BatchNorm2d":
      return "BatchNormalization";
    case "GroupNorm":
      return "GroupNormalization";
    case "LayerNorm":
      return "LayerNormalization";
    case "Flatten":
      return "Flatten";
    case "Reshape":
      return "Reshape";
    case "MultiHeadAttention":
      return "MultiHeadAttention";
    case "ReLU":
      return "Relu";
    case "GELU":
      return "Gelu";
    case "SiLU":
      return "Sigmoid";
    case "Sigmoid":
      return "Sigmoid";
    case "Tanh":
      return "Tanh";
    case "Dropout":
      return "Identity";
    case "Embedding":
      return "Gather";
    case "PositionalEncoding":
      return "Add";
    case "LSTM":
      return "LSTM";
    case "GRU":
      return "GRU";
    case "RNN":
      return "RNN";
    case "Split":
      return "Split";
    case "Merge":
      return node?.params && "mode" in node.params && node.params.mode === "concat"
        ? "Concat"
        : "Add";
    case "ResidualAdd":
      return "Add";
    default:
      return type;
  }
}

export function getWebGPUOpSupport(onnxOp: string): OpSupportInfo {
  return WEBGPU_OP_SUPPORT[onnxOp] ?? {
    status: "unknown",
    note: "No local compatibility entry yet; benchmark before relying on WebGPU.",
  };
}

export function analyzeWebGPUSupport(graph: NetworkGraph): WebGPUSupportReport {
  const byOp = new Map<string, OpSupportRow>();

  for (const node of graph.nodes) {
    const onnxOp = mapLayerToOnnxOp(node);
    const support = getWebGPUOpSupport(onnxOp);
    const existing = byOp.get(onnxOp);

    if (existing) {
      existing.nodeIds.push(node.id);
      continue;
    }

    byOp.set(onnxOp, {
      layerType: node.type,
      onnxOp,
      support: support.status,
      nodeIds: [node.id],
      note: support.note,
    });
  }

  const rows = Array.from(byOp.values()).sort((a, b) => a.onnxOp.localeCompare(b.onnxOp));
  const unsupportedOps = rows.filter((row) => row.support === "missing").map((row) => row.onnxOp);
  const partialOps = rows.filter((row) => row.support === "partial").map((row) => row.onnxOp);
  const unknownOps = rows.filter((row) => row.support === "unknown").map((row) => row.onnxOp);

  return {
    canUseWebGPU: unsupportedOps.length === 0 && unknownOps.length === 0,
    recommendedBackend: unsupportedOps.length === 0 && unknownOps.length === 0 ? "webgpu" : "wasm",
    rows,
    unsupportedOps,
    partialOps,
    unknownOps,
  };
}

export async function detectWebGPUCapability(): Promise<WebGPUCapability> {
  if (typeof navigator === "undefined") {
    return {
      available: false,
      features: [],
      limits: null,
      reason: "Navigator is not available in this runtime.",
    };
  }

  const nav = navigator as NavigatorWithGpu;
  if (!nav.gpu?.requestAdapter) {
    return {
      available: false,
      features: [],
      limits: null,
      reason: "navigator.gpu is not available.",
    };
  }

  try {
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        features: [],
        limits: null,
        reason: "No WebGPU adapter was returned.",
      };
    }

    const info = adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : undefined;
    const features = adapter.features ? Array.from(adapter.features) : [];
    const adapterName = info?.description ?? info?.vendor ?? info?.architecture ?? "unknown WebGPU adapter";

    return {
      available: true,
      adapter: adapterName,
      features,
      limits: adapter.limits ?? null,
    };
  } catch (error) {
    return {
      available: false,
      features: [],
      limits: null,
      reason: error instanceof Error ? error.message : String(error),
    };
  }
}
