import type { NetworkEdge, NetworkGraph, NetworkNode, Shape } from "../types";

export type EdgeCompileTarget = "coreml" | "tflite" | "tensorrt" | "openvino" | "onnx";
export type QuantizationMode = "none" | "fp16" | "int8";

export interface EdgeTargetInfo {
  id: EdgeCompileTarget;
  label: string;
  outputExtension: string;
  installExtra: string;
  description: string;
}

export interface JsonExportOptions {
  name?: string;
  includeMetadata?: boolean;
}

export interface EdgeCompileCommandOptions {
  target: EdgeCompileTarget;
  input?: string;
  output?: string;
  quantize?: QuantizationMode;
  opset?: number;
}

export interface SerializedNetworkV2 {
  version: 2;
  schema: "nn-architect/network-graph";
  name: string;
  exportedAt: string;
  inputShape: Shape;
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  metadata?: {
    nodeCount: number;
    edgeCount: number;
    layerTypes: string[];
  };
}

export const EDGE_TARGETS: EdgeTargetInfo[] = [
  {
    id: "coreml",
    label: "CoreML (iOS/macOS)",
    outputExtension: "mlmodel",
    installExtra: "coreml",
    description: "Compiles through coremltools on macOS for Xcode deployment.",
  },
  {
    id: "tflite",
    label: "TensorFlow Lite (Android)",
    outputExtension: "tflite",
    installExtra: "tflite",
    description: "Builds a TensorFlow Lite flatbuffer for Android and edge devices.",
  },
  {
    id: "tensorrt",
    label: "TensorRT (NVIDIA)",
    outputExtension: "engine",
    installExtra: "tensorrt",
    description: "Uses NVIDIA tooling from an ONNX handoff.",
  },
  {
    id: "openvino",
    label: "OpenVINO (Intel)",
    outputExtension: "xml",
    installExtra: "openvino",
    description: "Converts to OpenVINO IR for Intel CPU/GPU/NPU targets.",
  },
  {
    id: "onnx",
    label: "ONNX (portable)",
    outputExtension: "onnx",
    installExtra: "onnx",
    description: "Exports a portable ONNX model for downstream compilers.",
  },
];

export function getEdgeTarget(target: EdgeCompileTarget): EdgeTargetInfo {
  const info = EDGE_TARGETS.find((candidate) => candidate.id === target);
  if (!info) {
    throw new Error(`Unknown edge compile target: ${target}`);
  }
  return info;
}

export function serializeNetworkForCli(
  graph: NetworkGraph,
  options: JsonExportOptions = {}
): SerializedNetworkV2 {
  const layerTypes = Array.from(new Set(graph.nodes.map((node) => node.type))).sort();

  const payload: SerializedNetworkV2 = {
    version: 2,
    schema: "nn-architect/network-graph",
    name: options.name ?? "nn-architect-model",
    exportedAt: new Date().toISOString(),
    inputShape: graph.inputShape,
    nodes: graph.nodes,
    edges: graph.edges,
  };

  if (options.includeMetadata ?? true) {
    payload.metadata = {
      nodeCount: graph.nodes.length,
      edgeCount: graph.edges.length,
      layerTypes,
    };
  }

  return payload;
}

export function exportNetworkGraphToJson(
  graph: NetworkGraph,
  options: JsonExportOptions = {}
): string {
  return JSON.stringify(serializeNetworkForCli(graph, options), null, 2);
}

export function buildCompileCommand(options: EdgeCompileCommandOptions): string {
  const target = getEdgeTarget(options.target);
  const input = options.input ?? "model.json";
  const output = options.output ?? `model.${target.outputExtension}`;
  const opset = options.opset ?? 17;
  const parts = [
    "nn-architect-cli",
    "compile",
    "--target",
    target.id,
    "--input",
    input,
    "--output",
    output,
    "--opset",
    String(opset),
  ];

  if (options.quantize && options.quantize !== "none") {
    parts.push("--quantize", options.quantize);
  }

  return parts.join(" ");
}

export function createModelJsonBlob(
  graph: NetworkGraph,
  options: JsonExportOptions = {}
): Blob {
  return new Blob([exportNetworkGraphToJson(graph, options)], {
    type: "application/json",
  });
}

export function downloadModelJson(
  graph: NetworkGraph,
  filename = "model.json",
  options: JsonExportOptions = {}
): void {
  const blob = createModelJsonBlob(graph, options);
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}
