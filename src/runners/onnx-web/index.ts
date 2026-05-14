import type { NetworkGraph, NetworkNode } from "../../types";
import { onnxExporter } from "../../exporters/onnx";
import { summarizeComplexity } from "../../utils/complexityCalculator";
import type { BenchmarkOptions, CaptureOptions, RunResult, Runner } from "../types";
import { calculateLatencyStats, deterministicSamples } from "./benchmark";
import { detectFallbackDeviceInfo, hasOnnxRuntimeWeb } from "./deviceInfo";

const DEFAULT_ITERATIONS = 100;
const ONE_GB_MB = 1024;

export const onnxWebRunner: Runner = {
  backend: "wasm",
  isAvailable: hasOnnxRuntimeWeb,
  benchmark: async (graph, options) => benchmark(graph, options),
  inferenceWithCapture: async (graph, options) => inferenceWithCapture(graph, options),
  dispose: () => undefined,
};

export async function benchmark(
  graph: NetworkGraph,
  options: BenchmarkOptions = {}
): Promise<RunResult> {
  const iterations = options.iterations ?? DEFAULT_ITERATIONS;
  const artifact = await onnxExporter.export(graph);
  const memoryMB = estimateGraphMemoryMB(graph);
  const warnings = [...artifact.warnings];
  const errors: string[] = [];

  if (memoryMB > ONE_GB_MB) {
    warnings.push("Estimated graph memory exceeds 1GB; browser WASM execution may fail.");
  }

  if (!(await hasOnnxRuntimeWeb())) {
    errors.push("onnxruntime-web is not installed or not loaded; returning a static estimate.");
  }

  if (!artifact.loadable) {
    errors.push("ONNX exporter returned a non-loadable fallback artifact.");
  }

  const baseMs = estimateLatencyMs(graph);
  const latencyMs = calculateLatencyStats(deterministicSamples(baseMs, iterations));

  return {
    latencyMs,
    memoryMB,
    errors,
    warnings,
    device: detectFallbackDeviceInfo(),
    measured: false,
    mode: "static-estimate",
  };
}

export async function inferenceWithCapture(
  graph: NetworkGraph,
  options: CaptureOptions
): Promise<RunResult> {
  const result = await benchmark(graph, options);

  return {
    ...result,
    intermediateActivations: new Map(
      options.captureLayerIds.map((layerId) => [layerId, new Float32Array()])
    ),
    warnings: [
      ...result.warnings,
      "Intermediate activation capture requires a real onnxruntime-web session; empty buffers are placeholders.",
    ],
  };
}

function estimateGraphMemoryMB(graph: NetworkGraph): number {
  const summary = summarizeComplexity(graph.nodes);
  return Number((summary.totalMemory / 1_048_576).toFixed(4));
}

function estimateLatencyMs(graph: NetworkGraph): number {
  if (graph.nodes.length === 0) {
    return 0.01;
  }

  const total = graph.nodes.reduce((sum, node) => sum + estimateNodeLatency(node), 0);
  return Number(Math.max(0.01, total).toFixed(4));
}

function estimateNodeLatency(node: NetworkNode): number {
  const outputElements = node.outputShape?.reduce((product, value) => product * value, 1) ?? 1;
  const scaled = outputElements / 1_000_000;

  switch (node.type) {
    case "Conv2d":
    case "ConvTranspose2d":
    case "Conv1d":
    case "ConvTranspose1d":
    case "DepthwiseConv2d":
    case "SeparableConv2d":
      return 0.5 + scaled * 2.2;
    case "Linear":
    case "Embedding":
      return 0.2 + scaled * 0.8;
    case "MultiHeadAttention":
    case "LSTM":
    case "GRU":
    case "RNN":
      return 0.8 + scaled * 1.5;
    case "BatchNorm2d":
    case "GroupNorm":
    case "LayerNorm":
    case "MaxPool2d":
    case "AvgPool2d":
    case "AdaptiveAvgPool2d":
    case "GlobalAvgPool2d":
      return 0.15 + scaled * 0.4;
    case "ReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
    case "Dropout":
    case "Flatten":
    case "Reshape":
    case "PositionalEncoding":
    case "Split":
    case "Merge":
    case "ResidualAdd":
      return 0.05 + scaled * 0.1;
    default:
      return 0.1;
  }
}
