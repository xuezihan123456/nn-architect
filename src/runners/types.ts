import type { NetworkGraph } from "../types";

export type RunnerBackend = "wasm" | "webgpu" | "webnn" | "cpu" | "static-estimate";

export interface LatencyStats {
  p50: number;
  p95: number;
  p99: number;
  mean: number;
  iterations: number;
}

export interface DeviceInfo {
  backend: RunnerBackend;
  threadsAvailable: number;
  webgpuAdapter?: string;
  ramEstimateMB: number;
}

export interface BenchmarkOptions {
  iterations?: number;
  warmupIterations?: number;
  timeoutMs?: number;
  backend?: "wasm" | "webgpu" | "auto";
  inputData?: Float32Array;
}

export interface CaptureOptions extends BenchmarkOptions {
  captureLayerIds: string[];
}

export interface RunResult {
  latencyMs: LatencyStats;
  memoryMB: number;
  intermediateActivations?: Map<string, Float32Array>;
  errors: string[];
  warnings: string[];
  device: DeviceInfo;
  measured: boolean;
  mode: "onnxruntime-web" | "static-estimate";
}

export interface Runner {
  backend: RunnerBackend;
  isAvailable: () => Promise<boolean>;
  benchmark: (graph: NetworkGraph, options?: BenchmarkOptions) => Promise<RunResult>;
  inferenceWithCapture: (graph: NetworkGraph, options: CaptureOptions) => Promise<RunResult>;
  dispose: () => void;
}
