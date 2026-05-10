import type { NetworkGraph } from "../../types";
import type { WebGPUBackend } from "./opSupport";

export interface LatencyStats {
  p50: number;
  p95: number;
  p99?: number;
}

export interface BackendRunResult {
  backend: WebGPUBackend;
  latencyMs: LatencyStats;
  memoryMB?: number;
  warnings?: string[];
  errors?: string[];
}

export interface BackendComparisonResult {
  wasm: BackendRunResult | null;
  webgpu: BackendRunResult | null;
  speedup: number | null;
  winner: WebGPUBackend | "tie" | "incomplete";
  warnings: string[];
}

export interface BackendBenchmarkOptions {
  iterations?: number;
  timeoutMs?: number;
}

export type BackendBenchmarkRunner = (
  graph: NetworkGraph,
  backend: WebGPUBackend,
  options: BackendBenchmarkOptions
) => Promise<BackendRunResult>;

export function calculateSpeedup(
  wasm: BackendRunResult | null,
  webgpu: BackendRunResult | null
): number | null {
  if (!wasm || !webgpu) return null;
  if (webgpu.latencyMs.p50 <= 0) return null;
  return wasm.latencyMs.p50 / webgpu.latencyMs.p50;
}

export function pickWinner(
  wasm: BackendRunResult | null,
  webgpu: BackendRunResult | null
): BackendComparisonResult["winner"] {
  if (!wasm || !webgpu) return "incomplete";

  const delta = Math.abs(wasm.latencyMs.p50 - webgpu.latencyMs.p50);
  if (delta < Math.max(0.1, wasm.latencyMs.p50 * 0.03)) return "tie";
  return webgpu.latencyMs.p50 < wasm.latencyMs.p50 ? "webgpu" : "wasm";
}

export function summarizeComparison(
  wasm: BackendRunResult | null,
  webgpu: BackendRunResult | null
): BackendComparisonResult {
  const warnings = [
    ...(wasm?.warnings ?? []),
    ...(webgpu?.warnings ?? []),
    ...(wasm?.errors ?? []),
    ...(webgpu?.errors ?? []),
  ];

  return {
    wasm,
    webgpu,
    speedup: calculateSpeedup(wasm, webgpu),
    winner: pickWinner(wasm, webgpu),
    warnings,
  };
}

async function runWithTimeout<T>(
  promise: Promise<T>,
  timeoutMs: number,
  label: string
): Promise<T> {
  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timeoutId = setTimeout(() => reject(new Error(`${label} timed out after ${timeoutMs}ms`)), timeoutMs);
  });

  try {
    return await Promise.race([promise, timeout]);
  } finally {
    if (timeoutId) clearTimeout(timeoutId);
  }
}

export async function compareBackendBenchmarks(
  graph: NetworkGraph,
  benchmark: BackendBenchmarkRunner,
  options: BackendBenchmarkOptions = {}
): Promise<BackendComparisonResult> {
  const resolvedOptions = {
    iterations: options.iterations ?? 100,
    timeoutMs: options.timeoutMs ?? 10_000,
  };
  const warnings: string[] = [];

  let wasm: BackendRunResult | null = null;
  let webgpu: BackendRunResult | null = null;

  try {
    wasm = await runWithTimeout(
      benchmark(graph, "wasm", resolvedOptions),
      resolvedOptions.timeoutMs,
      "WASM benchmark"
    );
  } catch (error) {
    warnings.push(`WASM benchmark failed: ${error instanceof Error ? error.message : String(error)}`);
  }

  try {
    webgpu = await runWithTimeout(
      benchmark(graph, "webgpu", resolvedOptions),
      resolvedOptions.timeoutMs,
      "WebGPU benchmark"
    );
  } catch (error) {
    warnings.push(`WebGPU benchmark failed: ${error instanceof Error ? error.message : String(error)}`);
  }

  const summary = summarizeComparison(wasm, webgpu);
  return {
    ...summary,
    warnings: [...warnings, ...summary.warnings],
  };
}
