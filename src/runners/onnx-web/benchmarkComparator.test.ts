import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../../types";
import {
  calculateSpeedup,
  compareBackendBenchmarks,
  pickWinner,
  type BackendBenchmarkRunner,
  type BackendRunResult,
} from "./benchmarkComparator";

const graph: NetworkGraph = { inputShape: [1, 3, 32, 32], nodes: [], edges: [] };

function result(backend: "wasm" | "webgpu", p50: number): BackendRunResult {
  return {
    backend,
    latencyMs: { p50, p95: p50 * 1.2 },
  };
}

describe("benchmarkComparator", () => {
  it("calculates speedup from p50 latency", () => {
    expect(calculateSpeedup(result("wasm", 40), result("webgpu", 10))).toBe(4);
  });

  it("picks the lower-latency backend", () => {
    expect(pickWinner(result("wasm", 40), result("webgpu", 10))).toBe("webgpu");
    expect(pickWinner(result("wasm", 10), result("webgpu", 40))).toBe("wasm");
  });

  it("runs both backends through an injected runner", async () => {
    const runner: BackendBenchmarkRunner = async (_graph, backend) =>
      backend === "wasm" ? result("wasm", 30) : result("webgpu", 12);

    const comparison = await compareBackendBenchmarks(graph, runner, { iterations: 5 });

    expect(comparison.wasm?.latencyMs.p50).toBe(30);
    expect(comparison.webgpu?.latencyMs.p50).toBe(12);
    expect(comparison.speedup).toBe(2.5);
    expect(comparison.winner).toBe("webgpu");
  });
});
