import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../../types";
import { calculateLatencyStats, deterministicSamples } from "./benchmark";
import { onnxWebRunner } from "./index";

const graph: NetworkGraph = {
  inputShape: [1, 3, 32, 32],
  edges: [],
  nodes: [
    {
      id: "conv_1",
      type: "Conv2d",
      params: { in_channels: 3, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 },
      inputShape: [1, 3, 32, 32],
      outputShape: [1, 8, 32, 32],
      position: { x: 0, y: 0 },
    },
  ],
};

describe("onnxWebRunner fallback", () => {
  it("calculates percentile stats deterministically", () => {
    const stats = calculateLatencyStats([4, 1, 3, 2]);

    expect(stats.iterations).toBe(4);
    expect(stats.p50).toBe(2.5);
    expect(stats.p95).toBeCloseTo(3.85);
    expect(stats.mean).toBe(2.5);
  });

  it("creates deterministic synthetic samples", () => {
    expect(deterministicSamples(10, 3)).toEqual([10, 10.1, 10.2]);
  });

  it("returns an async static estimate when runtime support is absent", async () => {
    const result = await onnxWebRunner.benchmark(graph, { iterations: 5 });

    expect(result.measured).toBe(false);
    expect(result.mode).toBe("static-estimate");
    expect(result.latencyMs.iterations).toBe(5);
    expect(result.errors.join(" ")).toContain("onnxruntime-web");
  });

  it("returns empty capture buffers with an explicit warning", async () => {
    const result = await onnxWebRunner.inferenceWithCapture(graph, {
      iterations: 2,
      captureLayerIds: ["conv_1"],
    });

    expect(result.intermediateActivations?.get("conv_1")).toBeInstanceOf(Float32Array);
    expect(result.warnings.join(" ")).toContain("requires a real onnxruntime-web session");
  });
});
