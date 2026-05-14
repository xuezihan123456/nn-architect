import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../../types";
import { analyzeWebGPUSupport, getWebGPUOpSupport, mapLayerToOnnxOp } from "./opSupport";

const graph: NetworkGraph = {
  inputShape: [1, 3, 32, 32],
  nodes: [
    {
      id: "conv1",
      type: "Conv2d",
      params: { in_channels: 3, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 },
      inputShape: null,
      outputShape: null,
      position: { x: 0, y: 0 },
    },
    {
      id: "relu1",
      type: "ReLU",
      params: {},
      inputShape: null,
      outputShape: null,
      position: { x: 0, y: 0 },
    },
    {
      id: "fc1",
      type: "Linear",
      params: { in_features: 8, out_features: 2 },
      inputShape: null,
      outputShape: null,
      position: { x: 0, y: 0 },
    },
  ],
  edges: [],
};

describe("opSupport", () => {
  it("maps NN-Architect layers to ONNX ops", () => {
    expect(mapLayerToOnnxOp("Conv2d")).toBe("Conv");
    expect(mapLayerToOnnxOp("Linear")).toBe("Gemm");
    expect(mapLayerToOnnxOp("ReLU")).toBe("Relu");
  });

  it("reports WebGPU compatibility for supported graphs", () => {
    const report = analyzeWebGPUSupport(graph);

    expect(report.canUseWebGPU).toBe(true);
    expect(report.recommendedBackend).toBe("webgpu");
    expect(report.unsupportedOps).toEqual([]);
    expect(report.rows.map((row) => row.onnxOp)).toEqual(["Conv", "Gemm", "Relu"]);
  });

  it("returns unknown for missing compatibility entries", () => {
    expect(getWebGPUOpSupport("CustomOp").status).toBe("unknown");
  });
});
