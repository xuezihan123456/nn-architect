import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../../types";
import { onnxExporter } from "./index";

describe("onnxExporter fallback", () => {
  it("exports a deterministic non-loadable JSON artifact", async () => {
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

    const artifact = await onnxExporter.export(graph, { modelName: "tiny" });
    const content = artifact.files.get("tiny.onnx.json");

    expect(artifact.loadable).toBe(false);
    expect(artifact.format).toBe("onnx-json-fallback");
    expect(artifact.warnings[0]).toContain("No ONNX protobuf serializer");
    expect(typeof content).toBe("string");
    expect(content).toContain('"opType": "Conv"');
  });
});
