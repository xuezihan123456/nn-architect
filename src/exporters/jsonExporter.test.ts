import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../types";
import {
  buildCompileCommand,
  exportNetworkGraphToJson,
  getEdgeTarget,
  serializeNetworkForCli,
} from "./jsonExporter";

const graph: NetworkGraph = {
  inputShape: [1, 3, 32, 32],
  nodes: [
    {
      id: "fc1",
      type: "Linear",
      params: { in_features: 32, out_features: 10 },
      inputShape: null,
      outputShape: null,
      position: { x: 0, y: 0 },
    },
  ],
  edges: [],
};

describe("jsonExporter", () => {
  it("serializes v2 CLI payloads", () => {
    const payload = serializeNetworkForCli(graph, { name: "demo" });

    expect(payload.version).toBe(2);
    expect(payload.schema).toBe("nn-architect/network-graph");
    expect(payload.name).toBe("demo");
    expect(payload.metadata?.layerTypes).toEqual(["Linear"]);
  });

  it("exports parseable JSON", () => {
    const json = exportNetworkGraphToJson(graph);
    expect(JSON.parse(json).nodes).toHaveLength(1);
  });

  it("builds edge compile commands with quantization", () => {
    expect(buildCompileCommand({ target: "coreml", quantize: "fp16" })).toBe(
      "nn-architect-cli compile --target coreml --input model.json --output model.mlmodel --opset 17 --quantize fp16"
    );
    expect(getEdgeTarget("tflite").outputExtension).toBe("tflite");
  });
});
