import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../types";
import { generateJaxCode } from "./jax";

const cnnGraph: NetworkGraph = {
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
      id: "bn1",
      type: "BatchNorm2d",
      params: { num_features: 8 },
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
      id: "flat1",
      type: "Flatten",
      params: { start_dim: 1, end_dim: -1 },
      inputShape: null,
      outputShape: null,
      position: { x: 0, y: 0 },
    },
    {
      id: "fc1",
      type: "Linear",
      params: { in_features: 8192, out_features: 10 },
      inputShape: null,
      outputShape: null,
      position: { x: 0, y: 0 },
    },
  ],
  edges: [],
};

describe("jax exporter", () => {
  it("generates runnable-looking Flax module code for common layers", () => {
    const result = generateJaxCode(cnnGraph);

    expect(result.valid).toBe(true);
    expect(result.code).toContain("class GeneratedNetwork(nn.Module)");
    expect(result.code).toContain("nn.Conv");
    expect(result.code).toContain("nn.BatchNorm");
    expect(result.code).toContain("nn.relu");
    expect(result.code).toContain("nn.Dense");
    expect(result.instructions).toContain("pip install jax flax");
  });

  it("supports MultiHeadAttention emission", () => {
    const result = generateJaxCode({
      inputShape: [1, 8, 64],
      nodes: [
        {
          id: "mha1",
          type: "MultiHeadAttention",
          params: { embed_dim: 64, num_heads: 4, dropout: 0.1 },
          inputShape: null,
          outputShape: null,
          position: { x: 0, y: 0 },
        },
      ],
      edges: [],
    });

    expect(result.valid).toBe(true);
    expect(result.code).toContain("nn.MultiHeadDotProductAttention");
  });
});
