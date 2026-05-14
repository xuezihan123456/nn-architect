import { describe, expect, it, vi } from "vitest";
import { createOpenAIProvider } from "./llm-architect/providers";
import { generateArchitecture } from "./llm-architect/retryLoop";
import type { LLMProvider, LLMProviderRequest } from "./types";

function validClassifierJson(outFeatures = 2): string {
  return JSON.stringify({
    inputShape: [1, 3, 32, 32],
    nodes: [
      {
        id: "conv1",
        type: "Conv2d",
        params: {
          in_channels: 3,
          out_channels: 8,
          kernel_size: 3,
          stride: 1,
          padding: 1,
        },
      },
      { id: "relu1", type: "ReLU", params: {} },
      { id: "pool1", type: "AdaptiveAvgPool2d", params: { output_size: [1, 1] } },
      { id: "flat1", type: "Flatten", params: { start_dim: 1, end_dim: -1 } },
      { id: "head", type: "Linear", params: { in_features: 8, out_features: outFeatures } },
    ],
    edges: [],
    explanation: "Small CNN for binary classification.",
    trainingHints: {
      optimizer: "AdamW",
      learningRate: 0.001,
      batchSize: 32,
      epochs: 20,
    },
  });
}

describe("generateArchitecture", () => {
  it("retries with validation feedback and returns a shaped graph", async () => {
    const requests: LLMProviderRequest[] = [];
    const provider: LLMProvider = {
      id: "mock",
      label: "Mock",
      defaultModel: "mock-1",
      models: ["mock-1"],
      complete: async (request) => {
        requests.push(request);
        return {
          text: requests.length === 1 ? "{ invalid json" : validClassifierJson(2),
        };
      },
      estimateCostUSD: () => 0,
    };

    const result = await generateArchitecture({
      prompt: "cats vs dogs, 32x32 RGB, 2 classes",
      provider,
      model: "mock-1",
      maxRetries: 3,
    });

    expect(requests).toHaveLength(2);
    expect(requests[1].messages.at(-1)?.content).toContain("Previous validation error");
    expect(result.graph.nodes.at(-1)?.type).toBe("Linear");
    expect(result.graph.nodes.at(-1)?.outputShape).toEqual([1, 2]);
    expect(result.explanation).toContain("binary classification");
    expect(result.trainingHints?.optimizer).toBe("AdamW");
  });

  it("accepts v2 Embedding layer types in generated graphs", async () => {
    const provider: LLMProvider = {
      id: "mock",
      label: "Mock",
      defaultModel: "mock-1",
      models: ["mock-1"],
      complete: async () => ({
        text: JSON.stringify({
          inputShape: [1, 128],
          nodes: [{ id: "embed", type: "Embedding", params: { vocab_size: 100, embed_dim: 32 } }],
          edges: [],
          explanation: "Accepted with the v2 layer registry.",
        }),
      }),
      estimateCostUSD: () => 0,
    };

    const result = await generateArchitecture({
      prompt: "small text classifier",
      provider,
      model: "mock-1",
      maxRetries: 1,
    });

    expect(result.graph.nodes[0].type).toBe("Embedding");
    expect(result.graph.nodes[0].outputShape).toEqual([1, 128, 32]);
  });
});

describe("createOpenAIProvider", () => {
  it("sends BYOK credentials only in headers, never in the request URL", async () => {
    const fetchMock = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
        void input;
        void init;
        return new Response(
          JSON.stringify({ choices: [{ message: { content: validClassifierJson(3) } }] }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
    );

    const provider = createOpenAIProvider(fetchMock);
    const response = await provider.complete({
      apiKey: "sk-secret",
      model: "gpt-4o",
      messages: [{ role: "user", content: "make a classifier" }],
    });

    expect(response.text).toContain("\"out_features\":3");
    const call = fetchMock.mock.calls[0] as [RequestInfo | URL, RequestInit | undefined];
    const [url, init] = call;
    expect(String(url)).not.toContain("sk-secret");
    expect((init?.headers as Record<string, string>).Authorization).toBe("Bearer sk-secret");
  });
});
