import { describe, expect, it, vi } from "vitest";
import { createHfHubClient, MemoryHubCache } from "./api";
import { createHfHubParser } from "./index";
import { searchHfModels } from "./searchClient";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

describe("searchHfModels", () => {
  it("builds a filtered search request and keeps the token out of the URL", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      void input;
      void init;
      return jsonResponse([
        {
          id: "microsoft/resnet-50",
          author: "microsoft",
          pipeline_tag: "image-classification",
          tags: ["vision", "resnet"],
          downloads: 1200,
          likes: 50,
          library_name: "transformers",
          private: false,
        },
      ]);
    });
    const client = createHfHubClient({ fetchFn: fetchMock, token: "hf_secret" });

    const results = await searchHfModels(client, "resnet", {
      pipeline: "image-classification",
      library: "transformers",
      limit: 10,
    });

    expect(results[0].modelId).toBe("microsoft/resnet-50");
    const call = fetchMock.mock.calls[0] as [RequestInfo | URL, RequestInit | undefined];
    const [url, init] = call;
    expect(String(url)).toContain("search=resnet");
    expect(String(url)).toContain("pipeline_tag=image-classification");
    expect(String(url)).toContain("library=transformers");
    expect(String(url)).not.toContain("hf_secret");
    expect((init?.headers as Record<string, string>).Authorization).toBe("Bearer hf_secret");
  });

  it("serves cached search results inside the TTL", async () => {
    const fetchMock = vi.fn(async () => jsonResponse([{ id: "timm/resnet50.a1_in1k" }]));
    const cache = new MemoryHubCache(24 * 60 * 60 * 1000, () => 1000);
    const client = createHfHubClient({ fetchFn: fetchMock });

    await searchHfModels(client, "resnet", { limit: 5 }, cache);
    const cached = await searchHfModels(client, "resnet", { limit: 5 }, cache);

    expect(cached[0].modelId).toBe("timm/resnet50.a1_in1k");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("hfHubParser", () => {
  it("imports a transformers ResNet config without requesting model weights", async () => {
    const requested: string[] = [];
    const fetchMock = vi.fn(async (url: RequestInfo | URL) => {
      requested.push(String(url));
      return jsonResponse({
        model_type: "resnet",
        depths: [3, 4, 6, 3],
        hidden_sizes: [256, 512, 1024, 2048],
        num_channels: 3,
        num_labels: 1000,
      });
    });
    const parser = createHfHubParser(createHfHubClient({ fetchFn: fetchMock }));

    const result = await parser.parse("microsoft/resnet-50");

    expect(result.graph.inputShape).toEqual([1, 3, 224, 224]);
    expect(result.graph.nodes.length).toBeGreaterThan(50);
    expect(result.graph.nodes.at(-1)?.type).toBe("Linear");
    expect(result.warnings.map((warning) => warning.message).join(" ")).toContain(
      "Residual edges"
    );
    expect(requested).toEqual([
      "https://huggingface.co/microsoft/resnet-50/resolve/main/config.json",
    ]);
  });

  it("imports a timm ResNet from the model id when config fields are sparse", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ architecture: "resnet50" }));
    const parser = createHfHubParser(createHfHubClient({ fetchFn: fetchMock }));

    const result = await parser.parse("timm/resnet50.a1_in1k");

    expect(result.graph.nodes.length).toBeGreaterThan(50);
    expect(result.graph.nodes[0].type).toBe("Conv2d");
    expect(result.unsupported).toEqual([]);
  });

  it("reports unsupported model types clearly", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ model_type: "wav2vec2" }));
    const parser = createHfHubParser(createHfHubClient({ fetchFn: fetchMock }));

    await expect(parser.parse("facebook/wav2vec2-base")).rejects.toThrow(
      /Unsupported HuggingFace model_type: wav2vec2/
    );
  });
});
