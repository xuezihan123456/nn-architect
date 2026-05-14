import type {
  LLMMessage,
  LLMProvider,
  LLMProviderId,
  LLMProviderRequest,
} from "../../types";

type FetchLike = typeof fetch;

export function createClaudeProvider(fetchFn: FetchLike = fetch): LLMProvider {
  return {
    id: "claude",
    label: "Claude",
    defaultModel: "claude-sonnet-4-6",
    models: ["claude-sonnet-4-6", "claude-opus-4-7"],
    complete: async (request) => {
      requireApiKey(request, "Claude");
      const response = await fetchFn("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-api-key": request.apiKey ?? "",
          "anthropic-version": "2023-06-01",
          "anthropic-dangerous-direct-browser-access": "true",
        },
        signal: request.signal,
        body: JSON.stringify({
          model: request.model,
          max_tokens: 4096,
          system: firstSystemMessage(request.messages),
          messages: request.messages
            .filter((message) => message.role !== "system")
            .map((message) => ({
              role: message.role === "assistant" ? "assistant" : "user",
              content: message.content,
            })),
        }),
      });

      const json = await parseProviderResponse(response, "Claude");
      const content = Array.isArray(json.content)
        ? json.content
            .map((part) =>
              isRecord(part) && typeof part.text === "string" ? part.text : ""
            )
            .join("")
        : "";
      request.onToken?.(content);
      return { text: content, usage: normalizeAnthropicUsage(json.usage) };
    },
    estimateCostUSD: (inputTokens, outputTokens) =>
      (inputTokens * 3 + outputTokens * 15) / 1_000_000,
  };
}

export function createOpenAIProvider(fetchFn: FetchLike = fetch): LLMProvider {
  return {
    id: "openai",
    label: "OpenAI",
    defaultModel: "gpt-4o",
    models: ["gpt-4o", "gpt-4o-mini"],
    complete: async (request) => {
      requireApiKey(request, "OpenAI");
      const response = await fetchFn("https://api.openai.com/v1/chat/completions", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          Authorization: `Bearer ${request.apiKey ?? ""}`,
        },
        signal: request.signal,
        body: JSON.stringify({
          model: request.model,
          response_format: { type: "json_object" },
          messages: request.messages,
        }),
      });

      const json = await parseProviderResponse(response, "OpenAI");
      const text = readPath(json, ["choices", 0, "message", "content"]);
      if (typeof text !== "string") {
        throw new Error("OpenAI response did not include message content.");
      }
      request.onToken?.(text);
      return { text, usage: normalizeOpenAIUsage(json.usage) };
    },
    estimateCostUSD: (inputTokens, outputTokens, model) => {
      const inputRate = model.includes("mini") ? 0.15 : 5;
      const outputRate = model.includes("mini") ? 0.6 : 15;
      return (inputTokens * inputRate + outputTokens * outputRate) / 1_000_000;
    },
  };
}

export function createOllamaProvider(fetchFn: FetchLike = fetch): LLMProvider {
  return {
    id: "ollama",
    label: "Ollama",
    defaultModel: "llama3.1",
    models: ["llama3.1", "mistral", "qwen2.5"],
    complete: async (request) => {
      const response = await fetchFn("http://localhost:11434/api/generate", {
        method: "POST",
        headers: { "content-type": "application/json" },
        signal: request.signal,
        body: JSON.stringify({
          model: request.model,
          prompt: renderMessages(request.messages),
          stream: false,
          format: "json",
        }),
      });

      const json = await parseProviderResponse(response, "Ollama");
      const text = typeof json.response === "string" ? json.response : "";
      if (!text) {
        throw new Error("Ollama response did not include generated text.");
      }
      request.onToken?.(text);
      return { text };
    },
    estimateCostUSD: () => 0,
  };
}

export function createLLMProvider(
  providerId: LLMProviderId,
  fetchFn: FetchLike = fetch
): LLMProvider {
  switch (providerId) {
    case "claude":
      return createClaudeProvider(fetchFn);
    case "openai":
      return createOpenAIProvider(fetchFn);
    case "ollama":
      return createOllamaProvider(fetchFn);
    default:
      return exhaustiveProvider(providerId);
  }
}

export function createLLMProviders(fetchFn: FetchLike = fetch): Record<LLMProviderId, LLMProvider> {
  return {
    claude: createClaudeProvider(fetchFn),
    openai: createOpenAIProvider(fetchFn),
    ollama: createOllamaProvider(fetchFn),
  };
}

function requireApiKey(request: LLMProviderRequest, providerLabel: string): void {
  if (!request.apiKey || request.apiKey.trim().length === 0) {
    throw new Error(`${providerLabel} requires a BYOK API key stored locally by the browser.`);
  }
}

async function parseProviderResponse(response: Response, providerLabel: string) {
  const text = await response.text();
  if (!response.ok) {
    throw new Error(`${providerLabel} request failed: ${response.status} ${text}`);
  }

  try {
    return JSON.parse(text) as Record<string, unknown>;
  } catch {
    throw new Error(`${providerLabel} response was not valid JSON.`);
  }
}

function normalizeAnthropicUsage(value: unknown) {
  if (!isRecord(value)) {
    return undefined;
  }

  return {
    inputTokens:
      typeof value.input_tokens === "number" ? value.input_tokens : undefined,
    outputTokens:
      typeof value.output_tokens === "number" ? value.output_tokens : undefined,
  };
}

function normalizeOpenAIUsage(value: unknown) {
  if (!isRecord(value)) {
    return undefined;
  }

  return {
    inputTokens:
      typeof value.prompt_tokens === "number" ? value.prompt_tokens : undefined,
    outputTokens:
      typeof value.completion_tokens === "number" ? value.completion_tokens : undefined,
  };
}

function firstSystemMessage(messages: LLMMessage[]): string {
  return messages.find((message) => message.role === "system")?.content ?? "";
}

function renderMessages(messages: LLMMessage[]): string {
  return messages
    .map((message) => `${message.role.toUpperCase()}:\n${message.content}`)
    .join("\n\n");
}

function readPath(value: unknown, path: Array<string | number>): unknown {
  let current = value;
  for (const segment of path) {
    if (typeof segment === "number") {
      if (!Array.isArray(current)) {
        return undefined;
      }
      current = current[segment];
    } else {
      if (!isRecord(current)) {
        return undefined;
      }
      current = current[segment];
    }
  }
  return current;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function exhaustiveProvider(value: never): never {
  throw new Error(`Unsupported LLM provider: ${value}`);
}
