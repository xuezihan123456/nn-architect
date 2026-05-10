import type { HfHubClient, HfModelInfo, HfSearchOptions } from "./types";

const DEFAULT_HF_API_BASE = "https://huggingface.co/api";
const DEFAULT_HF_RESOLVE_BASE = "https://huggingface.co";
const DEFAULT_CACHE_TTL_MS = 24 * 60 * 60 * 1000;

type FetchLike = typeof fetch;

interface HfHubClientOptions {
  fetchFn?: FetchLike;
  token?: string;
  apiBase?: string;
  resolveBase?: string;
}

interface CacheEntry<T> {
  timestamp: number;
  value: T;
}

export class MemoryHubCache {
  private readonly entries = new Map<string, CacheEntry<unknown>>();
  private readonly ttlMs: number;
  private readonly now: () => number;

  constructor(ttlMs = DEFAULT_CACHE_TTL_MS, now = () => Date.now()) {
    this.ttlMs = ttlMs;
    this.now = now;
  }

  get<T>(key: string): T | null {
    const entry = this.entries.get(key);
    if (!entry) {
      return null;
    }

    if (this.now() - entry.timestamp > this.ttlMs) {
      this.entries.delete(key);
      return null;
    }

    return entry.value as T;
  }

  set<T>(key: string, value: T): void {
    this.entries.set(key, { timestamp: this.now(), value });
  }

  clear(): void {
    this.entries.clear();
  }
}

export function createHfHubClient(options: HfHubClientOptions = {}): HfHubClient {
  const fetchFn = options.fetchFn ?? fetch;
  const apiBase = options.apiBase ?? DEFAULT_HF_API_BASE;
  const resolveBase = options.resolveBase ?? DEFAULT_HF_RESOLVE_BASE;

  return {
    searchModels: async (query, searchOptions = {}) => {
      const url = new URL(`${apiBase}/models`);
      url.searchParams.set("search", query);
      if (searchOptions.pipeline) {
        url.searchParams.set("pipeline_tag", searchOptions.pipeline);
      }
      if (searchOptions.library) {
        url.searchParams.set("library", searchOptions.library);
      }
      url.searchParams.set("sort", searchOptions.sort ?? "downloads");
      url.searchParams.set("limit", String(searchOptions.limit ?? 50));

      const response = await fetchFn(url.toString(), {
        headers: authHeaders(options.token),
      });
      const json = await parseResponse(response, "HF Hub search");

      if (!Array.isArray(json)) {
        throw new Error("HF Hub search returned an unexpected payload.");
      }

      return json.map(normalizeModelInfo);
    },
    getModelFile: async (modelId, filename) => {
      const response = await fetchFn(
        `${resolveBase}/${encodeModelId(modelId)}/resolve/main/${filename}`,
        { headers: authHeaders(options.token) }
      );
      if (!response.ok) {
        throw new Error(`Failed to fetch ${filename} for ${modelId}: ${response.status}`);
      }
      return response.text();
    },
  };
}

export function cacheKeyForSearch(query: string, options: HfSearchOptions = {}): string {
  return JSON.stringify({
    query,
    pipeline: options.pipeline ?? "",
    library: options.library ?? "",
    sort: options.sort ?? "downloads",
    limit: options.limit ?? 50,
  });
}

function normalizeModelInfo(value: unknown): HfModelInfo {
  const record = isRecord(value) ? value : {};
  const modelId = stringField(record.id) ?? stringField(record.modelId) ?? "";

  return {
    modelId,
    author: stringField(record.author) ?? modelId.split("/")[0] ?? "",
    pipelineTag: stringField(record.pipeline_tag),
    tags: Array.isArray(record.tags)
      ? record.tags.filter((tag): tag is string => typeof tag === "string")
      : [],
    downloads: numberField(record.downloads),
    likes: numberField(record.likes),
    libraryName: stringField(record.library_name),
    private: booleanField(record.private),
  };
}

async function parseResponse(response: Response, label: string): Promise<unknown> {
  const text = await response.text();
  if (!response.ok) {
    throw new Error(`${label} failed: ${response.status} ${text}`);
  }

  try {
    return JSON.parse(text) as unknown;
  } catch {
    throw new Error(`${label} response was not valid JSON.`);
  }
}

function authHeaders(token?: string): HeadersInit {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function encodeModelId(modelId: string): string {
  return modelId
    .split("/")
    .map((part) => encodeURIComponent(part))
    .join("/");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function stringField(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function numberField(value: unknown): number {
  return typeof value === "number" ? value : 0;
}

function booleanField(value: unknown): boolean {
  return typeof value === "boolean" ? value : false;
}
