import { cacheKeyForSearch, MemoryHubCache } from "./api";
import type { HfHubClient, HfModelInfo, HfSearchOptions } from "./types";

export async function searchHfModels(
  client: HfHubClient,
  query: string,
  options: HfSearchOptions = {},
  cache?: MemoryHubCache
): Promise<HfModelInfo[]> {
  const trimmedQuery = query.trim();
  if (!trimmedQuery) {
    return [];
  }

  const cacheKey = cacheKeyForSearch(trimmedQuery, options);
  const cached = cache?.get<HfModelInfo[]>(cacheKey);
  if (cached) {
    return cached;
  }

  const results = await client.searchModels(trimmedQuery, options);
  cache?.set(cacheKey, results);
  return results;
}
