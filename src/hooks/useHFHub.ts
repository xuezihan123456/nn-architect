import { useCallback, useMemo, useState } from "react";
import type { NetworkGraph } from "../types";
import {
  createHfHubClient,
  createHfHubParser,
  MemoryHubCache,
  searchHfModels,
} from "../parsers/hf-hub";
import type { HfModelInfo, HfParseResult, HfSearchOptions } from "../parsers/hf-hub";

export const HF_TOKEN_STORAGE_KEY = "nna_hf";

type ImportStage = "idle" | "download" | "parse" | "apply";

interface HFHubHookOptions {
  fetchFn?: typeof fetch;
  storage?: Pick<Storage, "getItem" | "setItem" | "removeItem">;
  onGraph?: (graph: NetworkGraph) => void;
}

export function useHFHub(options: HFHubHookOptions = {}) {
  const storage = options.storage ?? safeLocalStorage();
  const [token, setTokenState] = useState(() => storage?.getItem(HF_TOKEN_STORAGE_KEY) ?? "");
  const [results, setResults] = useState<HfModelInfo[]>([]);
  const [searching, setSearching] = useState(false);
  const [importing, setImporting] = useState<string | null>(null);
  const [importStage, setImportStage] = useState<ImportStage>("idle");
  const [lastImport, setLastImport] = useState<HfParseResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cache = useMemo(() => new MemoryHubCache(), []);
  const client = useMemo(
    () => createHfHubClient({ fetchFn: options.fetchFn ?? fetch, token }),
    [options.fetchFn, token]
  );
  const parser = useMemo(() => createHfHubParser(client), [client]);

  const setToken = useCallback(
    (value: string) => {
      setTokenState(value);
      if (value) {
        storage?.setItem(HF_TOKEN_STORAGE_KEY, value);
      } else {
        storage?.removeItem(HF_TOKEN_STORAGE_KEY);
      }
    },
    [storage]
  );

  const clearLocalSettings = useCallback(() => {
    setTokenState("");
    storage?.removeItem(HF_TOKEN_STORAGE_KEY);
    cache.clear();
  }, [cache, storage]);

  const search = useCallback(
    async (query: string, filters: HfSearchOptions = {}) => {
      setSearching(true);
      setError(null);
      try {
        const found = await searchHfModels(client, query, filters, cache);
        setResults(found);
        return found;
      } catch (caught) {
        const message = caught instanceof Error ? caught.message : String(caught);
        setError(message);
        throw caught;
      } finally {
        setSearching(false);
      }
    },
    [cache, client]
  );

  const importModel = useCallback(
    async (modelId: string) => {
      setImporting(modelId);
      setImportStage("download");
      setError(null);

      try {
        setImportStage("parse");
        const parsed = await parser.parse(modelId);
        setImportStage("apply");
        setLastImport(parsed);
        options.onGraph?.(parsed.graph);
        return parsed;
      } catch (caught) {
        const message = caught instanceof Error ? caught.message : String(caught);
        setError(message);
        throw caught;
      } finally {
        setImporting(null);
        setImportStage("idle");
      }
    },
    [options, parser]
  );

  return {
    token,
    setToken,
    clearLocalSettings,
    results,
    searching,
    search,
    importing,
    importStage,
    importModel,
    lastImport,
    error,
  };
}

function safeLocalStorage(): Storage | null {
  return typeof window === "undefined" ? null : window.localStorage;
}
