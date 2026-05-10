import { useCallback, useMemo, useState } from "react";
import type { GeneratedArchitecture, LLMProviderId } from "../intelligence/types";
import { createLLMProvider, generateArchitecture } from "../intelligence/llm-architect";
import type { NetworkGraph } from "../types";

export const LLM_KEY_STORAGE_KEY = "nna_lk";

interface LLMArchitectHookOptions {
  fetchFn?: typeof fetch;
  storage?: Pick<Storage, "getItem" | "setItem" | "removeItem">;
  onGraph?: (graph: NetworkGraph) => void;
}

export function useLLMArchitect(options: LLMArchitectHookOptions = {}) {
  const storage = options.storage ?? safeLocalStorage();
  const [providerId, setProviderId] = useState<LLMProviderId>("claude");
  const provider = useMemo(
    () => createLLMProvider(providerId, options.fetchFn ?? fetch),
    [options.fetchFn, providerId]
  );
  const [model, setModel] = useState(provider.defaultModel);
  const [apiKey, setApiKeyState] = useState(() => storage?.getItem(LLM_KEY_STORAGE_KEY) ?? "");
  const [prompt, setPrompt] = useState("");
  const [streamText, setStreamText] = useState("");
  const [result, setResult] = useState<GeneratedArchitecture | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const setApiKey = useCallback(
    (value: string) => {
      setApiKeyState(value);
      if (value) {
        storage?.setItem(LLM_KEY_STORAGE_KEY, value);
      } else {
        storage?.removeItem(LLM_KEY_STORAGE_KEY);
      }
    },
    [storage]
  );

  const clearLocalSettings = useCallback(() => {
    setApiKeyState("");
    storage?.removeItem(LLM_KEY_STORAGE_KEY);
  }, [storage]);

  const generate = useCallback(
    async (overridePrompt?: string) => {
      const activePrompt = overridePrompt ?? prompt;
      setRunning(true);
      setError(null);
      setStreamText("");

      try {
        const generated = await generateArchitecture({
          prompt: activePrompt,
          provider,
          model,
          apiKey,
          onToken: (token) => setStreamText((current) => current + token),
        });
        setResult(generated);
        options.onGraph?.(generated.graph);
        return generated;
      } catch (caught) {
        const message = caught instanceof Error ? caught.message : String(caught);
        setError(message);
        throw caught;
      } finally {
        setRunning(false);
      }
    },
    [apiKey, model, options, prompt, provider]
  );

  return {
    provider,
    providerId,
    setProviderId,
    model,
    setModel,
    apiKey,
    setApiKey,
    clearLocalSettings,
    prompt,
    setPrompt,
    streamText,
    result,
    error,
    running,
    generate,
  };
}

function safeLocalStorage(): Storage | null {
  return typeof window === "undefined" ? null : window.localStorage;
}
