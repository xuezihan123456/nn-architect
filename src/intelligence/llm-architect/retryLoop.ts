import type { GeneratedArchitecture, GenerateArchitectureOptions } from "../types";
import { ARCHITECT_SYSTEM_PROMPT, buildUserPrompt } from "./prompts";
import { parseArchitectureResponse } from "./validator";

const DEFAULT_MAX_RETRIES = 3;

export async function generateArchitecture(
  options: GenerateArchitectureOptions
): Promise<GeneratedArchitecture> {
  const maxRetries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
  let lastError = "";

  for (let attempt = 1; attempt <= maxRetries; attempt += 1) {
    const response = await options.provider.complete({
      apiKey: options.apiKey,
      model: options.model ?? options.provider.defaultModel,
      signal: options.signal,
      onToken: options.onToken,
      messages: [
        { role: "system", content: ARCHITECT_SYSTEM_PROMPT },
        {
          role: "user",
          content: buildUserPrompt(options.prompt, lastError || undefined),
        },
      ],
    });

    try {
      const parsed = parseArchitectureResponse(response.text);
      return { ...parsed, attempts: attempt };
    } catch (error) {
      lastError = errorMessage(error);
    }
  }

  throw new Error(
    `LLM failed to generate a valid NetworkGraph after ${maxRetries} attempts. Last error: ${lastError}`
  );
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
