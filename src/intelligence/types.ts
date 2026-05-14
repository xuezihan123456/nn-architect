import type { NetworkGraph } from "../types";

export type LLMProviderId = "claude" | "openai" | "ollama";

export interface LLMMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface LLMProviderRequest {
  messages: LLMMessage[];
  model: string;
  apiKey?: string;
  signal?: AbortSignal;
  onToken?: (token: string) => void;
}

export interface LLMProviderResponse {
  text: string;
  usage?: {
    inputTokens?: number;
    outputTokens?: number;
  };
}

export interface LLMProvider {
  id: LLMProviderId | "mock";
  label: string;
  defaultModel: string;
  models: string[];
  complete: (request: LLMProviderRequest) => Promise<LLMProviderResponse>;
  estimateCostUSD: (
    inputTokens: number,
    outputTokens: number,
    model: string
  ) => number;
}

export interface TrainingHints {
  optimizer?: string;
  learningRate?: number;
  batchSize?: number;
  epochs?: number;
  notes?: string[];
}

export interface GeneratedArchitecture {
  graph: NetworkGraph;
  explanation: string;
  trainingHints?: TrainingHints;
  rawJson: unknown;
  attempts: number;
}

export interface GenerateArchitectureOptions {
  prompt: string;
  provider: LLMProvider;
  model?: string;
  apiKey?: string;
  maxRetries?: number;
  signal?: AbortSignal;
  onToken?: (token: string) => void;
}
