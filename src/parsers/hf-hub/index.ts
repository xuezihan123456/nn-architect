import { createHfHubClient } from "./api";
import { parseHfConfig } from "./configAdapter";
import { parseTimmConfig } from "./timmAdapter";
import type { HfHubClient, HfParseResult, HfTransformersConfig } from "./types";

export interface HfHubParser {
  name: "hf-hub";
  canParse: (input: string) => boolean;
  parse: (modelId: string) => Promise<HfParseResult>;
}

export function createHfHubParser(client: HfHubClient = createHfHubClient()): HfHubParser {
  return {
    name: "hf-hub",
    canParse: (input) => looksLikeModelId(input),
    parse: async (modelId) => {
      const config = await getConfig(client, modelId);
      const result = isTimmModel(modelId, config)
        ? parseTimmConfig(modelId, config)
        : parseHfConfig(modelId, config);

      return {
        ...result,
        graph: {
          ...result.graph,
          metadata: {
            source: "hf-hub",
            sourceRef: modelId,
            tags: result.graph.metadata?.tags,
          },
        },
      };
    },
  };
}

export const hfHubParser = createHfHubParser();

async function getConfig(client: HfHubClient, modelId: string): Promise<HfTransformersConfig> {
  const raw = await client.getModelFile(modelId, "config.json");

  try {
    return JSON.parse(raw) as HfTransformersConfig;
  } catch {
    throw new Error(`config.json for ${modelId} was not valid JSON.`);
  }
}

function looksLikeModelId(input: string): boolean {
  const trimmed = input.trim();
  return trimmed.length > 0 && !trimmed.includes("\n") && /^[\w.-]+\/[\w./-]+$/.test(trimmed);
}

function isTimmModel(modelId: string, config: HfTransformersConfig): boolean {
  return modelId.toLowerCase().startsWith("timm/") || config.architecture !== undefined;
}

export { createHfHubClient, MemoryHubCache } from "./api";
export { searchHfModels } from "./searchClient";
export type {
  HfGraphMetadata,
  HfHubClient,
  HfModelInfo,
  HfParseResult,
  HfSearchOptions,
  HfTransformersConfig,
  ParseWarning,
  UnsupportedNode,
} from "./types";
