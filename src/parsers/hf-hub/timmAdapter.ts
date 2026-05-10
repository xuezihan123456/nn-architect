import { parseHfConfig } from "./configAdapter";
import type { HfParseResult, HfTransformersConfig } from "./types";

export function parseTimmConfig(modelId: string, config: HfTransformersConfig): HfParseResult {
  const architecture = config.architecture ?? inferArchitectureFromModelId(modelId);
  return parseHfConfig(modelId, { ...config, architecture });
}

function inferArchitectureFromModelId(modelId: string): string {
  const normalized = modelId.toLowerCase();

  if (normalized.includes("resnet18")) {
    return "resnet18";
  }
  if (normalized.includes("resnet34")) {
    return "resnet34";
  }
  if (normalized.includes("resnet101")) {
    return "resnet101";
  }
  if (normalized.includes("resnet152")) {
    return "resnet152";
  }
  if (normalized.includes("resnet")) {
    return "resnet50";
  }
  if (normalized.includes("vit")) {
    return "vit";
  }

  return normalized.split("/").pop() ?? normalized;
}
