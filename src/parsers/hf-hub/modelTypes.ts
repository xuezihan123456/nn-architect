import type { HfTransformersConfig } from "./types";

export type KnownHfModelType = "resnet" | "vit" | "unknown";

export function detectModelType(modelId: string, config: HfTransformersConfig): KnownHfModelType {
  const text = [
    modelId,
    config.model_type,
    config.architecture,
    ...(config.architectures ?? []),
  ]
    .filter((value): value is string => typeof value === "string")
    .join(" ")
    .toLowerCase();

  if (text.includes("resnet")) {
    return "resnet";
  }

  if (text.includes("vit")) {
    return "vit";
  }

  return "unknown";
}
