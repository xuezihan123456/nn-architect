import type { LayerType } from "../../types";

const LAYER_COLORS: Record<LayerType, string> = {
  Conv2d: "#35f4ff",
  ConvTranspose2d: "#00aacc",
  Conv1d: "#4dd8ff",
  ConvTranspose1d: "#2aa8d8",
  DepthwiseConv2d: "#00d1b2",
  SeparableConv2d: "#00b894",
  Linear: "#d26bff",
  MaxPool2d: "#4ce39e",
  AvgPool2d: "#ff66aa",
  AdaptiveAvgPool2d: "#45dfcf",
  GlobalAvgPool2d: "#ff88cc",
  BatchNorm2d: "#ffd96a",
  GroupNorm: "#66ffaa",
  LayerNorm: "#33ff99",
  Flatten: "#ff82d4",
  Reshape: "#9a8fff",
  MultiHeadAttention: "#ffbf5d",
  ReLU: "#b8f73f",
  GELU: "#ff8800",
  SiLU: "#ff6600",
  Sigmoid: "#ff5f87",
  Tanh: "#ff7f50",
  Dropout: "#d5ddf4",
  Embedding: "#ff0088",
  PositionalEncoding: "#cc4cff",
  LSTM: "#0088ff",
  GRU: "#00aaff",
  RNN: "#5d8cff",
  Split: "#ffad5a",
  Merge: "#ffc07f",
  ResidualAdd: "#ffaa00",
};

const FALLBACK_COLOR = "#95a6cb";

export function getLayerColor(layerType: string): string {
  return LAYER_COLORS[layerType as LayerType] ?? FALLBACK_COLOR;
}

export function getEmissiveIntensity(input: {
  hasOutput: boolean;
  selected: boolean;
}): number {
  if (!input.hasOutput) return 0;
  return input.selected ? 0.85 : 0.35;
}
