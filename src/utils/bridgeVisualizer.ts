import type { LayerType, NetworkNode, Shape } from "../types";
import {
  getLayerDisplayMeta,
  getLayerVisualLabel,
  PARAM_FIELD_LABELS,
} from "./uiText";

export interface BridgeLayerVisualMeta {
  label: string;
  primary: string;
  secondary: string;
  glow: string;
}

export interface BridgeHudPanel {
  id: "overview" | "detail" | "shape-flow" | "status";
  title: string;
  rows: Array<[string, string]>;
}

const BRIDGE_LAYER_COLORS: Record<
  LayerType,
  Omit<BridgeLayerVisualMeta, "label">
> = {
  Conv2d: { primary: "#35f4ff", secondary: "#0f7dff", glow: "rgba(53,244,255,0.45)" },
  ConvTranspose2d: { primary: "#00aacc", secondary: "#006d99", glow: "rgba(0,170,204,0.42)" },
  Conv1d: { primary: "#4dd8ff", secondary: "#2072cc", glow: "rgba(77,216,255,0.42)" },
  ConvTranspose1d: { primary: "#2aa8d8", secondary: "#166d99", glow: "rgba(42,168,216,0.42)" },
  DepthwiseConv2d: { primary: "#00d1b2", secondary: "#007d6f", glow: "rgba(0,209,178,0.42)" },
  SeparableConv2d: { primary: "#00b894", secondary: "#006b5d", glow: "rgba(0,184,148,0.42)" },
  Linear: { primary: "#d26bff", secondary: "#ff4fd8", glow: "rgba(210,107,255,0.45)" },
  MaxPool2d: { primary: "#4ce39e", secondary: "#1ca87a", glow: "rgba(76,227,158,0.42)" },
  AvgPool2d: { primary: "#ff66aa", secondary: "#cf3f82", glow: "rgba(255,102,170,0.42)" },
  AdaptiveAvgPool2d: { primary: "#45dfcf", secondary: "#2bb8c4", glow: "rgba(69,223,207,0.42)" },
  GlobalAvgPool2d: { primary: "#ff88cc", secondary: "#cf5fa1", glow: "rgba(255,136,204,0.42)" },
  BatchNorm2d: { primary: "#ffd96a", secondary: "#ff9b47", glow: "rgba(255,217,106,0.42)" },
  GroupNorm: { primary: "#66ffaa", secondary: "#2fcf7f", glow: "rgba(102,255,170,0.42)" },
  LayerNorm: { primary: "#33ff99", secondary: "#1abf73", glow: "rgba(51,255,153,0.42)" },
  Flatten: { primary: "#ff82d4", secondary: "#ff5f98", glow: "rgba(255,130,212,0.42)" },
  Reshape: { primary: "#9a8fff", secondary: "#7056ff", glow: "rgba(154,143,255,0.42)" },
  MultiHeadAttention: { primary: "#ffbf5d", secondary: "#ff8a2d", glow: "rgba(255,191,93,0.42)" },
  ReLU: { primary: "#b8f73f", secondary: "#53d769", glow: "rgba(184,247,63,0.42)" },
  GELU: { primary: "#ff8800", secondary: "#cc5f00", glow: "rgba(255,136,0,0.42)" },
  SiLU: { primary: "#ff6600", secondary: "#c94d00", glow: "rgba(255,102,0,0.42)" },
  Sigmoid: { primary: "#ff5f87", secondary: "#cf365f", glow: "rgba(255,95,135,0.42)" },
  Tanh: { primary: "#ff7f50", secondary: "#cf5930", glow: "rgba(255,127,80,0.42)" },
  Dropout: { primary: "#d5ddf4", secondary: "#95a6cb", glow: "rgba(213,221,244,0.32)" },
  Embedding: { primary: "#ff0088", secondary: "#bd0065", glow: "rgba(255,0,136,0.42)" },
  PositionalEncoding: { primary: "#cc4cff", secondary: "#8c2fc2", glow: "rgba(204,76,255,0.42)" },
  LSTM: { primary: "#0088ff", secondary: "#005eb5", glow: "rgba(0,136,255,0.42)" },
  GRU: { primary: "#00aaff", secondary: "#0077b8", glow: "rgba(0,170,255,0.42)" },
  RNN: { primary: "#5d8cff", secondary: "#3458c7", glow: "rgba(93,140,255,0.42)" },
  Split: { primary: "#ffad5a", secondary: "#ff7e47", glow: "rgba(255,173,90,0.42)" },
  Merge: { primary: "#ffc07f", secondary: "#ff9355", glow: "rgba(255,192,127,0.42)" },
  ResidualAdd: { primary: "#ffaa00", secondary: "#cc7a00", glow: "rgba(255,170,0,0.42)" },
};

function formatShape(shape: Shape | null): string {
  if (!shape) return "?";
  return `[${shape.join(", ")}]`;
}

function formatNodeParams(node: NetworkNode): string {
  return Object.entries(node.params as Record<string, unknown>)
    .slice(0, 3)
    .map(([key, value]) => {
      const label = PARAM_FIELD_LABELS[key] ?? key;
      const displayValue = Array.isArray(value) ? `[${value.join(", ")}]` : String(value);
      return `${label}: ${displayValue}`;
    })
    .join(" / ");
}

export function getBridgeLayerVisualMeta(layerType: LayerType): BridgeLayerVisualMeta {
  return {
    label: getLayerVisualLabel(layerType),
    ...BRIDGE_LAYER_COLORS[layerType],
  };
}

export function buildBridgeHudPanels(input: {
  nodes: NetworkNode[];
  inputShape: Shape;
  selectedNodeId: string | null;
  scale: number;
}): BridgeHudPanel[] {
  const { nodes, inputShape, selectedNodeId, scale } = input;
  const selectedNode =
    nodes.find((node) => node.id === selectedNodeId) ?? null;
  const outputShape = nodes.at(-1)?.outputShape ?? null;
  const invalidCount = nodes.filter(
    (node) => node.outputShape === null && node.inputShape !== null
  ).length;

  const overview: BridgeHudPanel = {
    id: "overview",
    title: "网络总览",
    rows: [
      ["层数", String(nodes.length)],
      ["异常层", String(invalidCount)],
      ["输入形状", formatShape(inputShape)],
      ["输出形状", formatShape(outputShape)],
    ],
  };

  const detail: BridgeHudPanel = selectedNode
    ? {
        id: "detail",
        title: "当前层详情",
        rows: [
          ["当前层", getLayerDisplayMeta(selectedNode.type).displayName],
          ["说明", getLayerDisplayMeta(selectedNode.type).description],
          ["输入形状", formatShape(selectedNode.inputShape)],
          ["输出形状", formatShape(selectedNode.outputShape)],
          ["参数摘要", formatNodeParams(selectedNode) || "无"],
        ],
      }
    : {
        id: "detail",
        title: "当前层详情",
        rows: [
          ["当前层", "未选中"],
          ["说明", "点击主投影中的节点查看详情"],
        ],
      };

  const shapeFlow: BridgeHudPanel = {
    id: "shape-flow",
    title: "形状流转",
    rows: selectedNode
      ? [
          ["入口", formatShape(inputShape)],
          ["当前输入", formatShape(selectedNode.inputShape)],
          ["当前输出", formatShape(selectedNode.outputShape)],
          ["终点", formatShape(outputShape)],
        ]
      : [
          ["入口", formatShape(inputShape)],
          ["当前", "等待选择节点"],
          ["终点", formatShape(outputShape)],
        ],
  };

  const status: BridgeHudPanel = {
    id: "status",
    title: "运行状态",
    rows: [
      ["视图模式", "舰桥全息台"],
      ["缩放比例", `${Math.round(scale * 100)}%`],
      ["校验状态", invalidCount > 0 ? "存在异常" : "结构稳定"],
      ["导出状态", nodes.length > 0 ? "可导出" : "等待搭建"],
    ],
  };

  return [overview, detail, shapeFlow, status];
}
