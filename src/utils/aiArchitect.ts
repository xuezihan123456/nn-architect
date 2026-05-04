import type { NetworkGraph, NetworkNode, LayerType } from "../types";

// ---------------------------------------------------------------------------
// 规则引擎：根据关键词匹配返回预设网络架构（v1 mock，不依赖外部API）
// ---------------------------------------------------------------------------

interface ArchitecturePreset {
  label: string;
  description: string;
  graph: NetworkGraph;
}

let nodeIdCounter = 0;

function makeNode(type: LayerType, params: Record<string, unknown>, y: number): NetworkNode {
  return {
    id: `ai_node_${++nodeIdCounter}_${Date.now()}`,
    type,
    params,
    inputShape: null,
    outputShape: null,
    position: { x: 0, y },
  } as NetworkNode;
}

// CNN 分类器
function buildCNNClassifier(): NetworkGraph {
  return {
    inputShape: [1, 3, 32, 32],
    nodes: [
      makeNode("Conv2d", { in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }, 0),
      makeNode("ReLU", {}, 1),
      makeNode("MaxPool2d", { kernel_size: 2, stride: 2, padding: 0 }, 2),
      makeNode("Conv2d", { in_channels: 32, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, 3),
      makeNode("ReLU", {}, 4),
      makeNode("MaxPool2d", { kernel_size: 2, stride: 2, padding: 0 }, 5),
      makeNode("Flatten", { start_dim: 1, end_dim: -1 }, 6),
      makeNode("Linear", { in_features: 4096, out_features: 256 }, 7),
      makeNode("ReLU", {}, 8),
      makeNode("Linear", { in_features: 256, out_features: 10 }, 9),
    ],
    edges: [],
  };
}

// 分割网络（简易UNet encoder）
function buildSegmentation(): NetworkGraph {
  return {
    inputShape: [1, 3, 256, 256],
    nodes: [
      makeNode("Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, 0),
      makeNode("BatchNorm2d", { num_features: 64 }, 1),
      makeNode("ReLU", {}, 2),
      makeNode("Conv2d", { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, 3),
      makeNode("BatchNorm2d", { num_features: 64 }, 4),
      makeNode("ReLU", {}, 5),
      makeNode("MaxPool2d", { kernel_size: 2, stride: 2, padding: 0 }, 6),
      makeNode("Conv2d", { in_channels: 64, out_channels: 128, kernel_size: 3, stride: 1, padding: 1 }, 7),
      makeNode("BatchNorm2d", { num_features: 128 }, 8),
      makeNode("ReLU", {}, 9),
      makeNode("Conv2d", { in_channels: 128, out_channels: 128, kernel_size: 3, stride: 1, padding: 1 }, 10),
      makeNode("BatchNorm2d", { num_features: 128 }, 11),
      makeNode("ReLU", {}, 12),
    ],
    edges: [],
  };
}

// 检测backbone
function buildDetection(): NetworkGraph {
  return {
    inputShape: [1, 3, 416, 416],
    nodes: [
      makeNode("Conv2d", { in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }, 0),
      makeNode("BatchNorm2d", { num_features: 32 }, 1),
      makeNode("ReLU", {}, 2),
      makeNode("MaxPool2d", { kernel_size: 2, stride: 2, padding: 0 }, 3),
      makeNode("Conv2d", { in_channels: 32, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, 4),
      makeNode("BatchNorm2d", { num_features: 64 }, 5),
      makeNode("ReLU", {}, 6),
      makeNode("MaxPool2d", { kernel_size: 2, stride: 2, padding: 0 }, 7),
      makeNode("Conv2d", { in_channels: 64, out_channels: 128, kernel_size: 3, stride: 1, padding: 1 }, 8),
      makeNode("BatchNorm2d", { num_features: 128 }, 9),
      makeNode("ReLU", {}, 10),
      makeNode("Conv2d", { in_channels: 128, out_channels: 256, kernel_size: 3, stride: 1, padding: 1 }, 11),
      makeNode("BatchNorm2d", { num_features: 256 }, 12),
      makeNode("ReLU", {}, 13),
    ],
    edges: [],
  };
}

// GAN 生成器
function buildGANGenerator(): NetworkGraph {
  return {
    inputShape: [1, 100],
    nodes: [
      makeNode("Linear", { in_features: 100, out_features: 256 }, 0),
      makeNode("ReLU", {}, 1),
      makeNode("Linear", { in_features: 256, out_features: 512 }, 2),
      makeNode("ReLU", {}, 3),
      makeNode("Linear", { in_features: 512, out_features: 1024 }, 4),
      makeNode("ReLU", {}, 5),
      makeNode("Linear", { in_features: 1024, out_features: 784 }, 6),
      makeNode("ReLU", {}, 7),
    ],
    edges: [],
  };
}

// Transformer
function buildTransformer(): NetworkGraph {
  return {
    inputShape: [1, 128, 512],
    nodes: [
      makeNode("MultiHeadAttention", { embed_dim: 512, num_heads: 8, dropout: 0.1 }, 0),
      makeNode("Dropout", { p: 0.1 }, 1),
      makeNode("Linear", { in_features: 512, out_features: 2048 }, 2),
      makeNode("ReLU", {}, 3),
      makeNode("Linear", { in_features: 2048, out_features: 512 }, 4),
      makeNode("Dropout", { p: 0.1 }, 5),
    ],
    edges: [],
  };
}

// ResNet block
function buildResNet(): NetworkGraph {
  return {
    inputShape: [1, 3, 224, 224],
    nodes: [
      makeNode("Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 7, stride: 2, padding: 3 }, 0),
      makeNode("BatchNorm2d", { num_features: 64 }, 1),
      makeNode("ReLU", {}, 2),
      makeNode("MaxPool2d", { kernel_size: 3, stride: 2, padding: 1 }, 3),
      makeNode("Conv2d", { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, 4),
      makeNode("BatchNorm2d", { num_features: 64 }, 5),
      makeNode("ReLU", {}, 6),
      makeNode("Conv2d", { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, 7),
      makeNode("BatchNorm2d", { num_features: 64 }, 8),
      makeNode("ReLU", {}, 9),
      makeNode("AdaptiveAvgPool2d", { output_size: [1, 1] }, 10),
      makeNode("Flatten", { start_dim: 1, end_dim: -1 }, 11),
      makeNode("Linear", { in_features: 64, out_features: 1000 }, 12),
    ],
    edges: [],
  };
}

// 简单三层
function buildSimple(): NetworkGraph {
  return {
    inputShape: [1, 3, 224, 224],
    nodes: [
      makeNode("Conv2d", { in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }, 0),
      makeNode("ReLU", {}, 1),
      makeNode("Flatten", { start_dim: 1, end_dim: -1 }, 2),
      makeNode("Linear", { in_features: 32 * 224 * 224, out_features: 10 }, 3),
    ],
    edges: [],
  };
}

// ---------------------------------------------------------------------------
// 关键词匹配
// ---------------------------------------------------------------------------

type KeywordEntry = {
  keywords: string[];
  builder: () => NetworkGraph;
};

const keywordMap: KeywordEntry[] = [
  { keywords: ["分类", "classifier", "cifar", "imagenet", "分类器"], builder: buildCNNClassifier },
  { keywords: ["分割", "segmentation", "unet", "u-net"], builder: buildSegmentation },
  { keywords: ["检测", "detection", "yolo", "目标检测"], builder: buildDetection },
  { keywords: ["gan", "生成", "generator", "生成器"], builder: buildGANGenerator },
  { keywords: ["transformer", "注意力", "nlp", "attention"], builder: buildTransformer },
  { keywords: ["残差", "resnet", "residual", "残差网络"], builder: buildResNet },
];

function matchKeywords(description: string): KeywordEntry | null {
  const lower = description.toLowerCase();
  for (const entry of keywordMap) {
    for (const kw of entry.keywords) {
      if (lower.includes(kw.toLowerCase())) return entry;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// 公共API
// ---------------------------------------------------------------------------

/** 根据自然语言描述推荐网络架构（v1规则引擎，快速且不依赖API） */
export function suggestArchitecture(description: string): NetworkGraph {
  nodeIdCounter = 0;
  const match = matchKeywords(description);
  if (match) return match.builder();
  return buildSimple();
}

export const PRESET_EXAMPLES: ArchitecturePreset[] = [
  { label: "CNN 图像分类器", description: "适用于 CIFAR-10 / ImageNet 的卷积分类网络", graph: buildCNNClassifier() },
  { label: "UNet 分割编码器", description: "图像语义分割的编码器部分", graph: buildSegmentation() },
  { label: "检测 Backbone", description: "目标检测任务的特征提取骨干", graph: buildDetection() },
  { label: "GAN 生成器", description: "从噪声向量生成图像的生成网络", graph: buildGANGenerator() },
  { label: "Transformer 块", description: "自注意力机制的核心 Transformer 层", graph: buildTransformer() },
  { label: "ResNet 风格网络", description: "含残差块的深度卷积网络", graph: buildResNet() },
];
