import type {
  NetworkNode,
  LayerType,
  Conv2dParams,
  LinearParams,
  BatchNorm2dParams,
  MultiHeadAttentionParams,
  MaxPool2dParams,
} from "../types";

// ---------------------------------------------------------------------------
// 每层参数数量
// ---------------------------------------------------------------------------

/** 计算单层的可学习参数量 */
export function countParams(node: NetworkNode): number {
  switch (node.type) {
    case "Conv2d": {
      const p = node.params as Conv2dParams;
      // weights: out_c * in_c * k * k  +  bias: out_c
      return p.out_channels * p.in_channels * p.kernel_size * p.kernel_size + p.out_channels;
    }
    case "Linear": {
      const p = node.params as LinearParams;
      // weights: in_f * out_f  +  bias: out_f
      return p.in_features * p.out_features + p.out_features;
    }
    case "BatchNorm2d": {
      const p = node.params as BatchNorm2dParams;
      // gamma + beta (各 num_features)
      return 2 * p.num_features;
    }
    case "MultiHeadAttention": {
      const p = node.params as MultiHeadAttentionParams;
      // Q, K, V, out 投影权重 + bias
      return 4 * p.embed_dim * p.embed_dim + 4 * p.embed_dim;
    }
    case "ReLU":
    case "Dropout":
    case "Flatten":
    case "Reshape":
    case "Split":
    case "Merge":
    case "MaxPool2d":
    case "AdaptiveAvgPool2d":
      return 0;
    default:
      return 0;
  }
}

// ---------------------------------------------------------------------------
// 每层 FLOPs
// ---------------------------------------------------------------------------

/** 计算单层的浮点运算次数（基于 outputShape） */
export function countFLOPs(node: NetworkNode): number {
  const shape = node.outputShape;
  if (!shape || shape.length === 0) return 0;

  switch (node.type) {
    case "Conv2d": {
      const p = node.params as Conv2dParams;
      // 2 * out_c * in_c * k^2 * H_out * W_out（乘加各一次）
      const [/*B*/, /*C_out*/, H_out, W_out] = shape;
      return 2 * p.out_channels * p.in_channels * p.kernel_size * p.kernel_size * H_out * W_out;
    }
    case "Linear": {
      const p = node.params as LinearParams;
      // 2 * in_f * out_f
      return 2 * p.in_features * p.out_features;
    }
    case "BatchNorm2d": {
      // 对每个元素做标准化 + 缩放 + 偏移，约 4 * N
      const totalElements = shape.reduce((a, b) => a * b, 1);
      return 4 * totalElements;
    }
    case "MaxPool2d": {
      const p = node.params as MaxPool2dParams;
      const [/*B*/, C, H_out, W_out] = shape;
      // 每个输出元素需要 k^2 次比较
      return C * H_out * W_out * p.kernel_size * p.kernel_size;
    }
    case "AdaptiveAvgPool2d": {
      // 每个输出元素需要 avg，约输入区域大小次加法
      const totalElements = shape.reduce((a, b) => a * b, 1);
      return 2 * totalElements;
    }
    case "ReLU": {
      // 每个元素一次比较
      const totalElements = shape.reduce((a, b) => a * b, 1);
      return totalElements;
    }
    case "MultiHeadAttention": {
      const p = node.params as MultiHeadAttentionParams;
      const [/*B*/, seq_len] = shape;
      // 简化：4 * embed_dim^2 * seq_len（QKV投影 + out投影）
      return 4 * p.embed_dim * p.embed_dim * seq_len;
    }
    case "Dropout":
    case "Flatten":
    case "Reshape":
    case "Split":
    case "Merge":
      return 0;
    default:
      return 0;
  }
}

// ---------------------------------------------------------------------------
// 内存估算（bytes, float32 = 4 bytes）
// ---------------------------------------------------------------------------

/** 估算单层的内存占用（参数 + 输出激活，单位 bytes） */
export function estimateMemory(node: NetworkNode): number {
  const paramsBytes = countParams(node) * 4; // float32 weights
  const shape = node.outputShape;
  if (!shape || shape.length === 0) return paramsBytes;
  const activationElements = shape.reduce((a, b) => a * b, 1);
  return paramsBytes + activationElements * 4;
}

// ---------------------------------------------------------------------------
// 汇总
// ---------------------------------------------------------------------------

export interface LayerComplexity {
  id: string;
  type: LayerType;
  params: number;
  flops: number;
  memory: number;
}

export interface ComplexitySummary {
  totalParams: number;
  totalFLOPs: number;
  totalMemory: number;
  layerDetails: LayerComplexity[];
}

/** 汇总整个网络的复杂度 */
export function summarizeComplexity(nodes: NetworkNode[]): ComplexitySummary {
  let totalParams = 0;
  let totalFLOPs = 0;
  let totalMemory = 0;
  const layerDetails: LayerComplexity[] = [];

  for (const node of nodes) {
    const params = countParams(node);
    const flops = countFLOPs(node);
    const memory = estimateMemory(node);
    totalParams += params;
    totalFLOPs += flops;
    totalMemory += memory;
    layerDetails.push({
      id: node.id,
      type: node.type,
      params,
      flops,
      memory,
    });
  }

  return { totalParams, totalFLOPs, totalMemory, layerDetails };
}

// ---------------------------------------------------------------------------
// 格式化
// ---------------------------------------------------------------------------

/** 格式化大数字：>1M 显示为 x.xxM，>1K 显示为 x.xxK */
export function formatBigNumber(n: number): string {
  if (n >= 1_000_000_000) {
    return `${(n / 1_000_000_000).toFixed(2)}G`;
  }
  if (n >= 1_000_000) {
    return `${(n / 1_000_000).toFixed(2)}M`;
  }
  if (n >= 1_000) {
    return `${(n / 1_000).toFixed(2)}K`;
  }
  return n.toFixed(0);
}

/** 格式化 bytes */
export function formatBytes(bytes: number): string {
  if (bytes >= 1_073_741_824) {
    return `${(bytes / 1_073_741_824).toFixed(2)} GB`;
  }
  if (bytes >= 1_048_576) {
    return `${(bytes / 1_048_576).toFixed(2)} MB`;
  }
  if (bytes >= 1_024) {
    return `${(bytes / 1_024).toFixed(2)} KB`;
  }
  return `${bytes} B`;
}
