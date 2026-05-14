import type {
  NetworkNode,
  LayerType,
  Conv2dParams,
  ConvTranspose2dParams,
  Conv1dParams,
  ConvTranspose1dParams,
  DepthwiseConv2dParams,
  SeparableConv2dParams,
  LinearParams,
  BatchNorm2dParams,
  GroupNormParams,
  LayerNormParams,
  MultiHeadAttentionParams,
  MaxPool2dParams,
  AvgPool2dParams,
  EmbeddingParams,
  LSTMParams,
  GRUParams,
  RNNParams,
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
    case "ConvTranspose2d": {
      const p = node.params as ConvTranspose2dParams;
      return p.in_channels * p.out_channels * p.kernel_size * p.kernel_size + p.out_channels;
    }
    case "Conv1d": {
      const p = node.params as Conv1dParams;
      return p.out_channels * p.in_channels * p.kernel_size + p.out_channels;
    }
    case "ConvTranspose1d": {
      const p = node.params as ConvTranspose1dParams;
      return p.in_channels * p.out_channels * p.kernel_size + p.out_channels;
    }
    case "DepthwiseConv2d": {
      const p = node.params as DepthwiseConv2dParams;
      const outChannels = p.in_channels * p.depth_multiplier;
      return outChannels * p.kernel_size * p.kernel_size + outChannels;
    }
    case "SeparableConv2d": {
      const p = node.params as SeparableConv2dParams;
      const depthwiseChannels = p.in_channels * p.depth_multiplier;
      const depthwiseWeights = depthwiseChannels * p.kernel_size * p.kernel_size;
      const pointwiseWeights = depthwiseChannels * p.out_channels + p.out_channels;
      return depthwiseWeights + pointwiseWeights;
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
    case "GroupNorm": {
      const p = node.params as GroupNormParams;
      return 2 * p.num_channels;
    }
    case "LayerNorm": {
      const p = node.params as LayerNormParams;
      const normalizedElements = p.normalized_shape.reduce((a, b) => a * b, 1);
      return 2 * normalizedElements;
    }
    case "MultiHeadAttention": {
      const p = node.params as MultiHeadAttentionParams;
      // Q, K, V, out 投影权重 + bias
      return 4 * p.embed_dim * p.embed_dim + 4 * p.embed_dim;
    }
    case "Embedding": {
      const p = node.params as EmbeddingParams;
      return p.vocab_size * p.embed_dim;
    }
    case "LSTM":
      return countRecurrentParams(node.params as LSTMParams, 4);
    case "GRU":
      return countRecurrentParams(node.params as GRUParams, 3);
    case "RNN":
      return countRecurrentParams(node.params as RNNParams, 1);
    case "ReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
    case "Dropout":
    case "Flatten":
    case "Reshape":
    case "Split":
    case "Merge":
    case "ResidualAdd":
    case "MaxPool2d":
    case "AvgPool2d":
    case "AdaptiveAvgPool2d":
    case "GlobalAvgPool2d":
    case "PositionalEncoding":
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
    case "ConvTranspose2d": {
      const p = node.params as ConvTranspose2dParams;
      const [/*B*/, /*C_out*/, H_out, W_out] = shape;
      return 2 * p.out_channels * p.in_channels * p.kernel_size * p.kernel_size * H_out * W_out;
    }
    case "Conv1d": {
      const p = node.params as Conv1dParams;
      const [/*B*/, /*C_out*/, L_out] = shape;
      return 2 * p.out_channels * p.in_channels * p.kernel_size * L_out;
    }
    case "ConvTranspose1d": {
      const p = node.params as ConvTranspose1dParams;
      const [/*B*/, /*C_out*/, L_out] = shape;
      return 2 * p.out_channels * p.in_channels * p.kernel_size * L_out;
    }
    case "DepthwiseConv2d": {
      const p = node.params as DepthwiseConv2dParams;
      const [/*B*/, C_out, H_out, W_out] = shape;
      return 2 * C_out * p.kernel_size * p.kernel_size * H_out * W_out;
    }
    case "SeparableConv2d": {
      const p = node.params as SeparableConv2dParams;
      const [/*B*/, /*C_out*/, H_out, W_out] = shape;
      const depthwiseChannels = p.in_channels * p.depth_multiplier;
      const depthwise = 2 * depthwiseChannels * p.kernel_size * p.kernel_size * H_out * W_out;
      const pointwise = 2 * depthwiseChannels * p.out_channels * H_out * W_out;
      return depthwise + pointwise;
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
    case "GroupNorm":
    case "LayerNorm": {
      const totalElements = shape.reduce((a, b) => a * b, 1);
      return 4 * totalElements;
    }
    case "MaxPool2d": {
      const p = node.params as MaxPool2dParams;
      const [/*B*/, C, H_out, W_out] = shape;
      // 每个输出元素需要 k^2 次比较
      return C * H_out * W_out * p.kernel_size * p.kernel_size;
    }
    case "AvgPool2d": {
      const p = node.params as AvgPool2dParams;
      const [/*B*/, C, H_out, W_out] = shape;
      return 2 * C * H_out * W_out * p.kernel_size * p.kernel_size;
    }
    case "AdaptiveAvgPool2d": {
      // 每个输出元素需要 avg，约输入区域大小次加法
      const totalElements = shape.reduce((a, b) => a * b, 1);
      return 2 * totalElements;
    }
    case "GlobalAvgPool2d": {
      const totalElements = shape.reduce((a, b) => a * b, 1);
      return 2 * totalElements;
    }
    case "ReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh": {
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
    case "LSTM":
      return countRecurrentFLOPs(shape, node.params as LSTMParams, 4);
    case "GRU":
      return countRecurrentFLOPs(shape, node.params as GRUParams, 3);
    case "RNN":
      return countRecurrentFLOPs(shape, node.params as RNNParams, 1);
    case "Embedding":
    case "PositionalEncoding":
    case "Dropout":
    case "Flatten":
    case "Reshape":
    case "Split":
    case "Merge":
    case "ResidualAdd":
      return 0;
    default:
      return 0;
  }
}

function countRecurrentParams(params: LSTMParams | GRUParams | RNNParams, gates: number): number {
  const directions = params.bidirectional ? 2 : 1;
  let total = 0;

  for (let layer = 0; layer < params.num_layers; layer += 1) {
    const layerInputSize = layer === 0 ? params.input_size : params.hidden_size * directions;
    const perDirection =
      gates * params.hidden_size * layerInputSize +
      gates * params.hidden_size * params.hidden_size +
      2 * gates * params.hidden_size;
    total += perDirection * directions;
  }

  return total;
}

function countRecurrentFLOPs(
  shape: number[],
  params: LSTMParams | GRUParams | RNNParams,
  gates: number
): number {
  const batch = params.batch_first ? shape[0] : shape[1];
  const seqLen = params.batch_first ? shape[1] : shape[0];
  const directions = params.bidirectional ? 2 : 1;
  let perStep = 0;

  for (let layer = 0; layer < params.num_layers; layer += 1) {
    const layerInputSize = layer === 0 ? params.input_size : params.hidden_size * directions;
    perStep += gates * (layerInputSize * params.hidden_size + params.hidden_size * params.hidden_size) * directions;
  }

  return 2 * batch * seqLen * perStep;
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
