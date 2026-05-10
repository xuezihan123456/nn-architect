import type {
  LayerType,
  Shape,
  LayerParamsMap,
  Conv2dParams,
  ConvTranspose2dParams,
  Conv1dParams,
  ConvTranspose1dParams,
  DepthwiseConv2dParams,
  SeparableConv2dParams,
  LinearParams,
  MaxPool2dParams,
  AvgPool2dParams,
  AdaptiveAvgPool2dParams,
  BatchNorm2dParams,
  GroupNormParams,
  LayerNormParams,
  FlattenParams,
  ReshapeParams,
  MultiHeadAttentionParams,
  EmbeddingParams,
  PositionalEncodingParams,
  LSTMParams,
  GRUParams,
  RNNParams,
  SplitParams,
  MergeParams,
  NetworkGraph,
  NetworkNode,
} from "../types";

// ---------------------------------------------------------------------------
// 参数验证
// ---------------------------------------------------------------------------

/** 检查必要参数是否存在且合法 */
export function validateLayerParams<T extends LayerType>(
  layerType: T,
  params: LayerParamsMap[T]
): void {
  switch (layerType) {
    case "Conv2d": {
      const p = params as Conv2dParams;
      requirePositiveInt(p.in_channels, "in_channels");
      requirePositiveInt(p.out_channels, "out_channels");
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      break;
    }
    case "ConvTranspose2d": {
      const p = params as ConvTranspose2dParams;
      requirePositiveInt(p.in_channels, "in_channels");
      requirePositiveInt(p.out_channels, "out_channels");
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      requireNonNegativeInt(p.output_padding, "output_padding");
      if (p.output_padding >= p.stride)
        throw new Error("ConvTranspose2d: output_padding 必须小于 stride");
      break;
    }
    case "Conv1d": {
      const p = params as Conv1dParams;
      requirePositiveInt(p.in_channels, "in_channels");
      requirePositiveInt(p.out_channels, "out_channels");
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      break;
    }
    case "ConvTranspose1d": {
      const p = params as ConvTranspose1dParams;
      requirePositiveInt(p.in_channels, "in_channels");
      requirePositiveInt(p.out_channels, "out_channels");
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      requireNonNegativeInt(p.output_padding, "output_padding");
      if (p.output_padding >= p.stride)
        throw new Error("ConvTranspose1d: output_padding 必须小于 stride");
      break;
    }
    case "DepthwiseConv2d": {
      const p = params as DepthwiseConv2dParams;
      requirePositiveInt(p.in_channels, "in_channels");
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      requirePositiveInt(p.depth_multiplier, "depth_multiplier");
      break;
    }
    case "SeparableConv2d": {
      const p = params as SeparableConv2dParams;
      requirePositiveInt(p.in_channels, "in_channels");
      requirePositiveInt(p.out_channels, "out_channels");
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      requirePositiveInt(p.depth_multiplier, "depth_multiplier");
      break;
    }
    case "Linear": {
      const p = params as LinearParams;
      requirePositiveInt(p.in_features, "in_features");
      requirePositiveInt(p.out_features, "out_features");
      break;
    }
    case "MaxPool2d": {
      const p = params as MaxPool2dParams;
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      break;
    }
    case "AvgPool2d": {
      const p = params as AvgPool2dParams;
      requirePositiveInt(p.kernel_size, "kernel_size");
      requirePositiveInt(p.stride, "stride");
      requireNonNegativeInt(p.padding, "padding");
      break;
    }
    case "GlobalAvgPool2d":
      break;
    case "AdaptiveAvgPool2d": {
      const p = params as AdaptiveAvgPool2dParams;
      if (!Array.isArray(p.output_size) || p.output_size.length !== 2)
        throw new Error("AdaptiveAvgPool2d: output_size 必须为 [H, W] 二元数组");
      for (const d of p.output_size) {
        if (!Number.isInteger(d) || d <= 0)
          throw new Error(`AdaptiveAvgPool2d: output_size 中的维度必须为正整数，收到 ${d}`);
      }
      break;
    }
    case "BatchNorm2d": {
      const p = params as BatchNorm2dParams;
      requirePositiveInt(p.num_features, "num_features");
      break;
    }
    case "GroupNorm": {
      const p = params as GroupNormParams;
      requirePositiveInt(p.num_groups, "num_groups");
      requirePositiveInt(p.num_channels, "num_channels");
      if (p.num_channels % p.num_groups !== 0)
        throw new Error("GroupNorm: num_channels 必须能被 num_groups 整除");
      if (p.eps !== undefined && p.eps <= 0)
        throw new Error("GroupNorm: eps 必须为正数");
      break;
    }
    case "LayerNorm": {
      const p = params as LayerNormParams;
      validatePositiveIntArray(p.normalized_shape, "LayerNorm", "normalized_shape");
      if (p.eps !== undefined && p.eps <= 0)
        throw new Error("LayerNorm: eps 必须为正数");
      break;
    }
    case "Flatten": {
      const p = params as FlattenParams;
      if (!Number.isInteger(p.start_dim))
        throw new Error("Flatten: start_dim 必须为整数");
      if (!Number.isInteger(p.end_dim))
        throw new Error("Flatten: end_dim 必须为整数");
      break;
    }
    case "Reshape": {
      const p = params as ReshapeParams;
      if (!Array.isArray(p.target_shape) || p.target_shape.length === 0)
        throw new Error("Reshape: target_shape 必须为非空数组");
      const negCount = p.target_shape.filter((d) => d === -1).length;
      if (negCount > 1)
        throw new Error("Reshape: target_shape 中最多只能有一个 -1");
      for (const d of p.target_shape) {
        if (d !== -1 && (d <= 0 || !Number.isInteger(d)))
          throw new Error(
            `Reshape: target_shape 中的维度必须为正整数或 -1，收到 ${d}`
          );
      }
      break;
    }
    case "MultiHeadAttention": {
      const p = params as MultiHeadAttentionParams;
      requirePositiveInt(p.embed_dim, "embed_dim");
      requirePositiveInt(p.num_heads, "num_heads");
      if (p.embed_dim % p.num_heads !== 0)
        throw new Error(
          `MultiHeadAttention: embed_dim (${p.embed_dim}) 必须能被 num_heads (${p.num_heads}) 整除`
        );
      if (p.dropout < 0 || p.dropout > 1)
        throw new Error("MultiHeadAttention: dropout 必须在 [0, 1] 范围内");
      break;
    }
    case "ReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
      break;
    case "Dropout": {
      const p = params as { p: number };
      if (p.p < 0 || p.p > 1)
        throw new Error("Dropout: p 必须在 [0, 1] 范围内");
      break;
    }
    case "Embedding": {
      const p = params as EmbeddingParams;
      requirePositiveInt(p.vocab_size, "vocab_size");
      requirePositiveInt(p.embed_dim, "embed_dim");
      break;
    }
    case "PositionalEncoding": {
      const p = params as PositionalEncodingParams;
      requirePositiveInt(p.embed_dim, "embed_dim");
      requirePositiveInt(p.max_len, "max_len");
      break;
    }
    case "LSTM":
    case "GRU":
    case "RNN": {
      const p = params as LSTMParams | GRUParams | RNNParams;
      requirePositiveInt(p.input_size, "input_size");
      requirePositiveInt(p.hidden_size, "hidden_size");
      requirePositiveInt(p.num_layers, "num_layers");
      if (typeof p.bidirectional !== "boolean")
        throw new Error(`${layerType}: bidirectional 必须为 boolean`);
      if (typeof p.batch_first !== "boolean")
        throw new Error(`${layerType}: batch_first 必须为 boolean`);
      break;
    }
    case "Split": {
      const p = params as SplitParams;
      if (!Number.isInteger(p.num_branches) || p.num_branches < 2)
        throw new Error("Split: num_branches 必须为 >= 2 的整数");
      break;
    }
    case "Merge": {
      const p = params as MergeParams;
      if (p.mode !== "add" && p.mode !== "concat")
        throw new Error("Merge: mode 必须为 'add' 或 'concat'");
      if (p.mode === "concat") {
        if (!Number.isInteger(p.dim) || p.dim < 0)
          throw new Error("Merge: dim 必须为非负整数");
      }
      break;
    }
    case "ResidualAdd":
      break;
    default:
      throw new Error(`未知的层类型: ${layerType}`);
  }
}

// ---------------------------------------------------------------------------
// 各层的 shape 计算
// ---------------------------------------------------------------------------

/**
 * Conv2d 输出形状计算
 *
 * 公式:
 *   H_out = floor((H_in + 2 * padding - kernel_size) / stride) + 1
 *   W_out = floor((W_in + 2 * padding - kernel_size) / stride) + 1
 *
 * 输入: [B, C_in, H_in, W_in]
 * 输出: [B, C_out, H_out, W_out]
 */
function calcConv2d(input: Shape, params: Conv2dParams): Shape {
  assertRank(input, 4, "Conv2d");
  const [B, C_in, H_in, W_in] = input;
  if (C_in !== params.in_channels)
    throw new Error(
      `Conv2d: 输入通道数 ${C_in} 与 in_channels ${params.in_channels} 不匹配`
    );

  const H_out =
    Math.floor(
      (H_in + 2 * params.padding - params.kernel_size) / params.stride
    ) + 1;
  const W_out =
    Math.floor(
      (W_in + 2 * params.padding - params.kernel_size) / params.stride
    ) + 1;

  if (H_out <= 0 || W_out <= 0)
    throw new Error(
      `Conv2d: 输出空间维度为非正数 (H_out=${H_out}, W_out=${W_out})，请检查 kernel/stride/padding`
    );

  return [B, params.out_channels, H_out, W_out]; // [B, C_out, H_out, W_out]
}

function calcConvTranspose2d(input: Shape, params: ConvTranspose2dParams): Shape {
  assertRank(input, 4, "ConvTranspose2d");
  const [B, C_in, H_in, W_in] = input;
  if (C_in !== params.in_channels)
    throw new Error(
      `ConvTranspose2d: 输入通道数 ${C_in} 与 in_channels ${params.in_channels} 不匹配`
    );

  const H_out =
    (H_in - 1) * params.stride - 2 * params.padding + params.kernel_size + params.output_padding;
  const W_out =
    (W_in - 1) * params.stride - 2 * params.padding + params.kernel_size + params.output_padding;

  if (H_out <= 0 || W_out <= 0)
    throw new Error(
      `ConvTranspose2d: 输出空间维度为非正数 (H_out=${H_out}, W_out=${W_out})`
    );

  return [B, params.out_channels, H_out, W_out];
}

function calcConv1d(input: Shape, params: Conv1dParams): Shape {
  assertRank(input, 3, "Conv1d");
  const [B, C_in, L_in] = input;
  if (C_in !== params.in_channels)
    throw new Error(
      `Conv1d: 输入通道数 ${C_in} 与 in_channels ${params.in_channels} 不匹配`
    );

  const L_out =
    Math.floor((L_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;
  if (L_out <= 0)
    throw new Error(`Conv1d: 输出长度为非正数 (L_out=${L_out})`);

  return [B, params.out_channels, L_out];
}

function calcConvTranspose1d(input: Shape, params: ConvTranspose1dParams): Shape {
  assertRank(input, 3, "ConvTranspose1d");
  const [B, C_in, L_in] = input;
  if (C_in !== params.in_channels)
    throw new Error(
      `ConvTranspose1d: 输入通道数 ${C_in} 与 in_channels ${params.in_channels} 不匹配`
    );

  const L_out =
    (L_in - 1) * params.stride - 2 * params.padding + params.kernel_size + params.output_padding;
  if (L_out <= 0)
    throw new Error(`ConvTranspose1d: 输出长度为非正数 (L_out=${L_out})`);

  return [B, params.out_channels, L_out];
}

function calcDepthwiseConv2d(input: Shape, params: DepthwiseConv2dParams): Shape {
  assertRank(input, 4, "DepthwiseConv2d");
  const [B, C_in, H_in, W_in] = input;
  if (C_in !== params.in_channels)
    throw new Error(
      `DepthwiseConv2d: 输入通道数 ${C_in} 与 in_channels ${params.in_channels} 不匹配`
    );

  const H_out =
    Math.floor((H_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;
  const W_out =
    Math.floor((W_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;
  if (H_out <= 0 || W_out <= 0)
    throw new Error(
      `DepthwiseConv2d: 输出空间维度为非正数 (H_out=${H_out}, W_out=${W_out})`
    );

  return [B, params.in_channels * params.depth_multiplier, H_out, W_out];
}

function calcSeparableConv2d(input: Shape, params: SeparableConv2dParams): Shape {
  assertRank(input, 4, "SeparableConv2d");
  const [B, C_in, H_in, W_in] = input;
  if (C_in !== params.in_channels)
    throw new Error(
      `SeparableConv2d: 输入通道数 ${C_in} 与 in_channels ${params.in_channels} 不匹配`
    );

  const H_out =
    Math.floor((H_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;
  const W_out =
    Math.floor((W_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;
  if (H_out <= 0 || W_out <= 0)
    throw new Error(
      `SeparableConv2d: 输出空间维度为非正数 (H_out=${H_out}, W_out=${W_out})`
    );

  return [B, params.out_channels, H_out, W_out];
}

/**
 * Linear 输出形状计算
 *
 * 公式: output = input @ W^T + b
 * 输入最后一维必须等于 in_features
 *
 * 输入: [..., in_features]
 * 输出: [..., out_features]
 */
function calcLinear(input: Shape, params: LinearParams): Shape {
  if (input.length < 1)
    throw new Error("Linear: 输入至少需要 1 维");
  const lastDim = input[input.length - 1];
  if (lastDim !== params.in_features)
    throw new Error(
      `Linear: 输入最后一维 ${lastDim} 与 in_features ${params.in_features} 不匹配`
    );

  return [...input.slice(0, -1), params.out_features]; // [..., out_features]
}

/**
 * MaxPool2d 输出形状计算
 *
 * 公式:
 *   H_out = floor((H_in + 2 * padding - kernel_size) / stride) + 1
 *   W_out = floor((W_in + 2 * padding - kernel_size) / stride) + 1
 *
 * 输入: [B, C, H_in, W_in]
 * 输出: [B, C, H_out, W_out]
 */
function calcMaxPool2d(input: Shape, params: MaxPool2dParams): Shape {
  assertRank(input, 4, "MaxPool2d");
  const [B, C, H_in, W_in] = input;

  const H_out =
    Math.floor(
      (H_in + 2 * params.padding - params.kernel_size) / params.stride
    ) + 1;
  const W_out =
    Math.floor(
      (W_in + 2 * params.padding - params.kernel_size) / params.stride
    ) + 1;

  if (H_out <= 0 || W_out <= 0)
    throw new Error(
      `MaxPool2d: 输出空间维度为非正数 (H_out=${H_out}, W_out=${W_out})，请检查 kernel/stride/padding`
    );

  return [B, C, H_out, W_out]; // [B, C, H_out, W_out]
}

function calcAvgPool2d(input: Shape, params: AvgPool2dParams): Shape {
  assertRank(input, 4, "AvgPool2d");
  const [B, C, H_in, W_in] = input;

  const H_out =
    Math.floor((H_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;
  const W_out =
    Math.floor((W_in + 2 * params.padding - params.kernel_size) / params.stride) + 1;

  if (H_out <= 0 || W_out <= 0)
    throw new Error(
      `AvgPool2d: 输出空间维度为非正数 (H_out=${H_out}, W_out=${W_out})`
    );

  return [B, C, H_out, W_out];
}

/**
 * AdaptiveAvgPool2d 输出形状计算
 *
 * 输出空间维度由 output_size 直接指定
 *
 * 输入: [B, C, H_in, W_in]
 * 输出: [B, C, output_size[0], output_size[1]]
 */
function calcAdaptiveAvgPool2d(input: Shape, params: AdaptiveAvgPool2dParams): Shape {
  assertRank(input, 4, "AdaptiveAvgPool2d");
  const [B, C] = input;
  return [B, C, params.output_size[0], params.output_size[1]]; // [B, C, H_out, W_out]
}

function calcGlobalAvgPool2d(input: Shape): Shape {
  assertRank(input, 4, "GlobalAvgPool2d");
  const [B, C] = input;
  return [B, C, 1, 1];
}

/**
 * BatchNorm2d 输出形状计算
 *
 * shape 保持不变，仅验证通道数是否匹配
 *
 * 输入: [B, C, H, W]
 * 输出: [B, C, H, W]
 */
function calcBatchNorm2d(input: Shape, params: BatchNorm2dParams): Shape {
  assertRank(input, 4, "BatchNorm2d");
  const C = input[1];
  if (C !== params.num_features)
    throw new Error(
      `BatchNorm2d: 通道数 ${C} 与 num_features ${params.num_features} 不匹配`
    );

  return [...input]; // [B, C, H, W] 不变
}

function calcGroupNorm(input: Shape, params: GroupNormParams): Shape {
  if (input.length < 2)
    throw new Error("GroupNorm: 输入至少需要 [B, C] 两维");
  const C = input[1];
  if (C !== params.num_channels)
    throw new Error(
      `GroupNorm: 输入通道数 ${C} 与 num_channels ${params.num_channels} 不匹配`
    );
  return [...input];
}

function calcLayerNorm(input: Shape, params: LayerNormParams): Shape {
  const normalized = params.normalized_shape;
  if (normalized.length > input.length)
    throw new Error("LayerNorm: normalized_shape 维度不能超过输入维度");

  const suffix = input.slice(input.length - normalized.length);
  const matches = suffix.every((dim, index) => dim === normalized[index]);
  if (!matches)
    throw new Error(
      `LayerNorm: 输入末尾维度 [${suffix.join(", ")}] 与 normalized_shape [${normalized.join(", ")}] 不匹配`
    );

  return [...input];
}

/**
 * Flatten 输出形状计算
 *
 * 将 start_dim 到 end_dim 之间的维度展平为一个维度
 * PyTorch 语义: end_dim 为 -1 时表示最后一维
 *
 * 输入: [d0, d1, ..., dn]
 * 输出: [d0, ..., d_{start-1}, prod(d_start..d_end), d_{end+1}, ..., dn]
 */
function calcFlatten(input: Shape, params: FlattenParams): Shape {
  const ndim = input.length;
  if (ndim === 0) throw new Error("Flatten: 输入不能为 0 维");

  // 将负索引转换为正索引（PyTorch 语义）
  const start = params.start_dim >= 0 ? params.start_dim : ndim + params.start_dim;
  const end = params.end_dim >= 0 ? params.end_dim : ndim + params.end_dim;

  if (start < 0 || start >= ndim)
    throw new Error(`Flatten: start_dim ${params.start_dim} 超出范围 [0, ${ndim - 1}]`);
  if (end < 0 || end >= ndim)
    throw new Error(`Flatten: end_dim ${params.end_dim} 超出范围 [0, ${ndim - 1}]`);
  if (start > end)
    throw new Error(`Flatten: start_dim (${start}) > end_dim (${end})`);

  const before = input.slice(0, start);
  const middle = input.slice(start, end + 1);
  const after = input.slice(end + 1);
  const flatDim = middle.reduce((a, b) => a * b, 1);

  return [...before, flatDim, ...after]; // [..., prod(middle), ...]
}

/**
 * Reshape 输出形状计算
 *
 * target_shape 中可以有一个 -1，表示该维度由总元素数自动推断
 * 总元素数必须保持不变
 *
 * 输入: 任意 shape
 * 输出: target_shape（-1 被推断后）
 */
function calcReshape(input: Shape, params: ReshapeParams): Shape {
  const totalIn = input.reduce((a, b) => a * b, 1);
  const target = [...params.target_shape];

  const negIdx = target.indexOf(-1);
  if (negIdx !== -1) {
    const knownProduct = target
      .filter((d) => d !== -1)
      .reduce((a, b) => a * b, 1);
    if (totalIn % knownProduct !== 0)
      throw new Error(
        `Reshape: 总元素数 ${totalIn} 不能被已知维度乘积 ${knownProduct} 整除`
      );
    target[negIdx] = totalIn / knownProduct;
  }

  const totalOut = target.reduce((a, b) => a * b, 1);
  if (totalIn !== totalOut)
    throw new Error(
      `Reshape: 输入元素数 ${totalIn} 与目标元素数 ${totalOut} 不匹配`
    );

  return target;
}

/**
 * MultiHeadAttention 输出形状计算
 *
 * PyTorch nn.MultiheadAttention 的输出:
 *   attn_output: [B, seq_len, embed_dim] (batch_first=True)
 *
 * 输入: [B, seq_len, embed_dim]
 * 输出: [B, seq_len, embed_dim]
 */
function calcMultiHeadAttention(
  input: Shape,
  params: MultiHeadAttentionParams
): Shape {
  assertRank(input, 3, "MultiHeadAttention");
  const [B, seq_len, dim] = input;
  if (dim !== params.embed_dim)
    throw new Error(
      `MultiHeadAttention: 输入 embed_dim ${dim} 与参数 embed_dim ${params.embed_dim} 不匹配`
    );

  return [B, seq_len, params.embed_dim]; // [B, seq_len, embed_dim]
}

function calcEmbedding(input: Shape, params: EmbeddingParams): Shape {
  if (input.length < 1)
    throw new Error("Embedding: 输入至少需要 1 维 token 索引");
  return [...input, params.embed_dim];
}

function calcPositionalEncoding(input: Shape, params: PositionalEncodingParams): Shape {
  assertRank(input, 3, "PositionalEncoding");
  const seqLen = input[1];
  const embedDim = input[2];
  if (embedDim !== params.embed_dim)
    throw new Error(
      `PositionalEncoding: 输入 embed_dim ${embedDim} 与参数 embed_dim ${params.embed_dim} 不匹配`
    );
  if (seqLen > params.max_len)
    throw new Error(
      `PositionalEncoding: 序列长度 ${seqLen} 超过 max_len ${params.max_len}`
    );
  return [...input];
}

function calcRecurrent(
  input: Shape,
  params: LSTMParams | GRUParams | RNNParams,
  layerName: string
): Shape {
  assertRank(input, 3, layerName);
  const featureDim = params.batch_first ? input[2] : input[2];
  if (featureDim !== params.input_size)
    throw new Error(
      `${layerName}: 输入特征数 ${featureDim} 与 input_size ${params.input_size} 不匹配`
    );
  const directions = params.bidirectional ? 2 : 1;
  const outputSize = params.hidden_size * directions;
  return params.batch_first
    ? [input[0], input[1], outputSize]
    : [input[0], input[1], outputSize];
}

/**
 * ReLU / Dropout: shape 保持不变（element-wise 操作）
 *
 * 输入: 任意 shape
 * 输出: 同输入
 */
function calcIdentity(input: Shape): Shape {
  return [...input];
}

/**
 * Split: pass-through，输出 shape = 输入 shape
 * 实际分支由 edges 定义，这里仅做 shape 传播
 */
function calcSplit(input: Shape): Shape {
  return [...input]; // pass-through
}

/**
 * Merge: 合并多个分支的 shape
 * - add 模式: 所有输入 shape 必须相同，输出 = 输入
 * - concat 模式: 沿指定 dim 拼接
 *
 * 单输入退化场景（线性模式下）：直接 pass-through
 */
function calcMerge(input: Shape): Shape {
  // 在线性模式下，Merge 只有单输入，直接 pass-through
  return [...input];
}

// ---------------------------------------------------------------------------
// 主入口
// ---------------------------------------------------------------------------

/**
 * 计算给定层的输出形状
 *
 * @param inputShape - 输入张量形状
 * @param layerType  - 层类型
 * @param params     - 层参数
 * @returns 输出张量形状
 * @throws 参数非法或 shape 不匹配时抛出描述性错误
 */
export function calculateOutputShape<T extends LayerType>(
  inputShape: Shape,
  layerType: T,
  params: LayerParamsMap[T]
): Shape {
  validateLayerParams(layerType, params);

  switch (layerType) {
    case "Conv2d":
      return calcConv2d(inputShape, params as Conv2dParams);
    case "ConvTranspose2d":
      return calcConvTranspose2d(inputShape, params as ConvTranspose2dParams);
    case "Conv1d":
      return calcConv1d(inputShape, params as Conv1dParams);
    case "ConvTranspose1d":
      return calcConvTranspose1d(inputShape, params as ConvTranspose1dParams);
    case "DepthwiseConv2d":
      return calcDepthwiseConv2d(inputShape, params as DepthwiseConv2dParams);
    case "SeparableConv2d":
      return calcSeparableConv2d(inputShape, params as SeparableConv2dParams);
    case "Linear":
      return calcLinear(inputShape, params as LinearParams);
    case "MaxPool2d":
      return calcMaxPool2d(inputShape, params as MaxPool2dParams);
    case "AvgPool2d":
      return calcAvgPool2d(inputShape, params as AvgPool2dParams);
    case "AdaptiveAvgPool2d":
      return calcAdaptiveAvgPool2d(inputShape, params as AdaptiveAvgPool2dParams);
    case "GlobalAvgPool2d":
      return calcGlobalAvgPool2d(inputShape);
    case "BatchNorm2d":
      return calcBatchNorm2d(inputShape, params as BatchNorm2dParams);
    case "GroupNorm":
      return calcGroupNorm(inputShape, params as GroupNormParams);
    case "LayerNorm":
      return calcLayerNorm(inputShape, params as LayerNormParams);
    case "Flatten":
      return calcFlatten(inputShape, params as FlattenParams);
    case "Reshape":
      return calcReshape(inputShape, params as ReshapeParams);
    case "MultiHeadAttention":
      return calcMultiHeadAttention(
        inputShape,
        params as MultiHeadAttentionParams
      );
    case "Embedding":
      return calcEmbedding(inputShape, params as EmbeddingParams);
    case "PositionalEncoding":
      return calcPositionalEncoding(inputShape, params as PositionalEncodingParams);
    case "LSTM":
      return calcRecurrent(inputShape, params as LSTMParams, "LSTM");
    case "GRU":
      return calcRecurrent(inputShape, params as GRUParams, "GRU");
    case "RNN":
      return calcRecurrent(inputShape, params as RNNParams, "RNN");
    case "ReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
    case "Dropout":
      return calcIdentity(inputShape);
    case "Split":
      return calcSplit(inputShape);
    case "Merge":
      return calcMerge(inputShape);
    case "ResidualAdd":
      return calcMerge(inputShape);
    default:
      throw new Error(`未知的层类型: ${layerType}`);
  }
}

// ---------------------------------------------------------------------------
// DAG 拓扑传播
// ---------------------------------------------------------------------------

/**
 * 对 DAG 网络图做拓扑排序并传播 shape。
 * edges 为空时退化为线性序列行为（向后兼容）。
 */
export function recalcGraphShapes(graph: NetworkGraph): NetworkNode[] {
  const { nodes, edges, inputShape } = graph;

  // ---- edges 为空：线性序列（向后兼容） ----
  if (edges.length === 0) {
    let currentShape: Shape | null = inputShape;
    return nodes.map((node) => {
      const inShape = currentShape;
      let outShape: Shape | null = null;
      if (inShape !== null) {
        try {
          outShape = calculateOutputShape(inShape, node.type, node.params);
        } catch {
          outShape = null;
        }
      }
      currentShape = outShape;
      return { ...node, inputShape: inShape, outputShape: outShape };
    });
  }

  // ---- DAG 模式：拓扑排序 + 多输入传播 ----
  const nodeMap = new Map(nodes.map((n) => [n.id, { ...n }]));
  const inDegree = new Map<string, number>();
  const adjList = new Map<string, string[]>();
  const reverseAdj = new Map<string, string[]>(); // 反向邻接：target -> sources

  for (const node of nodes) {
    inDegree.set(node.id, 0);
    adjList.set(node.id, []);
    reverseAdj.set(node.id, []);
  }
  for (const edge of edges) {
    adjList.get(edge.sourceId)?.push(edge.targetId);
    reverseAdj.get(edge.targetId)?.push(edge.sourceId);
    inDegree.set(edge.targetId, (inDegree.get(edge.targetId) ?? 0) + 1);
  }

  // 找到入度为 0 的节点（根节点）
  const queue: string[] = [];
  for (const [id, deg] of inDegree) {
    if (deg === 0) queue.push(id);
  }

  const shapeMap = new Map<string, Shape | null>();

  while (queue.length > 0) {
    const id = queue.shift()!;
    const node = nodeMap.get(id);
    if (!node) continue;

    // 确定输入 shape
    const sources = reverseAdj.get(id) ?? [];
    let inShape: Shape | null;

    if (sources.length === 0) {
      // 根节点：使用网络输入 shape
      inShape = inputShape;
    } else if (sources.length === 1) {
      // 单输入
      inShape = shapeMap.get(sources[0]) ?? null;
    } else {
      // 多输入（Merge 节点）
      const inputShapes = sources.map((s) => shapeMap.get(s)).filter((s): s is Shape => s !== null);
      if (inputShapes.length === 0) {
        inShape = null;
      } else if (node.type === "Merge" || node.type === "ResidualAdd") {
        const mergeParams = node.params as MergeParams;
        const mode = node.type === "ResidualAdd" ? "add" : mergeParams.mode;
        if (mode === "add") {
          // add 模式：验证所有输入 shape 相同
          const ref = inputShapes[0];
          const allSame = inputShapes.every(
            (s) => s.length === ref.length && s.every((d, i) => d === ref[i])
          );
          if (!allSame) {
            inShape = null; // shape 不一致，标记错误
          } else {
            inShape = ref;
          }
        } else {
          // concat 模式：沿 dim 维求和
          const ref = inputShapes[0];
          const dim = mergeParams.dim;
          if (dim >= ref.length) {
            inShape = null;
          } else {
            const result = [...ref];
            for (let i = 1; i < inputShapes.length; i++) {
              result[dim] += inputShapes[i][dim];
            }
            inShape = result;
          }
        }
      } else {
        // 非 Merge 节点多输入（不应发生），取第一个
        inShape = inputShapes[0];
      }
    }

    // 计算输出 shape
    let outShape: Shape | null = null;
    if (inShape !== null) {
      try {
        if ((node.type === "Merge" || node.type === "ResidualAdd") && sources.length > 1) {
          // Merge 的 shape 已在上面计算好，直接使用 inShape 作为输出
          outShape = inShape;
        } else {
          outShape = calculateOutputShape(inShape, node.type, node.params);
        }
      } catch {
        outShape = null;
      }
    }

    node.inputShape = inShape;
    node.outputShape = outShape;
    shapeMap.set(id, outShape);

    // 推进下游节点
    for (const next of adjList.get(id) ?? []) {
      const newDeg = (inDegree.get(next) ?? 1) - 1;
      inDegree.set(next, newDeg);
      if (newDeg === 0) queue.push(next);
    }
  }

  // 按原始顺序返回更新后的节点
  return nodes.map((n) => nodeMap.get(n.id) ?? n);
}

// ---------------------------------------------------------------------------
// 辅助函数
// ---------------------------------------------------------------------------

function assertRank(shape: Shape, expected: number, layer: string): void {
  if (shape.length !== expected)
    throw new Error(
      `${layer}: 期望 ${expected} 维输入，收到 ${shape.length} 维 [${shape}]`
    );
}

function requirePositiveInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value <= 0)
    throw new Error(`${name} 必须为正整数，收到 ${value}`);
}

function requireNonNegativeInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 0)
    throw new Error(`${name} 必须为非负整数，收到 ${value}`);
}

function validatePositiveIntArray(value: number[], layer: string, name: string): void {
  if (!Array.isArray(value) || value.length === 0)
    throw new Error(`${layer}: ${name} 必须为非空数组`);
  for (const dim of value) {
    if (!Number.isInteger(dim) || dim <= 0)
      throw new Error(`${layer}: ${name} 中的维度必须为正整数，收到 ${dim}`);
  }
}
