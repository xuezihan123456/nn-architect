/** 支持的层类型 */
export type LayerType =
  | "Conv2d"
  | "Linear"
  | "MaxPool2d"
  | "AdaptiveAvgPool2d"
  | "BatchNorm2d"
  | "Flatten"
  | "Reshape"
  | "MultiHeadAttention"
  | "ReLU"
  | "Dropout"
  | "Split"
  | "Merge"
  | "ConvTranspose2d"
  | "GroupNorm"
  | "LayerNorm"
  | "GELU"
  | "SiLU"
  | "Sigmoid"
  | "Tanh"
  | "AvgPool2d"
  | "GlobalAvgPool2d"
  | "Embedding"
  | "PositionalEncoding"
  | "LSTM"
  | "GRU"
  | "RNN"
  | "Conv1d"
  | "ConvTranspose1d"
  | "DepthwiseConv2d"
  | "SeparableConv2d"
  | "ResidualAdd";

/** 形状：支持1-4维张量 */
export type Shape = number[];

/** Conv2d 层参数 */
export interface Conv2dParams {
  in_channels: number;
  out_channels: number;
  kernel_size: number;
  stride: number;
  padding: number;
}

export interface ConvTranspose2dParams {
  in_channels: number;
  out_channels: number;
  kernel_size: number;
  stride: number;
  padding: number;
  output_padding: number;
}

export interface Conv1dParams {
  in_channels: number;
  out_channels: number;
  kernel_size: number;
  stride: number;
  padding: number;
}

export interface ConvTranspose1dParams {
  in_channels: number;
  out_channels: number;
  kernel_size: number;
  stride: number;
  padding: number;
  output_padding: number;
}

export interface DepthwiseConv2dParams {
  in_channels: number;
  kernel_size: number;
  stride: number;
  padding: number;
  depth_multiplier: number;
}

export interface SeparableConv2dParams {
  in_channels: number;
  out_channels: number;
  kernel_size: number;
  stride: number;
  padding: number;
  depth_multiplier: number;
}

/** Linear 层参数 */
export interface LinearParams {
  in_features: number;
  out_features: number;
}

/** MaxPool2d 层参数 */
export interface MaxPool2dParams {
  kernel_size: number;
  stride: number;
  padding: number;
}

export interface AvgPool2dParams {
  kernel_size: number;
  stride: number;
  padding: number;
}

export type GlobalAvgPool2dParams = Record<string, never>;

/** AdaptiveAvgPool2d 层参数 */
export interface AdaptiveAvgPool2dParams {
  output_size: number[];  // [H, W] 如 [1, 1] 或 [7, 7]
}

/** BatchNorm2d 层参数 */
export interface BatchNorm2dParams {
  num_features: number;
}

export interface GroupNormParams {
  num_groups: number;
  num_channels: number;
  eps?: number;
}

export interface LayerNormParams {
  normalized_shape: number[];
  eps?: number;
}

/** Flatten 层参数 */
export interface FlattenParams {
  start_dim: number;
  end_dim: number;
}

/** Reshape 层参数 */
export interface ReshapeParams {
  target_shape: number[];
}

/** MultiHeadAttention 层参数 */
export interface MultiHeadAttentionParams {
  embed_dim: number;
  num_heads: number;
  dropout: number;
}

/** ReLU 层参数（无参数） */
export type ReLUParams = Record<string, never>;

export type GELUParams = Record<string, never>;
export type SiLUParams = Record<string, never>;
export type SigmoidParams = Record<string, never>;
export type TanhParams = Record<string, never>;

/** Dropout 层参数 */
export interface DropoutParams {
  p: number;
}

export interface EmbeddingParams {
  vocab_size: number;
  embed_dim: number;
}

export interface PositionalEncodingParams {
  embed_dim: number;
  max_len: number;
}

export interface RecurrentParams {
  input_size: number;
  hidden_size: number;
  num_layers: number;
  bidirectional: boolean;
  batch_first: boolean;
}

export type LSTMParams = RecurrentParams;
export type GRUParams = RecurrentParams;
export type RNNParams = RecurrentParams;

/** Split 层参数：1输入N输出，将同一张量送入多条分支 */
export interface SplitParams {
  num_branches: number;  // 分支数量，默认 2
}

/** Merge 层参数：N输入1输出，合并多条分支 */
export interface MergeParams {
  mode: "add" | "concat";  // add=残差加法, concat=拼接
  dim: number;             // concat 时的拼接维度，默认 1（通道维）
}

export type ResidualAddParams = Record<string, never>;

/** 层参数联合类型：每种层类型对应其参数接口 */
export interface LayerParamsMap {
  Conv2d: Conv2dParams;
  ConvTranspose2d: ConvTranspose2dParams;
  Conv1d: Conv1dParams;
  ConvTranspose1d: ConvTranspose1dParams;
  DepthwiseConv2d: DepthwiseConv2dParams;
  SeparableConv2d: SeparableConv2dParams;
  Linear: LinearParams;
  MaxPool2d: MaxPool2dParams;
  AvgPool2d: AvgPool2dParams;
  GlobalAvgPool2d: GlobalAvgPool2dParams;
  AdaptiveAvgPool2d: AdaptiveAvgPool2dParams;
  BatchNorm2d: BatchNorm2dParams;
  GroupNorm: GroupNormParams;
  LayerNorm: LayerNormParams;
  Flatten: FlattenParams;
  Reshape: ReshapeParams;
  MultiHeadAttention: MultiHeadAttentionParams;
  ReLU: ReLUParams;
  GELU: GELUParams;
  SiLU: SiLUParams;
  Sigmoid: SigmoidParams;
  Tanh: TanhParams;
  Dropout: DropoutParams;
  Embedding: EmbeddingParams;
  PositionalEncoding: PositionalEncodingParams;
  LSTM: LSTMParams;
  GRU: GRUParams;
  RNN: RNNParams;
  Split: SplitParams;
  Merge: MergeParams;
  ResidualAdd: ResidualAddParams;
}

/** 通用层配置 */
export interface LayerConfig<T extends LayerType = LayerType> {
  type: T;
  displayName: string;
  defaultParams: LayerParamsMap[T];
  description: string;
}

/** 网络中的一个节点 */
export interface NetworkNode<T extends LayerType = LayerType> {
  id: string;
  type: T;
  params: LayerParamsMap[T];
  inputShape: Shape | null;
  outputShape: Shape | null;
  /** 节点在画布上的位置 */
  position: { x: number; y: number };
}

/** 连接两个节点的边 */
export interface NetworkEdge {
  id: string;
  sourceId: string;
  targetId: string;
}

/** 整个网络图的状态 */
export interface NetworkGraph {
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  /** 输入张量形状，如 [1, 3, 224, 224] 表示 batch=1, C=3, H=224, W=224 */
  inputShape: Shape;
  /** v2 optional provenance and lifecycle metadata. */
  metadata?: GraphMetadata;
  /** Optional external or embedded model weights metadata. */
  weights?: ModelWeights;
  /** Optional measured or estimated benchmark records. */
  benchmarks?: BenchmarkRecord[];
}

export interface GraphMetadata {
  source?: "manual" | "parsed" | "llm" | "hf-hub";
  sourceRef?: string;
  parentArchitecture?: string;
  tags?: string[];
  createdAt?: number;
  modifiedAt?: number;
}

export interface ModelWeights {
  format: "onnx" | "safetensors";
  data?: Uint8Array;
  url?: string;
  shaSum: string;
}

export interface BenchmarkRecord {
  device: string;
  latencyMs: {
    p50: number;
    p95: number;
    p99?: number;
  };
  measuredAt: number;
  runner?: "onnxruntime-web" | "static-estimate";
}
