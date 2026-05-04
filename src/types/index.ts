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
  | "Merge";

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

/** AdaptiveAvgPool2d 层参数 */
export interface AdaptiveAvgPool2dParams {
  output_size: number[];  // [H, W] 如 [1, 1] 或 [7, 7]
}

/** BatchNorm2d 层参数 */
export interface BatchNorm2dParams {
  num_features: number;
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

/** Dropout 层参数 */
export interface DropoutParams {
  p: number;
}

/** Split 层参数：1输入N输出，将同一张量送入多条分支 */
export interface SplitParams {
  num_branches: number;  // 分支数量，默认 2
}

/** Merge 层参数：N输入1输出，合并多条分支 */
export interface MergeParams {
  mode: "add" | "concat";  // add=残差加法, concat=拼接
  dim: number;             // concat 时的拼接维度，默认 1（通道维）
}

/** 层参数联合类型：每种层类型对应其参数接口 */
export interface LayerParamsMap {
  Conv2d: Conv2dParams;
  Linear: LinearParams;
  MaxPool2d: MaxPool2dParams;
  AdaptiveAvgPool2d: AdaptiveAvgPool2dParams;
  BatchNorm2d: BatchNorm2dParams;
  Flatten: FlattenParams;
  Reshape: ReshapeParams;
  MultiHeadAttention: MultiHeadAttentionParams;
  ReLU: ReLUParams;
  Dropout: DropoutParams;
  Split: SplitParams;
  Merge: MergeParams;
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
}
