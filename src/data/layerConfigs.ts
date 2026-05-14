import type { LayerConfig, LayerType } from "../types";
import { getLayerDisplayMeta } from "../utils/uiText";

export const layerConfigs: Record<LayerType, LayerConfig> = {
  Conv2d: {
    type: "Conv2d",
    ...getLayerDisplayMeta("Conv2d"),
    defaultParams: {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    },
  },
  ConvTranspose2d: {
    type: "ConvTranspose2d",
    ...getLayerDisplayMeta("ConvTranspose2d"),
    defaultParams: {
      in_channels: 64,
      out_channels: 32,
      kernel_size: 4,
      stride: 2,
      padding: 1,
      output_padding: 0,
    },
  },
  Conv1d: {
    type: "Conv1d",
    ...getLayerDisplayMeta("Conv1d"),
    defaultParams: {
      in_channels: 16,
      out_channels: 32,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    },
  },
  ConvTranspose1d: {
    type: "ConvTranspose1d",
    ...getLayerDisplayMeta("ConvTranspose1d"),
    defaultParams: {
      in_channels: 32,
      out_channels: 16,
      kernel_size: 4,
      stride: 2,
      padding: 1,
      output_padding: 0,
    },
  },
  DepthwiseConv2d: {
    type: "DepthwiseConv2d",
    ...getLayerDisplayMeta("DepthwiseConv2d"),
    defaultParams: {
      in_channels: 32,
      kernel_size: 3,
      stride: 1,
      padding: 1,
      depth_multiplier: 1,
    },
  },
  SeparableConv2d: {
    type: "SeparableConv2d",
    ...getLayerDisplayMeta("SeparableConv2d"),
    defaultParams: {
      in_channels: 32,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
      depth_multiplier: 1,
    },
  },
  Linear: {
    type: "Linear",
    ...getLayerDisplayMeta("Linear"),
    defaultParams: {
      in_features: 512,
      out_features: 256,
    },
  },
  MaxPool2d: {
    type: "MaxPool2d",
    ...getLayerDisplayMeta("MaxPool2d"),
    defaultParams: {
      kernel_size: 2,
      stride: 2,
      padding: 0,
    },
  },
  AvgPool2d: {
    type: "AvgPool2d",
    ...getLayerDisplayMeta("AvgPool2d"),
    defaultParams: {
      kernel_size: 2,
      stride: 2,
      padding: 0,
    },
  },
  GlobalAvgPool2d: {
    type: "GlobalAvgPool2d",
    ...getLayerDisplayMeta("GlobalAvgPool2d"),
    defaultParams: {},
  },
  AdaptiveAvgPool2d: {
    type: "AdaptiveAvgPool2d",
    ...getLayerDisplayMeta("AdaptiveAvgPool2d"),
    defaultParams: {
      output_size: [1, 1],
    },
  },
  BatchNorm2d: {
    type: "BatchNorm2d",
    ...getLayerDisplayMeta("BatchNorm2d"),
    defaultParams: {
      num_features: 64,
    },
  },
  GroupNorm: {
    type: "GroupNorm",
    ...getLayerDisplayMeta("GroupNorm"),
    defaultParams: {
      num_groups: 8,
      num_channels: 64,
      eps: 0.00001,
    },
  },
  LayerNorm: {
    type: "LayerNorm",
    ...getLayerDisplayMeta("LayerNorm"),
    defaultParams: {
      normalized_shape: [512],
      eps: 0.00001,
    },
  },
  Flatten: {
    type: "Flatten",
    ...getLayerDisplayMeta("Flatten"),
    defaultParams: {
      start_dim: 1,
      end_dim: -1,
    },
  },
  Reshape: {
    type: "Reshape",
    ...getLayerDisplayMeta("Reshape"),
    defaultParams: {
      target_shape: [-1],
    },
  },
  MultiHeadAttention: {
    type: "MultiHeadAttention",
    ...getLayerDisplayMeta("MultiHeadAttention"),
    defaultParams: {
      embed_dim: 512,
      num_heads: 8,
      dropout: 0.0,
    },
  },
  ReLU: {
    type: "ReLU",
    ...getLayerDisplayMeta("ReLU"),
    defaultParams: {},
  },
  GELU: {
    type: "GELU",
    ...getLayerDisplayMeta("GELU"),
    defaultParams: {},
  },
  SiLU: {
    type: "SiLU",
    ...getLayerDisplayMeta("SiLU"),
    defaultParams: {},
  },
  Sigmoid: {
    type: "Sigmoid",
    ...getLayerDisplayMeta("Sigmoid"),
    defaultParams: {},
  },
  Tanh: {
    type: "Tanh",
    ...getLayerDisplayMeta("Tanh"),
    defaultParams: {},
  },
  Dropout: {
    type: "Dropout",
    ...getLayerDisplayMeta("Dropout"),
    defaultParams: {
      p: 0.5,
    },
  },
  Embedding: {
    type: "Embedding",
    ...getLayerDisplayMeta("Embedding"),
    defaultParams: {
      vocab_size: 1000,
      embed_dim: 128,
    },
  },
  PositionalEncoding: {
    type: "PositionalEncoding",
    ...getLayerDisplayMeta("PositionalEncoding"),
    defaultParams: {
      embed_dim: 128,
      max_len: 512,
    },
  },
  LSTM: {
    type: "LSTM",
    ...getLayerDisplayMeta("LSTM"),
    defaultParams: {
      input_size: 128,
      hidden_size: 128,
      num_layers: 1,
      bidirectional: false,
      batch_first: true,
    },
  },
  GRU: {
    type: "GRU",
    ...getLayerDisplayMeta("GRU"),
    defaultParams: {
      input_size: 128,
      hidden_size: 128,
      num_layers: 1,
      bidirectional: false,
      batch_first: true,
    },
  },
  RNN: {
    type: "RNN",
    ...getLayerDisplayMeta("RNN"),
    defaultParams: {
      input_size: 128,
      hidden_size: 128,
      num_layers: 1,
      bidirectional: false,
      batch_first: true,
    },
  },
  Split: {
    type: "Split",
    ...getLayerDisplayMeta("Split"),
    defaultParams: {
      num_branches: 2,
    },
  },
  Merge: {
    type: "Merge",
    ...getLayerDisplayMeta("Merge"),
    defaultParams: {
      mode: "add",
      dim: 1,
    },
  },
  ResidualAdd: {
    type: "ResidualAdd",
    ...getLayerDisplayMeta("ResidualAdd"),
    defaultParams: {},
  },
};

export const layerCategories: {
  name: string;
  layers: LayerType[];
}[] = [
  { name: "卷积层", layers: ["Conv2d", "ConvTranspose2d", "Conv1d", "ConvTranspose1d", "DepthwiseConv2d", "SeparableConv2d"] },
  { name: "池化层", layers: ["MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d", "GlobalAvgPool2d"] },
  { name: "全连接层", layers: ["Linear"] },
  { name: "序列/嵌入", layers: ["Embedding", "PositionalEncoding", "LSTM", "GRU", "RNN"] },
  { name: "归一化", layers: ["BatchNorm2d", "GroupNorm", "LayerNorm"] },
  { name: "激活函数", layers: ["ReLU", "GELU", "SiLU", "Sigmoid", "Tanh"] },
  { name: "正则化", layers: ["Dropout"] },
  { name: "形状操作", layers: ["Flatten", "Reshape"] },
  { name: "注意力", layers: ["MultiHeadAttention"] },
  { name: "分支控制", layers: ["Split", "Merge", "ResidualAdd"] },
];
