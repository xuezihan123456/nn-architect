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
  Dropout: {
    type: "Dropout",
    ...getLayerDisplayMeta("Dropout"),
    defaultParams: {
      p: 0.5,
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
};

export const layerCategories: {
  name: string;
  layers: LayerType[];
}[] = [
  { name: "卷积层", layers: ["Conv2d"] },
  { name: "池化层", layers: ["MaxPool2d", "AdaptiveAvgPool2d"] },
  { name: "全连接层", layers: ["Linear"] },
  { name: "归一化", layers: ["BatchNorm2d"] },
  { name: "激活函数", layers: ["ReLU"] },
  { name: "正则化", layers: ["Dropout"] },
  { name: "形状操作", layers: ["Flatten", "Reshape"] },
  { name: "注意力", layers: ["MultiHeadAttention"] },
  { name: "分支控制", layers: ["Split", "Merge"] },
];
