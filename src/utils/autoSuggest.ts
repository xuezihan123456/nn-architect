import type { LayerType, Shape, LayerParamsMap, NetworkNode } from "../types";

/** 超参建议结果 */
export interface SuggestedParams {
  params: LayerParamsMap[LayerType];
  reason: string;
}

/**
 * 根据层类型、输入形状和网络上下文，自动推荐最佳超参数。
 * 基于常见 CNN/Transformer 设计经验规则。
 */
export function suggestHyperparams(
  layerType: LayerType,
  inputShape: Shape | null,
  prevNodes: NetworkNode[]
): SuggestedParams | null {
  if (!inputShape || inputShape.length === 0) return null;

  switch (layerType) {
    case "Conv2d":
      return suggestConv2d(inputShape, prevNodes);
    case "Linear":
      return suggestLinear(inputShape, prevNodes);
    case "MaxPool2d":
      return suggestMaxPool2d(inputShape);
    case "AdaptiveAvgPool2d":
      return { params: { output_size: [1, 1] }, reason: "全局平均池化，常用于分类网络末端" };
    case "BatchNorm2d":
      return suggestBatchNorm2d(inputShape, prevNodes);
    case "Flatten":
      return { params: { start_dim: 1, end_dim: -1 }, reason: "保留 batch 维，展平其余维度" };
    case "Dropout":
      return suggestDropout(prevNodes);
    case "MultiHeadAttention":
      return suggestAttention(inputShape);
    case "Split":
      return { params: { num_branches: 2 }, reason: "双分支是最常见的分支模式" };
    case "Merge":
      return { params: { mode: "add", dim: 1 }, reason: "残差连接使用 add 模式" };
    default:
      return null;
  }
}

function suggestConv2d(inputShape: Shape, prevNodes: NetworkNode[]): SuggestedParams {
  const inChannels = inputShape.length >= 4 ? inputShape[1] : 3;
  const spatialSize = inputShape.length >= 4 ? Math.min(inputShape[2], inputShape[3]) : 32;

  const prevConv = prevNodes.filter((n) => n.type === "Conv2d");
  let outChannels = 64;
  if (prevConv.length > 0) {
    const lastOut = (prevConv[prevConv.length - 1].params as LayerParamsMap["Conv2d"]).out_channels;
    outChannels = Math.min(lastOut * 2, 512);
  }

  const kernelSize = spatialSize <= 8 ? 1 : 3;
  const padding = kernelSize === 3 ? 1 : 0;

  return {
    params: { in_channels: inChannels, out_channels: outChannels, kernel_size: kernelSize, stride: 1, padding },
    reason: kernelSize === 1
      ? "空间尺寸较小，使用 1x1 卷积"
      : `通道数从 ${inChannels} → ${outChannels}，标准 3x3 卷积`,
  };
}

function suggestLinear(inputShape: Shape, prevNodes: NetworkNode[]): SuggestedParams {
  const lastDim = inputShape[inputShape.length - 1];

  const prevLinear = prevNodes.filter((n) => n.type === "Linear");
  let outFeatures: number;
  if (prevLinear.length > 0) {
    const lastOut = (prevLinear[prevLinear.length - 1].params as LayerParamsMap["Linear"]).out_features;
    outFeatures = Math.max(Math.round(lastOut / 2), 32);
  } else {
    outFeatures = Math.max(Math.round(lastDim / 4), 64);
  }

  return {
    params: { in_features: lastDim, out_features: outFeatures },
    reason: `输入 ${lastDim} 维 → 输出 ${outFeatures} 维（逐步压缩）`,
  };
}

function suggestMaxPool2d(inputShape: Shape): SuggestedParams {
  const spatialSize = inputShape.length >= 4 ? Math.min(inputShape[2], inputShape[3]) : 32;

  if (spatialSize <= 8) {
    return { params: { kernel_size: 2, stride: 2, padding: 0 }, reason: "空间尺寸较小，2x2 池化减半" };
  }
  return { params: { kernel_size: 2, stride: 2, padding: 0 }, reason: "标准 2x2 最大池化，空间尺寸减半" };
}

function suggestBatchNorm2d(inputShape: Shape, prevNodes: NetworkNode[]): SuggestedParams {
  let numFeatures = inputShape.length >= 4 ? inputShape[1] : 64;

  const prevNode = prevNodes[prevNodes.length - 1];
  if (prevNode?.type === "Conv2d") {
    numFeatures = (prevNode.params as LayerParamsMap["Conv2d"]).out_channels;
  }

  return {
    params: { num_features: numFeatures },
    reason: `匹配前一层通道数 ${numFeatures}`,
  };
}

function suggestDropout(prevNodes: NetworkNode[]): SuggestedParams {
  const prevNode = prevNodes[prevNodes.length - 1];
  if (prevNode?.type === "Linear") {
    return { params: { p: 0.5 }, reason: "全连接层后使用 0.5 dropout" };
  }
  return { params: { p: 0.1 }, reason: "卷积区域后使用较低的 0.1 dropout" };
}

function suggestAttention(inputShape: Shape): SuggestedParams {
  const embedDim = inputShape.length >= 3 ? inputShape[inputShape.length - 1] : 512;
  let numHeads = 8;
  while (embedDim % numHeads !== 0 && numHeads > 1) {
    numHeads--;
  }

  return {
    params: { embed_dim: embedDim, num_heads: numHeads, dropout: 0.1 },
    reason: `嵌入维度 ${embedDim}，${numHeads} 头注意力`,
  };
}
