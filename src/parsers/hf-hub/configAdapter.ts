import type { LayerParamsMap, LayerType, NetworkEdge, NetworkGraph, NetworkNode } from "../../types";
import { recalcGraphShapes } from "../../utils/shapeCalculator";
import { detectModelType } from "./modelTypes";
import type { HfParseResult, HfTransformersConfig } from "./types";

interface NodeSpec {
  type: LayerType;
  params: LayerParamsMap[LayerType];
}

export function parseHfConfig(
  modelId: string,
  config: HfTransformersConfig
): HfParseResult {
  const modelType = detectModelType(modelId, config);

  switch (modelType) {
    case "resnet":
      return buildResNetGraph(modelId, config);
    case "vit":
      return buildVitApproximation(modelId, config);
    case "unknown":
      throw new Error(
        `Unsupported HuggingFace model_type: ${config.model_type ?? config.architecture ?? "unknown"}`
      );
    default:
      return exhaustiveModelType(modelType);
  }
}

function buildResNetGraph(modelId: string, config: HfTransformersConfig): HfParseResult {
  const depths = config.depths?.length ? config.depths : inferResNetDepths(modelId, config);
  const hiddenSizes = config.hidden_sizes?.length
    ? config.hidden_sizes
    : [256, 512, 1024, 2048];
  const numChannels = config.num_channels ?? 3;
  const imageSize = config.image_size ?? 224;
  const numLabels = config.num_labels ?? 1000;
  const specs: NodeSpec[] = [
    conv(numChannels, 64, 7, 2, 3),
    bn(64),
    relu(),
    pool(3, 2, 1),
  ];
  let currentChannels = 64;

  hiddenSizes.forEach((stageChannels, stageIndex) => {
    const blockCount = depths[stageIndex] ?? 1;
    const width = Math.max(1, Math.floor(stageChannels / 4));

    for (let block = 0; block < blockCount; block += 1) {
      specs.push(conv(currentChannels, width, 1, 1, 0), bn(width), relu());
      specs.push(
        conv(width, width, 3, stageIndex > 0 && block === 0 ? 2 : 1, 1),
        bn(width),
        relu()
      );
      specs.push(conv(width, stageChannels, 1, 1, 0), bn(stageChannels), relu());
      currentChannels = stageChannels;
    }
  });

  specs.push(
    { type: "AdaptiveAvgPool2d", params: { output_size: [1, 1] } },
    { type: "Flatten", params: { start_dim: 1, end_dim: -1 } },
    { type: "Linear", params: { in_features: currentChannels, out_features: numLabels } }
  );

  const graph = makeGraph(modelId, specs, [1, numChannels, imageSize, imageSize]);
  return {
    graph,
    warnings: [
      {
        severity: "warning",
        message:
          "Residual edges are approximated as sequential bottleneck blocks because current shared LayerType does not include ResidualAdd.",
      },
    ],
    unsupported: [],
  };
}

function buildVitApproximation(modelId: string, config: HfTransformersConfig): HfParseResult {
  const hiddenSize = firstNumber(config.hidden_sizes) ?? 768;
  const layers = config.depths?.[0] ?? 12;
  const specs: NodeSpec[] = [];

  for (let index = 0; index < layers; index += 1) {
    specs.push(
      {
        type: "MultiHeadAttention",
        params: { embed_dim: hiddenSize, num_heads: 12, dropout: 0.1 },
      },
      { type: "Dropout", params: { p: 0.1 } },
      { type: "Linear", params: { in_features: hiddenSize, out_features: hiddenSize * 4 } },
      { type: "ReLU", params: {} },
      { type: "Linear", params: { in_features: hiddenSize * 4, out_features: hiddenSize } }
    );
  }

  specs.push({ type: "Linear", params: { in_features: hiddenSize, out_features: config.num_labels ?? 1000 } });

  return {
    graph: makeGraph(modelId, specs, [1, 197, hiddenSize]),
    warnings: [
      {
        severity: "warning",
        message:
          "ViT import is a transformer-block approximation until shared v2 LayerType adds patch embedding and LayerNorm.",
      },
    ],
    unsupported: [],
  };
}

function makeGraph(modelId: string, specs: NodeSpec[], inputShape: number[]): NetworkGraph & {
  metadata: { source: "hf-hub"; sourceRef: string };
} {
  const nodes: NetworkNode[] = specs.map((spec, index) => ({
    id: `hf_${index}_${spec.type.toLowerCase()}`,
    type: spec.type,
    params: spec.params,
    inputShape: null,
    outputShape: null,
    position: { x: index * 140, y: 0 },
  }));
  const edges: NetworkEdge[] = [];
  const shapedNodes = recalcGraphShapes({ nodes, edges, inputShape });

  return {
    nodes: shapedNodes,
    edges,
    inputShape,
    metadata: { source: "hf-hub", sourceRef: modelId },
  };
}

function conv(
  inChannels: number,
  outChannels: number,
  kernelSize: number,
  stride: number,
  padding: number
): NodeSpec {
  return {
    type: "Conv2d",
    params: {
      in_channels: inChannels,
      out_channels: outChannels,
      kernel_size: kernelSize,
      stride,
      padding,
    },
  };
}

function bn(numFeatures: number): NodeSpec {
  return {
    type: "BatchNorm2d",
    params: { num_features: numFeatures },
  };
}

function relu(): NodeSpec {
  return { type: "ReLU", params: {} };
}

function pool(kernelSize: number, stride: number, padding: number): NodeSpec {
  return {
    type: "MaxPool2d",
    params: { kernel_size: kernelSize, stride, padding },
  };
}

function inferResNetDepths(modelId: string, config: HfTransformersConfig): number[] {
  const text = [modelId, config.architecture, ...(config.architectures ?? [])]
    .join(" ")
    .toLowerCase();

  if (text.includes("101")) {
    return [3, 4, 23, 3];
  }
  if (text.includes("152")) {
    return [3, 8, 36, 3];
  }
  if (text.includes("18")) {
    return [2, 2, 2, 2];
  }
  if (text.includes("34")) {
    return [3, 4, 6, 3];
  }
  return [3, 4, 6, 3];
}

function firstNumber(values: number[] | undefined): number | undefined {
  return values?.find((value) => Number.isFinite(value));
}

function exhaustiveModelType(value: never): never {
  throw new Error(`Unhandled HF model type: ${value}`);
}
