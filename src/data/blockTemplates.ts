import type { LayerParamsMap, LayerType, NetworkNode } from "../types";
import { getBlockTemplateMeta } from "../utils/uiText";

export interface BlockTemplate {
  name: string;
  description: string;
  createNodes: (inChannels: number, idPrefix: string) => NetworkNode[];
}

let templateIdCounter = 0;

function makeId(prefix: string): string {
  return `${prefix}_${++templateIdCounter}_${Date.now()}`;
}

function makeNode<T extends LayerType>(
  prefix: string,
  type: T,
  params: LayerParamsMap[T]
): NetworkNode<T> {
  return {
    id: makeId(prefix),
    type,
    params,
    inputShape: null,
    outputShape: null,
    position: { x: 0, y: 0 },
  };
}

const resnetBasicBlockMeta = getBlockTemplateMeta("resnetBasicBlock");
const vggBlockMeta = getBlockTemplateMeta("vggBlock");
const convBnReluMeta = getBlockTemplateMeta("convBnRelu");
const classifierHeadMeta = getBlockTemplateMeta("classifierHead");

const resnetBasicBlock: BlockTemplate = {
  ...resnetBasicBlockMeta,
  createNodes: (inChannels: number, prefix: string) => [
    makeNode(prefix, "Conv2d", {
      in_channels: inChannels,
      out_channels: inChannels,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }),
    makeNode(prefix, "BatchNorm2d", { num_features: inChannels }),
    makeNode(prefix, "ReLU", {} as LayerParamsMap["ReLU"]),
    makeNode(prefix, "Conv2d", {
      in_channels: inChannels,
      out_channels: inChannels,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }),
    makeNode(prefix, "BatchNorm2d", { num_features: inChannels }),
    makeNode(prefix, "ReLU", {} as LayerParamsMap["ReLU"]),
  ],
};

const vggBlock: BlockTemplate = {
  ...vggBlockMeta,
  createNodes: (inChannels: number, prefix: string) => {
    const outChannels = Math.min(inChannels * 2, 512);

    return [
      makeNode(prefix, "Conv2d", {
        in_channels: inChannels,
        out_channels: outChannels,
        kernel_size: 3,
        stride: 1,
        padding: 1,
      }),
      makeNode(prefix, "BatchNorm2d", { num_features: outChannels }),
      makeNode(prefix, "ReLU", {} as LayerParamsMap["ReLU"]),
      makeNode(prefix, "Conv2d", {
        in_channels: outChannels,
        out_channels: outChannels,
        kernel_size: 3,
        stride: 1,
        padding: 1,
      }),
      makeNode(prefix, "BatchNorm2d", { num_features: outChannels }),
      makeNode(prefix, "ReLU", {} as LayerParamsMap["ReLU"]),
      makeNode(prefix, "MaxPool2d", {
        kernel_size: 2,
        stride: 2,
        padding: 0,
      }),
    ];
  },
};

const convBnRelu: BlockTemplate = {
  ...convBnReluMeta,
  createNodes: (inChannels: number, prefix: string) => [
    makeNode(prefix, "Conv2d", {
      in_channels: inChannels,
      out_channels: inChannels,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    }),
    makeNode(prefix, "BatchNorm2d", { num_features: inChannels }),
    makeNode(prefix, "ReLU", {} as LayerParamsMap["ReLU"]),
  ],
};

const classifierHead: BlockTemplate = {
  ...classifierHeadMeta,
  createNodes: (inChannels: number, prefix: string) => [
    makeNode(prefix, "AdaptiveAvgPool2d", { output_size: [1, 1] }),
    makeNode(prefix, "Flatten", { start_dim: 1, end_dim: -1 }),
    makeNode(prefix, "Linear", {
      in_features: inChannels,
      out_features: 1000,
    }),
  ],
};

export const blockTemplates: BlockTemplate[] = [
  convBnRelu,
  resnetBasicBlock,
  vggBlock,
  classifierHead,
];
