import { blockTemplates } from "../data/blockTemplates";
import { layerConfigs } from "../data/layerConfigs";
import type { LayerParamsMap, LayerType, NetworkNode, Shape } from "../types";
import { recalcGraphShapes } from "./shapeCalculator";

export const DEFAULT_INPUT_SHAPE: Shape = [1, 3, 224, 224];

export type IdFactory = () => string;

function recalcLinearNodes(nodes: NetworkNode[], inputShape: Shape): NetworkNode[] {
  return recalcGraphShapes({ nodes, edges: [], inputShape });
}

function getLastOutputShape(nodes: NetworkNode[], inputShape: Shape): Shape {
  return nodes[nodes.length - 1]?.outputShape ?? inputShape;
}

function inferLayerParams(
  layerType: LayerType,
  lastOutputShape: Shape
): LayerParamsMap[LayerType] {
  const params = { ...layerConfigs[layerType].defaultParams } as LayerParamsMap[LayerType];

  if (layerType === "Conv2d" && lastOutputShape.length === 4) {
    (params as { in_channels: number }).in_channels = lastOutputShape[1];
  } else if (layerType === "BatchNorm2d" && lastOutputShape.length === 4) {
    (params as { num_features: number }).num_features = lastOutputShape[1];
  } else if (layerType === "Linear") {
    (params as { in_features: number }).in_features =
      lastOutputShape[lastOutputShape.length - 1];
  }

  return params;
}

function createLayerNode<T extends LayerType>(
  id: string,
  layerType: T,
  params: LayerParamsMap[T]
): NetworkNode<T> {
  return {
    id,
    type: layerType,
    params,
    inputShape: null,
    outputShape: null,
    position: { x: 0, y: 0 },
  };
}

export function appendLayer(
  nodes: NetworkNode[],
  inputShape: Shape,
  layerType: LayerType,
  makeId: IdFactory
): NetworkNode[] {
  const params = inferLayerParams(layerType, getLastOutputShape(nodes, inputShape));
  const newNode = createLayerNode(makeId(), layerType, params);
  return recalcLinearNodes([...nodes, newNode], inputShape);
}

export function batchAddLayers(
  nodes: NetworkNode[],
  inputShape: Shape,
  layerType: LayerType,
  count: number,
  makeId: IdFactory
): NetworkNode[] {
  let currentNodes = [...nodes];

  for (let index = 0; index < count; index += 1) {
    currentNodes = appendLayer(currentNodes, inputShape, layerType, makeId);
  }

  return currentNodes;
}

export function appendBlockTemplate(
  nodes: NetworkNode[],
  inputShape: Shape,
  templateIndex: number,
  prefix: string
): NetworkNode[] {
  const lastOutputShape = getLastOutputShape(nodes, inputShape);
  const inChannels =
    lastOutputShape.length >= 2
      ? lastOutputShape[1]
      : lastOutputShape[lastOutputShape.length - 1];
  const templateNodes = blockTemplates[templateIndex].createNodes(inChannels, prefix);

  return recalcLinearNodes([...nodes, ...templateNodes], inputShape);
}

export function deleteLayerNode(
  nodes: NetworkNode[],
  inputShape: Shape,
  nodeId: string
): NetworkNode[] {
  return recalcLinearNodes(
    nodes.filter((node) => node.id !== nodeId),
    inputShape
  );
}

export function updateLayerParams(
  nodes: NetworkNode[],
  inputShape: Shape,
  nodeId: string,
  params: LayerParamsMap[LayerType]
): NetworkNode[] {
  return recalcLinearNodes(
    nodes.map((node) => (node.id === nodeId ? { ...node, params } : node)),
    inputShape
  );
}

export function reorderLayerNodes(
  nodes: NetworkNode[],
  inputShape: Shape,
  fromIndex: number,
  toIndex: number
): NetworkNode[] {
  const reorderedNodes = [...nodes];
  const [movedNode] = reorderedNodes.splice(fromIndex, 1);

  if (!movedNode) {
    return recalcLinearNodes(nodes, inputShape);
  }

  reorderedNodes.splice(toIndex, 0, movedNode);
  return recalcLinearNodes(reorderedNodes, inputShape);
}

export function applyInputShape(nodes: NetworkNode[], inputShape: Shape): NetworkNode[] {
  return recalcLinearNodes(nodes, inputShape);
}

export function parseInputShapeText(text: string): Shape {
  const parsed = text.split(",").map((segment) => {
    const value = Number(segment.trim());

    if (Number.isNaN(value) || value <= 0 || !Number.isInteger(value)) {
      throw new Error("Input shape must contain positive integers.");
    }

    return value;
  });

  if (parsed.length === 0) {
    throw new Error("Input shape cannot be empty.");
  }

  return parsed;
}
