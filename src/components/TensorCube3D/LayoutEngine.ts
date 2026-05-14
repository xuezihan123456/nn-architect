import type { NetworkGraph, Shape } from "../../types";
import { getEmissiveIntensity, getLayerColor } from "./ColorScheme";
import { getLODForNode, type TensorLOD } from "./LODController";

export type Vector3 = [number, number, number];

export interface NodePosition3D {
  id: string;
  x: number;
  y: number;
  z: number;
}

export interface TensorSceneBlock {
  id: string;
  type: string;
  shape: Shape | null;
  position: Vector3;
  size: Vector3;
  color: string;
  selected: boolean;
  lod: TensorLOD;
  emissiveIntensity: number;
}

export interface TensorSceneFlow {
  id: string;
  from: Vector3;
  to: Vector3;
}

export interface TensorSceneModel {
  blocks: TensorSceneBlock[];
  flows: TensorSceneFlow[];
}

const SPACING_X = 6;
const SPACING_Y = 4;

function safeLog2(value: number): number {
  return Math.log2(Math.max(value, 1));
}

export function shapeToBoxSize(shape: Shape | null): Vector3 {
  if (!shape || shape.length === 0) return [1, 1, 1];

  if (shape.length === 4) {
    const [, c, h, w] = shape;
    return [safeLog2(w) + 1, safeLog2(h) + 1, safeLog2(c) * 0.5 + 1];
  }

  if (shape.length === 3) {
    const [, seq, dim] = shape;
    return [safeLog2(seq) + 1, safeLog2(dim) * 0.5 + 1, 0.5];
  }

  if (shape.length === 2) {
    return [safeLog2(shape[1]) + 1, 0.5, 0.5];
  }

  return [safeLog2(shape.reduce((product, value) => product * value, 1)) + 1, 0.75, 0.75];
}

function layoutSequential(graph: NetworkGraph): NodePosition3D[] {
  return graph.nodes.map((node, index) => ({
    id: node.id,
    x: index * SPACING_X,
    y: 0,
    z: 0,
  }));
}

export function layoutNodes(graph: NetworkGraph): NodePosition3D[] {
  if (graph.nodes.length === 0) return [];
  if (graph.edges.length === 0) return layoutSequential(graph);

  const nodeIds = new Set(graph.nodes.map((node) => node.id));
  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();
  const inDegree = new Map<string, number>();
  const nodeOrder = new Map(graph.nodes.map((node, index) => [node.id, index]));

  for (const node of graph.nodes) {
    incoming.set(node.id, []);
    outgoing.set(node.id, []);
    inDegree.set(node.id, 0);
  }

  for (const edge of graph.edges) {
    if (!nodeIds.has(edge.sourceId) || !nodeIds.has(edge.targetId)) continue;
    outgoing.get(edge.sourceId)?.push(edge.targetId);
    incoming.get(edge.targetId)?.push(edge.sourceId);
    inDegree.set(edge.targetId, (inDegree.get(edge.targetId) ?? 0) + 1);
  }

  const queue = graph.nodes
    .filter((node) => (inDegree.get(node.id) ?? 0) === 0)
    .map((node) => node.id);
  const layerById = new Map<string, number>();

  for (const id of queue) {
    layerById.set(id, 0);
  }

  let visitedCount = 0;
  while (queue.length > 0) {
    const id = queue.shift()!;
    visitedCount += 1;

    for (const nextId of outgoing.get(id) ?? []) {
      const proposedLayer = (layerById.get(id) ?? 0) + 1;
      layerById.set(nextId, Math.max(layerById.get(nextId) ?? 0, proposedLayer));
      const nextDegree = (inDegree.get(nextId) ?? 1) - 1;
      inDegree.set(nextId, nextDegree);
      if (nextDegree === 0) {
        queue.push(nextId);
        queue.sort((a, b) => (nodeOrder.get(a) ?? 0) - (nodeOrder.get(b) ?? 0));
      }
    }
  }

  if (visitedCount !== graph.nodes.length) {
    return layoutSequential(graph);
  }

  const layerBuckets = new Map<number, string[]>();
  for (const node of graph.nodes) {
    const layer = layerById.get(node.id) ?? 0;
    const bucket = layerBuckets.get(layer) ?? [];
    bucket.push(node.id);
    layerBuckets.set(layer, bucket);
  }

  const positionById = new Map<string, NodePosition3D>();
  for (const [layer, ids] of layerBuckets) {
    ids.forEach((id, slot) => {
      positionById.set(id, {
        id,
        x: layer * SPACING_X,
        y: (slot - (ids.length - 1) / 2) * SPACING_Y,
        z: 0,
      });
    });
  }

  return graph.nodes.map((node) => positionById.get(node.id) ?? {
    id: node.id,
    x: 0,
    y: 0,
    z: 0,
  });
}

function toVector(position: NodePosition3D): Vector3 {
  return [position.x, position.y, position.z];
}

export function buildTensorSceneModel(
  graph: NetworkGraph,
  selectedNodeId: string | null = null,
  cameraDistance = 25
): TensorSceneModel {
  const positions = layoutNodes(graph);
  const positionById = new Map(positions.map((position) => [position.id, position]));
  const totalNodes = graph.nodes.length;

  const blocks = graph.nodes.map((node) => {
    const selected = node.id === selectedNodeId;
    return {
      id: node.id,
      type: node.type,
      shape: node.outputShape,
      position: toVector(positionById.get(node.id) ?? { id: node.id, x: 0, y: 0, z: 0 }),
      size: shapeToBoxSize(node.outputShape),
      color: getLayerColor(node.type),
      selected,
      lod: getLODForNode({ totalNodes, cameraDistance }),
      emissiveIntensity: getEmissiveIntensity({
        hasOutput: node.outputShape !== null,
        selected,
      }),
    };
  });

  const edges =
    graph.edges.length > 0
      ? graph.edges
      : graph.nodes.slice(0, -1).map((node, index) => ({
          id: `${node.id}-${graph.nodes[index + 1].id}`,
          sourceId: node.id,
          targetId: graph.nodes[index + 1].id,
        }));

  const flows = edges.flatMap((edge) => {
    const from = positionById.get(edge.sourceId);
    const to = positionById.get(edge.targetId);
    if (!from || !to) return [];
    return [{
      id: edge.id,
      from: toVector(from),
      to: toVector(to),
    }];
  });

  return { blocks, flows };
}
