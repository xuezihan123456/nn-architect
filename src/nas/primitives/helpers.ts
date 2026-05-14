import type {
  NetworkEdge,
  NetworkGraph,
  NetworkNode,
  LayerType,
  LayerParamsMap,
} from "../../types";

let counter = 0;
export function resetIdCounter(): void {
  counter = 0;
}

export function nextId(prefix = "n"): string {
  counter += 1;
  return `${prefix}-${counter}`;
}

export function makeNode<T extends LayerType>(
  type: T,
  params: LayerParamsMap[T],
  index: number
): NetworkNode<T> {
  return {
    id: nextId(type.toLowerCase()),
    type,
    params,
    inputShape: null,
    outputShape: null,
    position: { x: index * 140, y: 80 },
  };
}

export function linkSequential(nodes: NetworkNode[]): NetworkEdge[] {
  const edges: NetworkEdge[] = [];
  for (let i = 0; i < nodes.length - 1; i += 1) {
    edges.push({
      id: `e-${nodes[i].id}-${nodes[i + 1].id}`,
      sourceId: nodes[i].id,
      targetId: nodes[i + 1].id,
    });
  }
  return edges;
}

export function buildGraph(
  nodes: NetworkNode[],
  inputShape: number[]
): NetworkGraph {
  return {
    nodes,
    edges: linkSequential(nodes),
    inputShape: [...inputShape],
  };
}

export function roundChannels(n: number): number {
  return Math.max(8, Math.round(n / 8) * 8);
}
