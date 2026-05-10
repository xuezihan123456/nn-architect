import type { NetworkGraph, NetworkNode } from "../../types";

const CHANNEL_FACTORS = [0.5, 0.75, 1.5, 2];

function cloneGraph(graph: NetworkGraph): NetworkGraph {
  return {
    inputShape: [...graph.inputShape],
    edges: graph.edges.map((edge) => ({ ...edge })),
    nodes: graph.nodes.map((node) => ({
      ...node,
      params: { ...(node.params as Record<string, unknown>) } as NetworkNode["params"],
      inputShape: node.inputShape ? [...node.inputShape] : null,
      outputShape: node.outputShape ? [...node.outputShape] : null,
      position: { ...node.position },
    })),
  };
}

function roundToMultipleOfEight(value: number): number {
  return Math.max(8, Math.round(value / 8) * 8);
}

function consumerIds(graph: NetworkGraph, nodeId: string, nodeIndex: number): string[] {
  const edgeTargets = graph.edges
    .filter((edge) => edge.sourceId === nodeId)
    .map((edge) => edge.targetId);
  if (edgeTargets.length > 0) return edgeTargets;

  const next = graph.nodes[nodeIndex + 1];
  return next ? [next.id] : [];
}

function updateChannelConsumers(graph: NetworkGraph, producerIndex: number, channels: number): void {
  const producer = graph.nodes[producerIndex];
  const targets = new Set(consumerIds(graph, producer.id, producerIndex));

  for (const node of graph.nodes) {
    if (!targets.has(node.id)) continue;
    const params = node.params as Record<string, unknown>;
    if (typeof params.in_channels === "number") params.in_channels = channels;
    if (typeof params.num_features === "number") params.num_features = channels;
    if (node.inputShape && node.inputShape.length === 4) node.inputShape[1] = channels;
    if (node.outputShape && node.outputShape.length === 4 && node.type === "BatchNorm2d") {
      node.outputShape[1] = channels;
    }
  }
}

export function generateNeighbors(graph: NetworkGraph, count = 8): NetworkGraph[] {
  const neighbors: NetworkGraph[] = [];

  graph.nodes.forEach((node, nodeIndex) => {
    if (neighbors.length >= count || node.type !== "Conv2d") return;
    const params = node.params as Record<string, unknown>;
    const outChannels = params.out_channels;
    if (typeof outChannels !== "number") return;

    for (const factor of CHANNEL_FACTORS) {
      if (neighbors.length >= count) break;
      const nextChannels = roundToMultipleOfEight(outChannels * factor);
      if (nextChannels === outChannels) continue;

      const candidate = cloneGraph(graph);
      const candidateNode = candidate.nodes[nodeIndex];
      (candidateNode.params as Record<string, unknown>).out_channels = nextChannels;
      if (candidateNode.outputShape && candidateNode.outputShape.length === 4) {
        candidateNode.outputShape[1] = nextChannels;
      }
      updateChannelConsumers(candidate, nodeIndex, nextChannels);
      neighbors.push(candidate);
    }
  });

  return neighbors.slice(0, count);
}
