import type { LayerType, NetworkEdge, NetworkGraph, NetworkNode } from "../../types";
import type {
  GradientEstimator,
  GradientFlowSnapshot,
  GradientNormPerNode,
} from "./types";

/**
 * Multiplicative gradient propagation factor per layer type.
 * Values < 1 model vanishing tendency; closer to 1 means well-conditioned.
 * Used during reverse-topological propagation: grad(src) = grad(dst) * factor(dst).
 */
export const LAYER_GRADIENT_FACTORS: Partial<Record<LayerType, number>> = {
  Linear: 0.85,
  Conv2d: 0.9,
  BatchNorm2d: 1.0,
  ReLU: 0.7,
  MaxPool2d: 0.6,
  Dropout: 0.5,
  MultiHeadAttention: 0.95,
  Flatten: 1.0,
  Reshape: 1.0,
};

/** Default factor for any layer type not explicitly mapped. */
export const DEFAULT_FACTOR = 0.8;

/** ±10% jitter applied per node so adjacent snapshots differ slightly. */
const JITTER_PCT = 0.1;

function getFactor(type: LayerType): number {
  return LAYER_GRADIENT_FACTORS[type] ?? DEFAULT_FACTOR;
}

function jitter(rng: () => number): number {
  // returns multiplier in [1 - JITTER_PCT, 1 + JITTER_PCT]
  return 1 - JITTER_PCT + rng() * 2 * JITTER_PCT;
}

/** Build adjacency maps. */
function buildAdjacency(nodes: NetworkNode[], edges: NetworkEdge[]) {
  const successors = new Map<string, string[]>();
  const predecessors = new Map<string, string[]>();
  for (const n of nodes) {
    successors.set(n.id, []);
    predecessors.set(n.id, []);
  }
  for (const e of edges) {
    successors.get(e.sourceId)?.push(e.targetId);
    predecessors.get(e.targetId)?.push(e.sourceId);
  }
  return { successors, predecessors };
}

/**
 * For a graph with explicit edges, find output nodes (no successors).
 * If edges are empty, treat node list as a linear chain: last node is the output.
 */
function findOutputNodeIds(
  nodes: NetworkNode[],
  edges: NetworkEdge[],
  successors: Map<string, string[]>
): string[] {
  if (edges.length === 0) {
    return nodes.length > 0 ? [nodes[nodes.length - 1].id] : [];
  }
  return nodes.filter((n) => (successors.get(n.id) ?? []).length === 0).map((n) => n.id);
}

/**
 * Compute reverse-topological order. If edges are empty, use reversed node array.
 * Falls back to reversed node order if a cycle is detected (defensive).
 */
function reverseTopoOrder(
  nodes: NetworkNode[],
  edges: NetworkEdge[],
  successors: Map<string, string[]>,
  predecessors: Map<string, string[]>
): string[] {
  if (edges.length === 0) {
    return [...nodes].reverse().map((n) => n.id);
  }

  // Kahn's algorithm on forward graph, then reverse.
  const inDeg = new Map<string, number>();
  for (const n of nodes) inDeg.set(n.id, (predecessors.get(n.id) ?? []).length);

  const queue: string[] = [];
  for (const [id, d] of inDeg) if (d === 0) queue.push(id);

  const forwardOrder: string[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    forwardOrder.push(id);
    for (const next of successors.get(id) ?? []) {
      const d = (inDeg.get(next) ?? 1) - 1;
      inDeg.set(next, d);
      if (d === 0) queue.push(next);
    }
  }

  if (forwardOrder.length !== nodes.length) {
    return [...nodes].reverse().map((n) => n.id);
  }
  return forwardOrder.reverse();
}

interface HeuristicOptions {
  /** Deterministic RNG for tests. */
  rng?: () => number;
  /** Override timestamp for tests. */
  now?: () => number;
}

/**
 * Estimate per-node gradient L2 norm using a simple vanishing/exploding heuristic.
 * Starts at output nodes with norm 1.0, then walks reverse topo order multiplying
 * by per-layer-type factor (plus ±10% jitter).
 */
export class HeuristicGradientEstimator implements GradientEstimator {
  private readonly rng: () => number;
  private readonly now: () => number;

  constructor(options: HeuristicOptions = {}) {
    this.rng = options.rng ?? Math.random;
    this.now = options.now ?? (() => Date.now());
  }

  async estimate(graph: NetworkGraph): Promise<GradientFlowSnapshot> {
    return this.estimateSync(graph);
  }

  /** Synchronous variant — useful for tests. */
  estimateSync(graph: NetworkGraph): GradientFlowSnapshot {
    const { nodes, edges } = graph;
    const perNode: GradientNormPerNode = {};

    if (nodes.length === 0) {
      return { perNode, min: 0, max: 0, mean: 0, timestamp: this.now() };
    }

    const { successors, predecessors } = buildAdjacency(nodes, edges);
    const outputs = findOutputNodeIds(nodes, edges, successors);
    const order = reverseTopoOrder(nodes, edges, successors, predecessors);
    const typeOf = new Map(nodes.map((n) => [n.id, n.type] as const));

    // Seed output nodes with norm 1.0 (× jitter so even outputs vary slightly).
    for (const id of outputs) {
      perNode[id] = 1.0 * jitter(this.rng);
    }

    // Walk reverse topo: each node's norm = max(downstream norm × factor(downstream type) × jitter).
    // We use "max" across successors so multi-branch graphs don't collapse to zero on the smaller branch.
    for (const id of order) {
      if (perNode[id] !== undefined) continue; // output seeded already

      const succs = edges.length === 0
        ? linearSuccessor(nodes, id)
        : successors.get(id) ?? [];

      if (succs.length === 0) {
        // Unconnected node — seed at 1.0 so it still appears on the legend.
        perNode[id] = 1.0 * jitter(this.rng);
        continue;
      }

      let best = 0;
      for (const sId of succs) {
        const sNorm = perNode[sId];
        if (sNorm === undefined) continue;
        const sType = typeOf.get(sId);
        const factor = sType ? getFactor(sType) : DEFAULT_FACTOR;
        const candidate = sNorm * factor * jitter(this.rng);
        if (candidate > best) best = candidate;
      }
      perNode[id] = best > 0 ? best : 1.0 * jitter(this.rng);
    }

    return summarize(perNode, this.now());
  }
}

/** For edge-less linear graphs, the successor of node i is node i+1. */
function linearSuccessor(nodes: NetworkNode[], id: string): string[] {
  const idx = nodes.findIndex((n) => n.id === id);
  if (idx < 0 || idx >= nodes.length - 1) return [];
  return [nodes[idx + 1].id];
}

function summarize(perNode: GradientNormPerNode, timestamp: number): GradientFlowSnapshot {
  const values = Object.values(perNode);
  if (values.length === 0) {
    return { perNode, min: 0, max: 0, mean: 0, timestamp };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { perNode, min, max, mean: sum / values.length, timestamp };
}

/** Convenience factory used by UI code that doesn't want to manage construction. */
export function createHeuristicEstimator(options?: HeuristicOptions): GradientEstimator {
  return new HeuristicGradientEstimator(options);
}
