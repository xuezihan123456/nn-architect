import type { NetworkGraph, NetworkNode } from "../types";
import type { SketchSpec } from "./types";
import { bottleneck } from "./primitives/bottleneck";
import { pyramid } from "./primitives/pyramid";
import { unet } from "./primitives/unet";
import { transformer } from "./primitives/transformer";
import { mlp } from "./primitives/mlp";

type Primitive = (spec: SketchSpec) => NetworkGraph;

const REGISTRY: Record<SketchSpec["primitive"], Primitive> = {
  bottleneck,
  pyramid,
  unet,
  transformer,
  mlp,
};

/** Deterministic PRNG (Mulberry32) for reproducible candidate sampling. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function injectDropout(graph: NetworkGraph, p: number): NetworkGraph {
  const nodes: NetworkNode[] = [];
  graph.nodes.forEach((node) => {
    nodes.push(node);
    if (node.type === "ReLU") {
      nodes.push({
        id: `${node.id}-do`,
        type: "Dropout",
        params: { p },
        inputShape: null,
        outputShape: null,
        position: { x: node.position.x + 60, y: node.position.y },
      } as NetworkNode);
    }
  });
  // Rebuild sequential edges
  const edges = [];
  for (let i = 0; i < nodes.length - 1; i += 1) {
    edges.push({
      id: `e-${nodes[i].id}-${nodes[i + 1].id}`,
      sourceId: nodes[i].id,
      targetId: nodes[i + 1].id,
    });
  }
  return { nodes, edges, inputShape: [...graph.inputShape] };
}

/**
 * Generate K candidate graphs around the base spec by varying width ±25%,
 * depth by ±1, and optional dropout/batchnorm toggling. Deterministic via seed.
 */
export function generateCandidates(
  spec: SketchSpec,
  k = 5,
  seed = 42
): NetworkGraph[] {
  const builder = REGISTRY[spec.primitive];
  if (!builder) throw new Error(`Unknown primitive: ${spec.primitive}`);

  const rand = mulberry32(seed);
  const out: NetworkGraph[] = [];

  // Always include the baseline as candidate #0.
  out.push(builder(spec));

  // Discrete variation grid we sample without replacement.
  const variations: { widthFactor: number; depthDelta: number; dropout: boolean }[] = [
    { widthFactor: 1.25, depthDelta: 1, dropout: false },
    { widthFactor: 0.75, depthDelta: -1, dropout: false },
    { widthFactor: 1.0, depthDelta: 1, dropout: true },
    { widthFactor: 1.25, depthDelta: 0, dropout: true },
    { widthFactor: 0.75, depthDelta: 1, dropout: false },
    { widthFactor: 1.0, depthDelta: -1, dropout: true },
    { widthFactor: 1.25, depthDelta: -1, dropout: false },
    { widthFactor: 0.75, depthDelta: 0, dropout: true },
  ];

  // Shuffle deterministically.
  for (let i = variations.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [variations[i], variations[j]] = [variations[j], variations[i]];
  }

  for (const v of variations) {
    if (out.length >= k) break;
    const newDepth = Math.max(1, spec.depth + v.depthDelta);
    const newWidth = Math.max(8, Math.round(spec.widthHint * v.widthFactor));
    let graph = builder({ ...spec, depth: newDepth, widthHint: newWidth });
    if (v.dropout) graph = injectDropout(graph, 0.1);
    out.push(graph);
  }

  return out.slice(0, k);
}
