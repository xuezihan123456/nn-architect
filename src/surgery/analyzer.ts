import type { NetworkGraph, NetworkNode } from "../types";
import type { NodeDiff } from "../diff/types";
import { countParams } from "../utils/complexityCalculator";
import type { LoRAStitch, MigrationPlan, WeightSurvival } from "./types";

/**
 * Inspect an old/new graph pair (with weights imported into `oldGraph`) and
 * emit a per-node survival classification, LoRA stitch opportunities, and a
 * rough trainable-parameter estimate.
 */
export function analyzeMigration(
  oldGraph: NetworkGraph,
  newGraph: NetworkGraph
): MigrationPlan {
  // Surgery cares about node identity (checkpoint tensors are keyed by id),
  // so we override the type-LCS diff with an ID-first alignment.
  const diff = alignById(oldGraph, newGraph);

  const survivals: WeightSurvival[] = [];
  const mustRetrain: string[] = [];
  const warnings: string[] = [];
  let trainableParams = 0;

  for (const nd of diff.nodes) {
    if (nd.kind === "unchanged" && nd.nodeB) {
      survivals.push(makeFullSurvival(nd.nodeB));
    } else if (nd.kind === "modified" && nd.nodeA && nd.nodeB) {
      const entry = classifyModified(nd);
      survivals.push(entry);
      if (entry.survives !== "full") {
        // Partial reuse still requires fine-tuning the mismatched slice.
        trainableParams += Math.max(0, countParams(nd.nodeB) - countParams(nd.nodeA));
      }
    } else if (nd.kind === "added" && nd.nodeB) {
      const params = countParams(nd.nodeB);
      survivals.push({
        nodeId: nd.nodeB.id,
        layerType: nd.nodeB.type,
        survives: "none",
        reason: `Inserted ${nd.nodeB.type}: no checkpoint tensor exists; weights must be initialized fresh.`,
        shapeAfter: weightShape(nd.nodeB),
      });
      mustRetrain.push(nd.nodeB.id);
      trainableParams += params;
    } else if (nd.kind === "removed" && nd.nodeA) {
      warnings.push(
        `Removed ${nd.nodeA.type} (${nd.nodeA.id}): ${countParams(nd.nodeA)} pretrained params are discarded.`
      );
    }
  }

  const lora = detectLoRAStitches(diff.nodes);
  for (const stitch of lora) {
    trainableParams += estimateLoRAParams(stitch, newGraph);
  }

  return {
    survivals,
    lora,
    mustRetrain,
    warnings,
    estimatedTrainableParams: trainableParams,
    summary: buildSummary(survivals, mustRetrain, lora, warnings),
  };
}

// ---------------------------------------------------------------------------
// Classification helpers
// ---------------------------------------------------------------------------

function makeFullSurvival(node: NetworkNode): WeightSurvival {
  return {
    nodeId: node.id,
    layerType: node.type,
    survives: "full",
    reason: `${node.type} unchanged: pretrained weights carry over directly.`,
    shapeBefore: weightShape(node),
    shapeAfter: weightShape(node),
  };
}

function classifyModified(nd: NodeDiff): WeightSurvival {
  const nodeA = nd.nodeA!;
  const nodeB = nd.nodeB!;
  const before = weightShape(nodeA);
  const after = weightShape(nodeB);
  const compatible = before && after && shapeCompatible(before, after);

  if (compatible) {
    return {
      nodeId: nodeB.id,
      layerType: nodeB.type,
      survives: "partial",
      reason: `${nodeB.type} ${nodeB.id}: shape ${fmt(before!)} -> ${fmt(after!)}, weights can be truncated or zero-padded along mismatched axes.`,
      shapeBefore: before,
      shapeAfter: after,
    };
  }
  return {
    nodeId: nodeB.id,
    layerType: nodeB.type,
    survives: "none",
    reason: `${nodeB.type} ${nodeB.id}: shape mismatch ${fmt(before)} vs ${fmt(after)} is not reusable; re-initialize.`,
    shapeBefore: before,
    shapeAfter: after,
  };
}

/** Two shapes are "compatible" (slice-portable) if they have the same rank. */
function shapeCompatible(a: number[], b: number[]): boolean {
  return a.length === b.length && a.length > 0;
}

function fmt(shape: number[] | undefined): string {
  if (!shape || shape.length === 0) return "[]";
  return `[${shape.join(",")}]`;
}

/** Approximate weight tensor shape for the layer types that own parameters. */
function weightShape(node: NetworkNode): number[] | undefined {
  // Cast through unknown to avoid the discriminated union check per layer type.
  const p = node.params as Record<string, number | number[] | undefined>;
  switch (node.type) {
    case "Conv2d":
    case "Conv1d":
      return [
        num(p.out_channels),
        num(p.in_channels),
        num(p.kernel_size),
        num(p.kernel_size),
      ];
    case "ConvTranspose2d":
    case "ConvTranspose1d":
      return [
        num(p.in_channels),
        num(p.out_channels),
        num(p.kernel_size),
        num(p.kernel_size),
      ];
    case "Linear":
      return [num(p.out_features), num(p.in_features)];
    case "BatchNorm2d":
      return [num(p.num_features)];
    case "GroupNorm":
      return [num(p.num_channels)];
    case "Embedding":
      return [num(p.vocab_size), num(p.embed_dim)];
    case "MultiHeadAttention": {
      const dim = num(p.embed_dim);
      return [4 * dim, dim];
    }
    default:
      return undefined;
  }
}

function num(value: number | number[] | undefined): number {
  if (typeof value === "number") return value;
  if (Array.isArray(value) && value.length > 0) return value[0];
  return 0;
}

// ---------------------------------------------------------------------------
// LoRA stitch detection
// ---------------------------------------------------------------------------

const LARGE_LAYER_TYPES = new Set(["Linear", "Conv2d", "MultiHeadAttention"]);
const SMALL_INSERT_TYPES = new Set([
  "ReLU",
  "GELU",
  "SiLU",
  "Sigmoid",
  "Tanh",
  "Dropout",
  "BatchNorm2d",
  "LayerNorm",
  "GroupNorm",
]);

/**
 * Detect a "small insertions between two large frozen layers" pattern.
 * Returns at most one LoRA stitch per qualifying run.
 */
function detectLoRAStitches(diffs: NodeDiff[]): LoRAStitch[] {
  const stitches: LoRAStitch[] = [];
  let i = 0;
  while (i < diffs.length) {
    const left = diffs[i];
    const leftLargeFrozen =
      left.kind === "unchanged" &&
      !!left.nodeB &&
      LARGE_LAYER_TYPES.has(left.nodeB.type);
    if (!leftLargeFrozen || !left.nodeB) {
      i++;
      continue;
    }
    // Scan forward over a non-empty run of small insertions.
    let j = i + 1;
    let smallInserts = 0;
    while (
      j < diffs.length &&
      diffs[j].kind === "added" &&
      diffs[j].nodeB &&
      SMALL_INSERT_TYPES.has(diffs[j].nodeB!.type)
    ) {
      smallInserts++;
      j++;
    }
    if (smallInserts > 0 && j < diffs.length) {
      const right = diffs[j];
      if (
        right.kind === "unchanged" &&
        right.nodeB &&
        LARGE_LAYER_TYPES.has(right.nodeB.type)
      ) {
        const rank = suggestRank(left.nodeB, right.nodeB);
        stitches.push({
          betweenNodes: [left.nodeB.id, right.nodeB.id],
          rank,
          reason: `${smallInserts} small layer(s) inserted between frozen ${left.nodeB.type} and ${right.nodeB.type}; a LoRA adapter (rank=${rank}) on the upstream ${left.nodeB.type} preserves pretrained weights while learning the gap.`,
        });
      }
    }
    i = j > i ? j : i + 1;
  }
  return stitches;
}

/**
 * ID-first alignment for surgery: for each new-graph node, if a same-id node
 * exists in old graph, compare them directly (unchanged / modified). Nodes
 * unique to either side become added / removed. Preserves new-graph order.
 */
function alignById(oldGraph: NetworkGraph, newGraph: NetworkGraph): { nodes: NodeDiff[] } {
  const oldById = new Map<string, NetworkNode>();
  for (const n of oldGraph.nodes) oldById.set(n.id, n);
  const newIds = new Set<string>(newGraph.nodes.map((n) => n.id));

  const nodes: NodeDiff[] = [];
  for (const nodeB of newGraph.nodes) {
    const nodeA = oldById.get(nodeB.id);
    if (!nodeA) {
      nodes.push({ kind: "added", nodeB });
      continue;
    }
    if (nodeA.type !== nodeB.type) {
      // Same id but different layer type — treat as remove + add.
      nodes.push({ kind: "removed", nodeA });
      nodes.push({ kind: "added", nodeB });
      continue;
    }
    const paramChanges = shallowParamDiff(nodeA.params, nodeB.params);
    if (paramChanges.length === 0) {
      nodes.push({ kind: "unchanged", nodeA, nodeB });
    } else {
      nodes.push({ kind: "modified", nodeA, nodeB, paramChanges });
    }
  }
  // Removed nodes (in old, not in new) — append to keep them visible.
  for (const nodeA of oldGraph.nodes) {
    if (!newIds.has(nodeA.id)) {
      nodes.push({ kind: "removed", nodeA });
    }
  }
  return { nodes };
}

function shallowParamDiff(
  a: Record<string, unknown>,
  b: Record<string, unknown>
): string[] {
  const keys = new Set([...Object.keys(a ?? {}), ...Object.keys(b ?? {})]);
  const changed: string[] = [];
  for (const k of keys) {
    if (!valueEqual(a?.[k], b?.[k])) changed.push(k);
  }
  return changed.sort();
}

function valueEqual(x: unknown, y: unknown): boolean {
  if (x === y) return true;
  if (Array.isArray(x) && Array.isArray(y)) {
    if (x.length !== y.length) return false;
    return x.every((v, i) => valueEqual(v, y[i]));
  }
  return false;
}

function suggestRank(upstream: NetworkNode, downstream: NetworkNode): number {
  const dim = Math.min(layerWidth(upstream), layerWidth(downstream));
  if (dim <= 0) return 8;
  return Math.max(2, Math.min(16, Math.floor(dim / 4)));
}

function layerWidth(node: NetworkNode): number {
  const p = node.params as Record<string, number | undefined>;
  if (node.type === "Linear") return p.out_features ?? 0;
  if (node.type === "Conv2d") return p.out_channels ?? 0;
  if (node.type === "MultiHeadAttention") return p.embed_dim ?? 0;
  return 0;
}

function estimateLoRAParams(stitch: LoRAStitch, graph: NetworkGraph): number {
  const upstream = graph.nodes.find((n) => n.id === stitch.betweenNodes[0]);
  if (!upstream) return stitch.rank * 16;
  const width = layerWidth(upstream);
  // A + B factors: 2 * dim * rank for the standard LoRA decomposition.
  return 2 * width * stitch.rank;
}

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

function buildSummary(
  survivals: WeightSurvival[],
  mustRetrain: string[],
  lora: LoRAStitch[],
  warnings: string[]
): string {
  const full = survivals.filter((s) => s.survives === "full").length;
  const partial = survivals.filter((s) => s.survives === "partial").length;
  const fresh = mustRetrain.length;
  return `${full} layer(s) reuse pretrained weights, ${partial} partial, ${fresh} need re-training, ${lora.length} LoRA stitch(es) suggested, ${warnings.length} warning(s).`;
}
