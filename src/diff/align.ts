import type { NetworkGraph, NetworkNode, NetworkEdge } from "../types";
import type { GraphDiff, NodeDiff } from "./types";

// ---------------------------------------------------------------------------
// Topological ordering
// ---------------------------------------------------------------------------

/**
 * Returns nodes in topological order. Falls back to the original node order
 * when edges are empty (linear mode, already in order).
 */
function topoSort(nodes: NetworkNode[], edges: NetworkEdge[]): NetworkNode[] {
  if (edges.length === 0) return [...nodes];

  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const indexMap = new Map(nodes.map((n, i) => [n.id, i]));
  const inDegree = new Map<string, number>();
  const adj = new Map<string, string[]>();

  for (const node of nodes) {
    inDegree.set(node.id, 0);
    adj.set(node.id, []);
  }
  for (const edge of edges) {
    adj.get(edge.sourceId)?.push(edge.targetId);
    inDegree.set(edge.targetId, (inDegree.get(edge.targetId) ?? 0) + 1);
  }

  // Stable Kahn: pick zero-indegree nodes in original order.
  const queue: string[] = [];
  for (const node of nodes) {
    if ((inDegree.get(node.id) ?? 0) === 0) queue.push(node.id);
  }

  const result: NetworkNode[] = [];
  const visited = new Set<string>();

  while (queue.length > 0) {
    // Choose the queued node with the smallest original index for determinism.
    queue.sort((a, b) => (indexMap.get(a) ?? 0) - (indexMap.get(b) ?? 0));
    const id = queue.shift()!;
    if (visited.has(id)) continue;
    visited.add(id);
    const node = nodeMap.get(id);
    if (node) result.push(node);

    for (const next of adj.get(id) ?? []) {
      const deg = (inDegree.get(next) ?? 1) - 1;
      inDegree.set(next, deg);
      if (deg === 0) queue.push(next);
    }
  }

  // Append any remaining nodes (cycle safety) preserving original order.
  for (const node of nodes) {
    if (!visited.has(node.id)) result.push(node);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Shallow param comparison
// ---------------------------------------------------------------------------

function shallowEqualValue(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }
  return false;
}

/** Returns the set of param keys whose values differ between A and B. */
function paramDiffKeys(
  a: Record<string, unknown>,
  b: Record<string, unknown>
): string[] {
  const keys = new Set<string>([...Object.keys(a), ...Object.keys(b)]);
  const changed: string[] = [];
  for (const key of keys) {
    if (!shallowEqualValue(a[key], b[key])) changed.push(key);
  }
  return changed.sort();
}

// ---------------------------------------------------------------------------
// LCS over layer-type sequences (Myers-style via DP table)
// ---------------------------------------------------------------------------

/**
 * Build an LCS DP table for sequences of layer-type strings.
 * Returns a 2D array where dp[i][j] is the length of LCS of a[0..i) and b[0..j).
 */
function buildLcsTable(a: string[], b: string[]): number[][] {
  const m = a.length;
  const n = b.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (a[i - 1] === b[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
      }
    }
  }
  return dp;
}

/**
 * Walk the LCS table from the bottom-right corner to produce diff operations.
 * Each operation is one of:
 *   { op: 'equal', i, j }      — both consumed
 *   { op: 'add', j }           — only B advanced (insertion)
 *   { op: 'remove', i }        — only A advanced (deletion)
 */
type DiffOp =
  | { op: "equal"; i: number; j: number }
  | { op: "add"; j: number }
  | { op: "remove"; i: number };

function walkLcs(a: string[], b: string[], dp: number[][]): DiffOp[] {
  const ops: DiffOp[] = [];
  let i = a.length;
  let j = b.length;
  while (i > 0 && j > 0) {
    if (a[i - 1] === b[j - 1]) {
      ops.push({ op: "equal", i: i - 1, j: j - 1 });
      i--;
      j--;
    } else if (dp[i - 1][j] >= dp[i][j - 1]) {
      ops.push({ op: "remove", i: i - 1 });
      i--;
    } else {
      ops.push({ op: "add", j: j - 1 });
      j--;
    }
  }
  while (i > 0) {
    ops.push({ op: "remove", i: i - 1 });
    i--;
  }
  while (j > 0) {
    ops.push({ op: "add", j: j - 1 });
    j--;
  }
  return ops.reverse();
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Align two NetworkGraphs by their topologically-sorted layer-type sequence.
 *
 * Algorithm:
 *   1. Topologically sort both graphs to obtain ordered node lists.
 *   2. Extract layer-type strings, run LCS-based diff (Myers-equivalent).
 *   3. Equal pairs are classified as `unchanged` (or `modified` if params differ).
 *   4. Insertions become `added`, deletions become `removed`.
 */
export function alignByTypeSequence(
  a: NetworkGraph,
  b: NetworkGraph
): GraphDiff {
  const nodesA = topoSort(a.nodes, a.edges);
  const nodesB = topoSort(b.nodes, b.edges);

  const typesA = nodesA.map((n) => n.type as string);
  const typesB = nodesB.map((n) => n.type as string);

  const dp = buildLcsTable(typesA, typesB);
  const ops = walkLcs(typesA, typesB, dp);

  const diffs: NodeDiff[] = [];
  let added = 0;
  let removed = 0;
  let modified = 0;
  let unchanged = 0;

  for (const op of ops) {
    if (op.op === "equal") {
      const nodeA = nodesA[op.i];
      const nodeB = nodesB[op.j];
      const changed = paramDiffKeys(
        nodeA.params as Record<string, unknown>,
        nodeB.params as Record<string, unknown>
      );
      if (changed.length === 0) {
        diffs.push({ kind: "unchanged", nodeA, nodeB });
        unchanged++;
      } else {
        diffs.push({ kind: "modified", nodeA, nodeB, paramChanges: changed });
        modified++;
      }
    } else if (op.op === "add") {
      diffs.push({ kind: "added", nodeB: nodesB[op.j] });
      added++;
    } else {
      diffs.push({ kind: "removed", nodeA: nodesA[op.i] });
      removed++;
    }
  }

  return {
    nodes: diffs,
    summary: { added, removed, modified, unchanged },
  };
}

/** Alias for {@link alignByTypeSequence}. */
export const align = alignByTypeSequence;
