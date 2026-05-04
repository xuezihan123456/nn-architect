import type { NetworkNode, NetworkEdge } from "../types";

/** DFS cycle detection: returns true if adding edge sourceId->targetId would create a cycle */
export function wouldCreateCycle(
  nodes: NetworkNode[],
  edges: NetworkEdge[],
  sourceId: string,
  targetId: string
): boolean {
  if (sourceId === targetId) return true;

  // Build adjacency list from existing edges + proposed edge
  const adj = new Map<string, string[]>();
  for (const node of nodes) {
    adj.set(node.id, []);
  }
  for (const edge of edges) {
    const list = adj.get(edge.sourceId);
    if (list) list.push(edge.targetId);
  }
  const list = adj.get(sourceId);
  if (list) list.push(targetId);

  // DFS from targetId - if we reach sourceId, cycle exists
  const visited = new Set<string>();
  const stack = [targetId];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (current === sourceId) return true;
    if (visited.has(current)) continue;
    visited.add(current);
    for (const next of adj.get(current) ?? []) {
      if (!visited.has(next)) stack.push(next);
    }
  }
  return false;
}

/** Check if an edge already exists between source and target */
export function edgeExists(
  edges: NetworkEdge[],
  sourceId: string,
  targetId: string
): boolean {
  return edges.some(
    (e) => e.sourceId === sourceId && e.targetId === targetId
  );
}

/** Generate a unique edge ID */
export function generateEdgeId(): string {
  return `edge_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}
