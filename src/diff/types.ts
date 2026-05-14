import type { NetworkNode } from "../types";

/** Kind of diff result for a single aligned node slot. */
export type NodeDiffKind = "unchanged" | "added" | "removed" | "modified";

/**
 * A single aligned slot between two graphs.
 *
 * - `unchanged`: same layer type + identical (shallow) params; both nodeA and nodeB present.
 * - `added`:     node exists only in graph B; nodeA is undefined.
 * - `removed`:   node exists only in graph A; nodeB is undefined.
 * - `modified`:  same layer type, but at least one param differs; paramChanges lists keys.
 */
export interface NodeDiff {
  kind: NodeDiffKind;
  nodeA?: NetworkNode;
  nodeB?: NetworkNode;
  /** Names of parameter keys that differ when kind === 'modified'. */
  paramChanges?: string[];
}

/** Aggregate diff summary for a pair of graphs. */
export interface GraphDiff {
  nodes: NodeDiff[];
  summary: {
    added: number;
    removed: number;
    modified: number;
    unchanged: number;
  };
}
