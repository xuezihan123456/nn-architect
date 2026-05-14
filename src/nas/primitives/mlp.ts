import type { NetworkGraph, NetworkNode } from "../../types";
import type { SketchSpec } from "../types";
import { buildGraph, makeNode, resetIdCounter, roundChannels } from "./helpers";

/**
 * Pure MLP:
 *   Flatten -> (Linear -> ReLU) x depth -> Linear head.
 */
export function mlp(spec: SketchSpec): NetworkGraph {
  resetIdCounter();
  const nodes: NetworkNode[] = [];
  const flat = spec.inputShape
    .slice(1)
    .reduce((a, b) => a * b, 1);
  const hidden = Math.max(8, roundChannels(spec.widthHint));
  let nodeIndex = 0;

  nodes.push(makeNode("Flatten", { start_dim: 1, end_dim: -1 }, nodeIndex++));

  let prev = flat;
  for (let i = 0; i < spec.depth; i += 1) {
    nodes.push(
      makeNode(
        "Linear",
        { in_features: prev, out_features: hidden },
        nodeIndex++
      )
    );
    nodes.push(makeNode("ReLU", {}, nodeIndex++));
    prev = hidden;
  }

  nodes.push(
    makeNode(
      "Linear",
      { in_features: prev, out_features: spec.numClasses ?? 10 },
      nodeIndex++
    )
  );

  return buildGraph(nodes, spec.inputShape);
}
