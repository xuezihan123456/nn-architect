import type { NetworkGraph, NetworkNode } from "../../types";
import type { SketchSpec } from "../types";
import { buildGraph, makeNode, resetIdCounter, roundChannels } from "./helpers";

/**
 * Vision-Transformer style:
 *   Conv2d patchify -> Flatten -> (MultiHeadAttention -> LayerNorm) x depth
 *   -> Linear head.
 */
export function transformer(spec: SketchSpec): NetworkGraph {
  resetIdCounter();
  const nodes: NetworkNode[] = [];
  const inputChannels = spec.inputShape[1] ?? 3;
  const inputH = spec.inputShape[2] ?? 32;
  const inputW = spec.inputShape[3] ?? 32;
  const patchSize = 4;
  const embedDim = Math.max(32, roundChannels(spec.widthHint));
  let nodeIndex = 0;

  // Patchify with stride=patchSize Conv2d
  nodes.push(
    makeNode(
      "Conv2d",
      {
        in_channels: inputChannels,
        out_channels: embedDim,
        kernel_size: patchSize,
        stride: patchSize,
        padding: 0,
      },
      nodeIndex++
    )
  );

  const numTokens =
    Math.max(1, Math.floor(inputH / patchSize)) *
    Math.max(1, Math.floor(inputW / patchSize));

  // Reshape (B, embedDim, H', W') -> (B, embedDim, numTokens) treated as (B, T, C)
  nodes.push(
    makeNode(
      "Reshape",
      { target_shape: [-1, numTokens, embedDim] },
      nodeIndex++
    )
  );

  // numHeads must divide embedDim
  let numHeads = 4;
  while (numHeads > 1 && embedDim % numHeads !== 0) numHeads -= 1;

  for (let i = 0; i < spec.depth; i += 1) {
    nodes.push(
      makeNode(
        "MultiHeadAttention",
        { embed_dim: embedDim, num_heads: numHeads, dropout: 0 },
        nodeIndex++
      )
    );
    nodes.push(
      makeNode(
        "LayerNorm",
        { normalized_shape: [embedDim], eps: 1e-5 },
        nodeIndex++
      )
    );
  }

  nodes.push(makeNode("Flatten", { start_dim: 1, end_dim: -1 }, nodeIndex++));
  nodes.push(
    makeNode(
      "Linear",
      {
        in_features: numTokens * embedDim,
        out_features: spec.numClasses ?? 1000,
      },
      nodeIndex++
    )
  );

  return buildGraph(nodes, spec.inputShape);
}
