import type { NetworkGraph, NetworkNode } from "../../types";
import type { SketchSpec } from "../types";
import { buildGraph, makeNode, resetIdCounter, roundChannels } from "./helpers";

/**
 * Emit a VGG-style pyramid:
 *   (Conv3x3 -> ReLU -> MaxPool2d) repeated `depth` times,
 *   with channels doubling at each stage.
 */
export function pyramid(spec: SketchSpec): NetworkGraph {
  resetIdCounter();
  const nodes: NetworkNode[] = [];
  let prevChannels = spec.inputShape[1] ?? 3;
  let channels = roundChannels(spec.widthHint);
  let nodeIndex = 0;

  for (let i = 0; i < spec.depth; i += 1) {
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: prevChannels,
          out_channels: channels,
          kernel_size: 3,
          stride: 1,
          padding: 1,
        },
        nodeIndex++
      )
    );
    nodes.push(makeNode("BatchNorm2d", { num_features: channels }, nodeIndex++));
    nodes.push(makeNode("ReLU", {}, nodeIndex++));
    nodes.push(
      makeNode(
        "MaxPool2d",
        { kernel_size: 2, stride: 2, padding: 0 },
        nodeIndex++
      )
    );
    prevChannels = channels;
    channels = roundChannels(channels * 2);
  }

  nodes.push(makeNode("GlobalAvgPool2d", {}, nodeIndex++));
  nodes.push(makeNode("Flatten", { start_dim: 1, end_dim: -1 }, nodeIndex++));
  nodes.push(
    makeNode(
      "Linear",
      {
        in_features: prevChannels,
        out_features: spec.numClasses ?? 1000,
      },
      nodeIndex++
    )
  );

  return buildGraph(nodes, spec.inputShape);
}
