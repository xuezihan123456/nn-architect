import type { NetworkGraph, NetworkNode } from "../../types";
import type { SketchSpec } from "../types";
import { buildGraph, makeNode, resetIdCounter, roundChannels } from "./helpers";

/**
 * Emit a ResNet-style bottleneck stack:
 *   Conv1x1 -> Conv3x3 -> Conv1x1 -> ReLU, repeated `depth` times,
 *   followed by GlobalAvgPool2d + Flatten + Linear head.
 */
export function bottleneck(spec: SketchSpec): NetworkGraph {
  resetIdCounter();
  const nodes: NetworkNode[] = [];
  const inChannelsStart = spec.inputShape[1] ?? 3;
  const width = roundChannels(spec.widthHint);
  const bottleneckChannels = roundChannels(width / 4);
  let prevChannels = inChannelsStart;
  let nodeIndex = 0;

  // Initial stem Conv 3x3
  nodes.push(
    makeNode(
      "Conv2d",
      {
        in_channels: prevChannels,
        out_channels: width,
        kernel_size: 3,
        stride: 1,
        padding: 1,
      },
      nodeIndex++
    )
  );
  nodes.push(makeNode("BatchNorm2d", { num_features: width }, nodeIndex++));
  nodes.push(makeNode("ReLU", {}, nodeIndex++));
  prevChannels = width;

  for (let i = 0; i < spec.depth; i += 1) {
    // 1x1 reduce
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: prevChannels,
          out_channels: bottleneckChannels,
          kernel_size: 1,
          stride: 1,
          padding: 0,
        },
        nodeIndex++
      )
    );
    nodes.push(makeNode("ReLU", {}, nodeIndex++));

    // 3x3
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: bottleneckChannels,
          out_channels: bottleneckChannels,
          kernel_size: 3,
          stride: 1,
          padding: 1,
        },
        nodeIndex++
      )
    );
    nodes.push(makeNode("ReLU", {}, nodeIndex++));

    // 1x1 expand
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: bottleneckChannels,
          out_channels: width,
          kernel_size: 1,
          stride: 1,
          padding: 0,
        },
        nodeIndex++
      )
    );
    nodes.push(makeNode("ReLU", {}, nodeIndex++));
    prevChannels = width;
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
