import type { NetworkGraph, NetworkNode, Shape } from "../../types";
import type { SketchSpec } from "../types";
import { buildGraph, makeNode, resetIdCounter, roundChannels } from "./helpers";

/**
 * Symmetric U-Net style encoder/decoder.
 * Down path: Conv2d -> ReLU -> MaxPool2d, doubling channels.
 * Up path: Reshape (placeholder for upsample) -> Conv2d -> ReLU,
 * halving channels until back to the input channel count.
 */
export function unet(spec: SketchSpec): NetworkGraph {
  resetIdCounter();
  const nodes: NetworkNode[] = [];
  const inputChannels = spec.inputShape[1] ?? 3;
  const inputH = spec.inputShape[2] ?? 64;
  const inputW = spec.inputShape[3] ?? 64;
  const depth = Math.max(1, spec.depth);
  const baseWidth = roundChannels(spec.widthHint);

  let prevChannels = inputChannels;
  let curH = inputH;
  let curW = inputW;
  let nodeIndex = 0;
  const stageChannels: number[] = [];

  // Down path
  for (let i = 0; i < depth; i += 1) {
    const outC = roundChannels(baseWidth * 2 ** i);
    stageChannels.push(outC);
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: prevChannels,
          out_channels: outC,
          kernel_size: 3,
          stride: 1,
          padding: 1,
        },
        nodeIndex++
      )
    );
    nodes.push(makeNode("ReLU", {}, nodeIndex++));
    nodes.push(
      makeNode(
        "MaxPool2d",
        { kernel_size: 2, stride: 2, padding: 0 },
        nodeIndex++
      )
    );
    prevChannels = outC;
    curH = Math.max(1, Math.floor(curH / 2));
    curW = Math.max(1, Math.floor(curW / 2));
  }

  // Up path (fake upsample via Reshape; channels go back down)
  for (let i = depth - 1; i >= 0; i -= 1) {
    const targetC = i === 0 ? inputChannels : stageChannels[i - 1];
    const upH = curH * 2;
    const upW = curW * 2;
    const reshape: Shape = [-1, prevChannels, upH, upW];
    nodes.push(
      makeNode("Reshape", { target_shape: reshape }, nodeIndex++)
    );
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: prevChannels,
          out_channels: targetC,
          kernel_size: 3,
          stride: 1,
          padding: 1,
        },
        nodeIndex++
      )
    );
    nodes.push(makeNode("ReLU", {}, nodeIndex++));
    prevChannels = targetC;
    curH = upH;
    curW = upW;
  }

  // Final 1x1 head to numClasses channels (segmentation map)
  if (spec.numClasses && spec.numClasses > 0) {
    nodes.push(
      makeNode(
        "Conv2d",
        {
          in_channels: prevChannels,
          out_channels: spec.numClasses,
          kernel_size: 1,
          stride: 1,
          padding: 0,
        },
        nodeIndex++
      )
    );
  }

  return buildGraph(nodes, spec.inputShape);
}
