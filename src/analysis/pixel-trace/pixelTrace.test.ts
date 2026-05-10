import { describe, expect, it } from "vitest";
import {
  traceInputPixelToOutputRange,
  traceOutputPixelToInputRect,
  type PixelTraceGraph,
} from "./pixelTrace";

function graph(nodes: PixelTraceGraph["nodes"]): PixelTraceGraph {
  return {
    inputShape: [1, 3, 16, 16],
    nodes,
    edges: [],
  };
}

describe("pixel trace receptive field", () => {
  it("maps a single Conv2d output pixel to its input rectangle", () => {
    const result = traceOutputPixelToInputRect(
      graph([
        {
          id: "conv",
          type: "Conv2d",
          params: { kernel_size: 3, stride: 1, padding: 0 },
          inputShape: [1, 3, 16, 16],
          outputShape: [1, 8, 14, 14],
        },
      ]),
      "conv",
      { x: 2, y: 1 }
    );

    expect(result.inputRect).toEqual({ xStart: 2, xEnd: 4, yStart: 1, yEnd: 3 });
    expect(result.effectiveStride).toEqual({ x: 1, y: 1 });
    expect(result.receptiveField).toEqual({ width: 3, height: 3 });
  });

  it("chains two Conv2d layers when tracing back to the input image", () => {
    const result = traceOutputPixelToInputRect(
      graph([
        {
          id: "conv1",
          type: "Conv2d",
          params: { kernel_size: 3, stride: 1, padding: 0 },
          inputShape: [1, 3, 16, 16],
          outputShape: [1, 8, 14, 14],
        },
        {
          id: "conv2",
          type: "Conv2d",
          params: { kernel_size: 3, stride: 1, padding: 0 },
          inputShape: [1, 8, 14, 14],
          outputShape: [1, 16, 12, 12],
        },
      ]),
      "conv2",
      { x: 2, y: 2 }
    );

    expect(result.inputRect).toEqual({ xStart: 2, xEnd: 6, yStart: 2, yEnd: 6 });
    expect(result.receptiveField).toEqual({ width: 5, height: 5 });
  });

  it("accounts for stride and padding when tracing a Conv2d pixel", () => {
    const result = traceOutputPixelToInputRect(
      graph([
        {
          id: "conv",
          type: "Conv2d",
          params: { kernel_size: 3, stride: 2, padding: 1 },
          inputShape: [1, 3, 16, 16],
          outputShape: [1, 8, 8, 8],
        },
      ]),
      "conv",
      { x: 2, y: 1 }
    );

    expect(result.inputRect).toEqual({ xStart: 3, xEnd: 5, yStart: 1, yEnd: 3 });
    expect(result.effectiveStride).toEqual({ x: 2, y: 2 });
  });

  it("estimates the output range affected by one input pixel", () => {
    const result = traceInputPixelToOutputRange(
      graph([
        {
          id: "conv",
          type: "Conv2d",
          params: { kernel_size: 3, stride: 2, padding: 1 },
          inputShape: [1, 3, 16, 16],
          outputShape: [1, 8, 8, 8],
        },
      ]),
      "conv",
      { x: 3, y: 3 }
    );

    expect(result.outputRange).toEqual({ xStart: 1, xEnd: 2, yStart: 1, yEnd: 2 });
    expect(result.targetLayerId).toBe("conv");
  });
});
