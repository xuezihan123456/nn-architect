import { describe, expect, it } from "vitest";
import type { NetworkGraph, NetworkNode } from "../../types";
import {
  buildTensorSceneModel,
  layoutNodes,
  shapeToBoxSize,
} from "./LayoutEngine";
import { getLayerColor } from "./ColorScheme";
import { getLODForNode } from "./LODController";

function node(
  id: string,
  type: NetworkNode["type"],
  outputShape: number[] | null
): NetworkNode {
  return {
    id,
    type,
    params: {},
    inputShape: null,
    outputShape,
    position: { x: 0, y: 0 },
  } as NetworkNode;
}

describe("TensorCube3D foundations", () => {
  it("maps common tensor ranks to stable 3D box sizes", () => {
    expect(shapeToBoxSize([1, 64, 256, 256])).toEqual([9, 9, 4]);
    expect(shapeToBoxSize([1, 1000])[0]).toBeCloseTo(Math.log2(1000) + 1, 5);
    expect(shapeToBoxSize([1, 1000]).slice(1)).toEqual([0.5, 0.5]);
    expect(shapeToBoxSize([])).toEqual([1, 1, 1]);

    const transformerBox = shapeToBoxSize([1, 196, 768]);
    expect(transformerBox[0]).toBeCloseTo(Math.log2(196) + 1, 5);
    expect(transformerBox[1]).toBeCloseTo(Math.log2(768) * 0.5 + 1, 5);
    expect(transformerBox[2]).toBe(0.5);
  });

  it("lays out DAG nodes in deterministic topological layers", () => {
    const graph: NetworkGraph = {
      inputShape: [1, 3, 224, 224],
      nodes: [
        node("a", "Conv2d", [1, 16, 224, 224]),
        node("b", "ReLU", [1, 16, 224, 224]),
        node("c", "BatchNorm2d", [1, 16, 224, 224]),
        node("d", "Linear", [1, 10]),
      ],
      edges: [
        { id: "a-b", sourceId: "a", targetId: "b" },
        { id: "a-c", sourceId: "a", targetId: "c" },
        { id: "b-d", sourceId: "b", targetId: "d" },
        { id: "c-d", sourceId: "c", targetId: "d" },
      ],
    };

    const positions = layoutNodes(graph);
    expect(positions.map((position) => position.id)).toEqual(["a", "b", "c", "d"]);
    expect(positions.find((position) => position.id === "a")?.x).toBe(0);
    expect(positions.find((position) => position.id === "b")?.x).toBe(6);
    expect(positions.find((position) => position.id === "c")?.x).toBe(6);
    expect(positions.find((position) => position.id === "d")?.x).toBe(12);
    expect(positions.find((position) => position.id === "b")?.y).toBeLessThan(
      positions.find((position) => position.id === "c")?.y ?? 0
    );
  });

  it("builds a testable scene model with fallback colors and edge endpoints", () => {
    const graph: NetworkGraph = {
      inputShape: [1, 3, 224, 224],
      nodes: [
        node("conv", "Conv2d", [1, 8, 112, 112]),
        node("relu", "ReLU", [1, 8, 112, 112]),
      ],
      edges: [{ id: "conv-relu", sourceId: "conv", targetId: "relu" }],
    };

    const scene = buildTensorSceneModel(graph, "relu", 35);
    expect(scene.blocks).toHaveLength(2);
    expect(scene.blocks[0]).toMatchObject({
      id: "conv",
      color: "#35f4ff",
      selected: false,
    });
    expect(scene.blocks[1]).toMatchObject({
      id: "relu",
      color: "#b8f73f",
      selected: true,
      lod: "full",
    });
    expect(scene.flows).toEqual([
      {
        id: "conv-relu",
        from: [0, 0, 0],
        to: [6, 0, 0],
      },
    ]);
    expect(getLayerColor("UnknownLayer")).toBe("#95a6cb");
  });

  it("downgrades level-of-detail for large distant graphs", () => {
    expect(getLODForNode({ totalNodes: 20, cameraDistance: 100 })).toBe("full");
    expect(getLODForNode({ totalNodes: 120, cameraDistance: 35 })).toBe("simplified");
    expect(getLODForNode({ totalNodes: 120, cameraDistance: 95 })).toBe("billboard");
  });
});
