import { describe, expect, it } from "vitest";
import type { NetworkGraph, NetworkNode } from "../../types";
import {
  buildParetoPoint,
  findFrontier,
  generateNeighbors,
  isParetoOptimal,
} from "./index";

function node(
  id: string,
  type: NetworkNode["type"],
  params: Record<string, unknown>,
  outputShape: number[] | null
): NetworkNode {
  return {
    id,
    type,
    params,
    inputShape: null,
    outputShape,
    position: { x: 0, y: 0 },
  } as NetworkNode;
}

describe("Pareto analysis", () => {
  it("identifies non-dominated points across latency, memory, and accuracy", () => {
    const points = [
      { id: "a", metrics: { latency: 10, memory: 100, accuracy: 0.7, params: 1, flops: 1 } },
      { id: "b", metrics: { latency: 20, memory: 150, accuracy: 0.8, params: 2, flops: 2 } },
      { id: "c", metrics: { latency: 15, memory: 120, accuracy: 0.65, params: 3, flops: 3 } },
      { id: "d", metrics: { latency: 30, memory: 200, accuracy: 0.85, params: 4, flops: 4 } },
    ];

    expect(isParetoOptimal(points[2], points)).toBe(false);
    expect(findFrontier(points).map((point) => point.id)).toEqual(["a", "b", "d"]);
  });

  it("generates bounded Conv2d channel neighbors and syncs immediate consumers", () => {
    const graph: NetworkGraph = {
      inputShape: [1, 3, 224, 224],
      nodes: [
        node(
          "conv",
          "Conv2d",
          { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 },
          [1, 64, 224, 224]
        ),
        node("bn", "BatchNorm2d", { num_features: 64 }, [1, 64, 224, 224]),
      ],
      edges: [],
    };

    const neighbors = generateNeighbors(graph, 8);
    expect(neighbors).toHaveLength(4);
    expect(
      neighbors.map((candidate) => (candidate.nodes[0].params as { out_channels: number }).out_channels)
    ).toEqual([32, 48, 96, 128]);
    expect((neighbors[0].nodes[1].params as { num_features: number }).num_features).toBe(32);
    expect(graph.nodes[0].params).toMatchObject({ out_channels: 64 });
  });

  it("builds a Pareto point from graph complexity and prediction inputs", () => {
    const graph: NetworkGraph = {
      inputShape: [1, 3, 32, 32],
      nodes: [
        node(
          "conv",
          "Conv2d",
          { in_channels: 3, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 },
          [1, 8, 32, 32]
        ),
      ],
      edges: [],
    };

    const point = buildParetoPoint({
      id: "current",
      graph,
      latency: 12,
      accuracy: 0.76,
    });

    expect(point.id).toBe("current");
    expect(point.metrics.latency).toBe(12);
    expect(point.metrics.accuracy).toBe(0.76);
    expect(point.metrics.params).toBeGreaterThan(0);
    expect(point.metrics.flops).toBeGreaterThan(0);
    expect(point.metrics.memory).toBeGreaterThan(0);
  });
});
