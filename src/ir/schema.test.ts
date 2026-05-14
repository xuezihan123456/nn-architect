import { describe, expect, it } from "vitest";
import {
  NetworkGraphSchema,
  parseNetworkGraph,
  safeParseNetworkGraph,
} from "./schema";

describe("ir/schema", () => {
  it("accepts a valid NetworkGraph with one Linear node", () => {
    // Arrange
    const graph = {
      inputShape: [1, 3, 32, 32],
      nodes: [
        {
          id: "fc1",
          type: "Linear",
          params: { in_features: 32, out_features: 10 },
          position: { x: 0, y: 0 },
          inputShape: null,
          outputShape: null,
        },
      ],
      edges: [],
    };

    // Act
    const result = parseNetworkGraph(graph);

    // Assert
    expect(result.nodes).toHaveLength(1);
    expect(result.nodes[0].type).toBe("Linear");
    expect(result.inputShape).toEqual([1, 3, 32, 32]);
  });

  it("accepts a multi-node graph with sourceId/targetId edges", () => {
    // Arrange
    const graph = {
      inputShape: [1, 3, 224, 224],
      nodes: [
        {
          id: "c1",
          type: "Conv2d",
          params: { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 },
          position: { x: 0, y: 0 },
        },
        {
          id: "r1",
          type: "ReLU",
          params: {},
          position: { x: 200, y: 0 },
        },
      ],
      edges: [{ id: "e1", sourceId: "c1", targetId: "r1" }],
      metadata: { source: "manual", createdAt: 123 },
    };

    // Act
    const result = NetworkGraphSchema.safeParse(graph);

    // Assert
    expect(result.success).toBe(true);
    if (result.success) {
      expect(result.data.edges).toHaveLength(1);
      expect(result.data.metadata?.source).toBe("manual");
    }
  });

  it("rejects a graph missing the required inputShape field", () => {
    // Arrange
    const badGraph = {
      nodes: [],
      edges: [],
    };

    // Act
    const result = safeParseNetworkGraph(badGraph);

    // Assert
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/inputShape/);
  });

  it("rejects a graph with an unknown layer type", () => {
    // Arrange
    const badGraph = {
      inputShape: [1, 3, 32, 32],
      nodes: [
        {
          id: "x1",
          type: "TotallyMadeUpLayer",
          params: {},
          position: { x: 0, y: 0 },
        },
      ],
      edges: [],
    };

    // Act & Assert
    expect(() => parseNetworkGraph(badGraph)).toThrow(/TotallyMadeUpLayer|Invalid/i);
  });

  it("rejects an edge that lacks both source/target pairs", () => {
    // Arrange
    const badGraph = {
      inputShape: [1, 3, 32, 32],
      nodes: [],
      edges: [{ id: "bad-edge" }],
    };

    // Act
    const result = safeParseNetworkGraph(badGraph);

    // Assert
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/sourceId|from/);
  });
});
