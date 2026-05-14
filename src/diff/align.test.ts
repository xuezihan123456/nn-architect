import { describe, it, expect } from "vitest";
import { align, alignByTypeSequence } from "./align";
import type {
  NetworkGraph,
  NetworkNode,
  Conv2dParams,
  LinearParams,
  ReLUParams,
} from "../types";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeNode<T extends NetworkNode["type"]>(
  id: string,
  type: T,
  params: NetworkNode["params"]
): NetworkNode {
  return {
    id,
    type,
    params,
    inputShape: null,
    outputShape: null,
    position: { x: 0, y: 0 },
  } as NetworkNode;
}

function makeGraph(nodes: NetworkNode[]): NetworkGraph {
  // Linear-mode graph: empty edges, simple input shape.
  return {
    nodes,
    edges: [],
    inputShape: [1, 3, 32, 32],
  };
}

const conv = (id: string, params: Partial<Conv2dParams> = {}): NetworkNode =>
  makeNode(id, "Conv2d", {
    in_channels: 3,
    out_channels: 16,
    kernel_size: 3,
    stride: 1,
    padding: 1,
    ...params,
  } as Conv2dParams);

const relu = (id: string): NetworkNode =>
  makeNode(id, "ReLU", {} as ReLUParams);

const linear = (id: string, params: Partial<LinearParams> = {}): NetworkNode =>
  makeNode(id, "Linear", {
    in_features: 128,
    out_features: 10,
    ...params,
  } as LinearParams);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("alignByTypeSequence", () => {
  it("returns all unchanged for identical graphs", () => {
    // Arrange
    const graphA = makeGraph([conv("a1"), relu("a2"), linear("a3")]);
    const graphB = makeGraph([conv("b1"), relu("b2"), linear("b3")]);

    // Act
    const diff = alignByTypeSequence(graphA, graphB);

    // Assert
    expect(diff.nodes).toHaveLength(3);
    expect(diff.nodes.every((n) => n.kind === "unchanged")).toBe(true);
    expect(diff.summary).toEqual({
      added: 0,
      removed: 0,
      modified: 0,
      unchanged: 3,
    });
  });

  it("detects a single node added at end", () => {
    // Arrange
    const graphA = makeGraph([conv("a1"), relu("a2")]);
    const graphB = makeGraph([conv("b1"), relu("b2"), linear("b3")]);

    // Act
    const diff = alignByTypeSequence(graphA, graphB);

    // Assert
    expect(diff.summary.added).toBe(1);
    expect(diff.summary.removed).toBe(0);
    expect(diff.summary.unchanged).toBe(2);
    const last = diff.nodes[diff.nodes.length - 1];
    expect(last.kind).toBe("added");
    expect(last.nodeB?.type).toBe("Linear");
    expect(last.nodeA).toBeUndefined();
  });

  it("detects a node removed from the middle, surrounding unchanged", () => {
    // Arrange: A has Conv -> ReLU -> Linear, B drops the ReLU.
    const graphA = makeGraph([conv("a1"), relu("a2"), linear("a3")]);
    const graphB = makeGraph([conv("b1"), linear("b3")]);

    // Act
    const diff = alignByTypeSequence(graphA, graphB);

    // Assert
    expect(diff.summary.removed).toBe(1);
    expect(diff.summary.added).toBe(0);
    expect(diff.summary.unchanged).toBe(2);

    const removedSlots = diff.nodes.filter((n) => n.kind === "removed");
    expect(removedSlots).toHaveLength(1);
    expect(removedSlots[0].nodeA?.type).toBe("ReLU");

    // First and last should be unchanged Conv2d / Linear.
    expect(diff.nodes[0].kind).toBe("unchanged");
    expect(diff.nodes[0].nodeA?.type).toBe("Conv2d");
    expect(diff.nodes[diff.nodes.length - 1].kind).toBe("unchanged");
    expect(diff.nodes[diff.nodes.length - 1].nodeA?.type).toBe("Linear");
  });

  it("flags a Conv2d param change as modified with paramChanges list", () => {
    // Arrange: same shape, but out_channels differs.
    const graphA = makeGraph([conv("a1", { out_channels: 16 })]);
    const graphB = makeGraph([conv("b1", { out_channels: 32 })]);

    // Act
    const diff = alignByTypeSequence(graphA, graphB);

    // Assert
    expect(diff.nodes).toHaveLength(1);
    expect(diff.nodes[0].kind).toBe("modified");
    expect(diff.nodes[0].paramChanges).toEqual(["out_channels"]);
    expect(diff.summary).toEqual({
      added: 0,
      removed: 0,
      modified: 1,
      unchanged: 0,
    });
  });

  it("handles combined add + remove + modify in a single diff", () => {
    // Arrange:
    // A: Conv2d(out=16) -> ReLU -> Linear
    // B: Conv2d(out=32) -> Linear -> ReLU
    // Best LCS: Conv2d (modified), then either ReLU or Linear matches.
    const graphA = makeGraph([
      conv("a1", { out_channels: 16 }),
      relu("a2"),
      linear("a3"),
    ]);
    const graphB = makeGraph([
      conv("b1", { out_channels: 32 }),
      linear("b3"),
      relu("b2"),
    ]);

    // Act
    const diff = alignByTypeSequence(graphA, graphB);

    // Assert: the Conv2d slot is modified and total ops conserve counts.
    const convSlot = diff.nodes.find(
      (n) => (n.nodeA?.type ?? n.nodeB?.type) === "Conv2d"
    );
    expect(convSlot?.kind).toBe("modified");
    expect(convSlot?.paramChanges).toContain("out_channels");

    // One element added and one removed (ReLU/Linear swap), plus the Conv modify.
    expect(diff.summary.added + diff.summary.removed).toBeGreaterThanOrEqual(2);
    expect(diff.summary.modified).toBe(1);
  });

  it("treats array param changes (e.g. Reshape target_shape) as modifications", () => {
    // Arrange
    const a = makeGraph([
      makeNode("a1", "Reshape", { target_shape: [1, 128] }),
    ]);
    const b = makeGraph([
      makeNode("b1", "Reshape", { target_shape: [1, 256] }),
    ]);

    // Act
    const diff = alignByTypeSequence(a, b);

    // Assert
    expect(diff.nodes[0].kind).toBe("modified");
    expect(diff.nodes[0].paramChanges).toEqual(["target_shape"]);
  });

  it("exports `align` as an alias for alignByTypeSequence", () => {
    // Arrange
    const g = makeGraph([conv("a1")]);

    // Act
    const fromAlias = align(g, g);
    const fromCanonical = alignByTypeSequence(g, g);

    // Assert
    expect(fromAlias).toEqual(fromCanonical);
  });
});
