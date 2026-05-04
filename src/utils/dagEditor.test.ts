import { describe, it, expect } from "vitest";
import { wouldCreateCycle, edgeExists, generateEdgeId } from "./dagEditor";
import type { NetworkNode, NetworkEdge } from "../types";

function n(id: string): NetworkNode {
  return {
    id,
    type: "ReLU",
    params: {},
    inputShape: null,
    outputShape: null,
    position: { x: 0, y: 0 },
  };
}

describe("wouldCreateCycle", () => {
  it("detects self-loop", () => {
    expect(wouldCreateCycle([n("a")], [], "a", "a")).toBe(true);
  });

  it("allows simple edge without cycle", () => {
    expect(wouldCreateCycle([n("a"), n("b")], [], "a", "b")).toBe(false);
  });

  it("detects direct cycle a->b b->a", () => {
    const edges: NetworkEdge[] = [
      { id: "e1", sourceId: "a", targetId: "b" },
    ];
    expect(wouldCreateCycle([n("a"), n("b")], edges, "b", "a")).toBe(true);
  });

  it("detects 3-node cycle", () => {
    const edges: NetworkEdge[] = [
      { id: "e1", sourceId: "a", targetId: "b" },
      { id: "e2", sourceId: "b", targetId: "c" },
    ];
    expect(wouldCreateCycle([n("a"), n("b"), n("c")], edges, "c", "a")).toBe(
      true
    );
  });

  it("allows diamond pattern (no cycle)", () => {
    // a -> b, a -> c, b -> d, c -> d (classic diamond DAG)
    const edges: NetworkEdge[] = [
      { id: "e1", sourceId: "a", targetId: "b" },
      { id: "e2", sourceId: "a", targetId: "c" },
      { id: "e3", sourceId: "b", targetId: "d" },
    ];
    expect(wouldCreateCycle([n("a"), n("b"), n("c"), n("d")], edges, "c", "d")).toBe(false);
  });
});

describe("edgeExists", () => {
  it("returns true for existing edge", () => {
    const edges: NetworkEdge[] = [
      { id: "e1", sourceId: "a", targetId: "b" },
    ];
    expect(edgeExists(edges, "a", "b")).toBe(true);
  });

  it("returns false for non-existing edge", () => {
    const edges: NetworkEdge[] = [
      { id: "e1", sourceId: "a", targetId: "b" },
    ];
    expect(edgeExists(edges, "b", "a")).toBe(false);
  });
});

describe("generateEdgeId", () => {
  it("generates unique IDs", () => {
    const a = generateEdgeId();
    const b = generateEdgeId();
    expect(a).not.toBe(b);
  });

  it("generates string IDs", () => {
    expect(typeof generateEdgeId()).toBe("string");
  });
});
