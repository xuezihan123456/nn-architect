import { describe, it, expect } from "vitest";
import type {
  Conv2dParams,
  LinearParams,
  NetworkGraph,
  NetworkNode,
  ReLUParams,
} from "../types";
import { analyzeMigration } from "./analyzer";
import { generateMigrationScript } from "./scriptGen";

// ---------------------------------------------------------------------------
// Test fixtures
// ---------------------------------------------------------------------------

function node<T extends NetworkNode["type"]>(
  id: string,
  type: T,
  params: NetworkNode<T>["params"]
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

function graphOf(nodes: NetworkNode[]): NetworkGraph {
  return { nodes, edges: [], inputShape: [1, 3, 32, 32] };
}

const conv = (id: string, p: Conv2dParams) => node(id, "Conv2d", p);
const linear = (id: string, p: LinearParams) => node(id, "Linear", p);
const relu = (id: string) => node(id, "ReLU", {} as ReLUParams);

// ---------------------------------------------------------------------------
// Tests (AAA pattern)
// ---------------------------------------------------------------------------

describe("analyzeMigration", () => {
  it("returns survives:'full' for every node when graphs are identical", () => {
    // Arrange
    const g = graphOf([
      conv("c1", { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 }),
      relu("r1"),
      linear("fc", { in_features: 16, out_features: 10 }),
    ]);

    // Act
    const plan = analyzeMigration(g, g);

    // Assert
    expect(plan.survivals).toHaveLength(3);
    expect(plan.survivals.every((s) => s.survives === "full")).toBe(true);
    expect(plan.mustRetrain).toHaveLength(0);
    expect(plan.estimatedTrainableParams).toBe(0);
  });

  it("marks an inserted Linear layer as mustRetrain and keeps others 'full'", () => {
    // Arrange
    const oldG = graphOf([
      linear("a", { in_features: 64, out_features: 64 }),
      linear("b", { in_features: 64, out_features: 10 }),
    ]);
    const newG = graphOf([
      linear("a", { in_features: 64, out_features: 64 }),
      linear("mid", { in_features: 64, out_features: 64 }),
      linear("b", { in_features: 64, out_features: 10 }),
    ]);

    // Act
    const plan = analyzeMigration(oldG, newG);

    // Assert
    const newcomer = plan.survivals.find((s) => s.nodeId === "mid");
    expect(newcomer?.survives).toBe("none");
    expect(plan.mustRetrain).toContain("mid");
    const others = plan.survivals.filter((s) => s.nodeId !== "mid");
    expect(others.every((s) => s.survives === "full")).toBe(true);
  });

  it("emits no survival entries for a removed Conv and keeps others 'full'", () => {
    // Arrange
    const oldG = graphOf([
      conv("c1", { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 }),
      conv("c2", { in_channels: 16, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }),
      linear("fc", { in_features: 32, out_features: 10 }),
    ]);
    const newG = graphOf([
      conv("c1", { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 }),
      linear("fc", { in_features: 32, out_features: 10 }),
    ]);

    // Act
    const plan = analyzeMigration(oldG, newG);

    // Assert
    expect(plan.survivals.find((s) => s.nodeId === "c2")).toBeUndefined();
    expect(plan.survivals.every((s) => s.survives === "full")).toBe(true);
    expect(plan.warnings.some((w) => w.includes("Removed Conv2d"))).toBe(true);
  });

  it("classifies Conv2d filter-count changes as 'partial' with a shape-mismatch reason", () => {
    // Arrange
    const oldG = graphOf([
      conv("c1", { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 }),
    ]);
    const newG = graphOf([
      conv("c1", { in_channels: 3, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }),
    ]);

    // Act
    const plan = analyzeMigration(oldG, newG);

    // Assert
    expect(plan.survivals).toHaveLength(1);
    expect(plan.survivals[0].survives).toBe("partial");
    expect(plan.survivals[0].reason).toMatch(/shape/);
    expect(plan.survivals[0].shapeBefore).toEqual([16, 3, 3, 3]);
    expect(plan.survivals[0].shapeAfter).toEqual([32, 3, 3, 3]);
  });

  it("suggests exactly one LoRA stitch when small inserts appear between two big Linears", () => {
    // Arrange
    const oldG = graphOf([
      linear("big1", { in_features: 512, out_features: 512 }),
      linear("big2", { in_features: 512, out_features: 512 }),
    ]);
    const newG = graphOf([
      linear("big1", { in_features: 512, out_features: 512 }),
      relu("act"),
      node("drop", "Dropout", { p: 0.1 }),
      linear("big2", { in_features: 512, out_features: 512 }),
    ]);

    // Act
    const plan = analyzeMigration(oldG, newG);

    // Assert
    expect(plan.lora).toHaveLength(1);
    expect(plan.lora[0].betweenNodes).toEqual(["big1", "big2"]);
    expect(plan.lora[0].rank).toBeGreaterThan(0);
    expect(plan.lora[0].rank).toBeLessThanOrEqual(16);
  });

  it("emits a script containing 'state_dict' and every surviving nodeId", () => {
    // Arrange
    const g = graphOf([
      linear("alpha", { in_features: 8, out_features: 8 }),
      linear("beta", { in_features: 8, out_features: 4 }),
    ]);
    const plan = analyzeMigration(g, g);

    // Act
    const script = generateMigrationScript(plan, "old.pt", "new.pt");

    // Assert
    expect(script).toContain("state_dict");
    for (const s of plan.survivals) {
      expect(script).toContain(s.nodeId);
    }
  });
});
