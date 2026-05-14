import { describe, expect, it } from "vitest";
import type { NetworkGraph, NetworkNode } from "../../types";
import { HeuristicGradientEstimator, LAYER_GRADIENT_FACTORS } from "./heuristicEstimator";
import { gradientToColor, normalizeLog } from "./colorize";

function linearNode(id: string, inF: number, outF: number): NetworkNode {
  return {
    id,
    type: "Linear",
    params: { in_features: inF, out_features: outF },
    inputShape: null,
    outputShape: null,
    position: { x: 0, y: 0 },
  };
}

function makeLinearStack(count: number): NetworkGraph {
  const nodes: NetworkNode[] = Array.from({ length: count }, (_, i) =>
    linearNode(`n${i}`, 10, 10)
  );
  return { nodes, edges: [], inputShape: [1, 10] };
}

// Deterministic RNG that returns 0.5 → jitter multiplier becomes exactly 1.0.
const deterministicRng = () => 0.5;

describe("HeuristicGradientEstimator", () => {
  it("returns finite, positive norms for every node", async () => {
    // Arrange
    const graph = makeLinearStack(5);
    const estimator = new HeuristicGradientEstimator({ rng: deterministicRng, now: () => 0 });

    // Act
    const snap = await estimator.estimate(graph);

    // Assert
    expect(Object.keys(snap.perNode)).toHaveLength(5);
    for (const v of Object.values(snap.perNode)) {
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBeGreaterThan(0);
    }
    expect(Number.isFinite(snap.min)).toBe(true);
    expect(Number.isFinite(snap.max)).toBe(true);
    expect(Number.isFinite(snap.mean)).toBe(true);
  });

  it("produces monotonically decreasing norms toward the input for a Linear stack", () => {
    // Arrange — 4 Linear layers, no jitter (rng=0.5 → multiplier 1.0)
    const graph = makeLinearStack(4);
    const estimator = new HeuristicGradientEstimator({ rng: deterministicRng, now: () => 0 });

    // Act
    const snap = estimator.estimateSync(graph);

    // Assert: n3 (output) is largest, n0 (input) is smallest
    const norms = graph.nodes.map((n) => snap.perNode[n.id]);
    for (let i = 0; i < norms.length - 1; i++) {
      expect(norms[i]).toBeLessThan(norms[i + 1]);
    }
    // Factor for Linear is 0.85; output seeded at 1.0
    expect(snap.perNode["n3"]).toBeCloseTo(1.0, 6);
    expect(snap.perNode["n2"]).toBeCloseTo(0.85, 6);
    expect(snap.perNode["n1"]).toBeCloseTo(0.85 * 0.85, 6);
  });

  it("uses each layer-type-specific factor table", () => {
    // Arrange — sanity check that the published factor table contains the 9 keys we promised
    const expectedKeys = [
      "Linear",
      "Conv2d",
      "BatchNorm2d",
      "ReLU",
      "MaxPool2d",
      "Dropout",
      "MultiHeadAttention",
      "Flatten",
      "Reshape",
    ];

    // Assert
    for (const k of expectedKeys) {
      expect(LAYER_GRADIENT_FACTORS[k as keyof typeof LAYER_GRADIENT_FACTORS]).toBeDefined();
    }
  });

  it("handles an empty graph without throwing", async () => {
    // Arrange
    const graph: NetworkGraph = { nodes: [], edges: [], inputShape: [1, 3, 32, 32] };
    const estimator = new HeuristicGradientEstimator({ rng: deterministicRng, now: () => 42 });

    // Act
    const snap = await estimator.estimate(graph);

    // Assert
    expect(snap.perNode).toEqual({});
    expect(snap.min).toBe(0);
    expect(snap.max).toBe(0);
    expect(snap.mean).toBe(0);
    expect(snap.timestamp).toBe(42);
  });
});

describe("normalizeLog", () => {
  it("returns 0 when norm equals min and 1 when norm equals max", () => {
    // Arrange / Act / Assert
    expect(normalizeLog(0.01, 0.01, 1)).toBe(0);
    expect(normalizeLog(1, 0.01, 1)).toBe(1);
  });

  it("returns 0.5 when min === max to avoid NaN", () => {
    // Arrange / Act
    const t = normalizeLog(0.7, 0.7, 0.7);

    // Assert
    expect(t).toBe(0.5);
    expect(Number.isNaN(t)).toBe(false);
  });

  it("clamps out-of-range inputs to [0, 1]", () => {
    expect(normalizeLog(-1, 0.1, 1)).toBe(0);
    expect(normalizeLog(1000, 0.1, 1)).toBe(1);
  });
});

describe("gradientToColor", () => {
  it("maps norm=min to the first LUT color and norm=max to the last", () => {
    // Arrange
    const min = 0.01;
    const max = 1.0;

    // Act
    const lo = gradientToColor(min, min, max);
    const hi = gradientToColor(max, min, max);

    // Assert — viridis goes from dark purple [68, 1, 84] to bright yellow [253, 231, 37]
    expect(lo[0]).toBeLessThan(100);
    expect(lo[2]).toBeGreaterThan(50);
    expect(hi[0]).toBeGreaterThan(200);
    expect(hi[1]).toBeGreaterThan(200);
  });

  it("returns a valid RGB triple even when min === max (no NaN)", () => {
    // Arrange / Act
    const [r, g, b] = gradientToColor(0.5, 0.5, 0.5);

    // Assert
    for (const c of [r, g, b]) {
      expect(Number.isFinite(c)).toBe(true);
      expect(Number.isNaN(c)).toBe(false);
      expect(c).toBeGreaterThanOrEqual(0);
      expect(c).toBeLessThanOrEqual(255);
    }
  });
});
