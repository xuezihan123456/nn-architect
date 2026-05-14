import { describe, expect, it } from "vitest";
import { bottleneck } from "./primitives/bottleneck";
import { pyramid } from "./primitives/pyramid";
import { unet } from "./primitives/unet";
import { transformer } from "./primitives/transformer";
import { mlp } from "./primitives/mlp";
import { generateCandidates } from "./generator";
import { scoreCandidate } from "./scorer";
import { runSketch, paretoFrontierOfCandidates } from "./index";
import type { SketchSpec } from "./types";

const baseImageSpec: SketchSpec = {
  primitive: "bottleneck",
  depth: 2,
  widthHint: 64,
  inputShape: [1, 3, 32, 32],
  numClasses: 10,
};

const baseMlpSpec: SketchSpec = {
  primitive: "mlp",
  depth: 3,
  widthHint: 128,
  inputShape: [1, 784],
  numClasses: 10,
};

describe("NAS primitives", () => {
  it("bottleneck returns a valid graph with at least 2 nodes", () => {
    // Arrange
    const spec = baseImageSpec;
    // Act
    const graph = bottleneck(spec);
    // Assert
    expect(graph.nodes.length).toBeGreaterThanOrEqual(2);
    expect(graph.edges.length).toBe(graph.nodes.length - 1);
    expect(graph.inputShape).toEqual([1, 3, 32, 32]);
  });

  it("pyramid returns a valid graph with at least 2 nodes", () => {
    const graph = pyramid({ ...baseImageSpec, primitive: "pyramid" });
    expect(graph.nodes.length).toBeGreaterThanOrEqual(2);
  });

  it("unet returns a valid graph with at least 2 nodes", () => {
    const graph = unet({ ...baseImageSpec, primitive: "unet" });
    expect(graph.nodes.length).toBeGreaterThanOrEqual(2);
  });

  it("transformer returns a valid graph with at least 2 nodes", () => {
    const graph = transformer({ ...baseImageSpec, primitive: "transformer" });
    expect(graph.nodes.length).toBeGreaterThanOrEqual(2);
    expect(graph.nodes.some((n) => n.type === "MultiHeadAttention")).toBe(true);
  });

  it("mlp depth=3 produces 3 hidden Linear layers + final head Linear", () => {
    // Arrange
    const spec = baseMlpSpec;
    // Act
    const graph = mlp(spec);
    // Assert
    const linears = graph.nodes.filter((n) => n.type === "Linear");
    // 3 hidden + 1 head = 4 linears total
    expect(linears.length).toBe(4);
    const relus = graph.nodes.filter((n) => n.type === "ReLU");
    expect(relus.length).toBe(3);
  });
});

describe("NAS generator", () => {
  it("returns k distinct graphs (varying node counts or params)", () => {
    // Arrange
    const k = 5;
    // Act
    const graphs = generateCandidates(baseImageSpec, k);
    // Assert
    expect(graphs.length).toBe(k);
    const signatures = new Set(
      graphs.map((g) => `${g.nodes.length}:${JSON.stringify(g.nodes.map((n) => n.type))}`)
    );
    expect(signatures.size).toBeGreaterThan(1);
  });

  it("is deterministic with the same seed", () => {
    const a = generateCandidates(baseImageSpec, 4, 7);
    const b = generateCandidates(baseImageSpec, 4, 7);
    expect(a.map((g) => g.nodes.length)).toEqual(b.map((g) => g.nodes.length));
  });
});

describe("NAS scorer", () => {
  it("returns positive finite params/flops/latency and a finite score", () => {
    // Arrange
    const graph = bottleneck(baseImageSpec);
    // Act
    const c = scoreCandidate(graph, "x");
    // Assert
    expect(Number.isFinite(c.score)).toBe(true);
    expect(c.estParams).toBeGreaterThan(0);
    expect(c.estFlops).toBeGreaterThan(0);
    expect(c.estLatencyMs).toBeGreaterThan(0);
  });
});

describe("runSketch", () => {
  it("ranks candidates by score descending", () => {
    // Arrange / Act
    const ranked = runSketch(baseMlpSpec, 5);
    // Assert
    for (let i = 1; i < ranked.length; i += 1) {
      expect(ranked[i - 1].score).toBeGreaterThanOrEqual(ranked[i].score);
    }
  });

  it("with k=3 returns exactly 3 candidates", () => {
    const ranked = runSketch(baseImageSpec, 3);
    expect(ranked.length).toBe(3);
  });

  it("paretoFrontierOfCandidates returns non-empty subset", () => {
    const ranked = runSketch(baseImageSpec, 5);
    const front = paretoFrontierOfCandidates(ranked);
    expect(front.length).toBeGreaterThan(0);
    expect(front.length).toBeLessThanOrEqual(ranked.length);
  });
});
