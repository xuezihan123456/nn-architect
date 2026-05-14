import { describe, it, expect } from "vitest";
import { recalcGraphShapes } from "../../src/utils/shapeCalculator";
import type { NetworkGraph } from "../../src/types";

import mlpMnist from "./fixtures/mlp-mnist.json";
import lenet5 from "./fixtures/lenet5.json";
import resnetBlock from "./fixtures/resnet-block.json";
import vitTiny from "./fixtures/vit-tiny.json";
import simpleCnn from "./fixtures/simple-cnn.json";
import expectedShapes from "./expectedShapes.json";

// ---------------------------------------------------------------------------
// Golden fixtures: known architectures with hand-computed expected shapes.
// Verifies shape propagation end-to-end plus JSON round-trip stability.
// Fixtures are imported as JSON modules so the renderer plugin does not
// shim node:fs in vitest's node environment.
// ---------------------------------------------------------------------------

interface FixtureFile {
  name: string;
  description: string;
  inputShape: number[];
  nodes: NetworkGraph["nodes"];
  edges: NetworkGraph["edges"];
}

const FIXTURES: Record<string, FixtureFile> = {
  "mlp-mnist": mlpMnist as unknown as FixtureFile,
  lenet5: lenet5 as unknown as FixtureFile,
  "resnet-block": resnetBlock as unknown as FixtureFile,
  "vit-tiny": vitTiny as unknown as FixtureFile,
  "simple-cnn": simpleCnn as unknown as FixtureFile,
};

const EXPECTED = expectedShapes as unknown as Record<
  string,
  Record<string, number[]>
>;

const FIXTURE_NAMES = Object.keys(FIXTURES);

describe("golden fixtures - shape propagation", () => {
  for (const fixtureName of FIXTURE_NAMES) {
    it(`${fixtureName}: every node output shape matches expected`, () => {
      // Arrange: clone the fixture so the calculator does not see frozen JSON.
      const fixture = JSON.parse(JSON.stringify(FIXTURES[fixtureName])) as FixtureFile;
      const expected = EXPECTED[fixtureName];
      expect(
        expected,
        `expectedShapes.json must define entry for "${fixtureName}"`
      ).toBeDefined();

      const graph: NetworkGraph = {
        nodes: fixture.nodes,
        edges: fixture.edges,
        inputShape: fixture.inputShape,
      };

      // Act: propagate shapes through the graph
      const result = recalcGraphShapes(graph);

      // Assert: each node's outputShape equals the expected value
      for (const node of result) {
        const expectedShape = expected[node.id];
        expect(
          expectedShape,
          `${fixtureName}: expected shape for node "${node.id}" is missing in expectedShapes.json`
        ).toBeDefined();
        expect(
          node.outputShape,
          `${fixtureName}: node "${node.id}" outputShape mismatch (got ${JSON.stringify(
            node.outputShape
          )})`
        ).toEqual(expectedShape);
      }
    });
  }
});

describe("golden fixtures - JSON round-trip", () => {
  for (const fixtureName of FIXTURE_NAMES) {
    it(`${fixtureName}: JSON.stringify -> JSON.parse preserves structure`, () => {
      // Arrange
      const original = FIXTURES[fixtureName];

      // Act
      const serialized = JSON.stringify(original);
      const roundTripped = JSON.parse(serialized) as FixtureFile;

      // Assert
      expect(roundTripped).toEqual(original);
    });
  }
});
