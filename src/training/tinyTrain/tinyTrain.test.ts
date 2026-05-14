import { describe, expect, it } from "vitest";
import type { NetworkGraph } from "../../types";
import { loadMnistMock, MNIST_MOCK_CONSTS } from "./datasets/mnistMock";
import { ortTrainer } from "./ortTrainer";
import { toyTrainer } from "./toyTrainer";
import type { TrainingConfig } from "./types";

const { PIXELS, NUM_CLASSES, TRAIN_SIZE, VAL_SIZE } = MNIST_MOCK_CONSTS;

function buildMlpGraph(hidden = 32): NetworkGraph {
  return {
    inputShape: [1, 1, 28, 28],
    nodes: [
      {
        id: "flatten",
        type: "Flatten",
        params: { start_dim: 1, end_dim: -1 },
        inputShape: [1, 1, 28, 28],
        outputShape: [1, 784],
        position: { x: 0, y: 0 },
      },
      {
        id: "linear1",
        type: "Linear",
        params: { in_features: 784, out_features: hidden },
        inputShape: [1, 784],
        outputShape: [1, hidden],
        position: { x: 1, y: 0 },
      },
      {
        id: "relu",
        type: "ReLU",
        params: {},
        inputShape: [1, hidden],
        outputShape: [1, hidden],
        position: { x: 2, y: 0 },
      },
      {
        id: "linear2",
        type: "Linear",
        params: { in_features: hidden, out_features: 10 },
        inputShape: [1, hidden],
        outputShape: [1, 10],
        position: { x: 3, y: 0 },
      },
    ],
    edges: [
      { id: "e1", sourceId: "flatten", targetId: "linear1" },
      { id: "e2", sourceId: "linear1", targetId: "relu" },
      { id: "e3", sourceId: "relu", targetId: "linear2" },
    ],
  };
}

function defaultConfig(overrides: Partial<TrainingConfig> = {}): TrainingConfig {
  return {
    epochs: 2,
    batchSize: 10,
    learningRate: 0.05,
    optimizer: "sgd",
    seed: 42,
    ...overrides,
  };
}

describe("mnistMock dataset", () => {
  it("reports correct train/val sizes and label range", async () => {
    // Arrange
    const dataset = loadMnistMock();

    // Act
    const { inputs, labels } = await dataset.getBatch(0, TRAIN_SIZE);

    // Assert
    expect(dataset.trainSize).toBe(TRAIN_SIZE);
    expect(dataset.valSize).toBe(VAL_SIZE);
    expect(dataset.numClasses).toBe(NUM_CLASSES);
    expect(inputs.length).toBe(TRAIN_SIZE * PIXELS);
    expect(labels.length).toBe(TRAIN_SIZE);
    const labelSet = new Set(Array.from(labels));
    for (const label of labelSet) {
      expect(label).toBeGreaterThanOrEqual(0);
      expect(label).toBeLessThan(NUM_CLASSES);
    }
    expect(labelSet.size).toBeGreaterThan(1);
  });

  it("getBatch returns Float32Array of length batchSize × 784 and Int32Array of length batchSize", async () => {
    // Arrange
    const dataset = loadMnistMock();
    const batchSize = 8;

    // Act
    const batch = await dataset.getBatch(0, batchSize);

    // Assert
    expect(batch.inputs).toBeInstanceOf(Float32Array);
    expect(batch.labels).toBeInstanceOf(Int32Array);
    expect(batch.inputs.length).toBe(batchSize * 784);
    expect(batch.labels.length).toBe(batchSize);
  });
});

describe("toyTrainer", () => {
  it("trains an MLP for 2 epochs and reduces loss from initial", async () => {
    // Arrange
    const graph = buildMlpGraph(32);
    const dataset = loadMnistMock();
    const config = defaultConfig({ epochs: 2, batchSize: 10, learningRate: 0.05 });

    // Act
    const result = await toyTrainer.train(graph, dataset, config);

    // Assert
    expect(result.steps.length).toBeGreaterThan(1);
    const initialLoss = result.steps[0].loss;
    expect(result.finalLoss).toBeLessThan(initialLoss);
    expect(Number.isFinite(result.finalLoss)).toBe(true);
  });

  it("respects seed (two runs with same seed produce same final loss within 1e-6)", async () => {
    // Arrange
    const config = defaultConfig({ epochs: 1, batchSize: 10, seed: 1234 });

    // Act
    const resultA = await toyTrainer.train(buildMlpGraph(16), loadMnistMock(), config);
    const resultB = await toyTrainer.train(buildMlpGraph(16), loadMnistMock(), config);

    // Assert
    expect(Math.abs(resultA.finalLoss - resultB.finalLoss)).toBeLessThan(1e-6);
  });

  it("throws on a graph containing Conv2d", async () => {
    // Arrange
    const badGraph: NetworkGraph = {
      inputShape: [1, 1, 28, 28],
      nodes: [
        {
          id: "conv",
          type: "Conv2d",
          params: { in_channels: 1, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 },
          inputShape: [1, 1, 28, 28],
          outputShape: [1, 8, 28, 28],
          position: { x: 0, y: 0 },
        },
      ],
      edges: [],
    };
    const dataset = loadMnistMock();

    // Act + Assert
    await expect(toyTrainer.train(badGraph, dataset, defaultConfig())).rejects.toMatchObject({
      code: "UNSUPPORTED_LAYER",
    });
  });
});

describe("ortTrainer", () => {
  it("throws not-yet-integrated error", async () => {
    // Arrange
    const graph = buildMlpGraph();
    const dataset = loadMnistMock();

    // Act + Assert
    await expect(ortTrainer.train(graph, dataset, defaultConfig())).rejects.toThrow(
      /ORT-Web training backend not yet integrated/
    );
  });
});
