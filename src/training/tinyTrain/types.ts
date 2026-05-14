import type { NetworkGraph } from "../../types";

/** Configuration for an in-browser training run. */
export interface TrainingConfig {
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: "sgd" | "adam";
  seed?: number;
}

/** A single observation collected during training. */
export interface TrainingStep {
  epoch: number;
  step: number;
  loss: number;
  accuracy?: number;
  timestampMs: number;
}

/** Aggregated outcome of a completed training run. */
export interface TrainingResult {
  steps: TrainingStep[];
  finalLoss: number;
  finalAccuracy: number;
  durationMs: number;
  /** Optional learned weights keyed by layer-name; future ORT-Web integration. */
  weights?: Record<string, Float32Array>;
}

/** Generic trainer interface; concrete backends implement `train`. */
export interface Trainer {
  train(
    graph: NetworkGraph,
    dataset: Dataset,
    config: TrainingConfig,
    onStep?: (step: TrainingStep) => void
  ): Promise<TrainingResult>;
}

/**
 * Dataset abstraction for tiny in-memory training.
 * `inputs` is a flat Float32Array of length `size × prod(inputShape)`.
 * `labels` is an Int32Array of length `size` containing class indices.
 */
export interface Dataset {
  name: string;
  inputShape: number[];
  numClasses: number;
  trainSize: number;
  valSize: number;
  getBatch(idx: number, size: number): Promise<{ inputs: Float32Array; labels: Int32Array }>;
}

/** Lightweight error structure used by tiny trainers. */
export interface TinyTrainError {
  code: "UNSUPPORTED_LAYER" | "INVALID_GRAPH" | "NOT_INTEGRATED" | "DATA_ERROR";
  message: string;
}
