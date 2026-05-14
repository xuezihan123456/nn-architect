import type { Trainer } from "./types";

/**
 * ortTrainer — placeholder for the upcoming ONNX Runtime Web training backend.
 *
 * Planned integration outline (do NOT implement until ORT-Web training is GA):
 *
 *   1. `initialize(graph, config)`:
 *        - Serialize the NetworkGraph to an ONNX training-mode model
 *          (forward graph + autodiff backward graph + optimizer node).
 *        - Create an `ort.TrainingSession` with checkpointState/trainModel/optimizerModel URIs.
 *
 *   2. `train(graph, dataset, config, onStep)`:
 *        - For each batch, build `ort.Tensor` inputs from `dataset.getBatch`.
 *        - Call `session.runTrainStep(feeds)` -> read loss output.
 *        - Call `session.runOptimizerStep()` and emit a TrainingStep.
 *
 *   3. `exportWeights()`:
 *        - Call `session.getContiguousParameters()` -> Float32Array map.
 *
 * Until the above is implemented, attempting to train via this backend throws.
 */
class OrtTrainerImpl implements Trainer {
  async train(): Promise<never> {
    throw new Error("ORT-Web training backend not yet integrated — use toyTrainer for now");
  }
}

export const ortTrainer: Trainer = new OrtTrainerImpl();
