import type { NetworkGraph, NetworkNode } from "../../types";
import { mulberry32, gaussian } from "./rng";
import type {
  Dataset,
  TinyTrainError,
  Trainer,
  TrainingConfig,
  TrainingResult,
  TrainingStep,
} from "./types";

/**
 * toyTrainer — pure-TS SGD trainer for a fixed MLP shape:
 *   Flatten -> Linear(in -> hidden) -> ReLU -> Linear(hidden -> numClasses)
 * Uses cross-entropy loss and either SGD or Adam updates.
 * Throws { code: 'UNSUPPORTED_LAYER' } shaped errors for non-MLP graphs.
 */
class ToyTrainerImpl implements Trainer {
  async train(
    graph: NetworkGraph,
    dataset: Dataset,
    config: TrainingConfig,
    onStep?: (step: TrainingStep) => void
  ): Promise<TrainingResult> {
    const shape = validateMlpShape(graph);
    if (shape.inputFeatures !== productOf(dataset.inputShape)) {
      throw makeError(
        "INVALID_GRAPH",
        `Dataset input size ${productOf(dataset.inputShape)} does not match Linear in_features ${shape.inputFeatures}`
      );
    }
    if (shape.numClasses !== dataset.numClasses) {
      throw makeError(
        "INVALID_GRAPH",
        `Output layer out_features ${shape.numClasses} does not match dataset numClasses ${dataset.numClasses}`
      );
    }

    const seed = config.seed ?? 1;
    const rng = mulberry32(seed);
    const { inputFeatures, hidden, numClasses } = shape;

    // He-style initialization for ReLU networks, scaled with the seeded RNG.
    const w1 = initMatrix(hidden, inputFeatures, Math.sqrt(2 / inputFeatures), rng);
    const b1 = new Float32Array(hidden);
    const w2 = initMatrix(numClasses, hidden, Math.sqrt(2 / hidden), rng);
    const b2 = new Float32Array(numClasses);

    // Adam moments.
    const mW1 = new Float32Array(w1.length);
    const vW1 = new Float32Array(w1.length);
    const mB1 = new Float32Array(b1.length);
    const vB1 = new Float32Array(b1.length);
    const mW2 = new Float32Array(w2.length);
    const vW2 = new Float32Array(w2.length);
    const mB2 = new Float32Array(b2.length);
    const vB2 = new Float32Array(b2.length);

    const steps: TrainingStep[] = [];
    const startedAt = nowMs();
    let stepCount = 0;
    let lastLoss = 0;
    let lastAcc = 0;

    const batchesPerEpoch = Math.max(1, Math.floor(dataset.trainSize / config.batchSize));
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;

    for (let epoch = 0; epoch < config.epochs; epoch += 1) {
      for (let batchIdx = 0; batchIdx < batchesPerEpoch; batchIdx += 1) {
        const { inputs, labels } = await dataset.getBatch(batchIdx, config.batchSize);
        const { loss, accuracy, gradients } = forwardBackward({
          inputs,
          labels,
          batchSize: config.batchSize,
          inputFeatures,
          hidden,
          numClasses,
          w1,
          b1,
          w2,
          b2,
        });

        stepCount += 1;
        if (config.optimizer === "adam") {
          adamUpdate(w1, gradients.dW1, mW1, vW1, stepCount, config.learningRate, beta1, beta2, eps);
          adamUpdate(b1, gradients.dB1, mB1, vB1, stepCount, config.learningRate, beta1, beta2, eps);
          adamUpdate(w2, gradients.dW2, mW2, vW2, stepCount, config.learningRate, beta1, beta2, eps);
          adamUpdate(b2, gradients.dB2, mB2, vB2, stepCount, config.learningRate, beta1, beta2, eps);
        } else {
          sgdUpdate(w1, gradients.dW1, config.learningRate);
          sgdUpdate(b1, gradients.dB1, config.learningRate);
          sgdUpdate(w2, gradients.dW2, config.learningRate);
          sgdUpdate(b2, gradients.dB2, config.learningRate);
        }

        lastLoss = loss;
        lastAcc = accuracy;
        const step: TrainingStep = {
          epoch,
          step: stepCount,
          loss,
          accuracy,
          timestampMs: nowMs() - startedAt,
        };
        steps.push(step);
        onStep?.(step);
      }
    }

    return {
      steps,
      finalLoss: lastLoss,
      finalAccuracy: lastAcc,
      durationMs: nowMs() - startedAt,
      weights: {
        "linear1.weight": w1,
        "linear1.bias": b1,
        "linear2.weight": w2,
        "linear2.bias": b2,
      },
    };
  }
}

export const toyTrainer: Trainer = new ToyTrainerImpl();

interface MlpShape {
  inputFeatures: number;
  hidden: number;
  numClasses: number;
}

/** Validate the supported MLP topology and return its dimensions. */
function validateMlpShape(graph: NetworkGraph): MlpShape {
  const ordered = orderNodes(graph);
  const types = ordered.map((n) => n.type);
  const expected = ["Flatten", "Linear", "ReLU", "Linear"];
  if (types.length !== expected.length || !types.every((t, i) => t === expected[i])) {
    throw makeError(
      "UNSUPPORTED_LAYER",
      `toyTrainer only supports Flatten -> Linear -> ReLU -> Linear MLPs; got: ${types.join(" -> ") || "<empty>"}`
    );
  }
  const linear1 = ordered[1] as NetworkNode<"Linear">;
  const linear2 = ordered[3] as NetworkNode<"Linear">;
  if (linear1.params.out_features !== linear2.params.in_features) {
    throw makeError(
      "INVALID_GRAPH",
      `Hidden dim mismatch: Linear1.out_features=${linear1.params.out_features} vs Linear2.in_features=${linear2.params.in_features}`
    );
  }
  return {
    inputFeatures: linear1.params.in_features,
    hidden: linear1.params.out_features,
    numClasses: linear2.params.out_features,
  };
}

/** Topologically order graph nodes by traversing edges from any source. */
function orderNodes(graph: NetworkGraph): NetworkNode[] {
  if (graph.nodes.length === 0) return [];
  if (graph.edges.length === 0) return [...graph.nodes];

  const incoming = new Map<string, number>();
  const adjacency = new Map<string, string[]>();
  for (const node of graph.nodes) {
    incoming.set(node.id, 0);
    adjacency.set(node.id, []);
  }
  for (const edge of graph.edges) {
    incoming.set(edge.targetId, (incoming.get(edge.targetId) ?? 0) + 1);
    adjacency.get(edge.sourceId)?.push(edge.targetId);
  }

  const queue: string[] = [];
  for (const [id, count] of incoming) {
    if (count === 0) queue.push(id);
  }
  const idToNode = new Map(graph.nodes.map((n) => [n.id, n] as const));
  const ordered: NetworkNode[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    const node = idToNode.get(id);
    if (node) ordered.push(node);
    for (const next of adjacency.get(id) ?? []) {
      const remaining = (incoming.get(next) ?? 0) - 1;
      incoming.set(next, remaining);
      if (remaining === 0) queue.push(next);
    }
  }
  return ordered;
}

interface ForwardArgs {
  inputs: Float32Array;
  labels: Int32Array;
  batchSize: number;
  inputFeatures: number;
  hidden: number;
  numClasses: number;
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
}

interface Gradients {
  dW1: Float32Array;
  dB1: Float32Array;
  dW2: Float32Array;
  dB2: Float32Array;
}

interface ForwardResult {
  loss: number;
  accuracy: number;
  gradients: Gradients;
}

/** Single-batch forward + backward pass for the fixed MLP. */
function forwardBackward(args: ForwardArgs): ForwardResult {
  const { inputs, labels, batchSize, inputFeatures, hidden, numClasses, w1, b1, w2, b2 } = args;

  // Hidden pre-activation z1 = x · W1^T + b1   (shape: batch x hidden)
  const z1 = new Float32Array(batchSize * hidden);
  for (let b = 0; b < batchSize; b += 1) {
    for (let h = 0; h < hidden; h += 1) {
      let sum = b1[h];
      const xOffset = b * inputFeatures;
      const wOffset = h * inputFeatures;
      for (let i = 0; i < inputFeatures; i += 1) {
        sum += inputs[xOffset + i] * w1[wOffset + i];
      }
      z1[b * hidden + h] = sum;
    }
  }
  // ReLU activation a1.
  const a1 = new Float32Array(z1.length);
  for (let i = 0; i < z1.length; i += 1) {
    a1[i] = z1[i] > 0 ? z1[i] : 0;
  }

  // Logits = a1 · W2^T + b2   (shape: batch x numClasses)
  const logits = new Float32Array(batchSize * numClasses);
  for (let b = 0; b < batchSize; b += 1) {
    for (let c = 0; c < numClasses; c += 1) {
      let sum = b2[c];
      const aOffset = b * hidden;
      const wOffset = c * hidden;
      for (let h = 0; h < hidden; h += 1) {
        sum += a1[aOffset + h] * w2[wOffset + h];
      }
      logits[b * numClasses + c] = sum;
    }
  }

  // Softmax + cross-entropy.
  const probs = new Float32Array(logits.length);
  let totalLoss = 0;
  let correct = 0;
  for (let b = 0; b < batchSize; b += 1) {
    const base = b * numClasses;
    let max = logits[base];
    for (let c = 1; c < numClasses; c += 1) {
      if (logits[base + c] > max) max = logits[base + c];
    }
    let sumExp = 0;
    for (let c = 0; c < numClasses; c += 1) {
      const e = Math.exp(logits[base + c] - max);
      probs[base + c] = e;
      sumExp += e;
    }
    let argmax = 0;
    let pMax = -Infinity;
    for (let c = 0; c < numClasses; c += 1) {
      probs[base + c] /= sumExp;
      if (probs[base + c] > pMax) {
        pMax = probs[base + c];
        argmax = c;
      }
    }
    const target = labels[b];
    totalLoss += -Math.log(Math.max(probs[base + target], 1e-12));
    if (argmax === target) correct += 1;
  }
  const loss = totalLoss / batchSize;
  const accuracy = correct / batchSize;

  // Backprop. dLogits = (probs - one_hot) / batch
  const dLogits = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i += 1) dLogits[i] = probs[i];
  for (let b = 0; b < batchSize; b += 1) {
    dLogits[b * numClasses + labels[b]] -= 1;
  }
  for (let i = 0; i < dLogits.length; i += 1) dLogits[i] /= batchSize;

  // dW2 = dLogits^T · a1   (numClasses x hidden); dB2 = sum_b dLogits
  const dW2 = new Float32Array(w2.length);
  const dB2 = new Float32Array(b2.length);
  for (let b = 0; b < batchSize; b += 1) {
    for (let c = 0; c < numClasses; c += 1) {
      const g = dLogits[b * numClasses + c];
      dB2[c] += g;
      const wOffset = c * hidden;
      const aOffset = b * hidden;
      for (let h = 0; h < hidden; h += 1) {
        dW2[wOffset + h] += g * a1[aOffset + h];
      }
    }
  }

  // dA1 = dLogits · W2  (batch x hidden), then ReLU mask -> dZ1.
  const dZ1 = new Float32Array(z1.length);
  for (let b = 0; b < batchSize; b += 1) {
    for (let h = 0; h < hidden; h += 1) {
      let sum = 0;
      for (let c = 0; c < numClasses; c += 1) {
        sum += dLogits[b * numClasses + c] * w2[c * hidden + h];
      }
      dZ1[b * hidden + h] = z1[b * hidden + h] > 0 ? sum : 0;
    }
  }

  // dW1 = dZ1^T · inputs (hidden x inputFeatures); dB1 = sum_b dZ1
  const dW1 = new Float32Array(w1.length);
  const dB1 = new Float32Array(b1.length);
  for (let b = 0; b < batchSize; b += 1) {
    for (let h = 0; h < hidden; h += 1) {
      const g = dZ1[b * hidden + h];
      dB1[h] += g;
      const wOffset = h * inputFeatures;
      const xOffset = b * inputFeatures;
      for (let i = 0; i < inputFeatures; i += 1) {
        dW1[wOffset + i] += g * inputs[xOffset + i];
      }
    }
  }

  return { loss, accuracy, gradients: { dW1, dB1, dW2, dB2 } };
}

function sgdUpdate(param: Float32Array, grad: Float32Array, lr: number): void {
  for (let i = 0; i < param.length; i += 1) param[i] -= lr * grad[i];
}

function adamUpdate(
  param: Float32Array,
  grad: Float32Array,
  m: Float32Array,
  v: Float32Array,
  step: number,
  lr: number,
  beta1: number,
  beta2: number,
  eps: number
): void {
  const biasCorrection1 = 1 - Math.pow(beta1, step);
  const biasCorrection2 = 1 - Math.pow(beta2, step);
  for (let i = 0; i < param.length; i += 1) {
    m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
    v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
    const mHat = m[i] / biasCorrection1;
    const vHat = v[i] / biasCorrection2;
    param[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
  }
}

function initMatrix(rows: number, cols: number, scale: number, rng: () => number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = gaussian(rng) * scale;
  }
  return out;
}

function productOf(shape: number[]): number {
  return shape.reduce((acc, dim) => acc * dim, 1);
}

function makeError(code: TinyTrainError["code"], message: string): Error & TinyTrainError {
  const err = new Error(message) as Error & TinyTrainError;
  err.code = code;
  err.message = message;
  return err;
}

function nowMs(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now();
  }
  return Date.now();
}
