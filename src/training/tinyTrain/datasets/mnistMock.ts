import { mulberry32 } from "../rng";
import type { Dataset } from "../types";

const IMAGE_SIZE = 28;
const PIXELS = IMAGE_SIZE * IMAGE_SIZE;
const NUM_CLASSES = 10;
const TRAIN_SIZE = 100;
const VAL_SIZE = 20;
const DEFAULT_SEED = 0xC0FFEE;

interface MockSamples {
  inputs: Float32Array;
  labels: Int32Array;
}

/**
 * Build a deterministic synthetic MNIST-like split.
 * Each digit produces a Gaussian blob centered at a label-dependent offset,
 * giving the toy MLP a learnable signal in only a few epochs.
 */
function buildSplit(size: number, seed: number): MockSamples {
  const rng = mulberry32(seed);
  const inputs = new Float32Array(size * PIXELS);
  const labels = new Int32Array(size);

  for (let i = 0; i < size; i += 1) {
    const label = Math.floor(rng() * NUM_CLASSES);
    labels[i] = label;

    // Place a blob center inside a 3x4-ish grid keyed by label.
    const col = label % 5;
    const row = Math.floor(label / 5);
    const cx = 5 + col * 4.5; // x in [5, 23]
    const cy = 7 + row * 12;  // y in 7 or 19
    const sigma = 3.0;

    const base = i * PIXELS;
    for (let y = 0; y < IMAGE_SIZE; y += 1) {
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        const dx = x - cx;
        const dy = y - cy;
        const blob = Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
        const noise = (rng() - 0.5) * 0.05;
        const value = Math.max(0, Math.min(1, blob + noise));
        inputs[base + y * IMAGE_SIZE + x] = value;
      }
    }
  }

  return { inputs, labels };
}

/**
 * Load the in-memory deterministic MNIST mock dataset.
 * 100 training + 20 validation 28x28 grayscale samples, labels 0-9.
 */
export function loadMnistMock(seed: number = DEFAULT_SEED): Dataset {
  const train = buildSplit(TRAIN_SIZE, seed);
  const val = buildSplit(VAL_SIZE, seed ^ 0x9E3779B1);

  return {
    name: "mnist-mock",
    inputShape: [1, IMAGE_SIZE, IMAGE_SIZE],
    numClasses: NUM_CLASSES,
    trainSize: TRAIN_SIZE,
    valSize: VAL_SIZE,
    async getBatch(idx: number, size: number) {
      if (size <= 0) {
        return { inputs: new Float32Array(0), labels: new Int32Array(0) };
      }
      const start = ((idx * size) % TRAIN_SIZE + TRAIN_SIZE) % TRAIN_SIZE;
      const inputs = new Float32Array(size * PIXELS);
      const labels = new Int32Array(size);

      for (let j = 0; j < size; j += 1) {
        const src = (start + j) % TRAIN_SIZE;
        inputs.set(
          train.inputs.subarray(src * PIXELS, (src + 1) * PIXELS),
          j * PIXELS
        );
        labels[j] = train.labels[src];
      }
      return { inputs, labels };
    },
  };
}

export const MNIST_MOCK_CONSTS = {
  IMAGE_SIZE,
  PIXELS,
  NUM_CLASSES,
  TRAIN_SIZE,
  VAL_SIZE,
};
