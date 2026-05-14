import { applyColormap, type ColorMapName } from "./ColorMaps";

export interface ImageDataLike {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export interface HeatmapData extends ImageDataLike {
  values: Float32Array;
}

export interface FeatureMapTileModel {
  layerId: string;
  channel: number;
  width: number;
  height: number;
  imageData: ImageDataLike;
}

const PREVIEW_LAYER_TYPES = new Set([
  "Conv2d",
  "ConvTranspose2d",
  "DepthwiseConv2d",
  "ReLU",
  "GELU",
  "SiLU",
  "BatchNorm2d",
  "GroupNorm",
  "LayerNorm",
  "MultiHeadAttention",
]);

export function supportsActivationPreview(layerType: string): boolean {
  return PREVIEW_LAYER_TYPES.has(layerType);
}

export function normalizeActivation(values: Float32Array): Float32Array {
  if (values.length === 0) return new Float32Array();

  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }

  const range = max - min;
  if (range === 0) {
    return new Float32Array(values.length).fill(0.5);
  }

  const normalized = new Float32Array(values.length);
  for (let index = 0; index < values.length; index += 1) {
    normalized[index] = (values[index] - min) / range;
  }
  return normalized;
}

function writeImageData(values: Float32Array, width: number, height: number, colormap: ColorMapName): ImageDataLike {
  const normalized = normalizeActivation(values);
  const data = new Uint8ClampedArray(width * height * 4);

  for (let index = 0; index < normalized.length; index += 1) {
    const [r, g, b] = applyColormap(normalized[index], colormap);
    data[index * 4] = r;
    data[index * 4 + 1] = g;
    data[index * 4 + 2] = b;
    data[index * 4 + 3] = 255;
  }

  return { width, height, data };
}

export function activationToImageData(
  activation: Float32Array,
  shape: number[],
  channel: number,
  colormap: ColorMapName = "viridis"
): ImageDataLike {
  if (shape.length !== 4) {
    throw new Error(`Expected [B, C, H, W] activation, received [${shape.join(", ")}]`);
  }

  const [, channels, height, width] = shape;
  if (channel < 0 || channel >= channels) {
    throw new Error(`Channel ${channel} is outside 0..${channels - 1}`);
  }

  const planeSize = height * width;
  const offset = channel * planeSize;
  const values = activation.slice(offset, offset + planeSize);
  return writeImageData(values, width, height, colormap);
}

export function attentionToHeatmapData(
  attention: Float32Array,
  shape: number[],
  colormap: ColorMapName = "viridis"
): HeatmapData {
  if (shape.length !== 4) {
    throw new Error(`Expected [B, heads, seq, seq] attention, received [${shape.join(", ")}]`);
  }

  const [, heads, queryCount, keyCount] = shape;
  const planeSize = queryCount * keyCount;
  const values = new Float32Array(planeSize);

  for (let head = 0; head < heads; head += 1) {
    const offset = head * planeSize;
    for (let index = 0; index < planeSize; index += 1) {
      values[index] += attention[offset + index] / heads;
    }
  }

  const image = writeImageData(values, keyCount, queryCount, colormap);
  return { ...image, values };
}

export function buildFeatureMapTiles(input: {
  activation: Float32Array;
  shape: number[];
  layerId: string;
  maxTiles?: number;
  colormap?: ColorMapName;
}): FeatureMapTileModel[] {
  const { activation, shape, layerId, maxTiles = 16, colormap = "viridis" } = input;
  if (shape.length !== 4) return [];

  const [, channels, height, width] = shape;
  const count = Math.min(channels, maxTiles);
  const tiles: FeatureMapTileModel[] = [];

  for (let channel = 0; channel < count; channel += 1) {
    tiles.push({
      layerId,
      channel,
      width,
      height,
      imageData: activationToImageData(activation, shape, channel, colormap),
    });
  }

  return tiles;
}

export function imageDataToCanvas(image: ImageDataLike): HTMLCanvasElement | null {
  if (typeof document === "undefined") return null;

  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext("2d");
  if (!context) return canvas;

  const canvasImage = context.createImageData(image.width, image.height);
  canvasImage.data.set(image.data);
  context.putImageData(canvasImage, 0, 0);
  return canvas;
}
