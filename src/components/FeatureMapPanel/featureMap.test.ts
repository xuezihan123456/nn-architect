import { describe, expect, it } from "vitest";
import { applyColormap } from "./ColorMaps";
import {
  activationToImageData,
  attentionToHeatmapData,
  buildFeatureMapTiles,
  normalizeActivation,
  supportsActivationPreview,
} from "./tensorToCanvas";

describe("FeatureMapPanel foundations", () => {
  it("normalizes activation values and handles flat tensors", () => {
    expect(Array.from(normalizeActivation(new Float32Array([2, 4, 6])))).toEqual([
      0,
      0.5,
      1,
    ]);
    expect(Array.from(normalizeActivation(new Float32Array([7, 7])))).toEqual([0.5, 0.5]);
  });

  it("applies required color maps with clamped inputs", () => {
    expect(applyColormap(-1, "gray")).toEqual([0, 0, 0]);
    expect(applyColormap(1.5, "gray")).toEqual([255, 255, 255]);
    expect(applyColormap(0, "viridis")).toEqual([68, 1, 84]);
    expect(applyColormap(1, "jet")).toEqual([128, 0, 0]);
  });

  it("renders one Conv-style activation channel into image data without DOM", () => {
    const activation = new Float32Array([
      1, 2, 3, 4,
      5, 6, 7, 8,
    ]);
    const image = activationToImageData(activation, [1, 2, 2, 2], 1, "gray");

    expect(image.width).toBe(2);
    expect(image.height).toBe(2);
    expect(image.data).toBeInstanceOf(Uint8ClampedArray);
    expect(Array.from(image.data.slice(0, 4))).toEqual([0, 0, 0, 255]);
    expect(Array.from(image.data.slice(12, 16))).toEqual([255, 255, 255, 255]);
  });

  it("averages attention heads into a heatmap image", () => {
    const attention = new Float32Array([
      1, 2, 3, 4,
      5, 6, 7, 8,
    ]);
    const heatmap = attentionToHeatmapData(attention, [1, 2, 2, 2], "gray");

    expect(heatmap.width).toBe(2);
    expect(heatmap.height).toBe(2);
    expect(Array.from(heatmap.values)).toEqual([3, 4, 5, 6]);
  });

  it("selects capped tiles and recognizes the Phase 3 preview layer families", () => {
    const tiles = buildFeatureMapTiles({
      activation: new Float32Array(32 * 4),
      shape: [1, 32, 2, 2],
      layerId: "conv1",
      maxTiles: 16,
    });

    expect(tiles).toHaveLength(16);
    expect(tiles[0]).toMatchObject({ layerId: "conv1", channel: 0, width: 2, height: 2 });
    expect(supportsActivationPreview("Conv2d")).toBe(true);
    expect(supportsActivationPreview("ConvTranspose2d")).toBe(true);
    expect(supportsActivationPreview("GELU")).toBe(true);
    expect(supportsActivationPreview("LayerNorm")).toBe(true);
    expect(supportsActivationPreview("Dropout")).toBe(false);
  });
});
