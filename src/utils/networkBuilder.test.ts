import { describe, expect, it } from "vitest";
import {
  DEFAULT_INPUT_SHAPE,
  appendBlockTemplate,
  appendLayer,
  batchAddLayers,
  parseInputShapeText,
} from "./networkBuilder";

describe("parseInputShapeText", () => {
  it("parses a comma-separated shape", () => {
    expect(parseInputShapeText("1, 3, 224, 224")).toEqual([1, 3, 224, 224]);
  });

  it("rejects non-positive or non-integer values", () => {
    expect(() => parseInputShapeText("1, 0, 224")).toThrow();
    expect(() => parseInputShapeText("1, 3.5, 224")).toThrow();
    expect(() => parseInputShapeText("1, foo, 224")).toThrow();
  });
});

describe("appendLayer", () => {
  it("creates a new layer with recalculated shapes", () => {
    const nodes = appendLayer([], DEFAULT_INPUT_SHAPE, "Conv2d", () => "conv_1");

    expect(nodes).toHaveLength(1);
    expect(nodes[0].id).toBe("conv_1");
    expect(nodes[0].type).toBe("Conv2d");
    expect(nodes[0].inputShape).toEqual([1, 3, 224, 224]);
    expect(nodes[0].outputShape).toEqual([1, 64, 224, 224]);
  });
});

describe("batchAddLayers", () => {
  it("infers layer params from the previous output shape", () => {
    const nodes = batchAddLayers([], DEFAULT_INPUT_SHAPE, "Conv2d", 2, (() => {
      let id = 0;
      return () => `node_${++id}`;
    })());

    expect(nodes).toHaveLength(2);
    expect(nodes[0].params).toMatchObject({ in_channels: 3, out_channels: 64 });
    expect(nodes[1].params).toMatchObject({ in_channels: 64, out_channels: 64 });
    expect(nodes[1].inputShape).toEqual([1, 64, 224, 224]);
  });
});

describe("appendBlockTemplate", () => {
  it("uses the previous output channels when appending the classifier head", () => {
    const network = appendLayer([], DEFAULT_INPUT_SHAPE, "Conv2d", () => "conv_1");
    const nodes = appendBlockTemplate(network, DEFAULT_INPUT_SHAPE, 3, "classifier");

    expect(nodes).toHaveLength(4);
    expect(nodes.slice(-3).map((node) => node.type)).toEqual([
      "AdaptiveAvgPool2d",
      "Flatten",
      "Linear",
    ]);
    expect(nodes.at(-1)?.params).toMatchObject({ in_features: 64, out_features: 1000 });
  });
});
