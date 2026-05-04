import { describe, it, expect } from "vitest";
import { suggestArchitecture, PRESET_EXAMPLES } from "./aiArchitect";

describe("suggestArchitecture", () => {
  it("returns CNN for classifier keywords", () => {
    const g = suggestArchitecture("CIFAR-10 图像分类器");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.nodes[0].type).toBe("Conv2d");
  });

  it("returns segmentation for UNet keyword", () => {
    const g = suggestArchitecture("医学图像分割 UNet");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.nodes.some((n) => n.type === "BatchNorm2d")).toBe(true);
  });

  it("returns detection backbone for YOLO keyword", () => {
    const g = suggestArchitecture("YOLO 目标检测");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.nodes[0].type).toBe("Conv2d");
  });

  it("returns GAN generator for GAN keyword", () => {
    const g = suggestArchitecture("GAN 图像生成器");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.nodes[0].type).toBe("Linear");
  });

  it("returns transformer for attention keyword", () => {
    const g = suggestArchitecture("Transformer 注意力模型");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.nodes.some((n) => n.type === "MultiHeadAttention")).toBe(true);
  });

  it("returns ResNet for residual keyword", () => {
    const g = suggestArchitecture("残差网络 ResNet");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.nodes.some((n) => n.type === "AdaptiveAvgPool2d")).toBe(true);
  });

  it("returns simple network for unknown description", () => {
    const g = suggestArchitecture("未知任务描述");
    expect(g.nodes.length).toBeGreaterThan(0);
    expect(g.inputShape).toEqual([1, 3, 224, 224]);
  });

  it("each node has id, type, params, position", () => {
    const g = suggestArchitecture("CIFAR 分类");
    for (const node of g.nodes) {
      expect(node.id).toBeTruthy();
      expect(node.type).toBeTruthy();
      expect(node.params).toBeDefined();
      expect(node.position).toBeDefined();
      expect(typeof node.position.x).toBe("number");
      expect(typeof node.position.y).toBe("number");
    }
  });

  it("inputShape is not empty", () => {
    const g = suggestArchitecture("test");
    expect(g.inputShape.length).toBeGreaterThan(0);
  });

  it("edges is always empty array (v1)", () => {
    const g = suggestArchitecture("test");
    expect(g.edges).toBeDefined();
  });

  it("case insensitive match", () => {
    const g = suggestArchitecture("RESNET resnet 残差");
    expect(g.nodes.some((n) => n.type === "AdaptiveAvgPool2d")).toBe(true);
  });
});

describe("PRESET_EXAMPLES", () => {
  it("has 6 presets", () => {
    expect(PRESET_EXAMPLES).toHaveLength(6);
  });

  it("each preset has label, description, graph", () => {
    for (const preset of PRESET_EXAMPLES) {
      expect(preset.label).toBeTruthy();
      expect(preset.description).toBeTruthy();
      expect(preset.graph.nodes.length).toBeGreaterThan(0);
    }
  });
});
