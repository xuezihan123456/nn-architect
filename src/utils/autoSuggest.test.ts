import { describe, it, expect } from "vitest";
import { suggestHyperparams } from "./autoSuggest";
import type { NetworkNode } from "../types";

function makeNode(type: string, params: Record<string, unknown>, inputShape?: number[]): NetworkNode {
  return {
    id: `node-${type}`,
    type: type as NetworkNode["type"],
    params: params as NetworkNode["params"],
    inputShape: inputShape ?? null,
    outputShape: null,
    position: { x: 0, y: 0 },
  };
}

describe("suggestHyperparams", () => {
  it("Conv2d: 首层推荐 64 通道 3x3", () => {
    const result = suggestHyperparams("Conv2d", [1, 3, 224, 224], []);
    expect(result).not.toBeNull();
    expect(result!.params).toMatchObject({ in_channels: 3, out_channels: 64, kernel_size: 3 });
    expect(result!.reason).toContain("3x3");
  });

  it("Conv2d: 前一层有 64 通道时推荐 128", () => {
    const prev = [makeNode("Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 })];
    const result = suggestHyperparams("Conv2d", [1, 64, 112, 112], prev);
    expect(result!.params).toMatchObject({ out_channels: 128 });
  });

  it("Conv2d: 小空间尺寸推荐 1x1 卷积", () => {
    const result = suggestHyperparams("Conv2d", [1, 256, 4, 4], []);
    expect(result!.params).toMatchObject({ kernel_size: 1 });
    expect(result!.reason).toContain("1x1");
  });

  it("Linear: 首层从输入维度缩小", () => {
    const result = suggestHyperparams("Linear", [1, 512], []);
    expect(result!.params).toMatchObject({ in_features: 512 });
    expect((result!.params as { out_features: number }).out_features).toBeLessThan(512);
  });

  it("Linear: 多层时逐步缩小", () => {
    const prev = [makeNode("Linear", { in_features: 512, out_features: 256 })];
    const result = suggestHyperparams("Linear", [1, 256], prev);
    expect((result!.params as { out_features: number }).out_features).toBe(128);
  });

  it("MaxPool2d: 推荐 2x2 池化", () => {
    const result = suggestHyperparams("MaxPool2d", [1, 64, 56, 56], []);
    expect(result!.params).toMatchObject({ kernel_size: 2, stride: 2 });
  });

  it("BatchNorm2d: 匹配前一层通道数", () => {
    const prev = [makeNode("Conv2d", { in_channels: 3, out_channels: 128, kernel_size: 3, stride: 1, padding: 1 })];
    const result = suggestHyperparams("BatchNorm2d", [1, 128, 56, 56], prev);
    expect(result!.params).toMatchObject({ num_features: 128 });
  });

  it("Dropout: 卷积后推荐 0.1", () => {
    const prev = [makeNode("Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 })];
    const result = suggestHyperparams("Dropout", [1, 64, 56, 56], prev);
    expect(result!.params).toMatchObject({ p: 0.1 });
  });

  it("Dropout: 全连接后推荐 0.5", () => {
    const prev = [makeNode("Linear", { in_features: 512, out_features: 256 })];
    const result = suggestHyperparams("Dropout", [1, 256], prev);
    expect(result!.params).toMatchObject({ p: 0.5 });
  });

  it("MultiHeadAttention: 根据嵌入维度推荐头数", () => {
    const result = suggestHyperparams("MultiHeadAttention", [1, 10, 512], []);
    expect(result!.params).toMatchObject({ embed_dim: 512, num_heads: 8 });
  });

  it("MultiHeadAttention: 非整除时自动降级", () => {
    const result = suggestHyperparams("MultiHeadAttention", [1, 10, 768], []);
    expect(768 % (result!.params as { num_heads: number }).num_heads).toBe(0);
  });

  it("Split: 推荐 2 分支", () => {
    const result = suggestHyperparams("Split", [1, 64, 56, 56], []);
    expect(result!.params).toMatchObject({ num_branches: 2 });
  });

  it("Merge: 推荐 add 模式", () => {
    const result = suggestHyperparams("Merge", [1, 64, 56, 56], []);
    expect(result!.params).toMatchObject({ mode: "add" });
  });

  it("无输入形状时返回 null", () => {
    expect(suggestHyperparams("Conv2d", null, [])).toBeNull();
    expect(suggestHyperparams("Conv2d", [], [])).toBeNull();
  });

  it("ReLU 返回 null（无参数建议）", () => {
    expect(suggestHyperparams("ReLU", [1, 64, 56, 56], [])).toBeNull();
  });
});
