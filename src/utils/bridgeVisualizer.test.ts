import { describe, expect, it } from "vitest";
import type { NetworkNode } from "../types";
import {
  buildBridgeHudPanels,
  getBridgeLayerVisualMeta,
} from "./bridgeVisualizer";

const sampleNodes: NetworkNode[] = [
  {
    id: "conv_1",
    type: "Conv2d",
    params: {
      in_channels: 3,
      out_channels: 64,
      kernel_size: 3,
      stride: 1,
      padding: 1,
    },
    inputShape: [1, 3, 224, 224],
    outputShape: [1, 64, 224, 224],
    position: { x: 0, y: 0 },
  },
  {
    id: "relu_1",
    type: "ReLU",
    params: {},
    inputShape: [1, 64, 224, 224],
    outputShape: [1, 64, 224, 224],
    position: { x: 0, y: 0 },
  },
];

describe("getBridgeLayerVisualMeta", () => {
  it("为层提供中文舰桥标签", () => {
    expect(getBridgeLayerVisualMeta("Conv2d").label).toBe("二维卷积");
    expect(getBridgeLayerVisualMeta("MultiHeadAttention").label).toBe("多头注意力");
  });
});

describe("buildBridgeHudPanels", () => {
  it("生成固定的舰桥 HUD 面板标题", () => {
    const panels = buildBridgeHudPanels({
      nodes: sampleNodes,
      inputShape: [1, 3, 224, 224],
      selectedNodeId: "conv_1",
      scale: 1.25,
    });

    expect(panels.map((panel) => panel.title)).toEqual([
      "网络总览",
      "当前层详情",
      "形状流转",
      "运行状态",
    ]);
  });

  it("选中节点时详情窗展示当前层中文信息", () => {
    const panels = buildBridgeHudPanels({
      nodes: sampleNodes,
      inputShape: [1, 3, 224, 224],
      selectedNodeId: "conv_1",
      scale: 1,
    });

    const detailPanel = panels.find((panel) => panel.id === "detail");
    expect(detailPanel?.rows).toContainEqual(["当前层", "二维卷积"]);
    expect(detailPanel?.rows).toContainEqual(["输入形状", "[1, 3, 224, 224]"]);
    expect(detailPanel?.rows).toContainEqual(["输出形状", "[1, 64, 224, 224]"]);
  });

  it("未选中节点时详情窗给出中文引导", () => {
    const panels = buildBridgeHudPanels({
      nodes: sampleNodes,
      inputShape: [1, 3, 224, 224],
      selectedNodeId: null,
      scale: 1,
    });

    const detailPanel = panels.find((panel) => panel.id === "detail");
    expect(detailPanel?.rows).toContainEqual(["当前层", "未选中"]);
    expect(detailPanel?.rows).toContainEqual(["说明", "点击主投影中的节点查看详情"]);
  });
});
