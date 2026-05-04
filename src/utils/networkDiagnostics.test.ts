import { describe, it, expect } from "vitest";
import { diagnoseNetwork, sortDiagnostics } from "./networkDiagnostics";
import type { NetworkGraph, NetworkNode } from "../types";

function makeNode(id: string, type: string, params: Record<string, unknown>, inputShape?: number[] | null, outputShape?: number[] | null): NetworkNode {
  return {
    id,
    type: type as NetworkNode["type"],
    params: params as NetworkNode["params"],
    inputShape: inputShape ?? null,
    outputShape: outputShape ?? null,
    position: { x: 0, y: 0 },
  };
}

describe("diagnoseNetwork", () => {
  it("空网络返回空诊断", () => {
    const graph: NetworkGraph = { nodes: [], edges: [], inputShape: [1, 3, 224, 224] };
    expect(diagnoseNetwork(graph)).toEqual([]);
  });

  it("检测 shape 错误", () => {
    const nodes = [makeNode("1", "Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 3, 224, 224], null)];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 3, 224, 224] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.category === "Shape 错误")).toBe(true);
  });

  it("检测通道不匹配", () => {
    const nodes = [makeNode("1", "Conv2d", { in_channels: 64, out_channels: 128, kernel_size: 3, stride: 1, padding: 1 }, [1, 3, 224, 224], [1, 128, 224, 224])];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 3, 224, 224] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.category === "通道不匹配")).toBe(true);
  });

  it("检测缺少激活函数", () => {
    const nodes = [
      makeNode("1", "Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 3, 224, 224], [1, 64, 224, 224]),
      makeNode("2", "Linear", { in_features: 64, out_features: 10 }, [1, 64], [1, 10]),
    ];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 3, 224, 224] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.category === "缺少激活函数")).toBe(true);
  });

  it("有激活函数时不警告", () => {
    const nodes = [
      makeNode("1", "Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 3, 224, 224], [1, 64, 224, 224]),
      makeNode("2", "ReLU", {}, [1, 64, 224, 224], [1, 64, 224, 224]),
    ];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 3, 224, 224] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.category === "缺少激活函数")).toBe(false);
  });

  it("检测高 dropout", () => {
    const nodes = [makeNode("1", "Dropout", { p: 0.9 }, [1, 64], [1, 64])];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 64] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.category === "Dropout 过高")).toBe(true);
  });

  it("包含总体统计", () => {
    const nodes = [makeNode("1", "ReLU", {}, [1, 64, 224, 224], [1, 64, 224, 224])];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 3, 224, 224] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.category === "总体统计")).toBe(true);
  });

  it("深层卷积无残差时建议添加", () => {
    const nodes = [
      makeNode("1", "Conv2d", { in_channels: 3, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 3, 224, 224], [1, 64, 224, 224]),
      makeNode("2", "Conv2d", { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 64, 224, 224], [1, 64, 224, 224]),
      makeNode("3", "Conv2d", { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 64, 224, 224], [1, 64, 224, 224]),
      makeNode("4", "Conv2d", { in_channels: 64, out_channels: 64, kernel_size: 3, stride: 1, padding: 1 }, [1, 64, 224, 224], [1, 64, 224, 224]),
    ];
    const graph: NetworkGraph = { nodes, edges: [], inputShape: [1, 3, 224, 224] };
    const diags = diagnoseNetwork(graph);
    expect(diags.some((d) => d.id === "suggest-residual")).toBe(true);
  });
});

describe("sortDiagnostics", () => {
  it("按 severity 排序：error > warning > info", () => {
    const diags = [
      { id: "1", severity: "info" as const, category: "", title: "", detail: "" },
      { id: "2", severity: "error" as const, category: "", title: "", detail: "" },
      { id: "3", severity: "warning" as const, category: "", title: "", detail: "" },
    ];
    const sorted = sortDiagnostics(diags);
    expect(sorted[0].severity).toBe("error");
    expect(sorted[1].severity).toBe("warning");
    expect(sorted[2].severity).toBe("info");
  });
});
