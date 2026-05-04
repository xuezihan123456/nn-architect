import type { NetworkGraph } from "../types";
import { countParams, countFLOPs, estimateMemory, formatBigNumber, formatBytes } from "./complexityCalculator";

export type DiagnosticSeverity = "info" | "warning" | "error";

export interface Diagnostic {
  id: string;
  severity: DiagnosticSeverity;
  category: string;
  title: string;
  detail: string;
}

/**
 * 对网络架构进行全面诊断，返回问题和建议列表。
 */
export function diagnoseNetwork(graph: NetworkGraph): Diagnostic[] {
  const diags: Diagnostic[] = [];
  const { nodes, edges, inputShape } = graph;

  if (nodes.length === 0) return diags;

  // 1. Shape 错误检测
  for (const node of nodes) {
    if (node.inputShape !== null && node.outputShape === null) {
      diags.push({
        id: `shape-error-${node.id}`,
        severity: "error",
        category: "Shape 错误",
        title: `${node.type} 层 shape 计算失败`,
        detail: `输入 shape [${node.inputShape?.join(", ")}]，请检查参数是否匹配`,
      });
    }
  }

  // 2. 通道数不匹配
  for (const node of nodes) {
    if (node.type === "Conv2d" && node.inputShape) {
      const p = node.params as { in_channels: number; out_channels: number };
      if (node.inputShape.length === 4 && node.inputShape[1] !== p.in_channels) {
        diags.push({
          id: `channel-mismatch-${node.id}`,
          severity: "error",
          category: "通道不匹配",
          title: `Conv2d 输入通道不匹配`,
          detail: `输入通道 ${node.inputShape[1]} ≠ in_channels ${p.in_channels}`,
        });
      }
    }
  }

  // 3. 空间尺寸过小警告
  for (const node of nodes) {
    if (node.outputShape && node.outputShape.length === 4) {
      const h = node.outputShape[2];
      const w = node.outputShape[3];
      if (h <= 1 || w <= 1) {
        diags.push({
          id: `tiny-spatial-${node.id}`,
          severity: "warning",
          category: "空间退化",
          title: `${node.type} 输出空间尺寸过小`,
          detail: `输出 [${node.outputShape.join(", ")}]，H=${h} W=${w}，后续卷积层可能失效`,
        });
      }
    }
  }

  // 4. 参数量过大警告
  const totalParams = nodes.reduce((sum, n) => sum + countParams(n), 0);
  if (totalParams > 50_000_000) {
    diags.push({
      id: "huge-model",
      severity: "warning",
      category: "模型过大",
      title: `参数量 ${formatBigNumber(totalParams)}`,
      detail: `模型参数超过 50M，推理和训练可能需要大量显存`,
    });
  }

  // 5. 没有激活函数
  const hasActivation = nodes.some((n) => n.type === "ReLU" || n.type === "Dropout");
  const hasLinear = nodes.some((n) => n.type === "Linear" || n.type === "Conv2d");
  if (hasLinear && !hasActivation) {
    diags.push({
      id: "no-activation",
      severity: "warning",
      category: "缺少激活函数",
      title: "网络中没有非线性激活层",
      detail: "连续的线性层等效于单层，缺少 ReLU 等激活函数会严重降低网络表达能力",
    });
  }

  // 6. Dropout 概率过高
  for (const node of nodes) {
    if (node.type === "Dropout") {
      const p = (node.params as { p: number }).p;
      if (p > 0.7) {
        diags.push({
          id: `high-dropout-${node.id}`,
          severity: "warning",
          category: "Dropout 过高",
          title: `Dropout p=${p}`,
          detail: "过高的 dropout 会导致训练困难，建议 p ≤ 0.5",
        });
      }
    }
  }

  // 7. 网络深度分析
  const convCount = nodes.filter((n) => n.type === "Conv2d").length;
  const linearCount = nodes.filter((n) => n.type === "Linear").length;
  if (convCount > 0 && linearCount === 0) {
    diags.push({
      id: "no-classifier",
      severity: "info",
      category: "缺少分类头",
      title: "有卷积层但没有全连接层",
      detail: "通常需要 Flatten + Linear 层将特征映射到类别空间",
    });
  }

  // 8. 未连接的节点（DAG 模式）
  if (edges.length > 0) {
    const connectedIds = new Set<string>();
    for (const edge of edges) {
      connectedIds.add(edge.sourceId);
      connectedIds.add(edge.targetId);
    }
    const orphans = nodes.filter((n) => !connectedIds.has(n.id));
    if (orphans.length > 0) {
      diags.push({
        id: "orphan-nodes",
        severity: "warning",
        category: "孤立节点",
        title: `${orphans.length} 个节点未连接`,
        detail: `节点 ${orphans.map((o) => o.type).join(", ")} 不在数据流路径中`,
      });
    }
  }

  // 9. ResNet 残差块建议
  const hasResidualPattern = nodes.some((n) => n.type === "Split") && nodes.some((n) => n.type === "Merge");
  if (convCount >= 4 && !hasResidualPattern) {
    diags.push({
      id: "suggest-residual",
      severity: "info",
      category: "优化建议",
      title: "考虑添加残差连接",
      detail: "深层网络使用 Split + Merge(add) 构建残差块可以缓解梯度消失问题",
    });
  }

  // 10. 总体统计信息
  const totalFLOPs = nodes.reduce((sum, n) => sum + countFLOPs(n), 0);
  const totalMemory = nodes.reduce((sum, n) => sum + estimateMemory(n), 0);
  diags.push({
    id: "summary",
    severity: "info",
    category: "总体统计",
    title: `${nodes.length} 层 | ${formatBigNumber(totalParams)} 参数 | ${formatBigNumber(totalFLOPs)} FLOPs`,
    detail: `估算内存 ${formatBytes(totalMemory)}，输入 [${inputShape.join(", ")}]`,
  });

  return diags;
}

/** 按严重程度排序 */
export function sortDiagnostics(diags: Diagnostic[]): Diagnostic[] {
  const order: Record<DiagnosticSeverity, number> = { error: 0, warning: 1, info: 2 };
  return [...diags].sort((a, b) => order[a.severity] - order[b.severity]);
}
