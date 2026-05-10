import type {
  NetworkGraph,
  NetworkNode,
  LayerType,
  Shape,
  Conv2dParams,
  ConvTranspose2dParams,
  Conv1dParams,
  ConvTranspose1dParams,
  DepthwiseConv2dParams,
  SeparableConv2dParams,
  LinearParams,
  MaxPool2dParams,
  AvgPool2dParams,
  AdaptiveAvgPool2dParams,
  BatchNorm2dParams,
  GroupNormParams,
  LayerNormParams,
  FlattenParams,
  ReshapeParams,
  MultiHeadAttentionParams,
  DropoutParams,
  EmbeddingParams,
  PositionalEncodingParams,
  LSTMParams,
  GRUParams,
  RNNParams,
  SplitParams,
  MergeParams,
} from "../types";
import { calculateOutputShape } from "./shapeCalculator";

// ---------------------------------------------------------------------------
// Shape 格式化
// ---------------------------------------------------------------------------

/** 将数值 shape 格式化为带 B 前缀的可读字符串，如 [B, 64, 30, 30] */
export function formatShape(shape: number[]): string {
  if (shape.length === 0) return "[]";
  // 第一维始终替换为 B（batch）
  const dims = ["B", ...shape.slice(1).map(String)];
  return `[${dims.join(", ")}]`;
}

function formatPythonTuple(values: number[]): string {
  return values.length === 1 ? `(${values[0]},)` : `(${values.join(", ")})`;
}

function formatPythonBool(value: boolean): string {
  return value ? "True" : "False";
}

// ---------------------------------------------------------------------------
// 单层代码生成
// ---------------------------------------------------------------------------

/**
 * 根据节点类型和参数，生成 nn.Module 中 __init__ 里的层定义代码。
 * 返回 null 表示该层在 __init__ 中无需定义（如 ReLU 使用 F.relu）。
 */
function generateInitLine(
  node: NetworkNode,
  varName: string
): string | null {
  const p = node.params;
  switch (node.type) {
    case "Conv2d": {
      const { in_channels, out_channels, kernel_size, stride, padding } =
        p as Conv2dParams;
      return `self.${varName} = nn.Conv2d(${in_channels}, ${out_channels}, kernel_size=${kernel_size}, stride=${stride}, padding=${padding})`;
    }
    case "ConvTranspose2d": {
      const { in_channels, out_channels, kernel_size, stride, padding, output_padding } =
        p as ConvTranspose2dParams;
      return `self.${varName} = nn.ConvTranspose2d(${in_channels}, ${out_channels}, kernel_size=${kernel_size}, stride=${stride}, padding=${padding}, output_padding=${output_padding})`;
    }
    case "Conv1d": {
      const { in_channels, out_channels, kernel_size, stride, padding } =
        p as Conv1dParams;
      return `self.${varName} = nn.Conv1d(${in_channels}, ${out_channels}, kernel_size=${kernel_size}, stride=${stride}, padding=${padding})`;
    }
    case "ConvTranspose1d": {
      const { in_channels, out_channels, kernel_size, stride, padding, output_padding } =
        p as ConvTranspose1dParams;
      return `self.${varName} = nn.ConvTranspose1d(${in_channels}, ${out_channels}, kernel_size=${kernel_size}, stride=${stride}, padding=${padding}, output_padding=${output_padding})`;
    }
    case "DepthwiseConv2d": {
      const { in_channels, kernel_size, stride, padding, depth_multiplier } =
        p as DepthwiseConv2dParams;
      return `self.${varName} = nn.Conv2d(${in_channels}, ${in_channels * depth_multiplier}, kernel_size=${kernel_size}, stride=${stride}, padding=${padding}, groups=${in_channels})`;
    }
    case "SeparableConv2d": {
      const { in_channels, out_channels, kernel_size, stride, padding, depth_multiplier } =
        p as SeparableConv2dParams;
      const depthwiseChannels = in_channels * depth_multiplier;
      return `self.${varName} = nn.Sequential(nn.Conv2d(${in_channels}, ${depthwiseChannels}, kernel_size=${kernel_size}, stride=${stride}, padding=${padding}, groups=${in_channels}, bias=False), nn.Conv2d(${depthwiseChannels}, ${out_channels}, kernel_size=1))`;
    }
    case "Linear": {
      const { in_features, out_features } = p as LinearParams;
      return `self.${varName} = nn.Linear(${in_features}, ${out_features})`;
    }
    case "MaxPool2d": {
      const { kernel_size, stride, padding } = p as MaxPool2dParams;
      return `self.${varName} = nn.MaxPool2d(kernel_size=${kernel_size}, stride=${stride}, padding=${padding})`;
    }
    case "AvgPool2d": {
      const { kernel_size, stride, padding } = p as AvgPool2dParams;
      return `self.${varName} = nn.AvgPool2d(kernel_size=${kernel_size}, stride=${stride}, padding=${padding})`;
    }
    case "GlobalAvgPool2d":
      return `self.${varName} = nn.AdaptiveAvgPool2d((1, 1))`;
    case "AdaptiveAvgPool2d": {
      const { output_size } = p as AdaptiveAvgPool2dParams;
      return `self.${varName} = nn.AdaptiveAvgPool2d((${output_size.join(", ")}))`;
    }
    case "BatchNorm2d": {
      const { num_features } = p as BatchNorm2dParams;
      return `self.${varName} = nn.BatchNorm2d(${num_features})`;
    }
    case "GroupNorm": {
      const { num_groups, num_channels, eps } = p as GroupNormParams;
      return `self.${varName} = nn.GroupNorm(${num_groups}, ${num_channels}, eps=${eps ?? 0.00001})`;
    }
    case "LayerNorm": {
      const { normalized_shape, eps } = p as LayerNormParams;
      return `self.${varName} = nn.LayerNorm(${formatPythonTuple(normalized_shape)}, eps=${eps ?? 0.00001})`;
    }
    case "Flatten": {
      const { start_dim, end_dim } = p as FlattenParams;
      return `self.${varName} = nn.Flatten(start_dim=${start_dim}, end_dim=${end_dim})`;
    }
    case "Reshape":
      // Reshape 在 forward 中用 x.view() 实现，不需要 init 定义
      return null;
    case "MultiHeadAttention": {
      const { embed_dim, num_heads, dropout } =
        p as MultiHeadAttentionParams;
      return `self.${varName} = nn.MultiheadAttention(embed_dim=${embed_dim}, num_heads=${num_heads}, dropout=${dropout}, batch_first=True)`;
    }
    case "ReLU":
      // 使用 F.relu()，不需要 init 定义
      return null;
    case "GELU":
      return `self.${varName} = nn.GELU()`;
    case "SiLU":
      return `self.${varName} = nn.SiLU()`;
    case "Sigmoid":
      return `self.${varName} = nn.Sigmoid()`;
    case "Tanh":
      return `self.${varName} = nn.Tanh()`;
    case "Dropout": {
      const { p: prob } = p as DropoutParams;
      return `self.${varName} = nn.Dropout(p=${prob})`;
    }
    case "Embedding": {
      const { vocab_size, embed_dim } = p as EmbeddingParams;
      return `self.${varName} = nn.Embedding(${vocab_size}, ${embed_dim})`;
    }
    case "PositionalEncoding": {
      const { embed_dim, max_len } = p as PositionalEncodingParams;
      return `self.${varName} = nn.Identity()  # PositionalEncoding placeholder: embed_dim=${embed_dim}, max_len=${max_len}`;
    }
    case "LSTM": {
      const { input_size, hidden_size, num_layers, bidirectional, batch_first } = p as LSTMParams;
      return `self.${varName} = nn.LSTM(input_size=${input_size}, hidden_size=${hidden_size}, num_layers=${num_layers}, bidirectional=${formatPythonBool(bidirectional)}, batch_first=${formatPythonBool(batch_first)})`;
    }
    case "GRU": {
      const { input_size, hidden_size, num_layers, bidirectional, batch_first } = p as GRUParams;
      return `self.${varName} = nn.GRU(input_size=${input_size}, hidden_size=${hidden_size}, num_layers=${num_layers}, bidirectional=${formatPythonBool(bidirectional)}, batch_first=${formatPythonBool(batch_first)})`;
    }
    case "RNN": {
      const { input_size, hidden_size, num_layers, bidirectional, batch_first } = p as RNNParams;
      return `self.${varName} = nn.RNN(input_size=${input_size}, hidden_size=${hidden_size}, num_layers=${num_layers}, bidirectional=${formatPythonBool(bidirectional)}, batch_first=${formatPythonBool(batch_first)})`;
    }
    case "Split":
    case "Merge":
    case "ResidualAdd":
      // Split/Merge 是控制流节点，不需要 init 定义
      return null;
    default:
      return null;
  }
}

/**
 * 生成 forward 方法中某层的调用代码（不含 shape 注释）。
 * 返回一行或多行代码字符串。
 */
function generateForwardLine(
  node: NetworkNode,
  varName: string
): string {
  switch (node.type) {
    case "Conv2d":
    case "ConvTranspose2d":
    case "Conv1d":
    case "ConvTranspose1d":
    case "DepthwiseConv2d":
    case "SeparableConv2d":
    case "Linear":
    case "MaxPool2d":
    case "AvgPool2d":
    case "AdaptiveAvgPool2d":
    case "GlobalAvgPool2d":
    case "BatchNorm2d":
    case "GroupNorm":
    case "LayerNorm":
    case "Flatten":
    case "Dropout":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
    case "Embedding":
    case "PositionalEncoding":
      return `x = self.${varName}(x)`;
    case "Reshape": {
      const { target_shape } = node.params as ReshapeParams;
      // 第一维保留 batch，其余按 target_shape 展开
      const dimsStr = target_shape.map(String).join(", ");
      return `x = x.view(x.size(0), ${dimsStr})`;
    }
    case "MultiHeadAttention":
      return `x, _ = self.${varName}(x, x, x)`;
    case "LSTM":
    case "GRU":
    case "RNN":
      return `x, _ = self.${varName}(x)`;
    case "ReLU":
      return `x = F.relu(x)`;
    case "Split":
      // Split 在线性模式下是 no-op
      return `# Split (pass-through)`;
    case "Merge": {
      const mergeParams = node.params as MergeParams;
      if (mergeParams.mode === "add") {
        return `# Merge (add)`;
      } else {
        return `# Merge (concat, dim=${mergeParams.dim})`;
      }
    }
    case "ResidualAdd":
      return `# ResidualAdd (add)`;
    default:
      return `x = self.${varName}(x)`;
  }
}

// ---------------------------------------------------------------------------
// 拓扑排序：将 edges 转换为执行顺序
// ---------------------------------------------------------------------------

/**
 * 根据 edges 对 nodes 做拓扑排序。
 * 如果 edges 为空，则按 nodes 数组原始顺序返回。
 */
function topologicalSort(graph: NetworkGraph): NetworkNode[] {
  const { nodes, edges } = graph;
  if (edges.length === 0) return [...nodes];

  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const inDegree = new Map<string, number>();
  const adjList = new Map<string, string[]>();

  for (const node of nodes) {
    inDegree.set(node.id, 0);
    adjList.set(node.id, []);
  }
  for (const edge of edges) {
    adjList.get(edge.sourceId)?.push(edge.targetId);
    inDegree.set(edge.targetId, (inDegree.get(edge.targetId) ?? 0) + 1);
  }

  const queue: string[] = [];
  for (const [id, deg] of inDegree) {
    if (deg === 0) queue.push(id);
  }

  const sorted: NetworkNode[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    const node = nodeMap.get(id);
    if (node) sorted.push(node);
    for (const next of adjList.get(id) ?? []) {
      const newDeg = (inDegree.get(next) ?? 1) - 1;
      inDegree.set(next, newDeg);
      if (newDeg === 0) queue.push(next);
    }
  }

  if (sorted.length !== nodes.length) {
    // 存在环或不连通节点，回退到原始顺序
    return [...nodes];
  }

  return sorted;
}

// ---------------------------------------------------------------------------
// 为每个节点生成变量名
// ---------------------------------------------------------------------------

function makeVarName(type: LayerType, index: number): string {
  const prefix: Record<LayerType, string> = {
    Conv2d: "conv",
    ConvTranspose2d: "deconv",
    Conv1d: "conv1d",
    ConvTranspose1d: "deconv1d",
    DepthwiseConv2d: "dwconv",
    SeparableConv2d: "sepconv",
    Linear: "fc",
    MaxPool2d: "pool",
    AvgPool2d: "avg_pool",
    AdaptiveAvgPool2d: "adaptive_pool",
    GlobalAvgPool2d: "global_avg_pool",
    BatchNorm2d: "bn",
    GroupNorm: "gn",
    LayerNorm: "ln",
    Flatten: "flatten",
    Reshape: "reshape",
    MultiHeadAttention: "attn",
    ReLU: "relu",
    GELU: "gelu",
    SiLU: "silu",
    Sigmoid: "sigmoid",
    Tanh: "tanh",
    Dropout: "dropout",
    Embedding: "embedding",
    PositionalEncoding: "pos_encoding",
    LSTM: "lstm",
    GRU: "gru",
    RNN: "rnn",
    Split: "split",
    Merge: "merge",
    ResidualAdd: "residual_add",
  };
  return `${prefix[type] ?? type.toLowerCase()}${index + 1}`;
}

// ---------------------------------------------------------------------------
// DAG 代码生成
// ---------------------------------------------------------------------------

/**
 * 针对 DAG 模式生成 forward 代码。
 * Split 生成多个分支变量，Merge 合并分支。
 */
function generateDAGForward(
  graph: NetworkGraph,
  orderedNodes: NetworkNode[],
  varNames: Map<string, string>
): { forwardLines: string[]; errors: string[] } {
  const errors: string[] = [];
  const forwardLines: string[] = [];

  // 跟踪每个节点的输出变量名
  const nodeOutputVar = new Map<string, string>();
  // 反向邻接
  const reverseAdj = new Map<string, string[]>();
  const adjList = new Map<string, string[]>();
  for (const node of orderedNodes) {
    reverseAdj.set(node.id, []);
    adjList.set(node.id, []);
  }
  for (const edge of graph.edges) {
    reverseAdj.get(edge.targetId)?.push(edge.sourceId);
    adjList.get(edge.sourceId)?.push(edge.targetId);
  }

  let currentShape: Shape = [...graph.inputShape];

  for (const node of orderedNodes) {
    const varName = varNames.get(node.id)!;
    const sources = reverseAdj.get(node.id) ?? [];

    // 确定输入变量
    let inputVar: string;
    if (sources.length === 0) {
      inputVar = "x";
    } else if (sources.length === 1) {
      inputVar = nodeOutputVar.get(sources[0]) ?? "x";
    } else {
      inputVar = "x"; // Merge 会特殊处理
    }

    const inputShape = node.inputShape ?? currentShape;

    // 计算输出 shape
    let outputShape: Shape;
    try {
      outputShape = calculateOutputShape(inputShape, node.type, node.params);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      errors.push(`${varName} (${node.type}): ${msg}`);
      outputShape = [...inputShape];
    }

    const shapeComment = `${formatShape(inputShape)} -> ${formatShape(outputShape)}`;

    if (node.type === "Split") {
      const splitParams = node.params as SplitParams;
      const targets = adjList.get(node.id) ?? [];
      const numBranches = Math.max(splitParams.num_branches, targets.length);
      for (let i = 0; i < numBranches; i++) {
        const branchVar = `x_branch_${i}`;
        forwardLines.push(`${branchVar} = ${inputVar}  # Split branch ${i}`);
        if (targets[i]) {
          nodeOutputVar.set(node.id + `_branch_${i}`, branchVar);
        }
      }
      // 对于 split 节点的每条输出 edge，关联对应的分支变量
      targets.forEach((targetId, i) => {
        // 我们需要让目标节点知道它应该使用哪个分支变量
        // 简单方案：用 Split 的 id 做前缀
        nodeOutputVar.set(`${node.id}_to_${targetId}`, `x_branch_${i}`);
      });
      nodeOutputVar.set(node.id, inputVar); // fallback
    } else if (node.type === "Merge" || node.type === "ResidualAdd") {
      const mergeParams = node.params as MergeParams;
      const branchVars = sources.map((s) => {
        // 检查是否有 Split 到 Merge 的映射
        return nodeOutputVar.get(`${s}_to_${node.id}`) ?? nodeOutputVar.get(s) ?? "x";
      });
      const outputVar = `x`;
      if (node.type === "ResidualAdd" || mergeParams.mode === "add") {
        forwardLines.push(`${outputVar} = ${branchVars.join(" + ")}  # Merge(add)  ${shapeComment}`);
      } else {
        forwardLines.push(`${outputVar} = torch.cat([${branchVars.join(", ")}], dim=${mergeParams.dim})  # Merge(concat)  ${shapeComment}`);
      }
      nodeOutputVar.set(node.id, outputVar);
    } else {
      // 普通层
      // 如果输入变量不是 x，先赋值
      if (inputVar !== "x") {
        forwardLines.push(`x = ${inputVar}`);
      }
      const fwdCode = generateForwardLine(node, varName);
      forwardLines.push(`${fwdCode}  # ${shapeComment}`);
      // 确定输出变量
      const targets = adjList.get(node.id) ?? [];
      if (targets.length > 0) {
        // 如果有多个下游，保存为独立变量
        const outVar = `x_${varName}`;
        forwardLines.push(`${outVar} = x`);
        nodeOutputVar.set(node.id, outVar);
      } else {
        nodeOutputVar.set(node.id, "x");
      }
    }

    currentShape = outputShape;
  }

  return { forwardLines, errors };
}

// ---------------------------------------------------------------------------
// 主函数
// ---------------------------------------------------------------------------

export interface GeneratedCode {
  code: string;
  valid: boolean;
  errors: string[];
}

/**
 * 生成单层代码（用于外部调用）。
 * 返回 { init, forward } 两段代码文本。
 */
export function generateLayerCode(
  node: NetworkNode,
  varName: string
): { init: string | null; forward: string } {
  return {
    init: generateInitLine(node, varName),
    forward: generateForwardLine(node, varName),
  };
}

/**
 * 核心函数：将网络图转换为完整的 PyTorch nn.Module 代码。
 *
 * 生成的代码包含：
 *   - import 声明
 *   - class GeneratedNetwork(nn.Module)
 *   - __init__: 按拓扑顺序定义所有层
 *   - forward: 按拓扑顺序调用所有层，每行带 shape 注释
 */
export function generatePyTorchCode(network: NetworkGraph): string {
  const errors: string[] = [];
  const orderedNodes = topologicalSort(network);
  const isDAG = network.edges.length > 0;

  // 为每个节点分配变量名
  const varNames = new Map<string, string>();
  const typeCounts = new Map<LayerType, number>();
  for (const node of orderedNodes) {
    const count = typeCounts.get(node.type) ?? 0;
    varNames.set(node.id, makeVarName(node.type, count));
    typeCounts.set(node.type, count + 1);
  }

  // ---- __init__ 行 ----
  const initLines: string[] = [];
  for (const node of orderedNodes) {
    const varName = varNames.get(node.id)!;
    const initLine = generateInitLine(node, varName);
    if (initLine !== null) {
      initLines.push(initLine);
    }
  }

  // ---- forward 行 ----
  let forwardLines: string[];

  if (isDAG) {
    // DAG 模式
    const dagResult = generateDAGForward(network, orderedNodes, varNames);
    forwardLines = dagResult.forwardLines;
    errors.push(...dagResult.errors);
  } else {
    // 线性模式
    forwardLines = [];
    let currentShape: Shape = [...network.inputShape];

    for (const node of orderedNodes) {
      const varName = varNames.get(node.id)!;
      const inputShape = [...currentShape];

      let outputShape: Shape;
      try {
        outputShape = calculateOutputShape(inputShape, node.type, node.params);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${varName} (${node.type}): ${msg}`);
        outputShape = [...inputShape];
      }

      const fwdCode = generateForwardLine(node, varName);
      const shapeComment = `${formatShape(inputShape)} -> ${formatShape(outputShape)}`;
      forwardLines.push(`${fwdCode}  # ${shapeComment}`);

      currentShape = outputShape;
    }
  }

  // ---- 组装完整代码 ----
  const indent = "        ";  // 8 spaces for method body
  const indent4 = "    ";     // 4 spaces for method definition

  const initBody =
    initLines.length > 0
      ? initLines.map((l) => `${indent}${l}`).join("\n")
      : `${indent}pass`;

  const forwardBody =
    forwardLines.length > 0
      ? forwardLines.map((l) => `${indent}${l}`).join("\n")
      : `${indent}pass`;

  // 计算最终输出 shape
  let finalShape: Shape = [...network.inputShape];
  const orderedForFinal = topologicalSort(network);
  for (const node of orderedForFinal) {
    try {
      finalShape = calculateOutputShape(finalShape, node.type, node.params);
    } catch {
      // keep last good shape
    }
  }

  const inputShapeStr = formatShape(network.inputShape);
  const outputShapeStr = formatShape(finalShape);

  const code = `import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneratedNetwork(nn.Module):
    """
    Auto-generated network.
    Input:  ${inputShapeStr}
    Output: ${outputShapeStr}
    """

${indent4}def __init__(self):
${indent}super().__init__()
${initBody}

${indent4}def forward(self, x):  # x: ${inputShapeStr}
${forwardBody}
${indent}return x  # ${outputShapeStr}


# ---------- Quick shape verification ----------
if __name__ == "__main__":
    model = GeneratedNetwork()
    dummy = torch.randn(${network.inputShape.join(", ")})
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    assert out.shape == torch.Size([${finalShape.join(", ")}]), \\
        f"Shape mismatch: expected [${finalShape.join(", ")}], got {out.shape}"
    print("Shape verification passed!")
`;

  return code;
}

// ---------------------------------------------------------------------------
// React 组件用的封装函数
// ---------------------------------------------------------------------------

/**
 * 生成代码并返回格式化结果。
 * 用于 React 组件消费：展示代码、校验状态、错误列表。
 */
export function generateAndFormat(network: NetworkGraph): GeneratedCode {
  const errors: string[] = [];

  // 基础校验
  if (!network.nodes || network.nodes.length === 0) {
    return {
      code: "",
      valid: false,
      errors: ["网络中没有任何层，请先添加层"],
    };
  }

  if (!network.inputShape || network.inputShape.length === 0) {
    return {
      code: "",
      valid: false,
      errors: ["未设置输入形状"],
    };
  }

  // 按拓扑顺序逐层验证 shape
  const orderedNodes = topologicalSort(network);
  let currentShape: Shape = [...network.inputShape];

  for (const node of orderedNodes) {
    try {
      currentShape = calculateOutputShape(
        currentShape,
        node.type,
        node.params
      );
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      errors.push(`${node.type}: ${msg}`);
    }
  }

  const code = generatePyTorchCode(network);
  return {
    code,
    valid: errors.length === 0,
    errors,
  };
}
