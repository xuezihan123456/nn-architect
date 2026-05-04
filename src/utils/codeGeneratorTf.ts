import type {
  NetworkGraph,
  NetworkNode,
  LayerType,
} from "../types";
import { calculateOutputShape, recalcGraphShapes } from "./shapeCalculator";
import { formatShape } from "./codeGenerator";

// ---------------------------------------------------------------------------
// TensorFlow / Keras 代码生成
// ---------------------------------------------------------------------------

function tfVarName(type: LayerType, index: number): string {
  const prefix: Record<LayerType, string> = {
    Conv2d: "conv",
    Linear: "dense",
    MaxPool2d: "pool",
    AdaptiveAvgPool2d: "gap",
    BatchNorm2d: "bn",
    Flatten: "flatten",
    Reshape: "reshape",
    MultiHeadAttention: "mha",
    ReLU: "relu",
    Dropout: "dropout",
    Split: "split",
    Merge: "merge",
  };
  return `${prefix[type] ?? type.toLowerCase()}${index + 1}`;
}

function generateTfLayerLine(node: NetworkNode, varName: string): string | null {
  const p = node.params;
  switch (node.type) {
    case "Conv2d": {
      const { out_channels, kernel_size, stride, padding } = p as { out_channels: number; kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.Conv2D(${out_channels}, (${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "Linear": {
      const { out_features } = p as { out_features: number };
      return `    ${varName} = layers.Dense(${out_features})`;
    }
    case "MaxPool2d": {
      const { kernel_size, stride, padding } = p as { kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.MaxPooling2D(pool_size=(${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "AdaptiveAvgPool2d": {
      const { output_size } = p as { output_size: number[] };
      return `    ${varName} = layers.GlobalAveragePooling2D()  # output: ${output_size.join("×")}`;
    }
    case "BatchNorm2d":
      return `    ${varName} = layers.BatchNormalization()`;
    case "Flatten":
      return `    ${varName} = layers.Flatten()`;
    case "Reshape": {
      const { target_shape } = p as { target_shape: number[] };
      const dimsStr = target_shape.filter((d) => d !== -1).join(", ");
      return `    ${varName} = layers.Reshape((${dimsStr}))`;
    }
    case "MultiHeadAttention": {
      const { embed_dim, num_heads } = p as { embed_dim: number; num_heads: number };
      return `    ${varName} = layers.MultiHeadAttention(num_heads=${num_heads}, key_dim=${Math.floor(embed_dim / num_heads)})`;
    }
    case "ReLU":
      return `    ${varName} = layers.ReLU()`;
    case "Dropout": {
      const { p: prob } = p as { p: number };
      return `    ${varName} = layers.Dropout(${prob})`;
    }
    case "Split":
    case "Merge":
      return null;
    default:
      return `    ${varName} = layers.Layer()  # ${node.type}`;
  }
}

export function generateTensorFlowCode(network: NetworkGraph): string {
  const { nodes, edges, inputShape } = network;
  const isDAG = edges.length > 0;

  if (isDAG) {
    return generateTfFunctional(network);
  }

  // Sequential mode
  const lines: string[] = [];
  const typeCounts = new Map<LayerType, number>();
  let shape = inputShape;

  lines.push("import tensorflow as tf");
  lines.push("from tensorflow.keras import layers, Model");
  lines.push("");
  lines.push("");
  lines.push(`# Input: ${formatShape(inputShape)}`);
  lines.push(`# Output: will be computed`);
  lines.push("");

  if (nodes.length === 0) {
    lines.push("model = tf.keras.Sequential()");
    return lines.join("\n");
  }

  lines.push("model = tf.keras.Sequential([");
  lines.push(`    layers.Input(shape=(${inputShape.slice(1).join(", ")}), batch_size=${inputShape[0]}),`);

  for (const node of nodes) {
    const count = typeCounts.get(node.type) ?? 0;
    const varName = tfVarName(node.type, count);
    typeCounts.set(node.type, count + 1);

    const layerLine = generateTfLayerLine(node, varName);
    if (layerLine) {
      try {
        shape = calculateOutputShape(shape, node.type, node.params);
      } catch {
        // keep last good shape
      }
      lines.push(`${layerLine},`);
    }
  }

  lines.push("])");
  lines.push("");
  const outputStr = formatShape(shape);
  lines.push(`# Input:  ${formatShape(inputShape)}`);
  lines.push(`# Output: ${outputStr}`);
  lines.push("");
  lines.push("# Verification");
  lines.push(`dummy = tf.random.normal((${inputShape.join(", ")}))`);
  lines.push("out = model(dummy)");
  lines.push("print(f'Input:  {dummy.shape}')");
  lines.push("print(f'Output: {out.shape}')");
  lines.push(`# Expected output: ${outputStr}`);

  return lines.join("\n");
}

function generateTfFunctional(network: NetworkGraph): string {
  const { edges, inputShape } = network;
  const lines: string[] = [];
  const typeCounts = new Map<LayerType, number>();
  const varNames = new Map<string, string>();

  lines.push("import tensorflow as tf");
  lines.push("from tensorflow.keras import layers, Model");
  lines.push("");
  lines.push("");
  lines.push(`# DAG Network`);
  lines.push(`# Input: ${formatShape(inputShape)}`);

  // Topological sort via shapeCalculator
  const sorted = recalcGraphShapes(network);

  // Build adjacency
  const adj = new Map<string, string[]>();
  const revAdj = new Map<string, string[]>();
  for (const node of sorted) {
    adj.set(node.id, []);
    revAdj.set(node.id, []);
  }
  for (const edge of edges) {
    adj.get(edge.sourceId)?.push(edge.targetId);
    revAdj.get(edge.targetId)?.push(edge.sourceId);
  }

  // Track tensor variables
  const tensorVars = new Map<string, string>();

  lines.push("");
  lines.push(`inputs = tf.keras.Input(shape=(${inputShape.slice(1).join(", ")}), batch_size=${inputShape[0]})`);
  lines.push("");

  for (const node of sorted) {
    const count = typeCounts.get(node.type) ?? 0;
    const varName = tfVarName(node.type, count);
    typeCounts.set(node.type, count + 1);
    varNames.set(node.id, varName);

    const sources = revAdj.get(node.id) ?? [];
    let inputVar: string;
    if (sources.length === 0) {
      inputVar = "inputs";
    } else if (sources.length === 1) {
      inputVar = tensorVars.get(sources[0]) ?? "inputs";
    } else {
      // Multi-input (Merge): concat or add
      const mergeParams = node.params as { mode: "add" | "concat"; dim?: number };
      const branchVars = sources.map((s) => tensorVars.get(s) ?? "inputs");
      if (mergeParams.mode === "add") {
        lines.push(`${varName}_input = ${branchVars.join(" + ")}  # Merge add`);
      } else {
        lines.push(`${varName}_input = tf.concat([${branchVars.join(", ")}], axis=${mergeParams.dim ?? 1})  # Merge concat`);
      }
      inputVar = `${varName}_input`;
    }

    const layerLine = generateTfLayerLine(node, varName);
    if (layerLine) {
      lines.push(layerLine);
    }
    if (inputVar !== "inputs" || layerLine) {
      lines.push(`${varName}_out = ${varName}(${inputVar})`);
      tensorVars.set(node.id, `${varName}_out`);
    } else {
      tensorVars.set(node.id, inputVar);
    }

    // After each layer
    lines.push("");
  }

  // Find sink nodes (no outgoing edges)
  const hasOutgoing = new Set<string>();
  for (const edge of edges) hasOutgoing.add(edge.sourceId);
  const sinks = sorted.filter((n) => !hasOutgoing.has(n.id));

  const outputVars = sinks.map((n) => tensorVars.get(n.id) ?? "inputs");
  lines.push(`outputs = ${outputVars.length === 1 ? outputVars[0] : `[${outputVars.join(", ")}]`}`);
  lines.push("model = Model(inputs=inputs, outputs=outputs)");
  lines.push("model.summary()");

  return lines.join("\n");
}

export interface GeneratedCode {
  code: string;
  valid: boolean;
  errors: string[];
}

export function generateAndFormat(network: NetworkGraph): GeneratedCode {
  const errors: string[] = [];

  if (!network.nodes || network.nodes.length === 0) {
    return { code: "", valid: false, errors: ["网络中没有任何层，请先添加层"] };
  }
  if (!network.inputShape || network.inputShape.length === 0) {
    return { code: "", valid: false, errors: ["未设置输入形状"] };
  }

  // Validate shapes
  const sorted = recalcGraphShapes(network);
  for (const node of sorted) {
    if (node.inputShape !== null && node.outputShape === null) {
      errors.push(`${node.type}: 形状计算失败`);
    }
  }

  const code = generateTensorFlowCode(network);
  return { code, valid: errors.length === 0, errors };
}
