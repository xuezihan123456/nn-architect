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
    ConvTranspose2d: "deconv",
    Conv1d: "conv1d",
    ConvTranspose1d: "deconv1d",
    DepthwiseConv2d: "dwconv",
    SeparableConv2d: "sepconv",
    Linear: "dense",
    MaxPool2d: "pool",
    AvgPool2d: "avg_pool",
    AdaptiveAvgPool2d: "gap",
    GlobalAvgPool2d: "global_avg_pool",
    BatchNorm2d: "bn",
    GroupNorm: "group_norm",
    LayerNorm: "layer_norm",
    Flatten: "flatten",
    Reshape: "reshape",
    MultiHeadAttention: "mha",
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

function generateTfLayerLine(node: NetworkNode, varName: string): string | null {
  const p = node.params;
  switch (node.type) {
    case "Conv2d": {
      const { out_channels, kernel_size, stride, padding } = p as { out_channels: number; kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.Conv2D(${out_channels}, (${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "ConvTranspose2d": {
      const { out_channels, kernel_size, stride, padding } = p as { out_channels: number; kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.Conv2DTranspose(${out_channels}, (${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "Conv1d": {
      const { out_channels, kernel_size, stride, padding } = p as { out_channels: number; kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.Conv1D(${out_channels}, ${kernel_size}, strides=${stride}, padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "ConvTranspose1d": {
      const { out_channels, kernel_size, stride, padding } = p as { out_channels: number; kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.Conv1DTranspose(${out_channels}, ${kernel_size}, strides=${stride}, padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "DepthwiseConv2d": {
      const { kernel_size, stride, padding, depth_multiplier } = p as { kernel_size: number; stride: number; padding: number; depth_multiplier: number };
      return `    ${varName} = layers.DepthwiseConv2D((${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}", depth_multiplier=${depth_multiplier})`;
    }
    case "SeparableConv2d": {
      const { out_channels, kernel_size, stride, padding, depth_multiplier } = p as { out_channels: number; kernel_size: number; stride: number; padding: number; depth_multiplier: number };
      return `    ${varName} = layers.SeparableConv2D(${out_channels}, (${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}", depth_multiplier=${depth_multiplier})`;
    }
    case "Linear": {
      const { out_features } = p as { out_features: number };
      return `    ${varName} = layers.Dense(${out_features})`;
    }
    case "MaxPool2d": {
      const { kernel_size, stride, padding } = p as { kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.MaxPooling2D(pool_size=(${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "AvgPool2d": {
      const { kernel_size, stride, padding } = p as { kernel_size: number; stride: number; padding: number };
      return `    ${varName} = layers.AveragePooling2D(pool_size=(${kernel_size}, ${kernel_size}), strides=(${stride}, ${stride}), padding="${padding > 0 ? "same" : "valid"}")`;
    }
    case "AdaptiveAvgPool2d": {
      const { output_size } = p as { output_size: number[] };
      return `    ${varName} = layers.GlobalAveragePooling2D()  # output: ${output_size.join("×")}`;
    }
    case "GlobalAvgPool2d":
      return `    ${varName} = layers.GlobalAveragePooling2D(keepdims=True)`;
    case "BatchNorm2d":
      return `    ${varName} = layers.BatchNormalization()`;
    case "GroupNorm": {
      const { num_groups } = p as { num_groups: number };
      return `    ${varName} = layers.GroupNormalization(groups=${num_groups})`;
    }
    case "LayerNorm":
      return `    ${varName} = layers.LayerNormalization()`;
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
    case "GELU":
      return `    ${varName} = layers.Activation("gelu")`;
    case "SiLU":
      return `    ${varName} = layers.Activation("silu")`;
    case "Sigmoid":
      return `    ${varName} = layers.Activation("sigmoid")`;
    case "Tanh":
      return `    ${varName} = layers.Activation("tanh")`;
    case "Dropout": {
      const { p: prob } = p as { p: number };
      return `    ${varName} = layers.Dropout(${prob})`;
    }
    case "Embedding": {
      const { vocab_size, embed_dim } = p as { vocab_size: number; embed_dim: number };
      return `    ${varName} = layers.Embedding(input_dim=${vocab_size}, output_dim=${embed_dim})`;
    }
    case "PositionalEncoding":
      return `    ${varName} = layers.Layer()  # PositionalEncoding placeholder`;
    case "LSTM": {
      const { hidden_size, num_layers, bidirectional } = p as { hidden_size: number; num_layers: number; bidirectional: boolean };
      const base = `layers.LSTM(${hidden_size}, return_sequences=True)`;
      return `    ${varName} = ${bidirectional ? `layers.Bidirectional(${base})` : base}  # num_layers=${num_layers}`;
    }
    case "GRU": {
      const { hidden_size, bidirectional } = p as { hidden_size: number; bidirectional: boolean };
      const base = `layers.GRU(${hidden_size}, return_sequences=True)`;
      return `    ${varName} = ${bidirectional ? `layers.Bidirectional(${base})` : base}`;
    }
    case "RNN": {
      const { hidden_size, bidirectional } = p as { hidden_size: number; bidirectional: boolean };
      const base = `layers.SimpleRNN(${hidden_size}, return_sequences=True)`;
      return `    ${varName} = ${bidirectional ? `layers.Bidirectional(${base})` : base}`;
    }
    case "Split":
    case "Merge":
    case "ResidualAdd":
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
      // Multi-input (Merge/ResidualAdd): concat or add
      const mergeParams = node.params as { mode: "add" | "concat"; dim?: number };
      const branchVars = sources.map((s) => tensorVars.get(s) ?? "inputs");
      if (node.type === "ResidualAdd" || mergeParams.mode === "add") {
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
