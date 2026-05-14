import type {
  AdaptiveAvgPool2dParams,
  BatchNorm2dParams,
  Conv2dParams,
  DropoutParams,
  FlattenParams,
  LayerType,
  LinearParams,
  MaxPool2dParams,
  MultiHeadAttentionParams,
  NetworkGraph,
  NetworkNode,
  ReshapeParams,
  Shape,
} from "../types";
import { calculateOutputShape } from "../utils/shapeCalculator";

export interface JaxExportResult {
  code: string;
  valid: boolean;
  errors: string[];
  warnings: string[];
  fileName: string;
  instructions: string;
}

const SUPPORTED_JAX_LAYERS = new Set<LayerType>([
  "Conv2d",
  "Linear",
  "MaxPool2d",
  "AdaptiveAvgPool2d",
  "BatchNorm2d",
  "Flatten",
  "Reshape",
  "MultiHeadAttention",
  "ReLU",
  "Dropout",
]);

function topologicalSort(graph: NetworkGraph): NetworkNode[] {
  const { nodes, edges } = graph;
  if (edges.length === 0) return [...nodes];

  const nodeMap = new Map(nodes.map((node) => [node.id, node]));
  const inDegree = new Map(nodes.map((node) => [node.id, 0]));
  const outgoing = new Map(nodes.map((node) => [node.id, [] as string[]]));

  for (const edge of edges) {
    outgoing.get(edge.sourceId)?.push(edge.targetId);
    inDegree.set(edge.targetId, (inDegree.get(edge.targetId) ?? 0) + 1);
  }

  const queue = Array.from(inDegree.entries())
    .filter(([, degree]) => degree === 0)
    .map(([id]) => id);
  const sorted: NetworkNode[] = [];

  while (queue.length > 0) {
    const id = queue.shift()!;
    const node = nodeMap.get(id);
    if (node) sorted.push(node);

    for (const targetId of outgoing.get(id) ?? []) {
      const nextDegree = (inDegree.get(targetId) ?? 1) - 1;
      inDegree.set(targetId, nextDegree);
      if (nextDegree === 0) queue.push(targetId);
    }
  }

  return sorted.length === nodes.length ? sorted : [...nodes];
}

function formatShape(shape: Shape): string {
  return `[${shape.join(", ")}]`;
}

function makePadding(padding: number): string {
  if (padding <= 0) return `"VALID"`;
  return `(( ${padding}, ${padding} ), ( ${padding}, ${padding} ))`;
}

function containsImageLayer(nodes: NetworkNode[]): boolean {
  return nodes.some((node) =>
    node.type === "Conv2d" ||
    node.type === "MaxPool2d" ||
    node.type === "AdaptiveAvgPool2d" ||
    node.type === "BatchNorm2d"
  );
}

function generateLayerLine(node: NetworkNode, index: number, warnings: string[]): string[] {
  switch (node.type) {
    case "Conv2d": {
      const params = node.params as Conv2dParams;
      return [
        `x = nn.Conv(features=${params.out_channels}, kernel_size=(${params.kernel_size}, ${params.kernel_size}), strides=(${params.stride}, ${params.stride}), padding=${makePadding(params.padding)}, name="conv_${index}")(x)`,
      ];
    }
    case "Linear": {
      const params = node.params as LinearParams;
      return [
        `x = nn.Dense(features=${params.out_features}, name="dense_${index}")(x)`,
      ];
    }
    case "MaxPool2d": {
      const params = node.params as MaxPool2dParams;
      const padding = params.padding > 0 ? `"SAME"` : `"VALID"`;
      return [
        `x = nn.max_pool(x, window_shape=(${params.kernel_size}, ${params.kernel_size}), strides=(${params.stride}, ${params.stride}), padding=${padding})`,
      ];
    }
    case "AdaptiveAvgPool2d": {
      const params = node.params as AdaptiveAvgPool2dParams;
      if (params.output_size.length !== 2 || params.output_size[0] !== 1 || params.output_size[1] !== 1) {
        warnings.push(`${node.id}: Flax exporter only maps AdaptiveAvgPool2d output_size=[1, 1] exactly.`);
      }
      return ["x = jnp.mean(x, axis=(1, 2), keepdims=True)"];
    }
    case "BatchNorm2d": {
      const params = node.params as BatchNorm2dParams;
      return [
        `x = nn.BatchNorm(use_running_average=not train, momentum=0.9, epsilon=1e-5, name="batch_norm_${index}")(x)  # num_features=${params.num_features}`,
      ];
    }
    case "Flatten": {
      const params = node.params as FlattenParams;
      if (params.start_dim !== 1 || params.end_dim !== -1) {
        warnings.push(`${node.id}: Flax exporter emits common Flatten(start_dim=1, end_dim=-1).`);
      }
      return ["x = x.reshape((x.shape[0], -1))"];
    }
    case "Reshape": {
      const params = node.params as ReshapeParams;
      return [`x = x.reshape((x.shape[0], ${params.target_shape.join(", ")}))`];
    }
    case "MultiHeadAttention": {
      const params = node.params as MultiHeadAttentionParams;
      return [
        `x = nn.MultiHeadDotProductAttention(num_heads=${params.num_heads}, dropout_rate=${params.dropout}, name="attention_${index}")(x, x, deterministic=not train)  # embed_dim=${params.embed_dim}`,
      ];
    }
    case "ReLU":
      return ["x = nn.relu(x)"];
    case "Dropout": {
      const params = node.params as DropoutParams;
      return [`x = nn.Dropout(rate=${params.p})(x, deterministic=not train)`];
    }
    case "Split":
    case "Merge":
      return [`# ${node.type} is a graph-control node; manual Flax DAG wiring is required for node ${node.id}.`];
    default:
      return [`# Unsupported layer ${node.type}; implement manually.`];
  }
}

function validateSupport(nodes: NetworkNode[]): string[] {
  return nodes
    .filter((node) => !SUPPORTED_JAX_LAYERS.has(node.type))
    .map((node) => `${node.id}: ${node.type}`);
}

function calculateFinalShape(graph: NetworkGraph, orderedNodes: NetworkNode[]): Shape {
  let currentShape = [...graph.inputShape];
  for (const node of orderedNodes) {
    if (!SUPPORTED_JAX_LAYERS.has(node.type)) continue;
    try {
      currentShape = calculateOutputShape(currentShape, node.type, node.params);
    } catch {
      return currentShape;
    }
  }
  return currentShape;
}

export function generateJaxCode(graph: NetworkGraph): JaxExportResult {
  const orderedNodes = topologicalSort(graph);
  const warnings: string[] = [];
  const errors = validateSupport(orderedNodes);
  const imageModel = containsImageLayer(orderedNodes);
  const finalShape = calculateFinalShape(graph, orderedNodes);

  const bodyLines: string[] = [];
  if (imageModel) {
    bodyLines.push("if x.ndim == 4:");
    bodyLines.push("    x = jnp.transpose(x, (0, 2, 3, 1))  # NCHW -> NHWC for Flax image layers");
  }

  orderedNodes.forEach((node, index) => {
    bodyLines.push(``);
    bodyLines.push(`# ${node.id}: ${node.type}`);
    const layerLines = generateLayerLine(node, index + 1, warnings);
    bodyLines.push(...layerLines);
  });

  const indentedBody = bodyLines.length > 0
    ? bodyLines.map((line) => line === "" ? "" : `        ${line}`).join("\n")
    : "        pass";

  const code = `from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn


class GeneratedNetwork(nn.Module):
    """Flax module exported from NN-Architect."""

    @nn.compact
    def __call__(self, x, train: bool = False):
${indentedBody}
        return x


def create_model() -> GeneratedNetwork:
    return GeneratedNetwork()


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    x = jnp.ones((${graph.inputShape.join(", ")}), dtype=jnp.float32)
    model = create_model()
    variables = model.init(key, x, train=False)
    y = model.apply(variables, x, train=False)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
`;

  return {
    code,
    valid: errors.length === 0,
    errors,
    warnings,
    fileName: "generated_network_flax.py",
    instructions: [
      "Install with: pip install jax flax",
      `Expected input shape: ${formatShape(graph.inputShape)}`,
      `Static shape estimate: ${formatShape(finalShape)}`,
      imageModel ? "Image models accept NN-Architect NCHW input and transpose to Flax NHWC internally." : "",
    ].filter(Boolean).join("\n"),
  };
}

export const jaxExporter = {
  target: "jax" as const,
  fileExtension: ".py",
  export: async (graph: NetworkGraph): Promise<JaxExportResult> => generateJaxCode(graph),
};
