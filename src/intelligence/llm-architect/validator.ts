import type {
  LayerParamsMap,
  LayerType,
  NetworkEdge,
  NetworkGraph,
  NetworkNode,
  Shape,
} from "../../types";
import { recalcGraphShapes } from "../../utils/shapeCalculator";
import type { TrainingHints } from "../types";

const SUPPORTED_LAYER_TYPES: readonly LayerType[] = [
  "Conv2d",
  "ConvTranspose2d",
  "Conv1d",
  "ConvTranspose1d",
  "DepthwiseConv2d",
  "SeparableConv2d",
  "Linear",
  "MaxPool2d",
  "AvgPool2d",
  "GlobalAvgPool2d",
  "AdaptiveAvgPool2d",
  "BatchNorm2d",
  "GroupNorm",
  "LayerNorm",
  "Flatten",
  "Reshape",
  "MultiHeadAttention",
  "ReLU",
  "GELU",
  "SiLU",
  "Sigmoid",
  "Tanh",
  "Dropout",
  "Embedding",
  "PositionalEncoding",
  "LSTM",
  "GRU",
  "RNN",
  "Split",
  "Merge",
  "ResidualAdd",
];

export interface ParsedArchitectureJson {
  graph: NetworkGraph;
  explanation: string;
  trainingHints?: TrainingHints;
  rawJson: unknown;
}

export function parseArchitectureResponse(text: string): ParsedArchitectureJson {
  const json = parseJsonObject(text);
  return architectureJsonToGraph(json);
}

export function architectureJsonToGraph(value: unknown): ParsedArchitectureJson {
  const record = requireRecord(value, "LLM response");

  if (typeof record.error === "string" && record.error.trim().length > 0) {
    throw new Error(`LLM reported invalid input: ${record.error}`);
  }

  const inputShape = requireShape(record.inputShape, "inputShape");
  const rawNodes = requireArray(record.nodes, "nodes").map((node, index) =>
    normalizeNode(node, index)
  );
  const rawEdges = (Array.isArray(record.edges) ? record.edges : []).map((edge, index) =>
    normalizeEdge(edge, index)
  );
  const explanation = typeof record.explanation === "string" ? record.explanation : "";
  const trainingHints = normalizeTrainingHints(record.trainingHints);

  if (rawNodes.length === 0) {
    throw new Error("NetworkGraph must include at least one node.");
  }

  const graph: NetworkGraph = {
    inputShape,
    nodes: rawNodes,
    edges: rawEdges,
  };
  const shapedNodes = recalcGraphShapes(graph);
  const invalidNode = shapedNodes.find((node) => node.outputShape === null);

  if (invalidNode) {
    throw new Error(
      `Shape validation failed at node ${invalidNode.id} (${invalidNode.type}).`
    );
  }

  return {
    graph: { ...graph, nodes: shapedNodes },
    explanation,
    trainingHints,
    rawJson: value,
  };
}

function parseJsonObject(text: string): unknown {
  const trimmed = text.trim();

  try {
    return JSON.parse(trimmed);
  } catch {
    const start = trimmed.indexOf("{");
    const end = trimmed.lastIndexOf("}");

    if (start === -1 || end === -1 || end <= start) {
      throw new Error("LLM response did not contain a JSON object.");
    }

    try {
      return JSON.parse(trimmed.slice(start, end + 1));
    } catch (error) {
      throw new Error(`Invalid JSON from LLM: ${errorMessage(error)}`);
    }
  }
}

function normalizeNode(value: unknown, index: number): NetworkNode {
  const record = requireRecord(value, `nodes[${index}]`);
  const id = requireString(record.id, `nodes[${index}].id`);
  const type = requireLayerType(record.type, `nodes[${index}].type`);
  const params = requireRecord(record.params, `nodes[${index}].params`);
  const rawPosition = record.position;
  const position: { x: number; y: number } =
    typeof rawPosition === "object" && rawPosition !== null
      ? {
          x: numberOrDefault((rawPosition as { x?: unknown }).x, index * 180),
          y: numberOrDefault((rawPosition as { y?: unknown }).y, 0),
        }
      : { x: index * 180, y: 0 };

  return {
    id,
    type,
    params: params as LayerParamsMap[LayerType],
    inputShape: null,
    outputShape: null,
    position,
  };
}

function normalizeEdge(value: unknown, index: number): NetworkEdge {
  const record = requireRecord(value, `edges[${index}]`);
  const sourceId = requireString(record.sourceId, `edges[${index}].sourceId`);
  const targetId = requireString(record.targetId, `edges[${index}].targetId`);

  return {
    id:
      typeof record.id === "string" && record.id.trim().length > 0
        ? record.id
        : `llm_edge_${index}_${sourceId}_${targetId}`,
    sourceId,
    targetId,
  };
}

function normalizeTrainingHints(value: unknown): TrainingHints | undefined {
  if (value === undefined) {
    return undefined;
  }

  const record = requireRecord(value, "trainingHints");
  const hints: TrainingHints = {};

  if (typeof record.optimizer === "string") {
    hints.optimizer = record.optimizer;
  }
  if (typeof record.learningRate === "number") {
    hints.learningRate = record.learningRate;
  }
  if (typeof record.batchSize === "number") {
    hints.batchSize = record.batchSize;
  }
  if (typeof record.epochs === "number") {
    hints.epochs = record.epochs;
  }
  if (Array.isArray(record.notes)) {
    hints.notes = record.notes.filter((note): note is string => typeof note === "string");
  }

  return hints;
}

function requireShape(value: unknown, path: string): Shape {
  const values = requireArray(value, path);
  if (values.length === 0) {
    throw new Error(`${path} must not be empty.`);
  }

  const shape: Shape = [];
  values.forEach((item, index) => {
    if (typeof item !== "number" || !Number.isInteger(item) || item <= 0) {
      throw new Error(`${path}[${index}] must be a positive integer.`);
    }
    shape.push(item);
  });
  return shape;
}

function requireLayerType(value: unknown, path: string): LayerType {
  if (typeof value !== "string") {
    throw new Error(`${path} must be a string.`);
  }

  if (!SUPPORTED_LAYER_TYPES.includes(value as LayerType)) {
    throw new Error(`Unsupported layer type: ${value}`);
  }

  return value as LayerType;
}

function requireString(value: unknown, path: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`${path} must be a non-empty string.`);
  }
  return value;
}

function requireRecord(value: unknown, path: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${path} must be an object.`);
  }
  return value as Record<string, unknown>;
}

function requireArray(value: unknown, path: string): unknown[] {
  if (!Array.isArray(value)) {
    throw new Error(`${path} must be an array.`);
  }
  return value;
}

function numberOrDefault(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
