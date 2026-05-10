import type { NetworkGraph, NetworkNode } from "../../types";
import type { ExportArtifact, Exporter, ExportOptions } from "./types";

interface SerializableOnnxFallback {
  irVersion: number;
  producerName: string;
  graph: {
    name: string;
    inputShape: number[];
    nodes: Array<{
      id: string;
      opType: string;
      params: NetworkNode["params"];
      inputs: string[];
      outputs: string[];
    }>;
  };
}

export type { ExportArtifact, Exporter, ExportOptions } from "./types";

export const onnxExporter: Exporter = {
  target: "onnx",
  fileExtension: ".onnx.json",
  export: async (graph, options) => exportOnnxFallback(graph, options),
};

export async function exportOnnxFallback(
  graph: NetworkGraph,
  options: ExportOptions = {}
): Promise<ExportArtifact> {
  const modelName = options.modelName ?? graph.metadata?.sourceRef ?? "nn-architect-model";
  const fallback = buildSerializableFallback(graph, modelName);
  const serialized = JSON.stringify(fallback, null, 2);

  return {
    files: new Map([[`${modelName}.onnx.json`, serialized]]),
    instructions:
      "This bounded foundation build emits a deterministic ONNX-shaped JSON fallback. It is not a loadable ONNX protobuf until an ONNX serializer dependency is added.",
    warnings: [
      "No ONNX protobuf serializer is installed in package.json; true .onnx export is intentionally not claimed.",
    ],
    loadable: false,
    format: "onnx-json-fallback",
  };
}

function buildSerializableFallback(graph: NetworkGraph, name: string): SerializableOnnxFallback {
  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();

  for (const node of graph.nodes) {
    incoming.set(node.id, []);
    outgoing.set(node.id, []);
  }

  for (const edge of graph.edges) {
    incoming.get(edge.targetId)?.push(edge.sourceId);
    outgoing.get(edge.sourceId)?.push(edge.targetId);
  }

  return {
    irVersion: 9,
    producerName: "nn-architect-phase1-foundation",
    graph: {
      name,
      inputShape: graph.inputShape,
      nodes: graph.nodes.map((node) => ({
        id: node.id,
        opType: mapLayerToOnnxOp(node.type),
        params: node.params,
        inputs: incoming.get(node.id) ?? [],
        outputs: outgoing.get(node.id) ?? [],
      })),
    },
  };
}

function mapLayerToOnnxOp(type: NetworkNode["type"]): string {
  const opMap: Record<NetworkNode["type"], string> = {
    Conv2d: "Conv",
    ConvTranspose2d: "ConvTranspose",
    Conv1d: "Conv",
    ConvTranspose1d: "ConvTranspose",
    DepthwiseConv2d: "Conv",
    SeparableConv2d: "Conv",
    Linear: "Gemm",
    MaxPool2d: "MaxPool",
    AvgPool2d: "AveragePool",
    AdaptiveAvgPool2d: "GlobalAveragePool",
    GlobalAvgPool2d: "GlobalAveragePool",
    BatchNorm2d: "BatchNormalization",
    GroupNorm: "GroupNormalization",
    LayerNorm: "LayerNormalization",
    Flatten: "Flatten",
    Reshape: "Reshape",
    MultiHeadAttention: "Attention",
    ReLU: "Relu",
    GELU: "Gelu",
    SiLU: "Sigmoid",
    Sigmoid: "Sigmoid",
    Tanh: "Tanh",
    Dropout: "Dropout",
    Embedding: "Gather",
    PositionalEncoding: "Add",
    LSTM: "LSTM",
    GRU: "GRU",
    RNN: "RNN",
    Split: "Split",
    Merge: "Add",
    ResidualAdd: "Add",
  };

  return opMap[type];
}
