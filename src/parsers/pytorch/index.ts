import type {
  LayerParamsMap,
  LayerType,
  NetworkEdge,
  NetworkGraph,
  NetworkNode,
  Shape,
} from "../../types";
import { recalcGraphShapes } from "../../utils/shapeCalculator";
import type { ParseResult, ParseWarning, Parser, UnsupportedNode } from "../types";
import { ParseError } from "../types";

type LayerParams = LayerParamsMap[LayerType];

interface LayerStub {
  name: string;
  type: LayerType;
  params: LayerParams;
  line: number;
}

interface FunctionCall {
  name: string;
  args: string[];
  kwargs: Record<string, string>;
}

const DEFAULT_INPUT_SHAPE: Shape = [1, 3, 224, 224];

const UNSUPPORTED_V2_LAYERS = new Set([
  "ConvTranspose2d",
  "GroupNorm",
  "LayerNorm",
  "GELU",
  "SiLU",
  "Sigmoid",
  "Tanh",
  "AvgPool2d",
  "Embedding",
  "LSTM",
  "GRU",
  "RNN",
  "Conv1d",
  "ConvTranspose1d",
]);

export const pytorchParser: Parser = {
  name: "PyTorch",
  fileExtensions: [".py"],
  canParse: (input) => /(?:import\s+torch|torch\.nn|nn\.Module|import\s+torch\.nn)/.test(input),
  parse: async (input) => parsePyTorch(input),
};

async function parsePyTorch(input: string): Promise<ParseResult> {
  const lines = input.replace(/\r\n/g, "\n").split("\n");
  assertLikelyPython(lines);

  const warnings: ParseWarning[] = [];
  const unsupported: UnsupportedNode[] = [];
  const moduleName = inferModuleName(lines) ?? "ParsedModule";
  const inputShape = inferInputShape(input) ?? DEFAULT_INPUT_SHAPE;
  const registry = parseLayerRegistry(lines, unsupported);
  const graph = buildGraphFromForward(lines, registry, inputShape, warnings, unsupported);
  const now = Date.now();

  graph.metadata = {
    source: "parsed",
    sourceRef: moduleName,
    tags: ["pytorch", "phase-1-foundation", "static-fallback"],
    createdAt: now,
    modifiedAt: now,
  };

  return {
    graph,
    warnings,
    unsupported,
    metadata: {
      moduleName,
      sourceLines: lines.length,
      inferredInputShape: inputShape,
      strategy: "static-pytorch-fallback",
    },
  };
}

function assertLikelyPython(lines: string[]): void {
  let parenBalance = 0;
  let bracketBalance = 0;

  for (const [index, line] of lines.entries()) {
    for (const char of stripComment(line)) {
      if (char === "(") parenBalance += 1;
      if (char === ")") parenBalance -= 1;
      if (char === "[") bracketBalance += 1;
      if (char === "]") bracketBalance -= 1;
      if (parenBalance < 0 || bracketBalance < 0) {
        throw new ParseError("Malformed Python: closing delimiter without opener.", index + 1);
      }
    }
  }

  if (parenBalance !== 0 || bracketBalance !== 0) {
    throw new ParseError("Malformed Python: unbalanced delimiters.", null);
  }
}

function inferModuleName(lines: string[]): string | null {
  for (const line of lines) {
    const match = line.match(/^\s*class\s+([A-Za-z_]\w*)\s*\([^)]*(?:nn\.Module|Module)[^)]*\)\s*:/);
    if (match) {
      return match[1];
    }
  }
  return null;
}

function inferInputShape(input: string): Shape | null {
  const torchRandn = input.match(/torch\.(?:randn|zeros|ones)\s*\(([^)]*)\)/);
  if (!torchRandn) {
    return null;
  }

  const values = splitArgs(torchRandn[1])
    .map((segment) => Number(segment.trim()))
    .filter((value) => Number.isInteger(value) && value > 0);

  return values.length > 0 ? values : null;
}

function parseLayerRegistry(lines: string[], unsupported: UnsupportedNode[]): Map<string, LayerStub> {
  const registry = new Map<string, LayerStub>();

  lines.forEach((line, index) => {
    const clean = stripComment(line);
    const assignment = clean.match(/self\.([A-Za-z_]\w*)\s*=\s*(?:nn|torch\.nn)\.([A-Za-z_]\w*)\s*\((.*)\)\s*$/);
    if (!assignment) {
      return;
    }

    const [, name, torchLayer, argText] = assignment;
    const call = parseCall(torchLayer, argText);
    const mapped = mapLayerCall(call, index + 1, clean, unsupported);
    if (mapped) {
      registry.set(name, { name, ...mapped, line: index + 1 });
    }
  });

  return registry;
}

function mapLayerCall(
  call: FunctionCall,
  line: number,
  expression: string,
  unsupported: UnsupportedNode[]
): { type: LayerType; params: LayerParams } | null {
  switch (call.name) {
    case "Conv2d":
      return {
        type: "Conv2d",
        params: {
          in_channels: readInt(call, "in_channels", 0, 3),
          out_channels: readInt(call, "out_channels", 1, 64),
          kernel_size: readInt(call, "kernel_size", 2, 3),
          stride: readInt(call, "stride", 3, 1),
          padding: readInt(call, "padding", 4, 0),
        },
      };
    case "ConvTranspose2d":
      return {
        type: "ConvTranspose2d",
        params: {
          in_channels: readInt(call, "in_channels", 0, 64),
          out_channels: readInt(call, "out_channels", 1, 32),
          kernel_size: readInt(call, "kernel_size", 2, 4),
          stride: readInt(call, "stride", 3, 1),
          padding: readInt(call, "padding", 4, 0),
          output_padding: readInt(call, "output_padding", 5, 0),
        },
      };
    case "Conv1d":
      return {
        type: "Conv1d",
        params: {
          in_channels: readInt(call, "in_channels", 0, 16),
          out_channels: readInt(call, "out_channels", 1, 32),
          kernel_size: readInt(call, "kernel_size", 2, 3),
          stride: readInt(call, "stride", 3, 1),
          padding: readInt(call, "padding", 4, 0),
        },
      };
    case "ConvTranspose1d":
      return {
        type: "ConvTranspose1d",
        params: {
          in_channels: readInt(call, "in_channels", 0, 32),
          out_channels: readInt(call, "out_channels", 1, 16),
          kernel_size: readInt(call, "kernel_size", 2, 4),
          stride: readInt(call, "stride", 3, 1),
          padding: readInt(call, "padding", 4, 0),
          output_padding: readInt(call, "output_padding", 5, 0),
        },
      };
    case "Linear":
      return {
        type: "Linear",
        params: {
          in_features: readInt(call, "in_features", 0, 512),
          out_features: readInt(call, "out_features", 1, 1000),
        },
      };
    case "MaxPool2d":
      return {
        type: "MaxPool2d",
        params: {
          kernel_size: readInt(call, "kernel_size", 0, 2),
          stride: readInt(call, "stride", 1, readInt(call, "kernel_size", 0, 2)),
          padding: readInt(call, "padding", 2, 0),
        },
      };
    case "AvgPool2d":
      return {
        type: "AvgPool2d",
        params: {
          kernel_size: readInt(call, "kernel_size", 0, 2),
          stride: readInt(call, "stride", 1, readInt(call, "kernel_size", 0, 2)),
          padding: readInt(call, "padding", 2, 0),
        },
      };
    case "AdaptiveAvgPool2d":
      return {
        type: "AdaptiveAvgPool2d",
        params: {
          output_size: readIntArray(call.args[0] ?? call.kwargs.output_size, [1, 1]),
        },
      };
    case "BatchNorm2d":
      return {
        type: "BatchNorm2d",
        params: {
          num_features: readInt(call, "num_features", 0, 64),
        },
      };
    case "GroupNorm":
      return {
        type: "GroupNorm",
        params: {
          num_groups: readInt(call, "num_groups", 0, 8),
          num_channels: readInt(call, "num_channels", 1, 64),
          eps: readNumber(call, "eps", 2, 0.00001),
        },
      };
    case "LayerNorm":
      return {
        type: "LayerNorm",
        params: {
          normalized_shape: readIntArray(call.args[0] ?? call.kwargs.normalized_shape, [512]),
          eps: readNumber(call, "eps", 1, 0.00001),
        },
      };
    case "Flatten":
      return {
        type: "Flatten",
        params: {
          start_dim: readInt(call, "start_dim", 0, 1),
          end_dim: readInt(call, "end_dim", 1, -1),
        },
      };
    case "MultiheadAttention":
    case "MultiHeadAttention":
      return {
        type: "MultiHeadAttention",
        params: {
          embed_dim: readInt(call, "embed_dim", 0, 512),
          num_heads: readInt(call, "num_heads", 1, 8),
          dropout: readNumber(call, "dropout", 2, 0),
        },
      };
    case "ReLU":
      return { type: "ReLU", params: {} };
    case "GELU":
      return { type: "GELU", params: {} };
    case "SiLU":
      return { type: "SiLU", params: {} };
    case "Sigmoid":
      return { type: "Sigmoid", params: {} };
    case "Tanh":
      return { type: "Tanh", params: {} };
    case "Dropout":
      return { type: "Dropout", params: { p: readNumber(call, "p", 0, 0.5) } };
    case "Embedding":
      return {
        type: "Embedding",
        params: {
          vocab_size: readInt(call, "num_embeddings", 0, 1000),
          embed_dim: readInt(call, "embedding_dim", 1, 128),
        },
      };
    case "LSTM":
      return {
        type: "LSTM",
        params: readRecurrentParams(call),
      };
    case "GRU":
      return {
        type: "GRU",
        params: readRecurrentParams(call),
      };
    case "RNN":
      return {
        type: "RNN",
        params: readRecurrentParams(call),
      };
    default:
      unsupported.push({
        line,
        expression,
        reason: UNSUPPORTED_V2_LAYERS.has(call.name)
          ? "Layer is listed in the v2 roadmap but cannot be represented by the current LayerType union without wider core/UI edits."
          : "PyTorch layer is not mapped by the Phase 1 static fallback parser.",
        layerType: call.name,
      });
      return null;
  }
}

function buildGraphFromForward(
  lines: string[],
  registry: Map<string, LayerStub>,
  inputShape: Shape,
  warnings: ParseWarning[],
  unsupported: UnsupportedNode[]
): NetworkGraph {
  const forwardRange = findForwardRange(lines);

  if (!forwardRange) {
    warnings.push({
      line: 1,
      severity: "warn",
      message: "No forward method found; graph follows __init__ layer declaration order.",
    });
    return recalcGraph({
      nodes: [...registry.values()].map((stub, index) => createNode(stub, index)),
      edges: [],
      inputShape,
    });
  }

  const nodes: NetworkNode[] = [];
  const edges: NetworkEdge[] = [];
  const varSources = new Map<string, string>();
  const usedLayerNames = new Set<string>();
  let inputSplitId: string | null = null;

  varSources.set("x", "input");

  const addEdge = (sourceId: string, targetId: string) => {
    if (sourceId === "input") {
      inputSplitId = ensureInputSplit(nodes, edges, inputSplitId);
      edges.push(makeEdge(inputSplitId, targetId));
      return;
    }
    edges.push(makeEdge(sourceId, targetId));
  };

  for (let lineNumber = forwardRange.start + 1; lineNumber < forwardRange.end; lineNumber += 1) {
    const clean = stripComment(lines[lineNumber - 1]).trim();
    if (clean.length === 0) {
      continue;
    }

    const alias = clean.match(/^([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)$/);
    if (alias) {
      varSources.set(alias[1], varSources.get(alias[2]) ?? "input");
      continue;
    }

    const moduleCall = clean.match(/^([A-Za-z_]\w*)\s*=\s*self\.([A-Za-z_]\w*)\s*\(([^)]*)\)/);
    if (moduleCall) {
      const [, targetVar, layerName, firstArg] = moduleCall;
      const stub = registry.get(layerName);
      if (!stub) {
        unsupported.push({
          line: lineNumber,
          expression: clean,
          reason: "Forward references a module that was not found in __init__.",
        });
        continue;
      }

      const node = createNode(stub, nodes.length);
      nodes.push(node);
      usedLayerNames.add(layerName);

      const sourceVar = splitArgs(firstArg)[0]?.trim() || "x";
      const sourceId = varSources.get(sourceVar);
      if (sourceId) {
        addEdge(sourceId, node.id);
      }
      varSources.set(targetVar, node.id);
      continue;
    }

    const functionalRelu = clean.match(/^(?:([A-Za-z_]\w*)\s*=\s*)?(?:F|torch\.nn\.functional)\.relu\s*\(([^)]*)\)/);
    if (functionalRelu) {
      const targetVar = functionalRelu[1] ?? "out";
      const sourceVar = functionalRelu[2].trim();
      const sourceId = varSources.get(sourceVar);
      const node = createFunctionalNode("ReLU", {}, nodes.length, lineNumber);
      nodes.push(node);
      if (sourceId) {
        addEdge(sourceId, node.id);
      }
      varSources.set(targetVar, node.id);
      continue;
    }

    const flattenCall = clean.match(/^([A-Za-z_]\w*)\s*=\s*torch\.flatten\s*\(([^)]*)\)/);
    if (flattenCall) {
      const [, targetVar, argText] = flattenCall;
      const args = splitArgs(argText);
      const sourceVar = args[0]?.trim() ?? "x";
      const sourceId = varSources.get(sourceVar);
      const node = createFunctionalNode(
        "Flatten",
        { start_dim: Number(args[1] ?? 1), end_dim: -1 },
        nodes.length,
        lineNumber
      );
      nodes.push(node);
      if (sourceId) {
        addEdge(sourceId, node.id);
      }
      varSources.set(targetVar, node.id);
      continue;
    }

    const augmentedAdd = clean.match(/^([A-Za-z_]\w*)\s*\+=\s*([A-Za-z_]\w*)$/);
    if (augmentedAdd) {
      const [, targetVar, rhsVar] = augmentedAdd;
      const node = createResidualNode(nodes.length, lineNumber);
      nodes.push(node);
      const lhsSource = varSources.get(targetVar);
      const rhsSource = varSources.get(rhsVar);
      if (lhsSource) addEdge(lhsSource, node.id);
      if (rhsSource) addEdge(rhsSource, node.id);
      varSources.set(targetVar, node.id);
      continue;
    }

    const binaryAdd = clean.match(/^([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\+\s*([A-Za-z_]\w*)$/);
    if (binaryAdd) {
      const [, targetVar, leftVar, rightVar] = binaryAdd;
      const node = createResidualNode(nodes.length, lineNumber);
      nodes.push(node);
      const lhsSource = varSources.get(leftVar);
      const rhsSource = varSources.get(rightVar);
      if (lhsSource) addEdge(lhsSource, node.id);
      if (rhsSource) addEdge(rhsSource, node.id);
      varSources.set(targetVar, node.id);
      continue;
    }

    const torchAdd = clean.match(/^([A-Za-z_]\w*)\s*=\s*torch\.add\s*\(([^,]+),\s*([^)]+)\)/);
    if (torchAdd) {
      const [, targetVar, leftVar, rightVar] = torchAdd;
      const node = createResidualNode(nodes.length, lineNumber);
      nodes.push(node);
      const lhsSource = varSources.get(leftVar.trim());
      const rhsSource = varSources.get(rightVar.trim());
      if (lhsSource) addEdge(lhsSource, node.id);
      if (rhsSource) addEdge(rhsSource, node.id);
      varSources.set(targetVar, node.id);
      continue;
    }
  }

  if (nodes.length === 0) {
    warnings.push({
      line: forwardRange.start,
      severity: "warn",
      message: "Forward method contained no recognized layer calls; graph follows __init__ order.",
    });
    nodes.push(...[...registry.values()].map((stub, index) => createNode(stub, index)));
  } else {
    for (const stub of registry.values()) {
      if (!usedLayerNames.has(stub.name)) {
        warnings.push({
          line: stub.line,
          severity: "info",
          message: `Layer self.${stub.name} is declared but not used in the recognized forward path.`,
        });
      }
    }
  }

  return recalcGraph({ nodes, edges: dedupeEdges(edges), inputShape });
}

function findForwardRange(lines: string[]): { start: number; end: number } | null {
  const startIndex = lines.findIndex((line) => /^\s*def\s+forward\s*\(/.test(line));
  if (startIndex === -1) {
    return null;
  }

  const indent = leadingSpaces(lines[startIndex]);
  let end = lines.length + 1;

  for (let index = startIndex + 1; index < lines.length; index += 1) {
    const line = lines[index];
    if (line.trim().length === 0) {
      continue;
    }
    if (leadingSpaces(line) <= indent && /^\s*(?:def|class)\s+/.test(line)) {
      end = index + 1;
      break;
    }
  }

  return { start: startIndex + 1, end };
}

function createNode(stub: LayerStub, index: number): NetworkNode {
  return {
    id: `${sanitizeId(stub.name)}_${index + 1}`,
    type: stub.type,
    params: stub.params,
    inputShape: null,
    outputShape: null,
    position: { x: index * 180, y: 0 },
  };
}

function createFunctionalNode(
  type: LayerType,
  params: LayerParams,
  index: number,
  line: number
): NetworkNode {
  return {
    id: `${type.toLowerCase()}_${line}_${index + 1}`,
    type,
    params,
    inputShape: null,
    outputShape: null,
    position: { x: index * 180, y: 0 },
  };
}

function createResidualNode(index: number, line: number): NetworkNode {
  return createFunctionalNode("ResidualAdd", {}, index, line);
}

function ensureInputSplit(
  nodes: NetworkNode[],
  edges: NetworkEdge[],
  existingId: string | null
): string {
  if (existingId) {
    return existingId;
  }

  const splitNode: NetworkNode<"Split"> = {
    id: "input_split",
    type: "Split",
    params: { num_branches: 2 },
    inputShape: null,
    outputShape: null,
    position: { x: -180, y: 0 },
  };
  nodes.unshift(splitNode);

  for (const node of nodes.slice(1)) {
    const hasIncoming = edges.some((edge) => edge.targetId === node.id);
    if (!hasIncoming) {
      edges.push(makeEdge(splitNode.id, node.id));
    }
  }

  return splitNode.id;
}

function recalcGraph(graph: NetworkGraph): NetworkGraph {
  return {
    ...graph,
    nodes: recalcGraphShapes(graph),
  };
}

function parseCall(name: string, argText: string): FunctionCall {
  const args: string[] = [];
  const kwargs: Record<string, string> = {};

  for (const segment of splitArgs(argText)) {
    const [key, ...rest] = segment.split("=");
    if (rest.length > 0 && /^[A-Za-z_]\w*$/.test(key.trim())) {
      kwargs[key.trim()] = rest.join("=").trim();
    } else if (segment.trim().length > 0) {
      args.push(segment.trim());
    }
  }

  return { name, args, kwargs };
}

function splitArgs(argText: string): string[] {
  const result: string[] = [];
  let current = "";
  let depth = 0;

  for (const char of argText) {
    if (char === "(" || char === "[" || char === "{") depth += 1;
    if (char === ")" || char === "]" || char === "}") depth -= 1;

    if (char === "," && depth === 0) {
      result.push(current.trim());
      current = "";
    } else {
      current += char;
    }
  }

  if (current.trim().length > 0) {
    result.push(current.trim());
  }

  return result;
}

function readInt(call: FunctionCall, key: string, argIndex: number, fallback: number): number {
  return Math.trunc(readNumber(call, key, argIndex, fallback));
}

function readNumber(call: FunctionCall, key: string, argIndex: number, fallback: number): number {
  const raw = call.kwargs[key] ?? call.args[argIndex];
  if (!raw) {
    return fallback;
  }

  const value = Number(stripParens(raw));
  return Number.isFinite(value) ? value : fallback;
}

function readBool(call: FunctionCall, key: string, fallback: boolean): boolean {
  const raw = call.kwargs[key];
  if (!raw) {
    return fallback;
  }
  if (raw === "True") return true;
  if (raw === "False") return false;
  return fallback;
}

function readRecurrentParams(call: FunctionCall): LayerParamsMap["LSTM"] {
  return {
    input_size: readInt(call, "input_size", 0, 128),
    hidden_size: readInt(call, "hidden_size", 1, 128),
    num_layers: readInt(call, "num_layers", 2, 1),
    bidirectional: readBool(call, "bidirectional", false),
    batch_first: readBool(call, "batch_first", false),
  };
}

function readIntArray(raw: string | undefined, fallback: number[]): number[] {
  if (!raw) {
    return fallback;
  }

  const values = stripParens(raw)
    .split(",")
    .map((part) => Number(part.trim()))
    .filter((value) => Number.isInteger(value) && value > 0);

  return values.length > 0 ? values : fallback;
}

function stripParens(value: string): string {
  return value.replace(/^[([ ]+/, "").replace(/[)\] ]+$/, "");
}

function stripComment(line: string): string {
  const commentIndex = line.indexOf("#");
  return commentIndex >= 0 ? line.slice(0, commentIndex) : line;
}

function leadingSpaces(line: string): number {
  return line.length - line.trimStart().length;
}

function sanitizeId(value: string): string {
  return value.replace(/[^A-Za-z0-9_]/g, "_").toLowerCase();
}

function makeEdge(sourceId: string, targetId: string): NetworkEdge {
  return {
    id: `${sourceId}__${targetId}`,
    sourceId,
    targetId,
  };
}

function dedupeEdges(edges: NetworkEdge[]): NetworkEdge[] {
  const seen = new Set<string>();
  return edges.filter((edge) => {
    const key = `${edge.sourceId}->${edge.targetId}`;
    if (seen.has(key)) {
      return false;
    }
    seen.add(key);
    return true;
  });
}
