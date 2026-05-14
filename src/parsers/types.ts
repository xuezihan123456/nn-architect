import type { NetworkGraph, Shape } from "../types";

export interface ParseWarning {
  line: number;
  message: string;
  severity: "info" | "warn";
}

export interface UnsupportedNode {
  line: number;
  expression: string;
  reason: string;
  layerType?: string;
}

export interface ParseMetadata {
  moduleName: string;
  sourceLines: number;
  inferredInputShape: Shape | null;
  strategy: "static-pytorch-fallback";
}

export interface ParseResult {
  graph: NetworkGraph;
  warnings: ParseWarning[];
  unsupported: UnsupportedNode[];
  metadata: ParseMetadata;
}

export interface Parser {
  name: string;
  fileExtensions: string[];
  canParse: (input: string) => boolean;
  parse: (input: string) => Promise<ParseResult>;
}

export class ParseError extends Error {
  readonly line: number | null;

  constructor(message: string, line: number | null = null) {
    super(message);
    this.name = "ParseError";
    this.line = line;
  }
}
