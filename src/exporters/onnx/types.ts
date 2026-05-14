import type { NetworkGraph } from "../../types";

export type ExportTarget = "onnx";

export interface ExportOptions {
  modelName?: string;
}

export interface ExportArtifact {
  files: Map<string, string | Uint8Array>;
  instructions: string;
  warnings: string[];
  loadable: boolean;
  format: "onnx-binary" | "onnx-json-fallback";
}

export interface Exporter {
  target: ExportTarget;
  fileExtension: string;
  export: (graph: NetworkGraph, options?: ExportOptions) => Promise<ExportArtifact>;
}
