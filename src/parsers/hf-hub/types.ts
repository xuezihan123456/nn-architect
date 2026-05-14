import type { NetworkGraph } from "../../types";

export interface HfModelInfo {
  modelId: string;
  author: string;
  pipelineTag?: string;
  tags: string[];
  downloads: number;
  likes: number;
  libraryName?: string;
  private: boolean;
}

export interface HfSearchOptions {
  pipeline?: string;
  library?: string;
  sort?: "downloads" | "lastModified" | "trending";
  limit?: number;
}

export interface ParseWarning {
  message: string;
  severity: "info" | "warning";
}

export interface UnsupportedNode {
  modelId: string;
  reason: string;
}

export interface HfGraphMetadata {
  source: "hf-hub";
  sourceRef: string;
  tags?: string[];
}

export interface HfParseResult {
  graph: NetworkGraph & { metadata?: HfGraphMetadata };
  warnings: ParseWarning[];
  unsupported: UnsupportedNode[];
}

export interface HfHubClient {
  searchModels: (query: string, options?: HfSearchOptions) => Promise<HfModelInfo[]>;
  getModelFile: (modelId: string, filename: string) => Promise<string>;
}

export interface HfTransformersConfig {
  model_type?: string;
  architectures?: string[];
  architecture?: string;
  depths?: number[];
  hidden_sizes?: number[];
  num_channels?: number;
  num_labels?: number;
  image_size?: number;
}
