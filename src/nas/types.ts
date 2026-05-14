import type { NetworkGraph } from "../types";

export type SketchPrimitive =
  | "bottleneck"
  | "pyramid"
  | "unet"
  | "transformer"
  | "mlp";

export interface SketchSpec {
  primitive: SketchPrimitive;
  depth: number;
  widthHint: number;
  inputShape: number[];
  numClasses?: number;
}

export interface NASCandidate {
  id: string;
  graph: NetworkGraph;
  estParams: number;
  estFlops: number;
  estLatencyMs: number;
  score: number;
}

export interface GenerateOptions {
  seed?: number;
  enableDropout?: boolean;
  enableBatchNorm?: boolean;
  widthFactor?: number;
  depthDelta?: number;
}
