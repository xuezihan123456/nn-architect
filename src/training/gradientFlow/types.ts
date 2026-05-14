import type { NetworkGraph } from "../../types";

/** Per-node gradient L2 norm map, keyed by NetworkNode.id. */
export type GradientNormPerNode = Record<string, number>;

/** One snapshot of gradient flow at a given training step / timestamp. */
export interface GradientFlowSnapshot {
  perNode: GradientNormPerNode;
  min: number;
  max: number;
  mean: number;
  timestamp: number;
}

/** Pluggable gradient estimator interface — mock now, real backward later. */
export interface GradientEstimator {
  estimate(graph: NetworkGraph): Promise<GradientFlowSnapshot>;
}
