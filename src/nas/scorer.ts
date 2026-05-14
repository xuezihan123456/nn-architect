import type { NetworkGraph } from "../types";
import { summarizeComplexity } from "../utils/complexityCalculator";
import { recalcGraphShapes } from "../utils/shapeCalculator";
import {
  DEVICE_PROFILES,
  predictLatency,
} from "../analysis/device-predictor";
import type { NASCandidate } from "./types";

/**
 * Score a candidate graph. Composite score rewards smaller params and lower
 * latency: score = -log(params + 1) - log(latency + 1) so that higher = better.
 */
export function scoreCandidate(
  graph: NetworkGraph,
  id: string,
  deviceProfile = "browser-webgpu"
): NASCandidate {
  // FLOPs depend on per-node inputShape; propagate shapes before summarizing.
  const nodesWithShapes = recalcGraphShapes(graph);
  const summary = summarizeComplexity(nodesWithShapes);
  const profile = DEVICE_PROFILES[deviceProfile] ?? DEVICE_PROFILES["browser-webgpu"];
  const latency = predictLatency(graph, profile);

  const estParams = summary.totalParams;
  const estFlops = summary.totalFLOPs;
  const estLatencyMs = latency.p50;
  const score =
    -Math.log(Math.max(1, estParams) + 1) -
    Math.log(Math.max(0.01, estLatencyMs) + 1);

  return {
    id,
    graph,
    estParams,
    estFlops,
    estLatencyMs,
    score,
  };
}
