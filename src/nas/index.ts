import type { NetworkGraph } from "../types";
import { generateCandidates } from "./generator";
import { scoreCandidate } from "./scorer";
import type { NASCandidate, SketchSpec } from "./types";
import {
  buildParetoPoint,
  findFrontier,
  type DataPoint,
} from "../analysis/pareto";

/**
 * Generate, score, and rank K candidates for a sketch spec. Returns the top-k
 * candidates sorted by score descending (higher score = better).
 */
export function runSketch(
  spec: SketchSpec,
  k = 5,
  deviceProfile = "browser-webgpu"
): NASCandidate[] {
  const graphs = generateCandidates(spec, k);
  const scored = graphs.map((graph, idx) =>
    scoreCandidate(graph, `cand-${idx}`, deviceProfile)
  );
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}

/**
 * Compute the Pareto frontier of candidates over (latency, memory, accuracy).
 * Accuracy is unknown for unmeasured graphs, so we substitute a proxy:
 *   accuracy_proxy = -log(params) which favors smaller models on a tie.
 */
export function paretoFrontierOfCandidates(
  candidates: NASCandidate[]
): DataPoint[] {
  const points: DataPoint[] = candidates.map((c) =>
    buildParetoPoint({
      id: c.id,
      graph: c.graph,
      latency: c.estLatencyMs,
      accuracy: -Math.log(Math.max(1, c.estParams)),
      kind: "neighbor",
      label: c.id,
    })
  );
  return findFrontier(points);
}

export type { NASCandidate, SketchSpec } from "./types";
export { generateCandidates } from "./generator";
export { scoreCandidate } from "./scorer";
