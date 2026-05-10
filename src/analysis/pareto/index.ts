import type { NetworkGraph } from "../../types";
import { summarizeComplexity } from "../../utils/complexityCalculator";
import {
  findFrontier,
  isParetoOptimal,
  sortFrontier,
  type DataPoint,
  type MetricDimension,
  type ParetoMetrics,
} from "./frontierCalc";
import { generateNeighbors } from "./neighborGen";

export interface BuildParetoPointInput {
  id: string;
  graph: NetworkGraph;
  latency: number;
  accuracy: number;
  kind?: DataPoint["kind"];
  label?: string;
}

export function buildParetoPoint(input: BuildParetoPointInput): DataPoint {
  const summary = summarizeComplexity(input.graph.nodes);
  return {
    id: input.id,
    kind: input.kind,
    label: input.label,
    metrics: {
      latency: input.latency,
      accuracy: input.accuracy,
      memory: summary.totalMemory,
      params: summary.totalParams,
      flops: summary.totalFLOPs,
    },
  };
}

export {
  findFrontier,
  generateNeighbors,
  isParetoOptimal,
  sortFrontier,
  type DataPoint,
  type MetricDimension,
  type ParetoMetrics,
};
