export interface ParetoMetrics {
  latency: number;
  memory: number;
  accuracy: number;
  params: number;
  flops: number;
}

export interface DataPoint {
  id: string;
  metrics: ParetoMetrics;
  kind?: "current" | "neighbor" | "baseline";
  label?: string;
}

export type MetricDimension = keyof ParetoMetrics;

export function isParetoOptimal(candidate: DataPoint, others: DataPoint[]): boolean {
  for (const other of others) {
    if (other.id === candidate.id) continue;

    const allNoWorse =
      other.metrics.latency <= candidate.metrics.latency &&
      other.metrics.memory <= candidate.metrics.memory &&
      other.metrics.accuracy >= candidate.metrics.accuracy;

    const atLeastOneBetter =
      other.metrics.latency < candidate.metrics.latency ||
      other.metrics.memory < candidate.metrics.memory ||
      other.metrics.accuracy > candidate.metrics.accuracy;

    if (allNoWorse && atLeastOneBetter) {
      return false;
    }
  }

  return true;
}

export function findFrontier(points: DataPoint[]): DataPoint[] {
  return points.filter((point) => isParetoOptimal(point, points));
}

export function sortFrontier(points: DataPoint[]): DataPoint[] {
  return [...points].sort((a, b) => a.metrics.latency - b.metrics.latency);
}
