import type { LatencyStats } from "../types";

export function calculateLatencyStats(samples: number[]): LatencyStats {
  if (samples.length === 0) {
    return {
      p50: 0,
      p95: 0,
      p99: 0,
      mean: 0,
      iterations: 0,
    };
  }

  const sorted = [...samples].sort((left, right) => left - right);
  const total = sorted.reduce((sum, sample) => sum + sample, 0);

  return {
    p50: percentile(sorted, 50),
    p95: percentile(sorted, 95),
    p99: percentile(sorted, 99),
    mean: total / sorted.length,
    iterations: sorted.length,
  };
}

export function deterministicSamples(baseMs: number, iterations: number): number[] {
  const count = Math.max(1, Math.trunc(iterations));
  return Array.from({ length: count }, (_value, index) => {
    const wave = (index % 7) / 100;
    return Number((baseMs * (1 + wave)).toFixed(4));
  });
}

function percentile(sortedSamples: number[], percentileValue: number): number {
  if (sortedSamples.length === 1) {
    return sortedSamples[0];
  }

  const rank = (percentileValue / 100) * (sortedSamples.length - 1);
  const lower = Math.floor(rank);
  const upper = Math.ceil(rank);
  const weight = rank - lower;
  const lowerValue = sortedSamples[lower];
  const upperValue = sortedSamples[upper];

  return lowerValue + (upperValue - lowerValue) * weight;
}
