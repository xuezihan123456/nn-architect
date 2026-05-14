import type { NetworkGraph, NetworkNode } from "../../types";
import { countFLOPs, estimateMemory } from "../../utils/complexityCalculator";
import type { DeviceProfile } from "./deviceProfiles";

export interface LatencyPrediction {
  deviceId: string;
  p50: number;
  p95: number;
  uncertainty: number;
  memoryMB: number;
}

function nodeScale(node: NetworkNode, device: DeviceProfile): number {
  if (node.type === "Conv2d") return device.calibration.convScale;
  if (node.type === "Linear") return device.calibration.linearScale;
  if (node.type === "MultiHeadAttention") return device.calibration.attentionScale;
  return device.calibration.elementwiseScale;
}

export function predictLatency(
  graph: NetworkGraph,
  device: DeviceProfile
): LatencyPrediction {
  let totalMs = device.calibration.overheadMs;
  let totalMemory = 0;

  for (const node of graph.nodes) {
    const flops = countFLOPs(node);
    const theoreticalMs = (flops / device.specs.flopsPerSec) * 1000;
    const memoryBytes = estimateMemory(node);
    const memoryPressure =
      memoryBytes / Math.max(1, device.specs.memoryBandwidthGBs * 1_000_000_000);

    totalMs += theoreticalMs * nodeScale(node, device) + memoryPressure * 1000;
    totalMemory += memoryBytes;
  }

  const p50 = Math.max(0.01, totalMs);
  const uncertainty = Math.max(0.05, p50 * 0.25);

  return {
    deviceId: device.id,
    p50,
    p95: p50 + uncertainty,
    uncertainty,
    memoryMB: totalMemory / 1_048_576,
  };
}
