import type { NetworkGraph } from "../../types";
import { BenchmarkDB, type AddRecordOptions, type BenchmarkRecord } from "./benchmarkDB";
import { DEVICE_PROFILES, type DeviceProfile } from "./deviceProfiles";
import { predictLatency, type LatencyPrediction } from "./regressionModel";

export function predictAcrossDevices(
  graph: NetworkGraph,
  profiles: Record<string, DeviceProfile> = DEVICE_PROFILES
): LatencyPrediction[] {
  return Object.values(profiles).map((profile) => predictLatency(graph, profile));
}

export {
  BenchmarkDB,
  DEVICE_PROFILES,
  predictLatency,
  type AddRecordOptions,
  type BenchmarkRecord,
  type DeviceProfile,
  type LatencyPrediction,
};
