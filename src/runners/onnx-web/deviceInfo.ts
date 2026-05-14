import type { DeviceInfo } from "../types";

export function detectFallbackDeviceInfo(): DeviceInfo {
  const navigatorLike = typeof navigator === "undefined" ? null : navigator;
  const cores = navigatorLike?.hardwareConcurrency ?? 1;

  return {
    backend: "static-estimate",
    threadsAvailable: Math.max(1, cores),
    ramEstimateMB: 0,
  };
}

export async function hasOnnxRuntimeWeb(): Promise<boolean> {
  const maybeRuntime = (globalThis as { ort?: unknown }).ort;
  return typeof maybeRuntime === "object" && maybeRuntime !== null;
}
