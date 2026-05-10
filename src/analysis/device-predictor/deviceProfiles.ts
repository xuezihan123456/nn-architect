export interface DeviceProfile {
  id: string;
  name: string;
  category: "browser" | "mobile" | "edge" | "server";
  specs: {
    flopsPerSec: number;
    memoryBandwidthGBs: number;
    cacheSizeMB: number;
    coresPhysical: number;
  };
  calibration: {
    convScale: number;
    linearScale: number;
    attentionScale: number;
    elementwiseScale: number;
    overheadMs: number;
  };
}

export const DEVICE_PROFILES: Record<string, DeviceProfile> = {
  "browser-wasm": {
    id: "browser-wasm",
    name: "Browser WASM",
    category: "browser",
    specs: { flopsPerSec: 120e9, memoryBandwidthGBs: 45, cacheSizeMB: 8, coresPhysical: 8 },
    calibration: { convScale: 3.2, linearScale: 1.8, attentionScale: 4.2, elementwiseScale: 2, overheadMs: 4 },
  },
  "browser-webgpu": {
    id: "browser-webgpu",
    name: "Browser WebGPU",
    category: "browser",
    specs: { flopsPerSec: 1.6e12, memoryBandwidthGBs: 180, cacheSizeMB: 16, coresPhysical: 16 },
    calibration: { convScale: 1.7, linearScale: 1.25, attentionScale: 2.1, elementwiseScale: 1.3, overheadMs: 2.5 },
  },
  "iphone-15-pro": {
    id: "iphone-15-pro",
    name: "iPhone 15 Pro",
    category: "mobile",
    specs: { flopsPerSec: 950e9, memoryBandwidthGBs: 50, cacheSizeMB: 12, coresPhysical: 6 },
    calibration: { convScale: 1.9, linearScale: 1.25, attentionScale: 2.4, elementwiseScale: 1.4, overheadMs: 3 },
  },
  a100: {
    id: "a100",
    name: "NVIDIA A100",
    category: "server",
    specs: { flopsPerSec: 19.5e12, memoryBandwidthGBs: 1555, cacheSizeMB: 40, coresPhysical: 6912 },
    calibration: { convScale: 1.1, linearScale: 1, attentionScale: 1.25, elementwiseScale: 1, overheadMs: 1 },
  },
  "jetson-nano": {
    id: "jetson-nano",
    name: "Jetson Nano",
    category: "edge",
    specs: { flopsPerSec: 236e9, memoryBandwidthGBs: 25.6, cacheSizeMB: 4, coresPhysical: 4 },
    calibration: { convScale: 2.8, linearScale: 1.8, attentionScale: 3.4, elementwiseScale: 2.3, overheadMs: 6 },
  },
  "raspberry-pi-5": {
    id: "raspberry-pi-5",
    name: "Raspberry Pi 5",
    category: "edge",
    specs: { flopsPerSec: 80e9, memoryBandwidthGBs: 17, cacheSizeMB: 2, coresPhysical: 4 },
    calibration: { convScale: 4.5, linearScale: 2.5, attentionScale: 5.5, elementwiseScale: 3, overheadMs: 8 },
  },
};
