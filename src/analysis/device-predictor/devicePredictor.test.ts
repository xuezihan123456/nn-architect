import { describe, expect, it } from "vitest";
import type { NetworkGraph, NetworkNode } from "../../types";
import {
  BenchmarkDB,
  DEVICE_PROFILES,
  predictAcrossDevices,
  predictLatency,
} from "./index";

function node(
  id: string,
  type: NetworkNode["type"],
  params: Record<string, unknown>,
  outputShape: number[] | null
): NetworkNode {
  return {
    id,
    type,
    params,
    inputShape: null,
    outputShape,
    position: { x: 0, y: 0 },
  } as NetworkNode;
}

function graph(): NetworkGraph {
  return {
    inputShape: [1, 3, 32, 32],
    nodes: [
      node(
        "conv",
        "Conv2d",
        { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 },
        [1, 16, 32, 32]
      ),
      node("relu", "ReLU", {}, [1, 16, 32, 32]),
      node("fc", "Linear", { in_features: 16, out_features: 10 }, [1, 10]),
    ],
    edges: [],
  };
}

describe("device predictor", () => {
  it("ships the six Phase 3 target device profiles", () => {
    expect(Object.keys(DEVICE_PROFILES)).toEqual(
      expect.arrayContaining([
        "browser-wasm",
        "browser-webgpu",
        "iphone-15-pro",
        "a100",
        "jetson-nano",
        "raspberry-pi-5",
      ])
    );
  });

  it("predicts positive latency and uncertainty for a graph", () => {
    const prediction = predictLatency(graph(), DEVICE_PROFILES["browser-wasm"]);
    expect(prediction.p50).toBeGreaterThan(0);
    expect(prediction.uncertainty).toBeGreaterThan(0);
    expect(prediction.deviceId).toBe("browser-wasm");
  });

  it("predicts across all configured devices", () => {
    const predictions = predictAcrossDevices(graph());
    expect(predictions).toHaveLength(Object.keys(DEVICE_PROFILES).length);
    expect(predictions.every((prediction) => prediction.p50 > 0)).toBe(true);
  });

  it("stores benchmark records locally and gates contributed records on consent", async () => {
    const db = new BenchmarkDB();
    await db.addRecord({
      graphHash: "abc",
      device: "browser-wasm",
      latencyP50: 23,
      measuredAt: 1,
    });

    await expect(
      db.addRecord({
        graphHash: "abc",
        device: "browser-wasm",
        latencyP50: 20,
        measuredAt: 2,
        contributorId: "user-1",
      })
    ).rejects.toThrow(/consent/i);

    await db.addRecord(
      {
        graphHash: "abc",
        device: "browser-wasm",
        latencyP50: 20,
        measuredAt: 2,
        contributorId: "user-1",
      },
      { consent: true }
    );

    const records = await db.query("abc", "browser-wasm");
    expect(records.map((record) => record.latencyP50)).toEqual([23, 20]);
    expect(await db.exportCSV()).toContain("graphHash,device,latencyP50,measuredAt,contributorId");
  });
});
