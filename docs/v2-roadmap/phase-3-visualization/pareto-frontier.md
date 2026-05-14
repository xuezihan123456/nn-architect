# Phase 3 — Pareto 前沿散点图 + 多设备性能预测

> 实现方向 3B（多设备预测）+ 3C（Pareto 散点图）

## 1. 目标

把"该不该改这个超参"从主观判断变成数据驱动的决策。

**用户旅程**：
1. 用户当前网络位于 Pareto 散点图上的某个点
2. 修改某 Conv 的 out_channels（如 64 → 128）
3. 散点图实时显示该修改会让点移动到哪
4. 切换"目标设备"：Browser WASM / WebGPU / iPhone 15 / A100 / Jetson Nano
5. 看到"在 iPhone 上从 23ms 增加到 41ms"

## 2. 两个独立但相关功能

| 功能 | 模块 | 核心问题 |
|---|---|---|
| **Pareto 散点图** | `ParetoChart` | 把单个网络放到精度-延迟-内存 3D 空间 |
| **多设备预测器** | `DevicePredictor` | 浏览器内估算其他设备的延迟 |

## 3. 模块结构

```
src/analysis/
├── pareto/
│   ├── index.ts              # Pareto 主入口
│   ├── frontierCalc.ts       # Pareto 前沿计算
│   ├── neighborGen.ts        # 邻域采样（"如果改 X 会怎样"）
│   └── pareto.test.ts
├── device-predictor/
│   ├── index.ts
│   ├── regressionModel.ts    # 线性回归 / XGBoost-lite
│   ├── deviceProfiles.ts     # 已知设备的硬件特征
│   ├── benchmarkDB.ts        # 实测数据库（IndexedDB）
│   └── devicePredictor.test.ts
└── ...

src/components/ParetoChart/
├── index.tsx
├── ScatterPlot.tsx           # 用 visx 或 recharts
├── DeviceSelector.tsx
├── DimensionPicker.tsx       # 选 X/Y/Z 轴
├── HighlightCurrent.tsx      # 高亮当前网络的点
└── ParetoLegend.tsx
```

## 4. Pareto 前沿数学

```typescript
// src/analysis/pareto/frontierCalc.ts
export interface DataPoint {
  id: string;          // 网络名或 hash
  metrics: {
    latency: number;   // 越小越好
    memory: number;    // 越小越好
    accuracy: number;  // 越大越好（估算）
    params: number;
    flops: number;
  };
}

export function isParetoOptimal(
  candidate: DataPoint,
  others: DataPoint[]
): boolean {
  // 如果存在另一个点在所有维度都不差且至少一个维度更好 → candidate 不是 Pareto 最优
  for (const other of others) {
    if (other.id === candidate.id) continue;

    const allBetter =
      other.metrics.latency <= candidate.metrics.latency &&
      other.metrics.memory <= candidate.metrics.memory &&
      other.metrics.accuracy >= candidate.metrics.accuracy;

    const someBetter =
      other.metrics.latency < candidate.metrics.latency ||
      other.metrics.memory < candidate.metrics.memory ||
      other.metrics.accuracy > candidate.metrics.accuracy;

    if (allBetter && someBetter) return false;
  }
  return true;
}

export function findFrontier(points: DataPoint[]): DataPoint[] {
  return points.filter(p => isParetoOptimal(p, points));
}
```

## 5. 邻域生成（"如果改了会怎样"）

```typescript
// src/analysis/pareto/neighborGen.ts
export function generateNeighbors(graph: NetworkGraph, count = 8): NetworkGraph[] {
  const neighbors: NetworkGraph[] = [];

  // 策略 1: 改 Conv 通道数 ±50% / ±100%
  for (const node of graph.nodes) {
    if (node.type !== "Conv2d") continue;
    const factors = [0.5, 0.75, 1.5, 2.0];
    for (const f of factors) {
      const newGraph = deepClone(graph);
      const idx = newGraph.nodes.findIndex(n => n.id === node.id);
      const oldOut = (newGraph.nodes[idx].params as any).out_channels;
      const newOut = Math.max(8, Math.round(oldOut * f / 8) * 8);  // 8 的倍数
      (newGraph.nodes[idx].params as any).out_channels = newOut;
      // 同步下一层的 in_channels
      if (idx + 1 < newGraph.nodes.length) {
        const next = newGraph.nodes[idx + 1].params as any;
        if ("in_channels" in next) next.in_channels = newOut;
        if ("num_features" in next) next.num_features = newOut;
      }
      neighbors.push(newGraph);
    }
  }

  // 策略 2: 移除一个 Dropout
  // 策略 3: 替换 BN → GroupNorm
  // ...

  return neighbors.slice(0, count);
}
```

## 6. 多设备预测器

### 6.1 设备 Profile

```typescript
// src/analysis/device-predictor/deviceProfiles.ts
export interface DeviceProfile {
  id: string;
  name: string;
  category: "browser" | "mobile" | "edge" | "server";
  specs: {
    flopsPerSec: number;     // 理论 FLOPS
    memoryBandwidthGBs: number;
    cacheSizeMB: number;
    coresPhysical: number;
  };
  // 校准系数（基于实测）
  calibration: {
    convScale: number;       // Conv 实际比理论慢多少
    linearScale: number;
    attentionScale: number;
    overheadMs: number;      // 启动开销
  };
}

export const DEVICE_PROFILES: Record<string, DeviceProfile> = {
  "browser-wasm-m2": {
    id: "browser-wasm-m2",
    name: "Browser WASM (M2 Mac)",
    category: "browser",
    specs: { flopsPerSec: 200e9, memoryBandwidthGBs: 100, cacheSizeMB: 16, coresPhysical: 8 },
    calibration: { convScale: 2.5, linearScale: 1.2, attentionScale: 3.0, overheadMs: 5 },
  },
  "browser-webgpu-m2": { ... },
  "iphone-15-pro": {
    id: "iphone-15-pro",
    name: "iPhone 15 Pro",
    specs: { flopsPerSec: 35e12, memoryBandwidthGBs: 50, cacheSizeMB: 12, coresPhysical: 6 },
    calibration: { convScale: 1.8, linearScale: 1.1, attentionScale: 2.0, overheadMs: 3 },
  },
  "a100": {
    id: "a100",
    name: "NVIDIA A100",
    specs: { flopsPerSec: 19.5e12, memoryBandwidthGBs: 1500, cacheSizeMB: 40, coresPhysical: 6912 },
    calibration: { convScale: 1.1, linearScale: 1.0, attentionScale: 1.3, overheadMs: 1 },
  },
  "jetson-nano": { ... },
  "raspberry-pi-5": { ... },
  // 共 8-10 个常见设备
};
```

### 6.2 预测算法

```typescript
// src/analysis/device-predictor/regressionModel.ts
export function predictLatency(
  graph: NetworkGraph,
  device: DeviceProfile
): { p50: number; uncertainty: number } {
  let totalMs = device.calibration.overheadMs;

  for (const node of graph.nodes) {
    const flops = countFLOPs(node);  // 复用 v1 已有
    let theoretical = flops / device.specs.flopsPerSec * 1000; // ms

    // 应用校准系数
    let scale = 1.0;
    switch (node.type) {
      case "Conv2d":
      case "ConvTranspose2d":
      case "DepthwiseConv2d":
        scale = device.calibration.convScale;
        break;
      case "Linear":
        scale = device.calibration.linearScale;
        break;
      case "MultiHeadAttention":
        scale = device.calibration.attentionScale;
        break;
    }

    totalMs += theoretical * scale;
  }

  // 不确定性：基于校准样本的标准差
  const uncertainty = totalMs * 0.25;  // ±25% 默认

  return { p50: totalMs, uncertainty };
}
```

### 6.3 校准数据来源

实测数据库由两部分组成：
1. **公共基准**（项目内置）：在 5-10 个标准设备上跑过 timm Top 50 的实测数据
2. **用户上报**：用户在自己设备上跑 benchmark 时可选择"贡献到数据库"

```typescript
// src/analysis/device-predictor/benchmarkDB.ts
interface BenchmarkRecord {
  graphHash: string;
  device: string;
  latencyP50: number;
  measuredAt: number;
  contributorId?: string;
}

export class BenchmarkDB {
  // IndexedDB 存储
  async addRecord(record: BenchmarkRecord): Promise<void> { ... }
  async query(graphHash: string, device: string): Promise<BenchmarkRecord[]> { ... }
  async exportCSV(): Promise<string> { ... }
}
```

## 7. UI 设计

```
┌─────────────────────────────────────────────────────────────┐
│  Pareto 前沿                                          [×]   │
├─────────────────────────────────────────────────────────────┤
│  目标设备: [iPhone 15 Pro      ▼]                          │
│  X 轴: [Latency  ▼]    Y 轴: [Accuracy ▼]                  │
│                                                             │
│   ↑ Accuracy                                                │
│   │                                  ◯ 当前网络             │
│   │            ●                                            │
│   │       ●         ●                                       │
│   │  ●        ●          ◇ ← 邻域候选                      │
│   │              ●           ◇                              │
│   │        ●        ●            ◇                          │
│   │ ●                                                       │
│   └───────────────────────────────────→ Latency             │
│                                                             │
│  Pareto 前沿: ─────                                         │
│                                                             │
│  当前点：23ms / 76% acc / 5.2M params                       │
│  改 conv3 通道 64→128: 41ms / 78% acc / 8.7M params (邻域) │
└─────────────────────────────────────────────────────────────┘
```

## 8. 性能预算

| 操作 | 目标 |
|---|---|
| 计算 50 个点的 Pareto 前沿 | < 50ms |
| 多设备预测（单网络 × 8 设备） | < 100ms |
| 邻域生成 + 全部预测 | < 500ms |
| 散点图渲染 | < 200ms |

## 9. 测试

```typescript
describe("Pareto", () => {
  it("identifies frontier correctly in 2D", () => {
    const points: DataPoint[] = [
      { id: "a", metrics: { latency: 10, accuracy: 0.7, ... } },
      { id: "b", metrics: { latency: 20, accuracy: 0.8, ... } },
      { id: "c", metrics: { latency: 15, accuracy: 0.65, ... } },  // 被 a 支配
      { id: "d", metrics: { latency: 30, accuracy: 0.85, ... } },
    ];
    const frontier = findFrontier(points);
    expect(frontier.map(p => p.id).sort()).toEqual(["a", "b", "d"]);
  });

  it("predicts latency within 30% of measured for ResNet18 on M2", async () => {
    const graph = buildResNet18Graph();
    const predicted = predictLatency(graph, DEVICE_PROFILES["browser-wasm-m2"]);
    const actual = await onnxWebRunner.benchmark(graph);
    const relErr = Math.abs(predicted.p50 - actual.latencyMs.p50) / actual.latencyMs.p50;
    expect(relErr).toBeLessThan(0.3);
  });

  it("generates 8 valid neighbors", () => { ... });
});
```

## 10. 文件清单

- `src/analysis/pareto/index.ts`
- `src/analysis/pareto/frontierCalc.ts`
- `src/analysis/pareto/neighborGen.ts`
- `src/analysis/pareto/pareto.test.ts`
- `src/analysis/device-predictor/index.ts`
- `src/analysis/device-predictor/regressionModel.ts`
- `src/analysis/device-predictor/deviceProfiles.ts`
- `src/analysis/device-predictor/benchmarkDB.ts`
- `src/analysis/device-predictor/devicePredictor.test.ts`
- `src/components/ParetoChart/index.tsx`
- `src/components/ParetoChart/ScatterPlot.tsx`
- `src/components/ParetoChart/DeviceSelector.tsx`
- `src/components/ParetoChart/DimensionPicker.tsx`
- `src/components/ParetoChart/HighlightCurrent.tsx`
- `src/components/ParetoChart/ParetoLegend.tsx`
