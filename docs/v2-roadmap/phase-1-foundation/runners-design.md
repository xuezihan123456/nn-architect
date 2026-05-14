# Phase 1 — `runners/onnx-web.ts` 技术设计

## 1. 目标

在浏览器内对任意 `NetworkGraph` 进行**真实 forward pass**，输出 P50/P95 延迟和（可选）中间激活。

**调用示例**：
```typescript
import { onnxWebRunner } from "@/runners/onnx-web";

const result = await onnxWebRunner.benchmark(graph, 100);
// result.latencyMs.p50 === 23.5
// result.latencyMs.p95 === 28.1
// result.memoryMB === 45.2
```

## 2. 技术栈

| 选型 | 用途 |
|---|---|
| `onnxruntime-web` ^1.18.0 | 浏览器内推理引擎 |
| `WASM SIMD` backend | Phase 1 默认 backend |
| `WebGPU` backend | Phase 4 升级，Phase 1 占位 |
| `exporters/onnx` | 把 NetworkGraph 转 ONNX 二进制 |

## 3. 模块结构

```
src/runners/
├── types.ts                # 通用 Runner 接口
├── onnx-web/
│   ├── index.ts            # OnnxWebRunner 主入口
│   ├── session.ts          # InferenceSession 封装
│   ├── randomWeights.ts    # 给没有权重的网络生成随机权重
│   ├── benchmark.ts        # 100 次跑 + 统计
│   ├── capture.ts          # 中间激活捕获（Phase 3 用）
│   └── deviceInfo.ts       # 检测 backend + 设备能力
└── onnx-web.test.ts
```

## 4. 核心 API

```typescript
// src/runners/types.ts
export interface RunResult {
  latencyMs: {
    p50: number;
    p95: number;
    p99: number;
    mean: number;
    iterations: number;
  };
  memoryMB: number;
  intermediateActivations?: Map<string, Float32Array>;
  errors: string[];
  warnings: string[];
  device: DeviceInfo;
}

export interface DeviceInfo {
  backend: "wasm" | "webgpu" | "webnn" | "cpu";
  threadsAvailable: number;
  webgpuAdapter?: string;     // 如 "Apple M2 Pro"
  ramEstimateMB: number;
}

export interface BenchmarkOptions {
  iterations?: number;        // 默认 100
  warmupIterations?: number;  // 默认 10
  timeoutMs?: number;         // 默认 30000
  backend?: "wasm" | "webgpu" | "auto";
  inputData?: Float32Array;   // 不提供则用随机数
}

export interface CaptureOptions extends BenchmarkOptions {
  captureLayerIds: string[];  // 要捕获中间激活的节点 id
}

export interface Runner {
  backend: string;
  isAvailable: () => Promise<boolean>;
  benchmark: (graph: NetworkGraph, options?: BenchmarkOptions) => Promise<RunResult>;
  inferenceWithCapture: (graph: NetworkGraph, options: CaptureOptions) => Promise<RunResult>;
  dispose: () => void;
}
```

## 5. 工作流

```
[1] 输入 NetworkGraph
   │
   ▼
[2] 调用 exporters/onnx 把 graph → ONNX bytes (Uint8Array)
   │   (复用 Phase 1 同期开发的 onnx exporter)
   │
   ▼
[3] 检测可用 backend：WebGPU → WASM → CPU
   │
   ▼
[4] 创建 InferenceSession
   │   const session = await ort.InferenceSession.create(onnxBytes, options);
   │
   ▼
[5] 生成随机权重（如果 graph.weights 不存在）
   │   按层类型生成符合分布的初始权重
   │
   ▼
[6] 生成随机输入张量
   │   const input = new ort.Tensor("float32", randomFloats, inputShape);
   │
   ▼
[7] Warmup（10 次跑，丢弃结果）
   │
   ▼
[8] 正式 benchmark（100 次跑，记录每次时间）
   │   for (let i = 0; i < 100; i++) {
   │     const t0 = performance.now();
   │     await session.run({ input });
   │     timings.push(performance.now() - t0);
   │   }
   │
   ▼
[9] 计算 P50/P95/P99
   │
   ▼
RunResult
```

## 6. ONNX 导出依赖

`runners/onnx-web` 依赖 `exporters/onnx`，后者需要在 Phase 1 内实现：

```typescript
// src/exporters/onnx/index.ts
export const onnxExporter: Exporter = {
  target: "onnx",
  fileExtension: ".onnx",
  export: async (graph) => {
    const bytes = await graphToOnnx(graph);
    return { files: new Map([["model.onnx", bytes]]), instructions: "..." };
  },
};
```

**实现策略**：用 `onnx-proto` (protobuf 定义) 或调用 PyTorch 端的 `torch.onnx.export` 不可行（浏览器没 Python）。

**最佳方案**：手写 ONNX builder，按 v1 已有 12 层 + Phase 1 必须的几个新层实现 protobuf 序列化。预估 800 行代码。

## 7. 性能预算

| 操作 | 目标 |
|---|---|
| `onnxruntime-web` 加载 | < 1s（首次，可缓存） |
| ResNet18 ONNX 导出 | < 200ms |
| InferenceSession 创建 | < 800ms |
| Warmup 10 次 | < 1.5s |
| Benchmark 100 次 | < 3s（ResNet18 在 M2 Mac） |
| 端到端（点按钮到看到数字） | < 5s |

## 8. 内存管理

WASM heap 内存有限（通常 2GB 上限），需要：
- 大模型（>500MB ONNX）警告用户
- session.dispose() 在不用时主动调用
- 同时只跑一个 session

```typescript
// src/runners/onnx-web/session.ts
export class SessionManager {
  private current: ort.InferenceSession | null = null;

  async load(graph: NetworkGraph): Promise<ort.InferenceSession> {
    if (this.current) await this.current.release();
    const bytes = await onnxExporter.export(graph);
    this.current = await ort.InferenceSession.create(bytes.files.get("model.onnx")!);
    return this.current;
  }

  dispose() {
    this.current?.release();
    this.current = null;
  }
}
```

## 9. 错误处理

| 错误 | 来源 | 处理 |
|---|---|---|
| `ort.InferenceSession.create` 抛错 | ONNX 文件无效 | 显示"ONNX 导出问题"，建议导出 PyTorch 代码自己跑 |
| 算子不支持（如 GroupNorm 旧版 ort） | 算子覆盖 | 升级 ort 版本 / 标记为 unsupported |
| OOM | WASM heap | 降级到更小 batch / 提示降低输入分辨率 |
| 跑得太慢（>30s） | 模型太大 | 显示警告但仍输出部分结果 |
| WebGPU 初始化失败 | 浏览器 | 自动 fallback 到 WASM |

## 10. UI 集成

```tsx
// src/components/BenchmarkPanel.tsx
import { onnxWebRunner } from "@/runners/onnx-web";
import { useState } from "react";

export function BenchmarkPanel({ graph }: { graph: NetworkGraph }) {
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<RunResult | null>(null);

  const handleBenchmark = async () => {
    setRunning(true);
    try {
      const r = await onnxWebRunner.benchmark(graph, { iterations: 100 });
      setResult(r);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="benchmark-panel">
      <button onClick={handleBenchmark} disabled={running}>
        {running ? "测速中..." : "实测延迟"}
      </button>
      {result && (
        <div>
          <div>P50: {result.latencyMs.p50.toFixed(1)} ms</div>
          <div>P95: {result.latencyMs.p95.toFixed(1)} ms</div>
          <div>Memory: {result.memoryMB.toFixed(1)} MB</div>
          <div>Backend: {result.device.backend}</div>
        </div>
      )}
    </div>
  );
}
```

## 11. 测试

```typescript
// src/runners/onnx-web.test.ts
describe("OnnxWebRunner", () => {
  it("benchmarks simple Conv network", async () => {
    const graph: NetworkGraph = {
      inputShape: [1, 3, 32, 32],
      nodes: [{ type: "Conv2d", params: { in_channels: 3, out_channels: 16, kernel_size: 3 }, ... }],
      edges: [],
    };
    const r = await onnxWebRunner.benchmark(graph, { iterations: 10 });
    expect(r.latencyMs.p50).toBeGreaterThan(0);
    expect(r.errors).toHaveLength(0);
  });

  it("handles ResNet18 from fixture", async () => { ... });

  it("warns when memory exceeds 1GB", async () => { ... });

  it("falls back from WebGPU to WASM gracefully", async () => { ... });

  it("captures intermediate activations", async () => {
    const r = await onnxWebRunner.inferenceWithCapture(graph, {
      captureLayerIds: ["conv1", "relu1"],
    });
    expect(r.intermediateActivations?.size).toBe(2);
  });
});
```

**测试目标**：80%+ 覆盖率 + 5 个真实 fixture 跑通。

## 12. Phase 4 升级路径

Phase 1 只做 WASM backend。Phase 4 需要：

```typescript
// src/runners/onnx-web/deviceInfo.ts (Phase 4 增强)
export async function detectBestBackend(): Promise<"wasm" | "webgpu"> {
  if ("gpu" in navigator) {
    try {
      const adapter = await (navigator as any).gpu.requestAdapter();
      if (adapter) return "webgpu";
    } catch { /* fallback */ }
  }
  return "wasm";
}
```

切换 backend 只需配置 `ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] })`，不需要重写运行逻辑。

## 13. 文件清单（Phase 1 末交付）

- ✅ `src/runners/types.ts`
- ✅ `src/runners/onnx-web/index.ts`
- ✅ `src/runners/onnx-web/session.ts`
- ✅ `src/runners/onnx-web/randomWeights.ts`
- ✅ `src/runners/onnx-web/benchmark.ts`
- ✅ `src/runners/onnx-web/capture.ts`
- ✅ `src/runners/onnx-web/deviceInfo.ts`
- ✅ `src/runners/onnx-web.test.ts`
- ✅ `src/exporters/onnx/index.ts`（必须随 runner 一起完成）
- ✅ `src/components/BenchmarkPanel.tsx`
- ✅ `package.json` 添加 `onnxruntime-web` 依赖
