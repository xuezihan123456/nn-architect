# Phase 4 — WebGPU 推理技术设计

> 实现方向 7C：让浏览器用 GPU 直接跑模型

## 1. 目标

把 Phase 1 的 WASM backend 升级为 WebGPU，实现：
- ResNet18 延迟从 100ms（WASM）降到 < 25ms（WebGPU）
- ViT-Base 从不可用变为可用
- 大模型（StableDiffusion UNet 等）变成可演示

## 2. 技术栈

| 选项 | 优点 | 缺点 | 决策 |
|---|---|---|---|
| **onnxruntime-web WebGPU EP** | 复用 Phase 1 代码 | 早期阶段算子覆盖不全 | ✅ 主方案 |
| **transformers.js** | 内置 WebGPU + 量化 | 仅适合 transformers 生态 | ➕ 备选 |
| **WebLLM (MLC)** | LLM 优化好 | 太专 | ❌ |
| **手写 WGSL shader** | 极致性能 | 工程量巨大 | ❌ 不做 |

**结论**：用 onnxruntime-web 的 WebGPU EP，保持与 Phase 1 同一代码路径。

## 3. 改动范围

```
src/runners/onnx-web/
├── deviceInfo.ts        # ★ 检测 WebGPU 能力
├── session.ts           # ★ 改为支持 multi-backend
├── benchmarkComparator.ts  # 新增：WASM vs WebGPU 对比
└── ...
```

主要改动是 `InferenceSession` 创建时的 `executionProviders` 选项：

```typescript
// 之前（Phase 1）
const session = await ort.InferenceSession.create(bytes, {
  executionProviders: ['wasm'],
});

// 现在（Phase 4）
const backend = await detectBestBackend();
const session = await ort.InferenceSession.create(bytes, {
  executionProviders: backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
  graphOptimizationLevel: 'all',
});
```

## 4. 能力检测

```typescript
// src/runners/onnx-web/deviceInfo.ts (Phase 4 增强)
export async function detectWebGPUCapability(): Promise<{
  available: boolean;
  adapter?: string;
  features: string[];
  limits: GPUSupportedLimits | null;
}> {
  if (!("gpu" in navigator)) {
    return { available: false, features: [] };
  }

  try {
    const adapter = await (navigator as any).gpu.requestAdapter();
    if (!adapter) return { available: false, features: [] };

    const info = await adapter.requestAdapterInfo();
    const features = Array.from(adapter.features as Set<string>);

    return {
      available: true,
      adapter: info.description ?? info.vendor ?? "unknown",
      features,
      limits: adapter.limits,
    };
  } catch (err) {
    return { available: false, features: [] };
  }
}
```

## 5. Backend 自动切换

```typescript
// src/runners/onnx-web/session.ts
export class MultiBackendSessionManager {
  private cache = new Map<string, ort.InferenceSession>();

  async create(graph: NetworkGraph, preferredBackend?: "wasm" | "webgpu"): Promise<{
    session: ort.InferenceSession;
    actualBackend: string;
    warnings: string[];
  }> {
    const cacheKey = `${graphHash(graph)}_${preferredBackend ?? "auto"}`;
    if (this.cache.has(cacheKey)) {
      return { session: this.cache.get(cacheKey)!, actualBackend: preferredBackend!, warnings: [] };
    }

    const bytes = await onnxExporter.export(graph);
    const warnings: string[] = [];

    let executionProviders: string[];
    if (preferredBackend === "webgpu") {
      executionProviders = ["webgpu", "wasm"];
    } else if (preferredBackend === "wasm") {
      executionProviders = ["wasm"];
    } else {
      // auto
      const cap = await detectWebGPUCapability();
      executionProviders = cap.available ? ["webgpu", "wasm"] : ["wasm"];
    }

    let session: ort.InferenceSession;
    let actualBackend = executionProviders[0];

    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders });
    } catch (err) {
      // WebGPU 失败 → 强制降级 WASM
      if (executionProviders[0] === "webgpu") {
        warnings.push(`WebGPU 加载失败，已降级到 WASM: ${err.message}`);
        session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
        actualBackend = "wasm";
      } else {
        throw err;
      }
    }

    this.cache.set(cacheKey, session);
    return { session, actualBackend, warnings };
  }
}
```

## 6. 算子兼容性矩阵

WebGPU EP 不支持所有 ONNX 算子。维护一个矩阵：

```typescript
// src/runners/onnx-web/opSupport.ts
export const WEBGPU_OP_SUPPORT: Record<string, "full" | "partial" | "missing"> = {
  Conv: "full",
  Gemm: "full",
  Add: "full",
  Mul: "full",
  Relu: "full",
  Sigmoid: "full",
  Tanh: "full",
  MaxPool: "full",
  AveragePool: "full",
  GlobalAveragePool: "full",
  Reshape: "full",
  Flatten: "full",
  BatchNormalization: "full",
  LayerNormalization: "full",
  GroupNormalization: "partial",   // 早期版本不全
  MultiHeadAttention: "partial",   // 取决于 ort 版本
  ConvTranspose: "full",
  Gelu: "full",
  Erf: "full",
  // ... 其余 100+ 算子
};

export function canUseWebGPU(graph: NetworkGraph): {
  canUse: boolean;
  unsupportedOps: string[];
} {
  const unsupportedOps: string[] = [];
  for (const node of graph.nodes) {
    const onnxOp = mapLayerToOnnxOp(node.type);
    if (WEBGPU_OP_SUPPORT[onnxOp] === "missing") {
      unsupportedOps.push(onnxOp);
    }
  }
  return { canUse: unsupportedOps.length === 0, unsupportedOps };
}
```

## 7. 性能对比 UI

让用户看到加速比是个吸引点：

```tsx
// src/components/BackendComparator.tsx
export function BackendComparator({ graph }: { graph: NetworkGraph }) {
  const [results, setResults] = useState<{
    wasm: RunResult | null;
    webgpu: RunResult | null;
  }>({ wasm: null, webgpu: null });

  const compare = async () => {
    const wasm = await onnxWebRunner.benchmark(graph, { backend: "wasm" });
    setResults(r => ({ ...r, wasm }));

    const webgpu = await onnxWebRunner.benchmark(graph, { backend: "webgpu" });
    setResults(r => ({ ...r, webgpu }));
  };

  const speedup = results.wasm && results.webgpu
    ? results.wasm.latencyMs.p50 / results.webgpu.latencyMs.p50
    : 0;

  return (
    <div>
      <button onClick={compare}>Backend 对比</button>
      {results.wasm && <div>WASM: {results.wasm.latencyMs.p50.toFixed(1)} ms</div>}
      {results.webgpu && <div>WebGPU: {results.webgpu.latencyMs.p50.toFixed(1)} ms</div>}
      {speedup > 0 && <div className="speedup">加速比: {speedup.toFixed(1)}x</div>}
    </div>
  );
}
```

## 8. 内存管理

WebGPU 用显存，WASM 用主内存。需要分别管理：

```typescript
// 对每种 backend 限制不同
const MEMORY_LIMITS = {
  wasm: { maxMB: 1500 },      // WASM heap 上限约 2GB
  webgpu: { maxMB: 4000 },    // 集成显卡通常 4-8GB
};
```

## 9. 性能预算

| 模型 | WASM | WebGPU | 加速比 |
|---|---|---|---|
| ResNet18 (1×3×224×224) | 100ms | < 25ms | > 4x |
| MobileNetV3 | 60ms | < 18ms | > 3x |
| ViT-Base/16 | 800ms | < 200ms | > 4x |
| Stable Diffusion UNet (1 step) | 45s | < 10s | > 4.5x |

测试设备：M2 MacBook Air，Chrome 120。

## 10. 错误处理

| 错误 | 处理 |
|---|---|
| WebGPU 不可用（旧浏览器） | 自动 fallback 到 WASM，显示提示 |
| Adapter 请求失败（独显未启用） | fallback + 提示用户检查 GPU 驱动 |
| 某算子不支持 | 显示具体算子名 + 提示用 WASM |
| GPU OOM（显存不足） | 提示降低 batch size |
| WebGPU 初始化超时 | 5s 超时后 fallback |

## 11. 测试

```typescript
describe("WebGPU Runtime", () => {
  beforeAll(async () => {
    const cap = await detectWebGPUCapability();
    if (!cap.available) {
      console.warn("Skipping WebGPU tests - not supported");
    }
  });

  it("creates session with WebGPU backend", async () => { ... });

  it("falls back to WASM when WebGPU fails", async () => { ... });

  it("ResNet18 on WebGPU is faster than WASM", async () => {
    const wasm = await onnxWebRunner.benchmark(graph, { backend: "wasm" });
    const webgpu = await onnxWebRunner.benchmark(graph, { backend: "webgpu" });
    expect(webgpu.latencyMs.p50).toBeLessThan(wasm.latencyMs.p50 * 0.5);
  });

  it("detects unsupported ops correctly", () => { ... });
});
```

## 12. 文件清单

- 改 `src/runners/onnx-web/deviceInfo.ts`（增强）
- 改 `src/runners/onnx-web/session.ts`（multi-backend）
- 新 `src/runners/onnx-web/opSupport.ts`
- 新 `src/runners/onnx-web/benchmarkComparator.ts`
- 新 `src/components/BackendComparator.tsx`
- 改 `src/runners/onnx-web.test.ts`（添加 WebGPU 测试）
