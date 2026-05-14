# 02 — 技术架构总览

## 1. 架构原则

1. **NetworkGraph 即真相之源**：所有功能都以 `NetworkGraph` 为核心数据模型，输入/输出/中间状态全部围绕它
2. **基础设施优先**：先建 `parsers/` `runners/` `exporters/` 三个共享模块，再做 UI 功能
3. **单向数据流**：用户操作 → reducer → state → UI；副作用（运行模型、调用 LLM）走 hook
4. **渐进增强**：核心功能不依赖任何外部服务（LLM/HF Hub/WebGPU 都是可选增强）
5. **可测试优先**：纯函数尽量脱离 React，UI 仅做渲染

## 2. 整体架构图

```
┌────────────────────────────────────────────────────────────────────┐
│                          UI Layer (React)                          │
│  ┌─────────────┐ ┌──────────────────┐ ┌──────────┐ ┌──────────────┐│
│  │ ListCanvas  │ │ NetworkVisualizer│ │TensorCube│ │ChatArchitect ││
│  └─────────────┘ └──────────────────┘ └──────────┘ └──────────────┘│
│  ┌─────────────┐ ┌──────────────────┐ ┌──────────┐ ┌──────────────┐│
│  │ParamsEditor │ │ CodePreview      │ │FeatureMap│ │ ParetoChart  ││
│  └─────────────┘ └──────────────────┘ └──────────┘ └──────────────┘│
└────────────────────────────┬───────────────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────────┐
│                    State / Hooks Layer                             │
│  useNetworkDesigner   useRunner   useLLMArchitect   useHFHub       │
└────────────────────────────┬───────────────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────────┐
│              Domain / Pure Logic Layer                             │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ NetworkGraph  +  shapeCalculator  +  complexityCalculator    │  │
│  │ networkDiagnostics  +  serializer  +  history                │  │
│  └──────────────────────────────────────────────────────────────┘  │
└────────────────────────────┬───────────────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────────┐
│                Shared Infrastructure (v2 新增)                     │
│  ┌───────────────┐ ┌───────────────┐ ┌─────────────────────────┐   │
│  │   parsers/    │ │   runners/    │ │      exporters/         │   │
│  │  PyTorch解析  │ │ ONNX/WebGPU   │ │  PyTorch/TF/JAX/CoreML  │   │
│  │  ONNX解析     │ │  跑模型/Bench │ │  TFLite/TensorRT        │   │
│  │  HF模型反推   │ │  Feature Map  │ │                         │   │
│  └───────────────┘ └───────────────┘ └─────────────────────────┘   │
└────────────────────────────┬───────────────────────────────────────┘
                             │
┌────────────────────────────▼───────────────────────────────────────┐
│              External Services (可选)                              │
│  Claude API   Ollama    HuggingFace Hub    onnxruntime-web         │
│  (方向 1A)    (方向 1A)  (方向 6A)          (方向 3A)              │
└────────────────────────────────────────────────────────────────────┘
```

## 3. 共享基础设施详细设计

### 3.1 `src/parsers/`

**职责**：把"非 NetworkGraph 表示"的网络 → `NetworkGraph`。

```typescript
// src/parsers/types.ts
export interface ParseResult {
  graph: NetworkGraph;
  warnings: ParseWarning[];
  unsupported: UnsupportedNode[];
}

export interface Parser {
  name: string;
  canParse: (input: string) => boolean;
  parse: (input: string) => Promise<ParseResult>;
}

// src/parsers/index.ts
export const parsers = {
  pytorch: pytorchParser,    // Phase 1
  onnx: onnxParser,          // Phase 2
  hfHub: hfHubParser,        // Phase 2
  keras: kerasParser,        // Phase 4
};
```

**Phase 1 目标**：`pytorch` 解析器达到 95% timm 模型可用。

### 3.2 `src/runners/`

**职责**：在浏览器里跑模型，输出延迟 + 中间激活。

```typescript
// src/runners/types.ts
export interface RunResult {
  latencyMs: { p50: number; p95: number; p99: number };
  memoryMB: number;
  intermediateActivations?: Map<string, Float32Array>;
  errors: string[];
}

export interface Runner {
  backend: "wasm" | "webgpu" | "webnn";
  isAvailable: () => Promise<boolean>;
  warmup: (graph: NetworkGraph, weights?: ModelWeights) => Promise<void>;
  benchmark: (graph: NetworkGraph, iterations?: number) => Promise<RunResult>;
  inferenceWithCapture: (
    graph: NetworkGraph,
    input: Float32Array,
    captureLayers: string[]
  ) => Promise<RunResult>;
}
```

**Phase 1 目标**：WASM backend 可用，跑通 ResNet18 + MobileNet。

### 3.3 `src/exporters/`

**职责**：把 `NetworkGraph` 导出为各种格式。

```typescript
// src/exporters/types.ts
export type ExportTarget =
  | "pytorch" | "tensorflow" | "jax"
  | "onnx" | "coreml" | "tflite" | "tensorrt"
  | "webgpu-shader";

export interface Exporter {
  target: ExportTarget;
  fileExtension: string;
  export: (graph: NetworkGraph, options?: ExportOptions) => Promise<ExportArtifact>;
}

export interface ExportArtifact {
  files: Map<string, string | Uint8Array>;
  instructions: string;  // 部署/使用说明
}
```

**v1 已有**：PyTorch + TF。**Phase 4 目标**：JAX + CoreML + TFLite + WebGPU shader。

## 4. 数据模型扩展

### 4.1 `NetworkGraph` 兼容性

v2 不破坏 v1 的 `NetworkGraph`，仅做**可选字段**扩展：

```typescript
export interface NetworkGraph {
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  inputShape: Shape;

  // v2 新增（可选）
  metadata?: GraphMetadata;
  weights?: ModelWeights;
  benchmarks?: BenchmarkRecord[];
}

export interface GraphMetadata {
  source?: "manual" | "parsed" | "llm" | "hf-hub";
  sourceRef?: string;          // HF model id 或文件路径
  parentArchitecture?: string;  // 用于血缘（方向 1C）
  tags?: string[];
  createdAt?: number;
  modifiedAt?: number;
}

export interface ModelWeights {
  format: "onnx" | "safetensors";
  data?: Uint8Array;            // 内联（小模型）
  url?: string;                 // 外链（大模型）
  shaSum: string;
}

export interface BenchmarkRecord {
  device: string;               // "browser-wasm" | "browser-webgpu" | "iPhone-15-Pro"
  latencyMs: { p50: number; p95: number };
  measuredAt: number;
}
```

### 4.2 新增层类型（v2 扩展）

为支持 HF Hub 主流模型，至少新增：

```typescript
export type LayerType =
  | "Conv2d" | "Linear" | "MaxPool2d"          // v1
  | "AdaptiveAvgPool2d" | "BatchNorm2d"        // v1
  | "Flatten" | "Reshape" | "MultiHeadAttention" // v1
  | "ReLU" | "Dropout" | "Split" | "Merge"     // v1
  // v2 新增
  | "ConvTranspose2d" | "GroupNorm" | "LayerNorm"
  | "GELU" | "SiLU" | "Sigmoid" | "Tanh"
  | "AvgPool2d" | "GlobalAvgPool2d"
  | "Embedding" | "PositionalEncoding"
  | "LSTM" | "GRU" | "RNN"
  | "Conv1d" | "ConvTranspose1d"
  | "DepthwiseConv2d" | "SeparableConv2d"
  | "ResidualAdd";
```

每新增一个层都要扩展：
- `types/index.ts`：参数接口
- `data/layerConfigs.ts`：默认参数
- `utils/shapeCalculator.ts`：shape 公式
- `utils/complexityCalculator.ts`：FLOPs/参数计算
- `utils/codeGenerator.ts` + `codeGeneratorTf.ts`：代码生成
- 测试用例

## 5. 模块依赖图

```
exporters/  ──┐
              ├─→  shapeCalculator + types  (核心)
parsers/    ──┘

runners/    ──→  exporters/onnx (必须先导出才能跑) + types

UI Hooks    ──→  parsers/ + runners/ + exporters/ + 核心
```

**关键约束**：
- `parsers/` 不依赖 `runners/`（解析不需要跑）
- `runners/` 依赖 `exporters/onnx`
- `exporters/` 不依赖 UI

## 6. 性能预算

| 操作 | 目标延迟 | 备注 |
|---|---|---|
| 单层参数变更 → shape 重算 | < 5ms | 已达标 |
| 50 层网络 shape 重算 | < 20ms | 已达标 |
| PyTorch 代码 → NetworkGraph | < 200ms | Phase 1 目标 |
| ResNet18 浏览器实测（100 iter） | < 3s | Phase 1 目标 |
| 3D 张量立方体首屏 | < 800ms | Phase 3 目标 |
| LLM 架构生成（首字节） | < 1.5s | Phase 2 目标 |
| HF Hub 搜索 + 解析 | < 2s | Phase 2 目标 |

## 7. 安全 / 隐私考量

| 风险 | 缓解 |
|---|---|
| 用户粘贴的 PyTorch 代码包含恶意 import | 解析器**不执行代码**，仅静态分析 AST |
| LLM API key 泄露 | key 仅存浏览器 localStorage，永不发到自己服务器 |
| HF Hub 模型权重含恶意 ONNX | 用 `safetensors` 优先；`.bin` / `.pt` 警告用户 |
| 大模型权重撑爆内存 | 解析器只读结构（`config.json`），不强制下载权重 |
| WebGPU shader 漏洞 | 使用 onnxruntime-web 官方编译，不自己写 shader |

## 8. 兼容性矩阵

| 浏览器 | WASM | WebGPU | WebGL | BroadcastChannel |
|---|---|---|---|---|
| Chrome 113+ | ✅ | ✅ | ✅ | ✅ |
| Edge 113+ | ✅ | ✅ | ✅ | ✅ |
| Firefox 121+ | ✅ | ⚠️ flag | ✅ | ✅ |
| Safari 16.4+ | ✅ | ⚠️ 17+ | ✅ | ✅ |

**兼容策略**：默认 WASM，能力检测后升级到 WebGPU。

## 9. 测试架构

```
tests/
├── unit/             # 已有：shape/complexity/parser
├── integration/      # 新增：parser → runner → exporter 链路
├── e2e/              # 新增：Playwright 跑 UI
└── fixtures/         # 新增：HF Hub 上下载的真实模型
    ├── resnet18.py
    ├── mobilenet_v3.py
    └── vit_base.py
```

**测试金字塔**：单元测试 70% / 集成 20% / E2E 10%。

## 10. 部署架构（不变）

v2 不引入服务器，依然是纯前端 + 可选 Electron 打包。LLM 调用走用户自己的 API key（浏览器直接请求 api.anthropic.com）。

唯一例外：**方向 7B 端侧编译**需要后端调用 CoreML / TFLite 的命令行工具。这部分可以：
- 选项 A：让用户本地装 Python + 调用一个命令行包（推荐）
- 选项 B：对接云端编译服务（如 Modal）
