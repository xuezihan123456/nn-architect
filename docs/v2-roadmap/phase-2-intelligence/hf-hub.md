# Phase 2 — HuggingFace Hub 集成技术设计

> 实现方向 6A：HF Hub 镜像 + 一键导入任意 timm/transformers 模型

## 1. 目标

让用户可以在 NN-Architect 内搜索整个 HuggingFace Hub（百万模型），点击任一模型一键导入成可视化、可编辑的网络。

**用户旅程**：
1. 用户点击"HF Hub"按钮
2. 输入 "resnet" 搜索
3. 列表显示 microsoft/resnet-50 等
4. 点击 → 1-2 秒后画布显示 ResNet50 完整结构

## 2. 关键洞察

HuggingFace 上的模型分两类，处理方式不同：

| 模型类型 | 来源 | 解析策略 |
|---|---|---|
| **timm 模型**（CNN/ViT） | `timm/...` repo | 下载 PyTorch 源码 → 复用 Phase 1 的 `parsers/pytorch` |
| **transformers 模型**（BERT/CLIP） | `microsoft/...` 等 | 下载 `config.json` → 用专用 `hfConfigParser` 解析 |

**核心设计**：HF Hub 模块**不下载权重**（避免几 GB 流量），只下载结构定义文件。

## 3. 模块结构

```
src/parsers/hf-hub/
├── index.ts                    # 主入口
├── api.ts                      # HF Hub REST API 包装
├── searchClient.ts             # 搜索 + 分页 + 缓存
├── timmAdapter.ts              # timm 模型 → pytorch parser
├── configAdapter.ts            # transformers config.json 解析
├── modelTypes.ts               # 已知模型类型识别
└── hf-hub.test.ts

src/components/HubSearch/
├── index.tsx                   # 主组件
├── SearchBar.tsx
├── FilterPanel.tsx             # 任务/参数/下载量过滤
├── ModelCard.tsx               # 单个模型卡片
└── ImportProgress.tsx
```

## 4. HuggingFace Hub API

```typescript
// src/parsers/hf-hub/api.ts
const HF_API_BASE = "https://huggingface.co/api";

export interface HfModelInfo {
  modelId: string;            // "microsoft/resnet-50"
  author: string;
  pipeline_tag?: string;       // "image-classification"
  tags: string[];
  downloads: number;
  likes: number;
  library_name?: string;       // "transformers" | "timm" | "diffusers"
  private: boolean;
}

export async function searchModels(query: string, options: {
  pipeline?: string;           // 任务类型过滤
  library?: string;            // 库过滤
  sort?: "downloads" | "lastModified" | "trending";
  limit?: number;
}): Promise<HfModelInfo[]> {
  const url = new URL(`${HF_API_BASE}/models`);
  url.searchParams.set("search", query);
  if (options.pipeline) url.searchParams.set("pipeline_tag", options.pipeline);
  if (options.library) url.searchParams.set("library", options.library);
  url.searchParams.set("sort", options.sort ?? "downloads");
  url.searchParams.set("limit", String(options.limit ?? 50));

  const res = await fetch(url, { headers: getAuthHeaders() });
  return res.json();
}

export async function getModelFile(modelId: string, filename: string): Promise<string> {
  const url = `https://huggingface.co/${modelId}/resolve/main/${filename}`;
  const res = await fetch(url, { headers: getAuthHeaders() });
  if (!res.ok) throw new Error(`Failed to fetch ${filename}: ${res.status}`);
  return res.text();
}

function getAuthHeaders(): HeadersInit {
  const token = localStorage.getItem("hf-token");
  return token ? { Authorization: `Bearer ${token}` } : {};
}
```

## 5. timm 模型解析（最常见）

```typescript
// src/parsers/hf-hub/timmAdapter.ts
import { pytorchParser } from "@/parsers/pytorch";

export async function parseTimmModel(modelId: string): Promise<ParseResult> {
  // timm 模型的源码通常在 model.py 或 modeling_xxx.py
  const candidateFiles = ["model.py", "modeling.py", "modeling_timm.py"];

  for (const filename of candidateFiles) {
    try {
      const code = await getModelFile(modelId, filename);
      return await pytorchParser.parse(code);
    } catch { /* try next */ }
  }

  // 都没找到 → 用 config.json + 已知 architecture 名映射到内置实现
  const config = JSON.parse(await getModelFile(modelId, "config.json"));
  return generateFromTimmConfig(config);
}

// 已知 timm 架构 → 内置 PyTorch 代码模板
const TIMM_TEMPLATES: Record<string, string> = {
  "resnet18": "...",
  "resnet50": "...",
  "mobilenetv3_small_100": "...",
  "vit_base_patch16_224": "...",
  "efficientnet_b0": "...",
  // ... 50+ 个
};

function generateFromTimmConfig(config: any): ParseResult {
  const arch = config.architecture;
  const template = TIMM_TEMPLATES[arch];
  if (!template) {
    throw new Error(`不支持的 timm 架构: ${arch}`);
  }
  return pytorchParser.parse(template);
}
```

## 6. transformers 模型解析

```typescript
// src/parsers/hf-hub/configAdapter.ts
export interface HfTransformersConfig {
  model_type: string;          // "bert" | "gpt2" | "vit" | "clip" | ...
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  intermediate_size?: number;
  vocab_size?: number;
  max_position_embeddings?: number;
  // ... 各模型差异较大
}

export async function parseTransformersModel(modelId: string): Promise<ParseResult> {
  const configRaw = await getModelFile(modelId, "config.json");
  const config: HfTransformersConfig = JSON.parse(configRaw);

  switch (config.model_type) {
    case "bert":
      return buildBertGraph(config);
    case "vit":
      return buildVitGraph(config);
    case "clip":
      return buildClipGraph(config);
    case "gpt2":
      return buildGpt2Graph(config);
    default:
      throw new Error(`不支持的 transformers model_type: ${config.model_type}`);
  }
}

function buildBertGraph(config: HfTransformersConfig): ParseResult {
  // 根据 num_hidden_layers 重复堆叠 Transformer block
  // 每个 block: LayerNorm → MultiHeadAttention → ResidualAdd → LayerNorm → FFN → ResidualAdd
  const nodes: NetworkNode[] = [];
  const edges: NetworkEdge[] = [];

  // Embedding
  nodes.push(makeNode("Embedding", { vocab_size: config.vocab_size, embed_dim: config.hidden_size }));
  nodes.push(makeNode("PositionalEncoding", { max_len: config.max_position_embeddings }));

  // 重复 num_hidden_layers 次
  for (let i = 0; i < config.num_hidden_layers!; i++) {
    nodes.push(makeNode("LayerNorm", { ... }));
    nodes.push(makeNode("MultiHeadAttention", {
      embed_dim: config.hidden_size,
      num_heads: config.num_attention_heads,
    }));
    nodes.push(makeNode("ResidualAdd", {}));
    // ... FFN
  }

  // Build edges from sequential nodes
  // ...

  return { graph: { nodes, edges, inputShape: [1, 128] }, warnings: [], unsupported: [], metadata: { ... } };
}
```

## 7. UI 设计

```
┌──────────────────────────────────────────────────────────────┐
│  🤗 HuggingFace Hub                                  [×]      │
├──────────────────────────────────────────────────────────────┤
│  🔍 [resnet                        ]  [🔄]                   │
│  Filters: Task▼  Library▼  Sort▼                            │
├──────────────────────────────────────────────────────────────┤
│  ╔════════════════════════════════════════════════════════╗ │
│  ║ microsoft/resnet-50                                    ║ │
│  ║ image-classification · transformers · 25.4M downloads ║ │
│  ║ tags: cv, classification, imagenet                     ║ │
│  ║ [📥 导入] [🔗 HF 页面]                                  ║ │
│  ╠════════════════════════════════════════════════════════╣ │
│  ║ timm/resnet50.a1_in1k                                 ║ │
│  ║ image-classification · timm · 12.1M downloads         ║ │
│  ║ [📥 导入]                                               ║ │
│  ╚════════════════════════════════════════════════════════╝ │
│  ... 显示 50 个                                              │
├──────────────────────────────────────────────────────────────┤
│  导入进度：                                                   │
│  ✓ 已下载 config.json                                        │
│  ✓ 已识别为 transformers/resnet                              │
│  ⏳ 正在构建图...                                             │
└──────────────────────────────────────────────────────────────┘
```

## 8. 缓存策略

HF Hub API 不限速但有礼仪。客户端缓存：

```typescript
// src/parsers/hf-hub/cache.ts
const CACHE_TTL_MS = 24 * 60 * 60 * 1000; // 24h

export class HubCache {
  async get<T>(key: string): Promise<T | null> {
    const raw = await idbGet(key);
    if (!raw) return null;
    if (Date.now() - raw.timestamp > CACHE_TTL_MS) {
      await idbDelete(key);
      return null;
    }
    return raw.value;
  }

  async set<T>(key: string, value: T): Promise<void> {
    await idbSet(key, { value, timestamp: Date.now() });
  }
}

// 用法
const cached = await hubCache.get<HfModelInfo[]>("search:resnet");
if (cached) return cached;
const fresh = await searchModels("resnet", {});
await hubCache.set("search:resnet", fresh);
```

## 9. 错误处理

| 错误 | 来源 | 处理 |
|---|---|---|
| 模型不存在 | HF API 404 | UI 显示"模型未找到" |
| 模型私有 | HF API 401 | 提示用户填 HF token |
| config.json 缺失 | HF 仓库结构异常 | fallback 到 timm 模板 |
| `model_type` 不支持 | 未知 transformers 类型 | 提示"暂不支持该模型类型，请提 issue" |
| 网络超时 | 用户网络 | 重试 + 友好提示 |
| Rate limit (429) | 大量请求 | 退避重试 + 提示登录获 token |

## 10. 测试

```typescript
describe("HF Hub Parser", () => {
  // 用 mock fetch 避免真实网络依赖
  it("searches and lists models", async () => { ... });

  it("imports microsoft/resnet-50 (transformers)", async () => {
    const result = await hfHubParser.parse("microsoft/resnet-50");
    expect(result.graph.nodes.length).toBeGreaterThan(50);
  });

  it("imports timm/resnet50.a1_in1k (timm)", async () => {
    const result = await hfHubParser.parse("timm/resnet50.a1_in1k");
    expect(result.graph.nodes.length).toBeGreaterThan(50);
  });

  it("imports BERT-base", async () => { ... });

  it("imports ViT-base", async () => { ... });

  it("imports CLIP-vit", async () => { ... });

  // 黄金集：50 个常见模型成功率 ≥ 90%
  it("golden 50 models", async () => {
    const models = JSON.parse(await readFixture("hf-top50.json"));
    let success = 0;
    for (const m of models) {
      try {
        await hfHubParser.parse(m.id);
        success++;
      } catch { /* count failure */ }
    }
    expect(success / 50).toBeGreaterThanOrEqual(0.9);
  });
});
```

## 11. 黄金 50 模型清单（节选）

```
# 视觉
microsoft/resnet-50
google/vit-base-patch16-224
facebook/convnext-tiny-224
timm/efficientnet_b0.ra_in1k
timm/mobilenetv3_small_100.lamb_in1k
timm/swin_tiny_patch4_window7_224.ms_in1k

# NLP
bert-base-uncased
roberta-base
distilbert-base-uncased
gpt2
google/flan-t5-base

# 多模态
openai/clip-vit-base-patch32
microsoft/Florence-2-base

# Diffusion
runwayml/stable-diffusion-v1-5  # 仅 unet 部分

# ... 共 50 个
```

## 12. 性能预算

| 操作 | 目标 |
|---|---|
| 搜索（10 个结果） | < 800ms |
| config.json 下载 | < 500ms |
| 解析为 NetworkGraph | < 1s |
| 端到端（点击模型 → 看到图） | < 2s |
| 缓存命中时 | < 200ms |

## 13. 集成 Hook

```typescript
// src/hooks/useHFHub.ts
export function useHFHub() {
  const { handleLoadFromJson } = useNetworkDesigner();
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<HfModelInfo[]>([]);
  const [importing, setImporting] = useState<string | null>(null);

  const search = async (query: string, filters: Filters) => {
    setSearching(true);
    try {
      const results = await searchModels(query, filters);
      setResults(results);
    } finally {
      setSearching(false);
    }
  };

  const importModel = async (modelId: string) => {
    setImporting(modelId);
    try {
      const result = await hfHubParser.parse(modelId);
      handleLoadFromJson({
        nodes: result.graph.nodes,
        edges: result.graph.edges,
        inputShape: result.graph.inputShape,
        metadata: { source: "hf-hub", sourceRef: modelId },
      });
    } finally {
      setImporting(null);
    }
  };

  return { search, importModel, results, searching, importing };
}
```

## 14. 文件清单

- `src/parsers/hf-hub/index.ts`
- `src/parsers/hf-hub/api.ts`
- `src/parsers/hf-hub/searchClient.ts`
- `src/parsers/hf-hub/timmAdapter.ts`
- `src/parsers/hf-hub/configAdapter.ts`
- `src/parsers/hf-hub/modelTypes.ts`
- `src/parsers/hf-hub/cache.ts`
- `src/parsers/hf-hub.test.ts`
- `src/components/HubSearch/index.tsx`
- `src/components/HubSearch/SearchBar.tsx`
- `src/components/HubSearch/FilterPanel.tsx`
- `src/components/HubSearch/ModelCard.tsx`
- `src/components/HubSearch/ImportProgress.tsx`
- `src/hooks/useHFHub.ts`
- `tests/fixtures/hf-top50.json`
