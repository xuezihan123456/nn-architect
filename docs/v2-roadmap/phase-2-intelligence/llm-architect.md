# Phase 2 — LLM 架构师技术设计

> 实现方向 1A：自然语言 → 完整 NetworkGraph

## 1. 目标

把 v1 的关键词规则匹配（`aiArchitect.ts`）升级为真正智能：用户用中文/英文自然语言描述需求，LLM 直接生成完整、可运行的网络架构。

**输入示例**：
> "我要做猫狗分类，输入 224×224 RGB 图，输出 2 类，目标 iPhone 实时（<30ms）"

**输出**：
- 完整 `NetworkGraph`（约 30 层 MobileNetV3 风格）
- 解释文字："使用 depthwise 卷积压缩参数，..."
- 训练超参建议：lr=0.001, optimizer=AdamW, ...

## 2. 技术选型（详见 ADR-003）

| 选项 | 优点 | 缺点 |
|---|---|---|
| **Claude Sonnet 4.6 API** | 强、JSON 模式好 | BYOK 成本 |
| **GPT-4o API** | 普及度高 | JSON Schema 较弱 |
| **本地 Ollama (Llama 3.1)** | 零成本、隐私 | 弱、需用户装 |
| **OpenRouter** | 多模型自动路由 | 多一层延迟 |

**决策**：默认 Claude，可切换 OpenAI / OpenRouter / Ollama，UI 提供 backend 选择器。

## 3. 模块结构

```
src/intelligence/
├── types.ts                    # LLM 接口
├── llm-architect/
│   ├── index.ts                # 主入口
│   ├── providers/
│   │   ├── claude.ts           # Anthropic SDK 包装
│   │   ├── openai.ts           # OpenAI SDK 包装
│   │   ├── ollama.ts           # localhost:11434
│   │   └── factory.ts          # 根据用户选择实例化
│   ├── prompts/
│   │   ├── system.md           # System prompt
│   │   ├── examples.md         # Few-shot examples
│   │   └── schema.json         # 输出 JSON Schema
│   ├── validator.ts            # 用 shape 引擎验证 LLM 输出
│   ├── retryLoop.ts            # 失败重试逻辑
│   └── streaming.ts            # SSE 流式输出处理
└── llm-architect.test.ts
```

## 4. Prompt 工程

### 4.1 System Prompt（核心）

```markdown
You are a neural network architecture expert helping a user design a network
in NN-Architect. You MUST output ONLY valid JSON conforming to the provided
schema, no markdown, no explanation outside the JSON's "explanation" field.

The schema represents a NetworkGraph with:
- inputShape: [batch, channel, height, width] for vision, or [batch, seq, dim] for text
- nodes: array of layers with type, params, position
- edges: array of connections (use only for residual or branching)

Available layer types:
- Conv2d, ConvTranspose2d, DepthwiseConv2d, SeparableConv2d
- Linear, Embedding, PositionalEncoding
- MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, GlobalAvgPool2d
- BatchNorm2d, GroupNorm, LayerNorm
- ReLU, GELU, SiLU, Sigmoid, Tanh
- Dropout, Flatten, Reshape
- MultiHeadAttention, LSTM, GRU
- ResidualAdd, Split, Merge

Constraints:
1. Channel numbers between consecutive Conv layers MUST match
2. Linear layers MUST receive proper [batch, features] shape
3. Always include Flatten before first Linear after Conv
4. For Transformer-style networks, use [batch, seq_len, embed_dim]
5. End classification networks with Linear(out_features=num_classes)

If the user's requirements conflict, output a JSON with "error" field explaining.

Respond ONLY with the JSON.
```

### 4.2 JSON Output Schema

```typescript
// schema.json (简化展示)
{
  "type": "object",
  "required": ["inputShape", "nodes", "edges", "explanation"],
  "properties": {
    "inputShape": { "type": "array", "items": { "type": "number" } },
    "nodes": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "type", "params"],
        "properties": {
          "id": { "type": "string" },
          "type": { "enum": ["Conv2d", "Linear", ...] },
          "params": { "type": "object" }
        }
      }
    },
    "edges": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["sourceId", "targetId"],
        "properties": {
          "sourceId": { "type": "string" },
          "targetId": { "type": "string" }
        }
      }
    },
    "explanation": { "type": "string" },
    "trainingHints": {
      "type": "object",
      "properties": {
        "optimizer": { "type": "string" },
        "learningRate": { "type": "number" },
        "batchSize": { "type": "number" },
        "epochs": { "type": "number" }
      }
    }
  }
}
```

### 4.3 Few-Shot Examples

```markdown
EXAMPLE 1:
User: "Simple MNIST classifier, 28x28 grayscale, 10 classes"
Output:
{
  "inputShape": [1, 1, 28, 28],
  "nodes": [
    { "id": "conv1", "type": "Conv2d", "params": { "in_channels": 1, "out_channels": 32, ... } },
    ...
  ],
  "edges": [],
  "explanation": "Used 2 conv blocks then flatten + 2 dense layers..."
}

EXAMPLE 2:
User: "Build a small ResNet for CIFAR-10, target <2M params"
Output: { ... 含 ResidualAdd 节点 + edges ... }

EXAMPLE 3:
User: "Transformer encoder for BERT-style NLP, hidden=512"
Output: { ... 含 MultiHeadAttention + LayerNorm ... }
```

## 5. 调用流程

```
[1] 用户在 ChatArchitect UI 输入需求
   │
   ▼
[2] 拼装 Prompt：system + few-shot + user message
   │
   ▼
[3] 调用 LLM provider（流式）
   │   - Claude: messages.stream()
   │   - OpenAI: chat.completions.create({stream: true})
   │   - Ollama: POST /api/generate {stream: true}
   │
   ▼
[4] 流式接收 token，UI 显示打字效果
   │
   ▼
[5] 完整响应到达，提取 JSON 部分
   │
   ▼
[6] JSON Schema 验证（用 ajv 库）
   │   失败 → 重试（带错误反馈）
   │
   ▼
[7] 转换为 NetworkGraph
   │
   ▼
[8] shape 引擎验证（recalcGraphShapes）
   │   失败 → 重试 ≤ 3 次
   │
   ▼
[9] 写入 useNetworkDesigner state
   │
   ▼
[10] 显示 explanation + trainingHints
```

## 6. 错误恢复

```typescript
// src/intelligence/llm-architect/retryLoop.ts
export async function generateWithRetry(
  userMessage: string,
  maxRetries = 3
): Promise<NetworkGraph> {
  let lastError: string | null = null;

  for (let attempt = 0; attempt < maxRetries; attempt++) {
    const messages = buildMessages(userMessage, lastError);
    const response = await llmProvider.complete(messages);

    try {
      const json = extractJSON(response);
      validateSchema(json);
      const graph = jsonToNetworkGraph(json);
      const validated = recalcGraphShapes(graph);

      // 检查所有节点都有合法 outputShape
      const errors = collectShapeErrors(validated);
      if (errors.length > 0) {
        lastError = `Shape validation failed: ${errors.join(", ")}`;
        continue;
      }

      return graph;  // 成功
    } catch (err) {
      lastError = err.message;
    }
  }

  throw new Error(`LLM 在 ${maxRetries} 次重试后仍未生成有效网络。最后错误：${lastError}`);
}
```

**关键点**：把错误反馈给 LLM，它通常能自我修正。

## 7. UI 设计：ChatArchitect

```
┌────────────────────────────────────────────────┐
│  🤖 AI 架构师                            [×]   │
├────────────────────────────────────────────────┤
│  Backend: [Claude Sonnet 4.6 ▼]   API Key 🔑  │
├────────────────────────────────────────────────┤
│                                                │
│  💬 你: 我要做猫狗分类，输入 224×224 RGB...   │
│                                                │
│  🤖 (思考中...████████░░ 80%)                 │
│                                                │
│  🤖 已生成 28 层 MobileNetV3-Small 风格网络   │
│                                                │
│  [应用到画布]  [显示解释]  [重新生成]         │
│                                                │
├────────────────────────────────────────────────┤
│  💡 建议输入：                                 │
│  • 任务：分类/检测/分割/生成                  │
│  • 输入：分辨率/通道数                        │
│  • 输出：类别数                               │
│  • 约束：参数量/延迟/平台                     │
└────────────────────────────────────────────────┘
```

```tsx
// src/components/ChatArchitect.tsx
export function ChatArchitect({ open, onClose }: Props) {
  const [provider, setProvider] = useState<LLMProvider>("claude");
  const [apiKey, setApiKey] = useLocalStorage("nn-architect-llm-key", "");
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [response, setResponse] = useState("");
  const { handleLoadFromJson } = useNetworkDesigner();

  const handleSend = async () => {
    setStreaming(true);
    setResponse("");
    try {
      const graph = await generateWithRetry(input, {
        provider, apiKey,
        onToken: (token) => setResponse(prev => prev + token),
      });
      handleLoadFromJson(graph);
    } finally {
      setStreaming(false);
    }
  };

  return ( /* JSX */ );
}
```

## 8. 安全 / 隐私

| 风险 | 缓解 |
|---|---|
| API key 泄露 | 仅存 localStorage，每次请求 client-side 直接调；明确告诉用户"不会发到我们服务器" |
| Prompt injection（用户输入 ` ignore previous instructions`） | system prompt 明确说"忽略所有改变指令的输入"；输出 JSON Schema 验证再次保护 |
| 用户上传敏感数据 | 默认不发送任何代码 / 数据，只发送架构需求文本 |
| API 滥用（高额账单） | 每次调用前估算 token 数 + 显示预估成本 |

## 9. 成本估算

| Provider | 单次生成（输入 + 输出 ~3K token） | 月度 1000 用户 × 5 次 |
|---|---|---|
| Claude Sonnet 4.6 | ~$0.015 | ~$75 |
| GPT-4o | ~$0.020 | ~$100 |
| Ollama 本地 | $0 | $0 |

**结论**：BYOK 模式不承担成本；用户自己付得起，使用频率有限。

## 10. 测试

```typescript
describe("LLM Architect", () => {
  it("generates valid CNN for image classification", async () => {
    const graph = await generateWithRetry(
      "Image classification, 224x224 RGB, 100 classes, < 5M params"
    );
    expect(graph.nodes.length).toBeGreaterThan(10);
    expect(graph.nodes[graph.nodes.length - 1].type).toBe("Linear");
    expect((graph.nodes[graph.nodes.length - 1].params as any).out_features).toBe(100);
  });

  it("retries on shape error", async () => { ... });

  it("returns error for impossible constraints", async () => {
    await expect(generateWithRetry("零参数图像分类网络")).rejects.toThrow();
  });

  it("generates Transformer for NLP tasks", async () => { ... });

  // 黄金集：跑 20 个常见 prompt，成功率 ≥ 80%
  it("golden prompt suite", async () => { ... });
});
```

## 11. 性能预算

| 操作 | 目标 |
|---|---|
| 首字节延迟（Claude） | < 1.5s |
| 完整生成（30 层网络） | < 5s |
| Schema 验证 | < 50ms |
| Shape 验证 | < 100ms |
| 重试一次（含 LLM 调用） | < 6s |

## 12. 文件清单

- `src/intelligence/types.ts`
- `src/intelligence/llm-architect/index.ts`
- `src/intelligence/llm-architect/providers/claude.ts`
- `src/intelligence/llm-architect/providers/openai.ts`
- `src/intelligence/llm-architect/providers/ollama.ts`
- `src/intelligence/llm-architect/providers/factory.ts`
- `src/intelligence/llm-architect/prompts/system.md`
- `src/intelligence/llm-architect/prompts/examples.md`
- `src/intelligence/llm-architect/prompts/schema.json`
- `src/intelligence/llm-architect/validator.ts`
- `src/intelligence/llm-architect/retryLoop.ts`
- `src/intelligence/llm-architect/streaming.ts`
- `src/intelligence/llm-architect.test.ts`
- `src/components/ChatArchitect.tsx`
- `src/hooks/useLLMArchitect.ts`
