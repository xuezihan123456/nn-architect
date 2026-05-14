# Phase 1 — `parsers/pytorch.ts` 技术设计

## 1. 目标

把"用户粘贴的 PyTorch 源码"转换为 `NetworkGraph`，使其在 NN-Architect 画布中可编辑。

**输入示例**：
```python
import torch.nn as nn

class ResNetBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = F.relu(self.bn1(out))
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        return F.relu(out)
```

**输出**：完整 `NetworkGraph`，包含 5 层（2× Conv2d + 2× BatchNorm2d + 1× ResidualAdd），edges 表达残差连接。

## 2. 实现策略选型（详见 ADR-002）

| 方案 | 优点 | 缺点 | 决策 |
|---|---|---|---|
| **正则匹配** | 简单 | 极脆弱，函数嵌套 / 控制流就废 | ❌ 拒绝 |
| **完整 Python AST**（用 RustPython 或 tree-sitter-python） | 准确 | 包大（500KB+） | ✅ 主要方案 |
| **LLM 解析** | 处理复杂代码强 | 慢 + 不稳定 | ➕ Fallback |

**结论**：主用 `tree-sitter-python` (WASM 编译版本，约 200KB)，遇到 AST 无法识别的模式时降级到 LLM。

## 3. 模块结构

```
src/parsers/
├── types.ts                 # 通用 Parser 接口
├── pytorch/
│   ├── index.ts             # PyTorchParser 主入口
│   ├── ast.ts               # tree-sitter 包装
│   ├── moduleAnalyzer.ts    # 识别 nn.Module class
│   ├── initAnalyzer.ts      # 解析 __init__ 中的 self.xxx = nn.YYY(...)
│   ├── forwardAnalyzer.ts   # 解析 forward(self, x) 控制流
│   ├── layerMapping.ts      # nn.Conv2d → "Conv2d" + 参数映射
│   ├── edgeBuilder.ts       # 从 forward 中推断 edges（残差等）
│   └── unsupported.ts       # 未识别的层处理
└── pytorch.test.ts          # 单元测试
```

## 4. 核心 API

```typescript
// src/parsers/types.ts
export interface ParseWarning {
  line: number;
  message: string;
  severity: "info" | "warn";
}

export interface UnsupportedNode {
  line: number;
  expression: string;       // 原始代码片段
  reason: string;
}

export interface ParseResult {
  graph: NetworkGraph;
  warnings: ParseWarning[];
  unsupported: UnsupportedNode[];
  metadata: {
    moduleName: string;     // 解析出的 class 名（如 "ResNetBlock"）
    sourceLines: number;
    inferredInputShape: Shape | null;
  };
}

export interface Parser {
  name: string;
  fileExtensions: string[];
  canParse: (input: string) => boolean;
  parse: (input: string) => Promise<ParseResult>;
}

// src/parsers/pytorch/index.ts
export const pytorchParser: Parser = {
  name: "PyTorch",
  fileExtensions: [".py"],
  canParse: (input) => /import\s+torch|nn\.Module/.test(input),
  parse: async (input) => { /* 实现见下 */ },
};
```

## 5. 解析流程

```
输入字符串
   │
   ▼
[1] tree-sitter 解析为 AST
   │
   ▼
[2] 找到第一个 class XXX(nn.Module)
   │
   ▼
[3] 解析 __init__ → 收集所有 self.layer_name = nn.YYY(args)
   │   生成"层注册表"：Map<varName, NetworkNode>
   │
   ▼
[4] 解析 forward(self, x) → 追踪每个变量的来源
   │   - x 来自参数
   │   - out = self.conv1(x) 表示数据流 x → conv1
   │   - out += identity 表示 ResidualAdd
   │   - F.relu(out) 表示 ReLU 节点
   │
   ▼
[5] 构建 edges：从数据流图中推导
   │
   ▼
[6] 推断 inputShape（如果 forward 中有 torch.randn 提示，否则用默认 [1,3,224,224]）
   │
   ▼
[7] 调用 shapeCalculator.recalcGraphShapes 验证
   │
   ▼
ParseResult
```

## 6. 层映射表（关键）

```typescript
// src/parsers/pytorch/layerMapping.ts
export const PYTORCH_LAYER_MAP: Record<string, LayerMappingRule> = {
  "nn.Conv2d": {
    layerType: "Conv2d",
    argMap: (args, kwargs) => ({
      in_channels: args[0] ?? kwargs.in_channels,
      out_channels: args[1] ?? kwargs.out_channels,
      kernel_size: args[2] ?? kwargs.kernel_size ?? 3,
      stride: args[3] ?? kwargs.stride ?? 1,
      padding: args[4] ?? kwargs.padding ?? 0,
    }),
  },
  "nn.Linear": {
    layerType: "Linear",
    argMap: (args, kwargs) => ({
      in_features: args[0] ?? kwargs.in_features,
      out_features: args[1] ?? kwargs.out_features,
    }),
  },
  "nn.BatchNorm2d": {
    layerType: "BatchNorm2d",
    argMap: (args, kwargs) => ({
      num_features: args[0] ?? kwargs.num_features,
    }),
  },
  // ... 其余 9 个 v1 层
  // v2 新增：
  "nn.ConvTranspose2d": { layerType: "ConvTranspose2d", argMap: ... },
  "nn.GroupNorm": { layerType: "GroupNorm", argMap: ... },
  "nn.LayerNorm": { layerType: "LayerNorm", argMap: ... },
  "nn.GELU": { layerType: "GELU", argMap: () => ({}) },
  // ...
};
```

## 7. 残差识别（最难的部分）

PyTorch 残差有多种写法：

```python
# 写法 1：显式 += 
out = self.conv(x)
out += identity

# 写法 2：函数式 add
out = torch.add(out, identity)

# 写法 3：Sequential 跳连
return out + self.shortcut(x)
```

**算法**：
1. 在 forward 解析中，跟踪每个变量的"来源节点"
2. 检测加法表达式 `a + b` 或 `a += b`
3. 如果 a 和 b 的来源不同 → 插入 `ResidualAdd` 节点 + 两条 edge

```typescript
// 简化伪代码
function detectResidual(forwardAST: AST): EdgeInfo[] {
  const edges: EdgeInfo[] = [];
  const varSources = new Map<string, string>();  // varName → nodeId

  for (const stmt of forwardAST.body) {
    if (stmt.type === "AugAssign" && stmt.op === "+=") {
      const lhsSource = varSources.get(stmt.target);
      const rhsSource = resolveExpressionSource(stmt.value, varSources);
      if (lhsSource && rhsSource && lhsSource !== rhsSource) {
        const residualNode = createNode("ResidualAdd");
        edges.push({ from: lhsSource, to: residualNode.id });
        edges.push({ from: rhsSource, to: residualNode.id });
        varSources.set(stmt.target, residualNode.id);
      }
    }
    // ... 其余分支
  }

  return edges;
}
```

## 8. 错误处理与降级

| 情况 | 处理 |
|---|---|
| 完全无法解析（语法错误） | 抛出 `ParseError`，UI 显示"代码语法错误" |
| 识别到 nn.XXX 但 v2 不支持 | 加入 `unsupported`，节点显示为灰色"unknown" |
| forward 用了 for 循环动态构建 | warning + 让 LLM 兜底解析 |
| 涉及未知 import | warning + 跳过该层 |
| inputShape 无法推断 | 默认 `[1, 3, 224, 224]` + warning 提示 |

## 9. 性能预算

| 操作 | 目标 |
|---|---|
| 200 行代码解析 | < 200ms |
| 1000 行代码解析 | < 800ms |
| tree-sitter 加载 | < 300ms（首次，可缓存到 IndexedDB） |
| 全链路（解析 + shape 验证） | < 500ms（200 行） |

## 10. 测试矩阵

```typescript
// src/parsers/pytorch.test.ts
describe("PyTorchParser", () => {
  // 基础层
  it("parses single Conv2d", async () => { ... });
  it("parses Linear with kwargs", async () => { ... });
  it("parses Sequential", async () => { ... });

  // 控制流
  it("parses forward with relu", async () => { ... });
  it("parses residual block (+=)", async () => { ... });
  it("parses functional torch.add residual", async () => { ... });

  // 真实模型
  it("parses ResNet18 fully (72 layers)", async () => {
    const code = await readFixture("resnet18.py");
    const result = await pytorchParser.parse(code);
    expect(result.graph.nodes.length).toBe(72);
    expect(result.unsupported.length).toBe(0);
  });

  it("parses MobileNetV3", async () => { ... });
  it("parses ViT-Base", async () => { ... });
  it("parses EfficientNet-B0", async () => { ... });

  // 错误处理
  it("returns warnings for unsupported layers", async () => { ... });
  it("rejects malformed Python", async () => { ... });
});
```

**单元测试覆盖率目标**：90%+
**集成 fixture 覆盖率目标**：timm Top 5 必须 100% 解析

## 11. 已知限制（Phase 1 范围内不解决）

| 限制 | 影响 | 解决计划 |
|---|---|---|
| 不支持 `nn.Sequential(*args)` 展开 | 中 | Phase 1 末一并处理 |
| 不支持动态 for 循环构建 | 低 | Phase 2 加 LLM fallback |
| 不解析 `__init__` 中的条件分支 | 低 | 提示用户简化 |
| 不解析多文件项目 | 中 | Phase 2 提供"项目导入"功能 |
| 不识别自定义层（用户自己写的 class） | 高 | Phase 2 加"展开自定义层"开关 |

## 12. 集成点

```typescript
// src/components/PasteCodeDialog.tsx
import { pytorchParser } from "@/parsers/pytorch";
import { useNetworkDesigner } from "@/hooks/useNetworkDesigner";

export function PasteCodeDialog() {
  const { handleLoadFromJson } = useNetworkDesigner();
  const [code, setCode] = useState("");
  const [warnings, setWarnings] = useState<ParseWarning[]>([]);

  const handleParse = async () => {
    const result = await pytorchParser.parse(code);
    setWarnings(result.warnings);
    handleLoadFromJson({
      nodes: result.graph.nodes,
      edges: result.graph.edges,
      inputShape: result.graph.inputShape,
    });
  };

  return ( /* JSX */ );
}
```

## 13. 文件清单（Phase 1 末交付）

- ✅ `src/parsers/types.ts`（接口定义）
- ✅ `src/parsers/pytorch/index.ts`（主入口）
- ✅ `src/parsers/pytorch/ast.ts`
- ✅ `src/parsers/pytorch/moduleAnalyzer.ts`
- ✅ `src/parsers/pytorch/initAnalyzer.ts`
- ✅ `src/parsers/pytorch/forwardAnalyzer.ts`
- ✅ `src/parsers/pytorch/layerMapping.ts`
- ✅ `src/parsers/pytorch/edgeBuilder.ts`
- ✅ `src/parsers/pytorch/unsupported.ts`
- ✅ `src/parsers/pytorch.test.ts`
- ✅ `src/components/PasteCodeDialog.tsx`
- ✅ `tests/fixtures/resnet18.py` 等 5 个 fixture
