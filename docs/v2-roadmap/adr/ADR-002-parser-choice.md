# ADR-002：PyTorch 解析器实现策略

- **状态**：Accepted
- **日期**：2026-05-10
- **决策者**：架构组 + Phase 1 工程负责人

## 上下文

Phase 1 必须实现"粘贴 PyTorch 代码 → NetworkGraph"。这是杀手级功能，但实现策略有多种选择，每种都有显著权衡。

## 备选方案

### A. 正则匹配（v1 关键词版的延伸）
```typescript
const match = code.match(/nn\.Conv2d\((\d+),\s*(\d+),\s*kernel_size=(\d+).../);
```

**优点**：实现极快，零依赖。
**缺点**：
- 处理嵌套调用就废（`nn.Conv2d(in_channels=Conv1.out_channels, ...)`）
- 不能处理 `for` 循环动态构建
- 不能识别残差结构
- 处理换行 / 注释 / 字符串很脆弱

### B. 完整 Python AST（tree-sitter-python WASM）
**优点**：
- 准确解析任何合法 Python
- 能识别函数嵌套、控制流、变量绑定
- 浏览器内可用（WASM 编译版）
- 包大小可接受（~200KB gzipped）

**缺点**：
- 学习曲线（tree-sitter API）
- 加载时间（首次约 300ms）
- 仍需自己写"AST → NetworkGraph"映射逻辑

### C. LLM 解析（Phase 2 才有）
**优点**：
- 复杂代码（动态构建、自定义 class）能搞定
- 不用维护映射表

**缺点**：
- 慢（首字节 1.5s+）
- 不稳定（同样输入可能不同输出）
- 成本（每次都调 API）
- 隐私（用户代码上传到 LLM 服务商）

### D. 调用真实 Python（pyodide 在浏览器跑 PyTorch）
**优点**：
- 100% 准确（直接 import）
- 能拿到模型结构 introspection

**缺点**：
- pyodide + pytorch 包总大小 ~500MB（不可接受）
- 启动时间 30s+
- 拒绝原因：根本不可行

## 决策

**主方案：B（tree-sitter-python AST）**
**Fallback：C（LLM）** — 仅 Phase 2 之后启用

具体策略：
1. 默认所有解析走 tree-sitter
2. 解析失败（识别到无法处理的模式）→ 标记 `unsupported`，UI 提示
3. Phase 2 起，UI 提供"用 AI 解析"按钮，对 unsupported 部分调 LLM

## 实现细节

### tree-sitter-python 集成

```typescript
// src/parsers/pytorch/ast.ts
import Parser from "web-tree-sitter";

let parser: Parser | null = null;

export async function getParser(): Promise<Parser> {
  if (parser) return parser;
  await Parser.init();
  parser = new Parser();
  const Python = await Parser.Language.load("/wasm/tree-sitter-python.wasm");
  parser.setLanguage(Python);
  return parser;
}

export async function parseCode(code: string) {
  const p = await getParser();
  return p.parse(code);
}
```

### 解析路径

```
PyTorch 源码 (string)
   │
   ▼
[1] tree-sitter parse → AST
   │
   ▼
[2] 找 class 定义（继承 nn.Module）
   │
   ▼
[3] 解析 __init__：识别 self.xxx = nn.YYY(args)
   │   构建 LayerRegistry: Map<varName, NodeStub>
   │
   ▼
[4] 解析 forward(self, x)：跟踪每个变量的来源
   │   x → "input"
   │   out = self.conv1(x) → out 来自 conv1 节点
   │   out += identity → 创建 ResidualAdd 节点
   │
   ▼
[5] 输出 NetworkGraph + warnings
```

### 不解析的部分（Phase 1 内）

明确不处理（标记 unsupported）：
- 多文件项目
- 自定义 class（非 nn.Module 的复杂子类）
- 用 `getattr` / `setattr` 动态构建
- `forward` 中的 if/else 分支
- 装饰器修改的 layer

这些用 LLM fallback。

## 后果

### 正面
- Phase 1 末可达到 timm Top 5 100% 解析
- 性能可接受（200 行代码 < 200ms）
- 不依赖外部服务（隐私好）

### 负面
- 学习成本：工程师要熟悉 tree-sitter 语法
- 维护成本：每加一个新层都要扩展映射表

### 缓解
- 写一份 `parsers/pytorch/CONTRIBUTING.md` 解释如何添加新层
- 单元测试覆盖所有支持的层类型
- CI 跑 timm Top 5 fixture 阻塞合并

## 复审

Phase 1 末必复审：
- 实际解析成功率是否达到目标？
- tree-sitter 包大小是否可接受？
- 用户反馈中"无法解析"的比例多高？
- 是否需要提前启用 LLM fallback？
