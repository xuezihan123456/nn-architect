# Phase 1：Foundation

> 第 1-4 周 · 建立 `parsers/` + `runners/` 共享基础设施 · 做出杀手级 demo

## 目标

完成两件事：
1. **PyTorch 代码 → NetworkGraph 解析器**（`src/parsers/pytorch.ts`）
2. **浏览器内 ONNX 实测**（`src/runners/onnx-web.ts`）

完成后，用户可以**粘贴 ResNet18 源码 → 自动还原成可视化图 + 一键看到真实浏览器延迟**。

## 子文档

| 文档 | 内容 |
|---|---|
| [parsers-design.md](./parsers-design.md) | PyTorch 解析器完整技术设计：AST 选型、数据流、API、错误处理 |
| [runners-design.md](./runners-design.md) | 浏览器 ONNX runtime 设计：onnxruntime-web 集成、benchmark 方法、性能优化 |
| [acceptance-criteria.md](./acceptance-criteria.md) | Phase 1 验收清单：必须全部勾选才算完成 |

## 时间线

| 周 | 任务 |
|---|---|
| W1 | parser 骨架 + AST 选型 + ADR-002 |
| W1-W2 | parser 实现（覆盖 v1 已有 12 层） |
| W2-W3 | runner 实现 + WASM backend |
| W3 | UI 集成：粘贴框 + 实测延迟显示 |
| W4 | 端到端测试 + timm Top 5 回归 |

## 关键依赖

- 新增 npm 包：`onnxruntime-web` ^1.18.0
- 新增 npm 包：`@babel/parser` 或类似 Python AST 解析方案
- 新增 npm 包：`onnx-proto` 或自己处理 ONNX 序列化

## 验收预演（demo 脚本）

1. 用户打开 NN-Architect
2. 点击 header "粘贴代码"按钮 → 弹出输入框
3. 粘贴 timm 的 `ResNet18` 源码（约 200 行 PyTorch）
4. 点击"解析" → 1.5 秒后右侧画布出现完整网络图（72 节点）
5. 点击"实测延迟" → 3 秒后每层旁边显示 P50/P95 延迟数字
6. 修改某个 Conv 的 out_channels → 实测自动重新跑

如果上面 6 步全部流畅，Phase 1 完成。

## 后置准备（Phase 2 启动条件）

- [ ] parsers 接口稳定，可被 HF Hub 模块调用
- [ ] runner 可以独立 import，不依赖 UI
- [ ] 测试通过率 100%
