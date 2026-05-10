# Phase 2：Intelligence

> 第 5-8 周 · LLM 架构师 + HuggingFace Hub 集成

## 目标

让"输入"从"拖拽 / 粘贴代码"扩展到"自然语言 + 模型库一键导入"，覆盖方向 1A + 方向 6A。

完成后：
1. 用户输入"我要做猫狗分类，输入 224×224，输出 2 类，参数 < 5M" → LLM 生成完整网络
2. 用户搜索 HF Hub 关键词"resnet" → 一键导入任意 timm 模型

## 子文档

| 文档 | 内容 |
|---|---|
| [llm-architect.md](./llm-architect.md) | LLM 架构师：API 选型、Prompt 设计、JSON Schema、错误恢复 |
| [hf-hub.md](./hf-hub.md) | HuggingFace Hub 集成：搜索、解析、权重处理 |
| [acceptance-criteria.md](./acceptance-criteria.md) | Phase 2 验收清单 |

## 时间线

| 周 | 任务 |
|---|---|
| W5 | LLM 选型 + Prompt 模板 + JSON Schema 设计（ADR-003） |
| W5-W6 | `useLLMArchitect` Hook + ChatArchitect UI |
| W6-W7 | HF Hub API 集成 + 搜索/筛选 UI |
| W7-W8 | timm Top 50 模型回归测试 + bug fix |

## 关键依赖

- Phase 1 的 `parsers/pytorch`（HF Hub 复用）
- 新增依赖：`@anthropic-ai/sdk` 或自己用 fetch
- 新增依赖：HuggingFace Hub API（无 SDK，REST 直接调）

## 验收预演

### Demo A：LLM 架构师
1. 打开 NN-Architect
2. 点击 header "AI 架构师"按钮
3. 输入框输入："我要做猫狗分类，输入 224×224，输出 2 类，目标 iPhone 部署"
4. 4 秒后画布显示完整网络（约 30 层 MobileNet 风格）
5. 右上角实测延迟显示 23ms（iPhone 预测）

### Demo B：HF Hub 一键导入
1. 点击 header "HF Hub"按钮
2. 搜索框输入 "resnet"
3. 列表显示 50 个匹配模型
4. 点击 `microsoft/resnet-50` → 1.5 秒后导入完成
5. 切换到代码视图 → 看到完整 PyTorch 代码
6. 点击"实测" → 看到延迟数字

## 关键设计决策

- **LLM 不直接生成 Python 代码**，而是输出受 Schema 约束的 JSON（NetworkGraph 结构）
- **shape 引擎是裁判**，LLM 输出必须通过 shape 验证才接收
- **失败重试 ≤ 3 次**，每次把错误反馈给 LLM
- **HF Hub 优先用 `config.json`**（结构）而非权重（避免下载几 GB 的 .bin）
- **API key 仅存 localStorage**，加密提示用户

## Phase 3 启动条件

- [ ] LLM 架构师在合理输入下成功率 ≥ 80%
- [ ] HF Hub Top 50 模型导入成功率 ≥ 90%
- [ ] 用户体验流畅（首字节 < 1.5s）
- [ ] 公开 Beta 收集到 ≥ 100 用户反馈
