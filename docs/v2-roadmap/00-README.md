# NN-Architect v2 Roadmap

> 从"可视化神经网络架构设计器"到"AI 驱动的可视化架构 IDE + 实时基准 + 模型生态"

本目录包含 NN-Architect 2.0 全部技术设计与规划文档。

---

## 文档导航

### 顶层规划（必读）

| 文档 | 内容 | 阅读对象 |
|---|---|---|
| [01-vision.md](./01-vision.md) | 产品愿景 + 五方向战略 + 价值主张 | 所有人 |
| [02-architecture.md](./02-architecture.md) | 技术架构总览 + 共享基础设施 + 数据模型 | 工程师 |
| [03-roadmap.md](./03-roadmap.md) | 4 个 Phase 时间线 + 里程碑 + 风险 + 测试策略 | PM + 工程师 |

### Phase 详细技术设计

| Phase | 时间 | 主要功能 | 文档 |
|---|---|---|---|
| **Phase 1: Foundation** | 第 1-4 周 | PyTorch 解析器 + 浏览器实测 | [phase-1-foundation/](./phase-1-foundation/) |
| **Phase 2: Intelligence** | 第 5-8 周 | LLM 架构师 + HuggingFace Hub | [phase-2-intelligence/](./phase-2-intelligence/) |
| **Phase 3: Visualization** | 第 9-14 周 | 3D 张量 + Feature Map + Pareto | [phase-3-visualization/](./phase-3-visualization/) |
| **Phase 4: Ecosystem** | 第 15-22 周 | WebGPU + 端侧部署 + 社区 | [phase-4-ecosystem/](./phase-4-ecosystem/) |

### 架构决策记录 (ADR)

| 编号 | 主题 | 文档 |
|---|---|---|
| ADR-001 | 共享基础设施分层（parsers / runners / exporters） | [adr/ADR-001-shared-infra.md](./adr/ADR-001-shared-infra.md) |
| ADR-002 | PyTorch 解析器实现策略（AST vs Regex vs LSP） | [adr/ADR-002-parser-choice.md](./adr/ADR-002-parser-choice.md) |
| ADR-003 | LLM 集成方案（云 API vs 本地 Ollama） | [adr/ADR-003-llm-integration.md](./adr/ADR-003-llm-integration.md) |

---

## 五个发展方向回顾

| 方向 | 名称 | 落地 Phase |
|---|---|---|
| **方向 1** | AI 原生架构师（自然语言→网络、反向提取、架构血缘） | Phase 1B + Phase 2 |
| **方向 3** | 实测性能（浏览器 ONNX 实测、多设备预测、Pareto 前沿） | Phase 1 + Phase 3 |
| **方向 5** | 可解释性原生（3D 张量、Feature Map、像素溯源） | Phase 3 + Phase 4 |
| **方向 6** | 模型动物园 + 社区（HF Hub、约束求解、社区 PR） | Phase 2 + Phase 4 |
| **方向 7** | 多框架/边缘部署（JAX/CoreML/TFLite/WebGPU） | Phase 4 |

---

## 阅读建议

- **第一次接触**：按 01 → 02 → 03 顺序读完顶层规划，再选感兴趣的 Phase 深入
- **决策者**：只看 01 + 03 即可
- **工程师准备开始 Phase 1**：02 + 03 + Phase 1 的所有文档 + ADR-001/002
- **关心某个具体功能**：直接进入对应 Phase 的子文档

---

## 文档约定

- 所有时间线为"理想周数"（单人全职），实际可能 1.5-2x
- 接口定义使用 TypeScript（与项目主语言一致）
- "MVP"指最小可演示版本；"完整版"指生产质量交付
- 验收标准用复选框列出，必须全部达成才算 Phase 完成

---

## 版本

- v1.0 初稿：2026-05-10
- 维护者：NN-Architect 项目组
