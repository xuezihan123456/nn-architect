# 03 — 路线图、里程碑、风险与测试

## 1. 4-Phase 总览

| Phase | 周数 | 名称 | 关键交付 | 演示效果 |
|---|---|---|---|---|
| **1** | 1-4 | Foundation | PyTorch parser + 浏览器实测 | 粘贴 ResNet 代码 → 还原成图 + 显示真实延迟 |
| **2** | 5-8 | Intelligence | LLM 架构师 + HF Hub | 自然语言生成网络 + 一键导入 timm 任意模型 |
| **3** | 9-14 | Visualization | 3D 张量 + Feature Map + Pareto | 网络变 3D 立方体 + 实时特征图预览 |
| **4** | 15-22 | Ecosystem | WebGPU + 端侧编译 + 社区 | 浏览器 GPU 推理 + 一键 CoreML/TFLite |

**总时长**：22 周（约 5.5 个月，单人全职）。实际按 1.5x 估算应留 8 个月。

## 2. 详细时间线

### Phase 1：Foundation（第 1-4 周）

**目标**：建立 `parsers/` + `runners/` 共享基础设施，做出杀手级 demo。

| 周 | 任务 | 交付物 |
|---|---|---|
| W1 | `parsers/pytorch.ts` 骨架 + AST 选型 | ADR-002 + 解析器接口 |
| W1-W2 | PyTorch parser 实现（覆盖 v1 已有 12 层） | 6+ 单元测试 |
| W2-W3 | `runners/onnx-web.ts` + WASM backend | benchmark API + 5 单元测试 |
| W3 | 集成 UI：粘贴框 + "实测延迟"显示 | 可演示版 |
| W4 | 端到端测试 + 测试 timm 5 个模型 | 验收文档 |

### Phase 2：Intelligence（第 5-8 周）

**目标**：让"输入"从拖拽变成"自然语言 + 模型库"。

| 周 | 任务 | 交付物 |
|---|---|---|
| W5 | LLM 接入选型 + Prompt 模板 | ADR-003 + Prompt 库 |
| W5-W6 | `useLLMArchitect` Hook + 对话 UI | ChatArchitect 组件 |
| W6-W7 | HF Hub API 集成 + 搜索/筛选 UI | HubSearch 组件 |
| W7-W8 | timm 50 个常见模型回归测试 + bug fix | 50 模型成功率 ≥ 90% |

### Phase 3：Visualization（第 9-14 周）

**目标**：把"看见网络"变成"看见张量 + 看见因果"。

| 周 | 任务 | 交付物 |
|---|---|---|
| W9-W10 | React Three Fiber 集成 + 3D 立方体骨架 | TensorCube3D 组件 |
| W10-W11 | 数据流粒子动画 + LOD 性能优化 | 50 层网络 60fps |
| W11-W12 | Feature Map 实时预览（运行 + 可视化） | FeatureMapPanel |
| W12-W13 | Pareto 散点图 + 多维过滤 | ParetoChart |
| W13-W14 | 多设备性能预测器（回归模型） | 预测误差 < 30% |

### Phase 4：Ecosystem（第 15-22 周）

**目标**：把模型送到任何平台，把 NN-Architect 变成生态。

| 周 | 任务 | 交付物 |
|---|---|---|
| W15-W16 | WebGPU runtime + onnxruntime-web GPU backend | GPU 比 WASM 快 3x+ |
| W16-W17 | JAX exporter + CoreML exporter | 2 个新 exporter |
| W17-W18 | TFLite exporter + 端侧编译命令行工具 | `nn-architect-cli compile` |
| W18-W19 | 像素溯源（receptive field 可视化） | PixelTracePanel |
| W19-W21 | 社区市场后端（轻量 backend，可用 Supabase） | 上传/下载/评论 |
| W21-W22 | 整体 polish + 文档 + 发布准备 | v2.0 GA |

## 3. 里程碑（外部可见）

| 里程碑 | 时间 | 标志事件 |
|---|---|---|
| **M1: 反向解析 demo** | 第 4 周末 | Twitter 发"粘贴 ResNet 代码 → 自动还原成图 + 显示真实延迟"视频 |
| **M2: AI 架构师 Beta** | 第 8 周末 | 公开 Beta，用户用 API key 即可用 LLM 生成网络 |
| **M3: 3D 视觉震撼** | 第 14 周末 | "看见你的张量"3D demo 视频 + ProductHunt 发布 |
| **M4: v2.0 GA** | 第 22 周末 | 正式发版，包含所有 Ecosystem 功能 |

## 4. 跨 Phase 依赖关系

```
                      Phase 1
                  ┌────────────────┐
                  │ parsers/       │──────┐
                  │ runners/       │──┐   │
                  └────────────────┘  │   │
                          │           │   │
                          ▼           ▼   ▼
                      Phase 2      Phase 3 (部分)
                  ┌────────────┐ ┌────────────┐
                  │ LLM        │ │ FeatureMap │ ◀── runner 依赖
                  │ HF Hub     │ │ Pareto     │
                  └─────┬──────┘ └────┬───────┘
                        │             │
                        ▼             ▼
                              Phase 4
                  ┌─────────────────────┐
                  │ WebGPU / CoreML     │ ◀── parser/runner/exporter 全依赖
                  │ Community / 像素溯源│
                  └─────────────────────┘
```

**关键约束**：
- Phase 2 的 HF Hub 依赖 Phase 1 的 parser
- Phase 3 的 FeatureMap 依赖 Phase 1 的 runner
- Phase 4 全面依赖前三个 Phase

## 5. 风险登记册

### 5.1 技术风险

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| PyTorch parser 覆盖度不够 | 高 | 高 | 不追求 100%，先覆盖 timm Top 50；不支持的层标"unsupported" |
| onnxruntime-web 算子缺失 | 中 | 高 | 维护 op 兼容矩阵；不支持的网络降级到"仅静态估算" |
| WebGPU 浏览器支持参差 | 中 | 中 | 默认 WASM fallback；WebGPU 是优化而非必需 |
| LLM 幻觉生成无效结构 | 高 | 中 | JSON Schema + shape 引擎后置验证；失败让 LLM 重试 3 次 |
| 3D 渲染性能瓶颈 | 中 | 中 | LOD（远处简化）+ Web Worker + 50 层硬上限 |
| HF Hub API rate limit | 中 | 低 | 客户端缓存 24h；用户自己的 token 不限速 |
| ResidualAdd / 残差结构难解析 | 高 | 高 | Phase 1 内重点测试；提供"手动修复"UI |

### 5.2 产品风险

| 风险 | 缓解 |
|---|---|
| 用户觉得"还不如自己写代码" | 抓住"反向解析" + "实时 3D" 两个无法用 IDE 替代的差异化点 |
| 进入门槛太高（需要懂 PyTorch） | Phase 2 的 LLM 架构师就是为了降门槛 |
| 与 Netron/TensorBoard 重叠 | 它们是只读查看工具；NN-Architect 是可编辑 + 可生成代码 + 可实测 |

### 5.3 资源风险

| 风险 | 缓解 |
|---|---|
| 单人开发 5 个月太长 | 优先做 Phase 1 + 关键 Phase 2 功能，剩余按需 |
| LLM API 成本爆炸 | 用户 BYOK（Bring Your Own Key），避免承担成本 |
| HF Hub 政策变更 | 用 `huggingface_hub` 公共 API + 缓存，不依赖未公开接口 |

## 6. 测试策略

### 6.1 单元测试

| 模块 | 覆盖率目标 | 关键 case |
|---|---|---|
| `parsers/pytorch` | 90%+ | 12 种 v1 层 + 残差 + 多分支 + 错误代码 |
| `runners/onnx-web` | 80%+ | warmup / benchmark / 中间激活 / 失败处理 |
| `exporters/*` | 85%+ | 每个 exporter 至少 5 个不同结构的网络 |
| 新层 shape/complexity | 100% | 每个新层都要新增测试 |

### 6.2 集成测试

```typescript
// tests/integration/parse-run-export.spec.ts
describe("Phase 1 端到端", () => {
  it("ResNet18 完整链路", async () => {
    const code = await readFile("fixtures/resnet18.py");
    const { graph } = await parsers.pytorch.parse(code);
    expect(graph.nodes.length).toBe(72);  // ResNet18 实际层数

    const onnx = await exporters.onnx.export(graph);
    const result = await runners.onnxWeb.benchmark(graph, 10);
    expect(result.latencyMs.p50).toBeGreaterThan(0);
    expect(result.latencyMs.p50).toBeLessThan(1000);
  });
});
```

### 6.3 E2E 测试（Playwright）

| 用户流程 | Phase | 验收 |
|---|---|---|
| 拖拽搭建 → 导出代码 | 1 | 已有 |
| 粘贴 PyTorch 代码 → 还原图 | 1 | 必须 |
| 自然语言 → 生成网络 | 2 | 必须 |
| 搜 HF Hub → 一键导入 | 2 | 必须 |
| 切换 3D 视图 → 看到立方体 | 3 | 必须 |
| 选层 → 看到 Feature Map | 3 | 必须 |
| 切换 WebGPU 后端 → 测速度 | 4 | 必须 |
| 一键导出 CoreML | 4 | 必须 |

### 6.4 回归测试集（黄金 fixture）

每个 Phase 结束都跑一遍：

```
fixtures/
├── timm-resnet18.py        # 残差经典
├── timm-mobilenet_v3.py    # 移动端
├── timm-vit_base.py        # Transformer
├── timm-efficientnet_b0.py # 复合缩放
├── timm-convnext_tiny.py   # 现代 CNN
├── hf-bert-base.json       # NLP（仅结构）
├── hf-clip-vit.json        # 多模态
└── ... (Phase 2 末扩到 50 个)
```

每次 PR 都跑 5 个 timm 模型的"解析 → 实测"链路，失败任何一个都阻塞合并。

## 7. 验收 Checklist（每个 Phase 必须全部勾选）

### Phase 1
- [ ] PyTorch parser 解析 timm Top 5 模型成功率 100%
- [ ] 浏览器实测 ResNet18 P50 < 500ms
- [ ] 集成测试 ≥ 5 个 fixture 全部通过
- [ ] 单元测试覆盖率 ≥ 80%
- [ ] 性能：粘贴代码到看到图 < 2s
- [ ] 文档：`parsers-design.md` + `runners-design.md` 完整

### Phase 2
- [ ] LLM 生成网络成功率（输入合理时）≥ 80%
- [ ] HF Hub 搜索 → 导入 timm Top 50 成功率 ≥ 90%
- [ ] LLM 失败时有清晰错误提示和修复建议
- [ ] LLM API key 仅存 localStorage（不发到任何服务器）

### Phase 3
- [ ] 50 层网络 3D 渲染 ≥ 30fps
- [ ] Feature Map 预览支持 Conv 层最常用 5 种
- [ ] Pareto 图至少展示 P50 延迟 + 参数 + FLOPs 三维
- [ ] 多设备预测器在 5 个标准设备上误差 < 30%

### Phase 4
- [ ] WebGPU 比 WASM 快 ≥ 3x（在 ResNet18 上）
- [ ] CoreML / TFLite exporter 可在真机部署成功
- [ ] 像素溯源支持任意 Conv2d 层
- [ ] 社区市场支持上传/下载/评论
- [ ] 完整 v2.0 文档 + 升级指南

## 8. 与 v1 的兼容性

- **数据**：v1 的 JSON 文件可直接打开（v2 字段都是可选）
- **API**：v1 的所有 hook/util 接口保留；新增模块通过新文件夹隔离
- **UI**：v1 的列表/DAG 视图保留；3D/对话/Hub 是**新视图**而非替代
- **测试**：v1 的 134+ 测试必须全部继续通过

## 9. 发布策略

- **Phase 1 末**：内部 alpha + Twitter demo（不开放注册）
- **Phase 2 末**：公开 Beta（带 LLM 功能，需 BYOK）
- **Phase 3 末**：ProductHunt 发布
- **Phase 4 末**：v2.0 GA + 1.0 → 2.0 升级文档 + 视频教程

## 10. 后置事项（v3 储备）

以下功能确认放到 v2 之后：
- 浏览器内训练（需要更成熟的 WebGPU + 数据集 API）
- 真实多人协作（需要 CRDT + 后端，先用 BroadcastChannel 撑着）
- 移动端 app（先把 web 做好）
- 自动 NAS（约束求解器是前置）
