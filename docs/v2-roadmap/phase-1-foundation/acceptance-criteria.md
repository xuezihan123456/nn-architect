# Phase 1 — 验收清单

> 全部勾选才算 Phase 1 完成。任一未达成都不允许进入 Phase 2。

## 功能验收

### Parser
- [ ] `pytorchParser.parse()` 能解析 v1 已有 12 种层
- [ ] 能识别残差结构（`+=` / `torch.add` / `+ shortcut`）
- [ ] 能识别 v2 新增 ConvTranspose2d / GroupNorm / LayerNorm / GELU 至少 4 种
- [ ] 能正确推断 inputShape（从代码 hint 或默认值）
- [ ] 不支持的层不会让解析崩溃，只是加入 `unsupported`
- [ ] 解析失败时返回有意义的错误信息（含行号）

### Runner
- [ ] `onnxWebRunner.benchmark()` 能跑 v1 已有 12 种层组成的网络
- [ ] WASM backend 可用，WebGPU 占位实现（Phase 4 完善）
- [ ] 100 次 benchmark 能正确计算 P50/P95/P99
- [ ] 内存超 1GB 时给出警告
- [ ] 失败时不阻塞 UI（异步 + 错误捕获）

### ONNX Exporter（Runner 依赖）
- [ ] 能把任意合法 NetworkGraph 导出为合法 ONNX 文件
- [ ] 导出文件能在 Netron 里正常显示
- [ ] 能在 onnxruntime-web 里正常加载并跑通

### UI
- [ ] header 添加"粘贴代码"按钮
- [ ] 弹出 Modal，含语法高亮的 textarea
- [ ] 解析成功后画布更新，warnings 显示在右下角
- [ ] 每个节点旁边新增"实测延迟"显示位
- [ ] 点击"实测全网"按钮 → 5 秒内显示数字

## 性能验收

| 指标 | 目标 | 实测 |
|---|---|---|
| 200 行代码解析时间 | < 200ms | □ |
| 1000 行代码解析时间 | < 800ms | □ |
| ResNet18 ONNX 导出 | < 200ms | □ |
| ResNet18 100 次 benchmark | < 3s | □ |
| 端到端（粘贴 → 看图） | < 2s | □ |
| 端到端（粘贴 → 看延迟） | < 8s | □ |

## 质量验收

- [ ] 单元测试覆盖率 ≥ 80%
- [ ] `parsers/pytorch.test.ts` ≥ 15 个测试
- [ ] `runners/onnx-web.test.ts` ≥ 8 个测试
- [ ] `exporters/onnx.test.ts` ≥ 6 个测试
- [ ] 集成测试：5 个 timm fixture 全部解析 + 实测成功
- [ ] v1 已有 134+ 测试全部继续通过
- [ ] `npm run lint` 无错误
- [ ] `npm run build` 成功

## 黄金 Fixture 测试

以下 5 个模型必须从粘贴代码到实测延迟完整跑通：

- [ ] **ResNet18**（72 层）：解析无 unsupported / 实测 < 500ms / 节点数正确
- [ ] **MobileNetV3-Small**：解析含 DepthwiseConv / 实测 < 200ms
- [ ] **EfficientNet-B0**：含 SiLU 激活 / 解析正确
- [ ] **ViT-Base/16**：含 MultiHeadAttention / 实测 < 1s
- [ ] **ConvNeXt-Tiny**：含 LayerNorm 和 GELU / 解析正确

每个测试都要有截图 / 录屏作为证据。

## 文档验收

- [ ] [parsers-design.md](./parsers-design.md) 与实际实现一致（不一致则更新文档）
- [ ] [runners-design.md](./runners-design.md) 与实际实现一致
- [ ] `package.json` 中新增依赖 ≤ 5 个
- [ ] 新增依赖总大小 < 2MB（gzipped）
- [ ] 写一篇博文 / Twitter 帖子草稿（M1 demo 用）

## 演示验收

按下面 6 步流程录一个 < 60 秒的视频：

1. 打开 NN-Architect
2. 点击"粘贴代码"
3. 粘贴 ResNet18 完整源码
4. 1.5 秒后看到完整网络图
5. 点击"实测延迟" → 3 秒后每层显示数字
6. 修改某 Conv 的 out_channels → 数字自动更新

视频保存到 `docs/v2-roadmap/demos/phase1-demo.mp4`。

## 已知遗留问题（允许带入 Phase 2）

- ⚠️ `nn.Sequential(*args)` 解析不完美 → Phase 2 末修
- ⚠️ 自定义 class 无法展开 → Phase 2 加"展开开关"
- ⚠️ 动态 for 循环构建网络解析失败 → Phase 2 加 LLM fallback
- ⚠️ WebGPU backend 仅占位 → Phase 4 完善

## Phase 1 关闭标志

✅ 上面所有 checkbox 全部勾选
✅ M1 demo 视频发布到 Twitter / 公司内部群
✅ Phase 2 启动条件全部满足（见 [Phase 2 README](../phase-2-intelligence/README.md)）

签字确认：
- 工程负责人：________________
- 测试负责人：________________
- 日期：____________
