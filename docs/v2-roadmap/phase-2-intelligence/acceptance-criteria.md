# Phase 2 — 验收清单

## 功能验收

### LLM 架构师
- [ ] 支持 Claude / OpenAI / Ollama 三个 provider
- [ ] API key 仅存 localStorage，不通过任何后端中转
- [ ] 流式输出（首字节 < 1.5s）
- [ ] JSON Schema 验证生效
- [ ] Shape 引擎二次验证生效
- [ ] 失败重试 ≤ 3 次后才报错
- [ ] 错误消息清晰（含 LLM 失败的具体原因）
- [ ] 显示生成的 explanation + trainingHints

### HF Hub 集成
- [ ] 搜索框支持模糊匹配 + 任务过滤 + 库过滤
- [ ] 结果列表显示模型名/作者/下载量/标签
- [ ] 一键导入按钮可用
- [ ] 导入进度可视化（下载 / 解析 / 构建图三阶段）
- [ ] 缓存机制生效（24h TTL）
- [ ] 私有模型走 HF token

### UI
- [ ] header 添加"AI 架构师"按钮（机器人图标）
- [ ] header 添加"HF Hub"按钮（HF 笑脸图标）
- [ ] ChatArchitect 弹窗设计与项目主题一致
- [ ] HubSearch 弹窗支持键盘导航

## 性能验收

| 指标 | 目标 | 实测 |
|---|---|---|
| LLM 首字节延迟（Claude） | < 1.5s | □ |
| LLM 完整生成（30 层） | < 5s | □ |
| LLM 重试一次 | < 6s | □ |
| HF 搜索（10 结果） | < 800ms | □ |
| HF config.json 下载 | < 500ms | □ |
| HF 解析为图 | < 1s | □ |
| HF 端到端（点击 → 看图） | < 2s | □ |
| HF 缓存命中 | < 200ms | □ |

## 质量验收

- [ ] LLM 架构师 20 个黄金 prompt 成功率 ≥ 80%
- [ ] HF Hub 50 个黄金模型导入成功率 ≥ 90%
- [ ] 单元测试覆盖率 ≥ 80%
- [ ] `intelligence/llm-architect.test.ts` ≥ 10 个测试
- [ ] `parsers/hf-hub.test.ts` ≥ 8 个测试
- [ ] v1 + Phase 1 的所有测试继续通过
- [ ] `npm run lint` 无错误
- [ ] `npm run build` 成功

## 黄金 Prompt 测试集（20 个）

- [ ] "MNIST 分类" → 简单 CNN
- [ ] "CIFAR-10 残差网络，<2M 参数" → 含 ResidualAdd
- [ ] "ImageNet 分类，目标 iPhone 实时" → MobileNet 风格
- [ ] "猫狗二分类，输入 224×224" → 标准 CNN
- [ ] "皮肤癌图像分类，10 类" → 深度 CNN
- [ ] "目标检测 backbone" → 含多尺度
- [ ] "语义分割 U-Net" → 编码器 + 解码器
- [ ] "BERT 编码器，hidden=512" → Transformer
- [ ] "GPT 风格自回归" → Decoder-only
- [ ] "ViT 图像分类" → Patch + Transformer
- [ ] "CLIP 风格双塔" → 视觉 + 文本两路
- [ ] "时序预测 LSTM" → RNN 系列
- [ ] "强化学习 policy net" → 简单 MLP
- [ ] "GAN 生成器" → 反卷积逐步上采样
- [ ] "语音识别 frontend" → 1D Conv + RNN
- [ ] "推荐系统 embedding" → 多路 embedding
- [ ] "异常检测 autoencoder" → 编码 + 解码对称
- [ ] "知识图谱 GNN"（边界 case）→ 报错或降级
- [ ] "100 层超深网络" → 残差 + 训练建议
- [ ] "极端约束: 0.1MB 模型" → 给出最小可行 + 警告

## 黄金 HF 模型测试集（50 个）

见 [hf-hub.md 第 11 节](./hf-hub.md#11-黄金-50-模型清单节选)。

每个模型必须：
1. 搜索可见
2. 导入成功（无 error）
3. 节点数与官方实现一致（±5%）
4. 至少能用 onnx exporter 导出（不一定能在 onnxruntime-web 里跑）

## 安全验收

- [ ] API key 不出现在 network tab 任何 GET 请求 URL 里
- [ ] API key 不出现在 console.log
- [ ] localStorage 中 API key 字段名混淆（如 `nna_lk` 而非 `apiKey`）
- [ ] 用户首次使用时弹"隐私说明"对话框
- [ ] 提供"清除所有本地 API key"按钮

## 文档验收

- [ ] [llm-architect.md](./llm-architect.md) 与实际实现一致
- [ ] [hf-hub.md](./hf-hub.md) 与实际实现一致
- [ ] ADR-003 完成
- [ ] 写一篇博文："How NN-Architect uses LLM safely"
- [ ] M2 demo 视频（< 90 秒）

## Phase 2 关闭标志

✅ 上面所有 checkbox 全部勾选
✅ 公开 Beta 上线
✅ M2 demo 发布
✅ 收到 ≥ 100 用户反馈

签字确认：
- 工程负责人：________________
- 测试负责人：________________
- 日期：____________
