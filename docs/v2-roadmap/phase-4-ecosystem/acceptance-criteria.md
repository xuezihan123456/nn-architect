# Phase 4 — 验收清单（v2.0 GA）

## 功能验收

### WebGPU Runtime
- [ ] WebGPU 能力检测正确
- [ ] WASM ↔ WebGPU 自动切换
- [ ] WebGPU 加载失败自动降级 WASM
- [ ] BackendComparator 组件可对比延迟
- [ ] 算子兼容性矩阵展示给用户

### 端侧编译
- [ ] `nn-architect-cli` 发布到 PyPI
- [ ] 支持 5 个 target：CoreML / TFLite / TensorRT / OpenVINO / ONNX
- [ ] 支持 INT8 / FP16 量化
- [ ] UI 一键生成 CLI 命令 + 复制
- [ ] 错误信息清晰（缺依赖时指引安装）

### JAX Exporter
- [ ] 新增 `src/exporters/jax.ts`
- [ ] 输出可运行的 Flax 代码
- [ ] 至少支持 Conv2d / Linear / BatchNorm / ReLU / MultiHeadAttention

### 像素溯源（方向 5C）
- [ ] 选输入图任一像素 → 高亮所有受其影响的输出像素
- [ ] 选输出像素 → 高亮所有影响它的输入像素
- [ ] 支持 Conv2d 链式感受野计算
- [ ] 可视化感受野边界（实线 + 半透明遮罩）

### 社区市场
- [ ] 后端：Supabase 或 Cloudflare D1 部署
- [ ] 上传：用户分享自己的网络（含描述、标签、screenshot）
- [ ] 浏览：按下载量 / 评分 / 时间排序
- [ ] Fork：一键复制到自己画布
- [ ] 评论：每个网络下可发评论
- [ ] 用户认证：GitHub OAuth
- [ ] 内容审核：举报 + 管理员审核

## 性能验收

| 指标 | 目标 | 实测 |
|---|---|---|
| ResNet18 WebGPU vs WASM 加速比 | ≥ 4x | □ |
| MobileNetV3 WebGPU vs WASM 加速比 | ≥ 3x | □ |
| ViT-Base WebGPU vs WASM 加速比 | ≥ 4x | □ |
| CoreML 编译 ResNet18 | < 30s | □ |
| TFLite 编译 ResNet18 | < 20s | □ |
| 像素溯源单像素查询 | < 100ms | □ |
| 社区市场首屏 | < 1.5s | □ |

## 质量验收

- [ ] 单元测试覆盖率 ≥ 80%
- [ ] CLI 测试 ≥ 12 个（每 target ≥ 2）
- [ ] WebGPU 测试 ≥ 5 个
- [ ] 像素溯源测试 ≥ 4 个
- [ ] 社区市场 E2E 测试 ≥ 5 个
- [ ] v1 + Phase 1/2/3 测试全部继续通过
- [ ] `npm run lint` 无错误
- [ ] `npm run build` 成功
- [ ] CLI 通过 PyPI publish 测试

## 黄金验证

### CoreML 真机
- [ ] 编译出的 ResNet18 在 iPhone 15 Pro 上跑通（Xcode 部署）
- [ ] 输出与 PyTorch 原始模型一致（容差 < 1e-3）

### TFLite 真机
- [ ] 编译出的 MobileNet 在 Pixel 8 上跑通（Android Studio）
- [ ] 输出一致

### TensorRT
- [ ] 在 A100 上跑通
- [ ] 加速比相比纯 PyTorch ≥ 2x

### 像素溯源
- [ ] ResNet18 conv5_x 输出像素 → 感受野约 64×64（与论文一致）
- [ ] DepthwiseConv 感受野计算正确

## 发布验收

- [ ] v2.0.0 GitHub Release
- [ ] CHANGELOG.md 包含全部 v1 → v2 变更
- [ ] UPGRADE_GUIDE.md（向后兼容性说明）
- [ ] README.md 重写
- [ ] 5 部视频教程发布到 YouTube + B 站
- [ ] HuggingFace Space 在线 demo
- [ ] ProductHunt 发布
- [ ] Twitter / X 发布线程
- [ ] HackerNews 提交

## 文档验收

- [ ] 所有 Phase 1-4 文档与实际实现一致
- [ ] CLI 用户指南
- [ ] WebGPU 故障排查指南
- [ ] 社区市场使用规范 + 内容政策
- [ ] API 完整文档（TypeDoc 自动生成）
- [ ] 整本 v2 文档进行最终 review

## 安全 / 合规验收

- [ ] 社区市场内容审核流程上线
- [ ] DMCA 政策页
- [ ] 用户数据隐私政策
- [ ] CLI 不含遥测 / 数据收集
- [ ] 浏览器 LLM 调用走用户自己的 API key

## 兼容性验收

- [ ] v1 JSON 文件可在 v2 直接打开（无需迁移）
- [ ] v1 已有 134+ 测试全部继续通过
- [ ] v1 用户工作流（拖拽 / 列表视图 / 代码导出）100% 保留

## v2.0 GA 关闭标志

✅ 上面所有 checkbox 全部勾选
✅ M4 demo 视频发布
✅ ProductHunt 发布完成
✅ 收到反馈 ≥ 500 条
✅ GitHub Stars 增长（24 小时内 ≥ 100）

签字确认：
- 工程负责人：________________
- 测试负责人：________________
- 产品负责人：________________
- 日期：____________

---

## 致谢（v2.0 文档收尾）

NN-Architect v2 从一份 22 周的路线图开始，落地为一个"AI 驱动的可视化神经网络架构 IDE"。

如果未来发版，**v3 候选方向**已记录在 [03-roadmap.md 第 10 节](../03-roadmap.md#10-后置事项v3-储备)：
- 浏览器内训练
- 真实多人协作（CRDT）
- 移动端原生 app
- 自动 NAS（神经架构搜索）
