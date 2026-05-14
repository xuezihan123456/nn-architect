# Phase 4：Ecosystem

> 第 15-22 周 · WebGPU + 端侧编译 + 社区市场 + 像素溯源

## 目标

把 NN-Architect 从"工具"升级为"生态"：
1. **WebGPU 推理**：浏览器原生 GPU 加速
2. **端侧编译矩阵**：CoreML / TFLite / TensorRT 一键导出
3. **JAX 导出**：服务下一代 ML 工程师
4. **社区市场**：上传 / 下载 / 评论 / Fork
5. **像素溯源**：方向 5C，可视化感受野

完成后 v2.0 GA 发布。

## 子文档

| 文档 | 内容 |
|---|---|
| [webgpu.md](./webgpu.md) | WebGPU runtime：onnxruntime-web GPU backend、性能优化 |
| [edge-deploy.md](./edge-deploy.md) | 端侧编译：CoreML / TFLite / TensorRT exporters + CLI |
| [acceptance-criteria.md](./acceptance-criteria.md) | Phase 4 验收清单 |

## 时间线

| 周 | 任务 |
|---|---|
| W15-W16 | WebGPU runtime + onnxruntime-web GPU backend |
| W16-W17 | JAX exporter + CoreML exporter |
| W17-W18 | TFLite exporter + 端侧编译 CLI 工具 |
| W18-W19 | 像素溯源（receptive field 可视化） |
| W19-W21 | 社区市场后端 + 上传/下载/评论 |
| W21-W22 | 整体 polish + 文档 + 发布准备 |

## 关键依赖

- 已有 Phase 1 的 onnxruntime-web 集成（升级到 GPU）
- 新增 Python CLI：`nn-architect-cli`（用 typer + 一些 ML SDK）
- 新增依赖（CLI 端）：`coremltools`、`tensorflow`、`torch`、`onnx`
- 社区后端：Supabase / Cloudflare D1（轻量）

## 演示效果

### Demo A：WebGPU 加速
- 当前 ResNet18 WASM 实测：100ms
- 切换到 WebGPU backend
- 实测：22ms（4.5x 加速）

### Demo B：一键 CoreML
- 设计完网络 → 点击"导出 CoreML"
- 弹出 CLI 命令：`nn-architect-cli compile --target coreml model.json`
- 用户终端运行 → 30 秒后得到 `.mlmodel` 文件
- 拖入 Xcode 即可

### Demo C：像素溯源
- 上传猫图 + ResNet18
- 点击 conv5 输出某像素
- 输入图上对应感受野高亮（约 32×32 区域）
- 看到该输出像素受输入哪些区域影响

### Demo D：社区市场
- 浏览市场看到其他人分享的"医学影像专用 U-Net"
- 一键 Fork 到自己的画布
- 修改后再分享

## v2.0 GA 发布物

- [ ] v2.0.0 主版本发布
- [ ] 升级指南：v1.x → v2.0 数据兼容性说明
- [ ] 用户文档完整重写
- [ ] 视频教程：5 部 × 5 分钟
- [ ] CLI 工具单独发布到 PyPI / npm
- [ ] HuggingFace Space 演示部署
