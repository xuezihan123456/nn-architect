# Phase 3 — 验收清单

## 功能验收

### 3D 张量立方体
- [ ] 新增 viewMode "3d"，可在 list/visual/3d 间切换
- [ ] 每个节点渲染为发光立方体，按层类型着色
- [ ] 立方体尺寸正确反映 C×H×W
- [ ] 鼠标悬停显示 tooltip（shape + 参数 + 延迟）
- [ ] OrbitControls：旋转 + 缩放 + 平移
- [ ] 数据流粒子在 edges 间流动
- [ ] 选中层有视觉高亮（缓慢旋转 + 加强发光）
- [ ] LOD 在 100+ 层时自动降级

### Feature Map 预览
- [ ] 图片上传支持 PNG/JPG/WebP
- [ ] 自动按 inputShape 预处理（resize + 归一化）
- [ ] 支持 Conv2d / ConvTranspose2d / DepthwiseConv2d 激活可视化
- [ ] 支持 ReLU / GELU / SiLU 激活可视化
- [ ] 支持 BatchNorm2d / GroupNorm / LayerNorm 激活可视化
- [ ] 支持 MultiHeadAttention attention heatmap
- [ ] 至少 3 种 colormap（viridis / jet / gray）
- [ ] 缩略图点击放大查看
- [ ] 虚拟滚动支持几百层

### Pareto + 多设备预测
- [ ] Pareto 散点图渲染当前网络 + 邻域 + Pareto 前沿
- [ ] X/Y 轴维度可选（latency / accuracy / params / flops / memory）
- [ ] 设备选择器至少 6 个设备：Browser WASM / WebGPU / iPhone / A100 / Jetson / Pi
- [ ] 邻域生成：自动展示 8 种"如果改了"的候选
- [ ] 用户实测后可贡献数据到 BenchmarkDB

## 性能验收

| 指标 | 目标 | 实测 |
|---|---|---|
| 3D 视图（10 层）帧率 | 60fps | □ |
| 3D 视图（50 层）帧率 | 60fps | □ |
| 3D 视图（100 层）帧率 | 30fps | □ |
| Feature Map ResNet18 全网渲染 | < 2s | □ |
| Pareto 前沿计算（50 点） | < 50ms | □ |
| 多设备预测（8 设备） | < 100ms | □ |
| 邻域生成 + 预测 | < 500ms | □ |
| 设备预测误差（ResNet18 M2） | < 30% | □ |
| 设备预测误差（MobileNet 模拟 iPhone） | < 30% | □ |

## 质量验收

- [ ] 单元测试覆盖率 ≥ 80%
- [ ] `TensorCube3D` LayoutEngine + LODController ≥ 6 测试
- [ ] `FeatureMap` 预处理 + 渲染 ≥ 6 测试
- [ ] `Pareto` 前沿 + 邻域 + 预测 ≥ 8 测试
- [ ] v1 + Phase 1/2 测试继续通过
- [ ] `npm run lint` 无错误
- [ ] `npm run build` 成功

## 视觉验收

- [ ] M2 demo 视频：3D 视图旋转 + 数据流（< 30 秒）
- [ ] M3 demo 视频：上传猫图 → 看 feature map（< 60 秒）
- [ ] Pareto 修改超参 → 实时移动 demo（< 30 秒）
- [ ] 整体 polish：无明显闪烁 / 抖动 / 错位

## 黄金测试集

### 3D 视图
- [ ] ResNet18 在 3D 视图中显示完整 72 节点
- [ ] ViT-Base 显示 transformer 重复结构
- [ ] U-Net 风格的编码-解码对称结构

### Feature Map
- [ ] cat.jpg → ResNet18 → conv1 显示 64 个边缘检测特征
- [ ] cat.jpg → ResNet18 → conv4_x → 显示更高级特征
- [ ] dog.jpg → ViT → attention heatmap 显示注意力区域

### Pareto
- [ ] ResNet18 vs MobileNetV3 vs EfficientNet → MobileNet 在 iPhone 上 Pareto 最优
- [ ] 同一网络在 A100 vs iPhone 上的相对位置不同

## 文档验收

- [ ] [3d-tensor.md](./3d-tensor.md) 与实际实现一致
- [ ] [feature-map.md](./feature-map.md) 与实际实现一致
- [ ] [pareto-frontier.md](./pareto-frontier.md) 与实际实现一致
- [ ] 用户文档：3D 视图操作手册（旋转 / 缩放 / 选择）
- [ ] 用户文档：Pareto 解读指南

## 安全 / 隐私验收

- [ ] 用户上传的图片不离开浏览器（不发往任何服务器）
- [ ] BenchmarkDB 用户上报需明确同意
- [ ] 上报数据不含 IP / 浏览器 fingerprint

## Phase 4 启动条件

✅ 上面所有 checkbox 全部勾选
✅ M3 demo 在 ProductHunt 发布
✅ 收到反馈 ≥ 200 条

签字确认：
- 工程负责人：________________
- 测试负责人：________________
- 日期：____________
