# Phase 3：Visualization

> 第 9-14 周 · 把"看见网络"升级为"看见张量 + 看见因果"

## 目标

落地方向 5（可解释性原生）+ 方向 3 剩余部分（Pareto + 多设备预测）：

1. **3D 张量立方体**：每层显示成 C×H×W 立方体，数据流粒子流动
2. **Feature Map 实时预览**：上传图片，每层都显示 feature map
3. **Pareto 散点图**：精度 × 延迟 × 内存三维可视化
4. **多设备性能预测**：基于实测数据库 + 回归预测 iPhone/A100/Jetson

## 子文档

| 文档 | 内容 |
|---|---|
| [3d-tensor.md](./3d-tensor.md) | 3D 立方体设计：React Three Fiber、LOD、性能优化 |
| [feature-map.md](./feature-map.md) | Feature Map 预览：runner 集成、可视化策略 |
| [pareto-frontier.md](./pareto-frontier.md) | Pareto 散点图 + 多设备预测器 |
| [acceptance-criteria.md](./acceptance-criteria.md) | Phase 3 验收清单 |

## 时间线

| 周 | 任务 |
|---|---|
| W9-W10 | React Three Fiber 集成 + 立方体骨架 |
| W10-W11 | 数据流粒子动画 + LOD |
| W11-W12 | Feature Map 实时预览（运行 + 可视化） |
| W12-W13 | Pareto 散点图 + 多维过滤 |
| W13-W14 | 多设备性能预测器 + 整合 |

## 关键依赖

- Phase 1 的 `runners/onnx-web`（Feature Map 必须）
- 新增依赖：`@react-three/fiber` ^8.x
- 新增依赖：`three` ^0.160.0
- 新增依赖：`@react-three/drei`（OrbitControls 等）
- 新增依赖：`recharts` 或 `visx`（Pareto 图）

## 演示效果

### Demo A：3D 张量
- 切换到 3D 视图
- 看到 ResNet18 每一层都显示为发光立方体
- 数据流粒子从输入流向输出
- 鼠标悬停某层 → 显示 shape + 参数 + 延迟
- 旋转 / 缩放 / 平移

### Demo B：Feature Map
- 上传一张猫的图
- 每个 Conv 层下方实时显示 16-32 个 feature map 缩略图
- 点击放大查看
- 切换层时即时更新

### Demo C：Pareto
- 在画布上修改一个 Conv 的 out_channels
- Pareto 图自动重新计算位置
- 可看到该网络在精度-延迟空间的位置
- 周围显示"如果改成 X，会移动到 Y"的预览点

## Phase 4 启动条件

- [ ] 3D 视图在 50 层网络上 ≥ 30fps
- [ ] Feature Map 支持至少 5 种常用层
- [ ] Pareto 图至少 3 维
- [ ] 多设备预测器误差 < 30%
