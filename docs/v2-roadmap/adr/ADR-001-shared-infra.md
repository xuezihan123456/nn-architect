# ADR-001：共享基础设施分层

- **状态**：Accepted
- **日期**：2026-05-10
- **决策者**：架构组
- **相关方**：所有 v2 工程师

## 上下文

v2 同时落地 5 个发展方向（1, 3, 5, 6, 7）。如果每个方向各自实现自己的"代码 → 图"、"跑模型"、"图 → 代码"逻辑，会出现：
- 大量重复代码
- 协议不一致（HF Hub 解析出来的图和 PyTorch 解析出来的图字段不同）
- 维护成本爆炸

## 决策

设立 3 个共享基础设施模块，所有方向必须复用：

```
src/parsers/    # 输入端：任何来源 → NetworkGraph
src/runners/    # 执行端：NetworkGraph → 真实 forward pass
src/exporters/  # 输出端：NetworkGraph → 任意目标格式
```

**核心契约**：
- `NetworkGraph` 是唯一中间表示（IR）
- 所有 parser 输出 `NetworkGraph`
- 所有 runner 输入 `NetworkGraph`（必要时内部转 ONNX）
- 所有 exporter 输入 `NetworkGraph`

**接口标准化**：
- 每个模块暴露明确 TypeScript 接口（`Parser` / `Runner` / `Exporter`）
- 错误处理统一为 warnings + unsupported 列表 + throw

## 替代方案

### A. 不抽象，每方向各自实现
- 优点：起步快
- 缺点：3 个月后变成屎山，5 个方向 × 5 套实现 = 25 个实现互不兼容
- 拒绝原因：违反 DRY，长期维护成本极高

### B. 抽象更彻底，搞个万能"插件系统"
- 优点：未来扩展性好
- 缺点：过度设计，YAGNI
- 拒绝原因：v2 已经够大了，不要再增加学习曲线

### C. 选当前的方案（三层基础设施）
- 优点：刚好够用，每层职责明确
- 缺点：仍需每个 parser 各自实现
- 接受原因：在 DRY 和 KISS 间最佳平衡

## 后果

### 正面
- HF Hub（方向 6A）只需写"调 API + 调 pytorch parser"，不重写解析
- Feature Map（方向 5B）和 Pareto（方向 3C）共享同一个 runner
- 端侧编译（方向 7B）通过 exporter 接口扩展，不影响其他方向
- 测试可分层：parser/runner/exporter 各自独立测，再加端到端集成测试

### 负面
- 第一周必须先建基础设施才能开干（用户看不到进度）
- 修改 NetworkGraph 字段时影响 3 个模块
- 接口设计错误会拖累整个项目

### 缓解
- 第一周交付 PoC（最简 PyTorch parser + WASM runner）证明设计可行
- NetworkGraph 字段扩展用 optional 字段，不破坏旧版本
- 在 02-architecture.md 中明确接口契约，PR 时严格 review

## 复审计划

每个 Phase 末复审一次：
- Phase 1 末：parser/runner 接口是否合理？
- Phase 2 末：parser 接口是否扛得住 HF Hub 复杂度？
- Phase 3 末：runner 是否扛得住 Feature Map 捕获？
- Phase 4 末：exporter 接口是否扛得住 5 个端侧目标？

如果某次复审发现接口不合理 → 提新 ADR 修订。
