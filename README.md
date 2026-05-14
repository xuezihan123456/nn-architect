# NN-Architect

> AI 驱动的可视化神经网络架构 IDE：在浏览器里设计网络、解析 PyTorch/HF 模型、看见张量、估算性能，并导出到多种部署目标。
>
> An AI-powered visual neural network architecture IDE for designing, importing, visualizing, benchmarking, and exporting model architectures.

---

## 中文简介

NN-Architect v2 是一个基于 **React + TypeScript + Vite** 的可视化神经网络架构 IDE。它保留拖拽搭建、实时 shape 传播、PyTorch/TensorFlow 导出等 v1 能力，并新增 v2 路线图中的核心模块：PyTorch 反向解析、LLM 架构生成、HuggingFace Hub 导入、3D 张量视图、Feature Map 预览、Pareto 分析、Pixel Trace 像素溯源、端侧部署 CLI 与本地社区市场切片。

当前版本是本地可验证的 v2 MVP：前端构建通过，核心逻辑有自动化测试覆盖；真实 loadable ONNX、真实 onnxruntime-web/WebGPU benchmark、远端社区后端和真机部署验证仍按 roadmap 继续推进。

### 核心功能

| 功能 | 说明 |
|---|---|
| **拖拽式网络设计** | 支持列表视图、DAG 全息视图和 3D 张量视图 |
| **v2 层类型扩展** | 支持 Conv/Pool/Norm/Activation/Embedding/RNN/Residual 等 30+ 层类型 |
| **实时 Shape 与复杂度分析** | 参数修改后自动传播 shape，并估算参数量、FLOPs、内存 |
| **PyTorch 代码反向解析** | 粘贴 PyTorch `nn.Module`，还原成可编辑 `NetworkGraph` |
| **LLM 架构师** | BYOK 调用 Claude/OpenAI/Ollama，生成受校验的网络结构 |
| **HuggingFace Hub 导入** | 搜索并导入 HF 模型配置，生成可编辑近似图 |
| **3D Tensor Cube** | 以 3D/伪 3D 方式展示层间张量尺寸和数据流 |
| **Feature Map 预览** | 上传图片并查看 activation/attention heatmap 的本地预览链路 |
| **Pareto 分析** | 展示候选网络在延迟、参数量、FLOPs、精度估计之间的取舍 |
| **Pixel Trace 像素溯源** | 从输出坐标反推输入感受野，支持 Conv/Pool 链式 MVP |
| **端侧导出** | 生成模型 JSON 与 CLI 命令，面向 CoreML/TFLite/TensorRT/OpenVINO/ONNX |
| **JAX/Flax 导出** | 输出 Flax 模型代码，覆盖常见 CNN/Attention 层 |
| **社区市场切片** | 本地 seed + localStorage repository，支持发布、Fork、评论、举报 |
| **Electron / PWA** | 支持桌面打包与离线安装体验 |

### 技术栈

- **前端框架：** React 19 + TypeScript 5.9
- **构建工具：** Vite 7
- **样式方案：** Tailwind CSS 4
- **拖拽系统：** react-dnd + HTML5 Drag API
- **测试框架：** Vitest 4（208 个前端测试）+ Pytest（19 个 CLI 测试）
- **桌面打包：** Electron 41
- **代码规范：** ESLint 9

### 快速开始

```bash
npm install
npm run dev
npm test
npm run lint
npm run build
```

### 端侧部署 CLI

```bash
cd nn-architect-cli
python -m pytest
nn-architect-cli check
nn-architect-cli compile --input model.json --output model.mlpackage --target coreml --dry-run
```

### 项目结构

```text
src/
├── analysis/             # Pareto、设备预测、Pixel Trace
├── community/            # 本地社区市场 repository 与 adapter 接口
├── components/           # React UI 组件
├── data/                 # 层配置与模板
├── exporters/            # JSON/ONNX fallback/JAX 等导出器
├── hooks/                # 设计器、LLM、HF Hub、协作 hooks
├── intelligence/         # LLM 架构师 provider、prompt、validator
├── parsers/              # PyTorch / HF Hub parser
├── runners/              # ONNX Web benchmark fallback 与后端对比
├── types/                # NetworkGraph 与 v2 层类型
└── utils/                # shape、complexity、codegen、diagnostics

nn-architect-cli/         # 本地端侧编译辅助 CLI
docs/v2-roadmap/          # v2 技术路线图与验收文档
electron/                 # Electron 主进程
```

---

## English Introduction

NN-Architect v2 is a **React + TypeScript + Vite** visual neural network architecture IDE. It keeps the v1 drag-and-drop designer, real-time shape propagation, and PyTorch/TensorFlow export, while adding v2 roadmap modules: PyTorch reverse parsing, LLM-assisted architecture generation, HuggingFace Hub import, tensor visualization, feature-map previews, Pareto analysis, pixel tracing, edge-deployment CLI support, and a local community-market slice.

This release is a locally verifiable v2 MVP. The frontend build and automated tests pass; true loadable ONNX export, real onnxruntime-web/WebGPU benchmarking, a deployed community backend, and device-level deployment validation remain roadmap work.

### Key Features

| Feature | Description |
|---|---|
| **Visual Network Design** | List view, DAG hologram view, and tensor-oriented 3D view |
| **Expanded v2 Layer Types** | 30+ Conv/Pool/Norm/Activation/Embedding/RNN/Residual layer types |
| **Shape and Complexity Analysis** | Live shape propagation plus parameter, FLOPs, and memory estimates |
| **PyTorch Reverse Parser** | Paste `nn.Module` code and recover an editable `NetworkGraph` |
| **LLM Architect** | BYOK Claude/OpenAI/Ollama providers with schema-like graph validation |
| **HuggingFace Hub Import** | Search and import HF model configs into editable graph approximations |
| **Tensor and Feature Visualization** | Tensor cube, activation tiles, and attention heatmaps |
| **Pareto Analysis** | Compare latency, parameter count, FLOPs, and estimated accuracy tradeoffs |
| **Pixel Trace** | Receptive-field MVP for tracing output pixels back to input regions |
| **Edge Export CLI** | CoreML, TFLite, TensorRT, OpenVINO, and ONNX compile command workflow |
| **Community Market Slice** | Local seed templates, publish, fork, comments, reports, and adapter boundary |

### Development

```bash
npm install
npm run dev
npm test
npm run lint
npm run build
```

### Verification

The current v2 branch is expected to pass:

```bash
npm run lint
npm run build
npm test
python -m pytest nn-architect-cli
```

### License

MIT

---

## Python CLI

A standalone Python package lives in [`cli/`](./cli) for compiling
`NetworkGraph` JSON exports to ONNX (and optionally CoreML / TFLite /
TensorRT / OpenVINO via extras).

```bash
cd cli
pip install -e ".[dev,onnx]"
nna export model.json --target onnx -o model.onnx
nna check
```

See [`cli/README.md`](./cli/README.md) for the full usage guide, supported
layer list, and extras matrix.

---

## 贡献指南 / Contributing

欢迎提交 Issue 和 Pull Request。

Issues and Pull Requests are welcome.

1. Fork 本仓库 / Fork this repository
2. 创建功能分支 / Create a feature branch
3. 提交更改 / Commit your changes
4. 推送分支 / Push to the branch
5. 创建 Pull Request / Open a Pull Request
