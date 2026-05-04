# NN-Architect

> 可视化神经网络架构设计器 — 在浏览器中拖拽搭建网络，实时查看 shape 变化，一键导出 PyTorch / TensorFlow 代码
>
> A visual neural network architecture designer — drag and drop layers in the browser, see shape propagation in real time, and export PyTorch / TensorFlow code with one click

---

## 中文简介

### 项目概述

NN-Architect 是一个基于 **React + TypeScript + Vite** 的可视化神经网络架构设计工具。用户无需编写代码，通过拖拽操作即可搭建卷积网络、Transformer 等常见架构，实时查看每一层的输入输出 shape、参数量、FLOPs 和内存估算，并一键导出可运行的 PyTorch 或 TensorFlow 代码。

### 核心功能

| 功能 | 说明 |
|------|------|
| **拖拽式画布** | 从左侧面板拖入 Conv2d、Linear、ReLU 等层，支持列表视图和 DAG 可视化视图 |
| **实时 Shape 传播** | 每次修改参数后自动计算所有层的输入输出 tensor shape |
| **多框架代码导出** | 一键生成 PyTorch 或 TensorFlow/Keras 代码，包含 shape 注释 |
| **FLOPs / 参数量分析** | 实时显示每层和全网的参数量、FLOPs、内存占用 |
| **DAG 拓扑编辑** | 支持 Split / Merge 节点，构建残差连接等有向无环图结构 |
| **AI 架构推荐** | 根据当前网络上下文智能推荐下一层类型和超参数 |
| **自动超参搜索** | 自动推荐 Conv2d 通道数、Linear 维度、Dropout 概率等 |
| **网络诊断分析** | 检测 shape 错误、通道不匹配、缺少激活函数等问题 |
| **模板市场** | 内置 CNN 分类器、残差块、Transformer 编码器等预设模板 |
| **交互式教程** | 7 步引导新用户了解所有功能 |
| **一键部署推理** | 生成包含预处理、推理、ONNX 导出的完整 Python 脚本 |
| **跨标签页协作** | 基于 BroadcastChannel API 实现多标签页实时同步 |
| **PWA 支持** | 可安装为桌面应用，支持离线使用 |
| **Undo / Redo** | 完整的操作历史记录 |
| **JSON 导入导出** | 保存和加载网络架构配置 |

### 技术栈

- **前端框架：** React 19 + TypeScript 5.9
- **构建工具：** Vite 7
- **样式方案：** Tailwind CSS 4
- **拖拽系统：** react-dnd + HTML5 Drag API
- **测试框架：** Vitest 4（134+ 测试用例）
- **桌面打包：** Electron 41
- **代码规范：** ESLint 9

### 快速开始

```bash
# 安装依赖
npm install

# 启动开发服务器
npm run dev

# 运行测试
npx vitest run

# 代码检查
npm run lint

# 生产构建
npm run build

# 打包桌面应用
npm run electron:build
```

### 项目结构

```
src/
├── components/          # UI 组件
│   ├── App.tsx          # 主应用入口
│   ├── NetworkCanvas.tsx    # 列表视图画布
│   ├── NetworkVisualizer.tsx # DAG 可视化视图
│   ├── LayerPalette.tsx     # 层调色板
│   ├── ParamsEditor.tsx     # 参数编辑面板
│   ├── CodePreview.tsx      # 代码预览
│   ├── DiagnosticsPanel.tsx # 网络诊断面板
│   ├── TutorialOverlay.tsx  # 交互式教程
│   └── TemplateMarketplace.tsx # 模板市场
├── hooks/               # React Hooks
│   ├── useNetworkDesigner.ts # 核心状态管理
│   ├── useCollaboration.ts  # 跨标签页协作
│   └── usePanZoom.ts       # 画布缩放平移
├── utils/               # 工具函数
│   ├── shapeCalculator.ts   # Shape 传播计算
│   ├── complexityCalculator.ts # FLOPs / 参数量
│   ├── codeGenerator.ts     # PyTorch 代码生成
│   ├── codeGeneratorTf.ts   # TensorFlow 代码生成
│   ├── aiArchitect.ts       # AI 架构推荐
│   ├── autoSuggest.ts       # 自动超参推荐
│   ├── networkDiagnostics.ts # 网络诊断
│   ├── inferenceGenerator.ts # 推理脚本生成
│   ├── dagEditor.ts         # DAG 拓扑编辑
│   └── listDrag.ts          # 列表拖拽逻辑
├── data/                # 层配置和模板数据
└── types/               # TypeScript 类型定义
electron/                # Electron 主进程
├── main.ts              # 主窗口
└── preload.ts           # 预加载脚本
```

---

## English Introduction

### Overview

NN-Architect is a **React + TypeScript + Vite** visual neural network architecture design tool. Users can build convolutional networks, Transformers, and other common architectures through drag-and-drop operations — no coding required. It provides real-time shape propagation, parameter/FLOPs/memory analysis, and one-click export to runnable PyTorch or TensorFlow code.

### Key Features

| Feature | Description |
|---------|-------------|
| **Drag-and-Drop Canvas** | Drag Conv2d, Linear, ReLU and other layers from the sidebar; supports list view and DAG visualization |
| **Real-time Shape Propagation** | Automatically computes input/output tensor shapes for every layer after each parameter change |
| **Multi-Framework Code Export** | Generate PyTorch or TensorFlow/Keras code with inline shape annotations |
| **FLOPs / Parameter Analysis** | Real-time per-layer and total parameter count, FLOPs, and memory estimation |
| **DAG Topology Editing** | Split / Merge nodes for building residual connections and other directed acyclic graph structures |
| **AI Architecture Recommendation** | Intelligently suggests next layer types and hyperparameters based on network context |
| **Auto Hyperparameter Search** | Auto-suggests Conv2d channels, Linear dimensions, Dropout rates, etc. |
| **Network Diagnostics** | Detects shape errors, channel mismatches, missing activations, and other issues |
| **Template Marketplace** | Built-in presets: CNN classifier, residual block, Transformer encoder, and more |
| **Interactive Tutorial** | 7-step guided walkthrough for new users |
| **One-Click Inference Deploy** | Generates complete Python scripts with preprocessing, inference, and ONNX export |
| **Cross-Tab Collaboration** | Real-time multi-tab synchronization via BroadcastChannel API |
| **PWA Support** | Installable as a desktop app with offline capability |
| **Undo / Redo** | Full operation history tracking |
| **JSON Import/Export** | Save and load network architecture configurations |

### Tech Stack

- **Frontend:** React 19 + TypeScript 5.9
- **Build Tool:** Vite 7
- **Styling:** Tailwind CSS 4
- **Drag & Drop:** react-dnd + HTML5 Drag API
- **Testing:** Vitest 4 (134+ test cases)
- **Desktop Packaging:** Electron 41
- **Linting:** ESLint 9

### Quick Start

```bash
# Install dependencies
npm install

# Start dev server
npm run dev

# Run tests
npx vitest run

# Lint
npm run lint

# Production build
npm run build

# Package as desktop app
npm run electron:build
```

### Project Structure

```
src/
├── components/          # UI components
│   ├── App.tsx          # Main application entry
│   ├── NetworkCanvas.tsx    # List view canvas
│   ├── NetworkVisualizer.tsx # DAG visualization view
│   ├── LayerPalette.tsx     # Layer palette sidebar
│   ├── ParamsEditor.tsx     # Parameter editing panel
│   ├── CodePreview.tsx      # Code preview panel
│   ├── DiagnosticsPanel.tsx # Network diagnostics panel
│   ├── TutorialOverlay.tsx  # Interactive tutorial
│   └── TemplateMarketplace.tsx # Template marketplace
├── hooks/               # React Hooks
│   ├── useNetworkDesigner.ts # Core state management
│   ├── useCollaboration.ts  # Cross-tab collaboration
│   └── usePanZoom.ts       # Canvas zoom & pan
├── utils/               # Utility functions
│   ├── shapeCalculator.ts   # Shape propagation
│   ├── complexityCalculator.ts # FLOPs / parameters
│   ├── codeGenerator.ts     # PyTorch code generation
│   ├── codeGeneratorTf.ts   # TensorFlow code generation
│   ├── aiArchitect.ts       # AI architecture recommendation
│   ├── autoSuggest.ts       # Auto hyperparameter suggestion
│   ├── networkDiagnostics.ts # Network diagnostics
│   ├── inferenceGenerator.ts # Inference script generation
│   ├── dagEditor.ts         # DAG topology editing
│   └── listDrag.ts          # List drag-and-drop logic
├── data/                # Layer configs and template data
└── types/               # TypeScript type definitions
electron/                # Electron main process
├── main.ts              # Main window
└── preload.ts           # Preload script
```

### Supported Layer Types

| Category | Layers |
|----------|--------|
| Convolution | Conv2d |
| Pooling | MaxPool2d, AdaptiveAvgPool2d |
| Normalization | BatchNorm2d |
| Activation | ReLU |
| Regularization | Dropout |
| Linear | Linear |
| Reshape | Flatten, Reshape |
| Attention | MultiHeadAttention |
| Graph | Split, Merge |

### Screenshots

> 暂无截图 / Screenshots coming soon

### License

MIT

---

## 贡献指南 / Contributing

欢迎提交 Issue 和 Pull Request！

Issues and Pull Requests are welcome!

1. Fork 本仓库 / Fork this repository
2. 创建功能分支 / Create a feature branch (`git checkout -b feature/amazing-feature`)
3. 提交更改 / Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. 推送分支 / Push to the branch (`git push origin feature/amazing-feature`)
5. 创建 Pull Request / Open a Pull Request
