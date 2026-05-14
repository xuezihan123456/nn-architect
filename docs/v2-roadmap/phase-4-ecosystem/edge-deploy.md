# Phase 4 — 端侧编译矩阵技术设计

> 实现方向 7B：CoreML / TFLite / TensorRT / OpenVINO 一键导出

## 1. 目标

让用户从 NN-Architect 设计完网络后，**不离开界面**，就能编译出 iOS / Android / NVIDIA / Intel 平台的部署模型文件。

**用户旅程**：
1. 用户设计完一个 MobileNetV3
2. 点击 header "导出 → CoreML"
3. 弹窗显示 CLI 安装指引（首次） + 命令
4. 用户复制命令到本地终端运行
5. 30 秒后得到 `model.mlmodel`
6. 拖入 Xcode 即可

## 2. 架构选型

浏览器内编译不可行（CoreML SDK 只在 macOS 跑，TFLite 需要 Python）。两个方案：

| 方案 | 优点 | 缺点 | 决策 |
|---|---|---|---|
| **A. 用户本地装 Python CLI** | 隐私好，零成本 | 用户需装 Python 环境 | ✅ 主方案 |
| **B. 云端编译服务** | 零本地依赖 | 服务器成本，隐私差 | ➕ 可选未来 |

**结论**：发布 `nn-architect-cli` Python 包到 PyPI；UI 只生成命令 + 模型 JSON 文件。

## 3. 整体架构

```
┌─────────────────────────────┐         ┌──────────────────────────────┐
│   NN-Architect (浏览器)     │         │  nn-architect-cli (本地)     │
│                             │         │                              │
│  1. 用户点击"导出 CoreML"   │         │  4. CLI 接收 model.json      │
│  2. 序列化 NetworkGraph     │         │  5. 转 PyTorch / TF 模型对象 │
│  3. 下载 model.json + 命令  │ ───────▶│  6. 调用 coremltools.convert │
│                             │         │  7. 输出 model.mlmodel       │
└─────────────────────────────┘         └──────────────────────────────┘
```

## 4. CLI 工具设计

### 4.1 包结构

```
nn-architect-cli/
├── pyproject.toml
├── src/
│   └── nn_architect_cli/
│       ├── __init__.py
│       ├── cli.py              # typer 入口
│       ├── loaders/
│       │   └── from_json.py    # JSON → PyTorch nn.Module
│       ├── compilers/
│       │   ├── coreml.py
│       │   ├── tflite.py
│       │   ├── tensorrt.py
│       │   ├── openvino.py
│       │   └── onnx.py
│       └── utils.py
└── tests/
```

### 4.2 命令接口

```bash
# 安装
pip install nn-architect-cli

# 用法
nn-architect-cli compile \
  --target coreml \
  --input model.json \
  --output model.mlmodel \
  --opset 17 \
  --quantize int8

# 支持的 target
nn-architect-cli compile --target coreml    # iOS/macOS
nn-architect-cli compile --target tflite    # Android
nn-architect-cli compile --target tensorrt  # NVIDIA
nn-architect-cli compile --target openvino  # Intel
nn-architect-cli compile --target onnx      # 通用

# 列出可用 target（带依赖检查）
nn-architect-cli check
```

### 4.3 主入口实现

```python
# src/nn_architect_cli/cli.py
import typer
import json
from pathlib import Path

app = typer.Typer()

@app.command()
def compile(
    input: Path = typer.Option(..., "--input", "-i"),
    output: Path = typer.Option(..., "--output", "-o"),
    target: str = typer.Option(..., "--target", "-t"),
    quantize: str = typer.Option(None, "--quantize"),
    opset: int = typer.Option(17, "--opset"),
):
    """从 NN-Architect JSON 编译到指定目标。"""
    graph = json.loads(input.read_text(encoding="utf-8"))

    if target == "coreml":
        from .compilers.coreml import compile_coreml
        compile_coreml(graph, output, quantize=quantize)
    elif target == "tflite":
        from .compilers.tflite import compile_tflite
        compile_tflite(graph, output, quantize=quantize)
    elif target == "tensorrt":
        from .compilers.tensorrt import compile_tensorrt
        compile_tensorrt(graph, output)
    elif target == "openvino":
        from .compilers.openvino import compile_openvino
        compile_openvino(graph, output)
    elif target == "onnx":
        from .compilers.onnx import compile_onnx
        compile_onnx(graph, output, opset=opset)
    else:
        typer.echo(f"未知 target: {target}", err=True)
        raise typer.Exit(1)

    typer.echo(f"✓ 已生成 {output} ({output.stat().st_size} bytes)")
```

### 4.4 CoreML 编译器

```python
# src/nn_architect_cli/compilers/coreml.py
import torch
import coremltools as ct
from ..loaders.from_json import load_pytorch_model

def compile_coreml(graph: dict, output_path: Path, quantize: str = None):
    model = load_pytorch_model(graph)
    model.eval()

    input_shape = graph["inputShape"]
    example_input = torch.randn(*input_shape)
    traced = torch.jit.trace(model, example_input)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(shape=input_shape)],
        compute_units=ct.ComputeUnit.ALL,  # CPU + GPU + ANE
        minimum_deployment_target=ct.target.iOS16,
    )

    if quantize == "int8":
        mlmodel = ct.compression.linear_quantize_weights(
            mlmodel, mode="linear_symmetric"
        )
    elif quantize == "fp16":
        mlmodel = ct.compression.float16_weights(mlmodel)

    mlmodel.save(output_path)
```

### 4.5 TFLite 编译器

```python
# src/nn_architect_cli/compilers/tflite.py
import tensorflow as tf
from ..loaders.from_json import load_tf_model

def compile_tflite(graph: dict, output_path: Path, quantize: str = None):
    model = load_tf_model(graph)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    elif quantize == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)
```

### 4.6 JSON → PyTorch 加载器

```python
# src/nn_architect_cli/loaders/from_json.py
import torch
import torch.nn as nn

def load_pytorch_model(graph: dict) -> nn.Module:
    """根据 NetworkGraph JSON 构造 nn.Module。"""

    class GeneratedNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            for node in graph["nodes"]:
                self.layers.append(_build_layer(node))

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    return GeneratedNetwork()

def _build_layer(node: dict) -> nn.Module:
    layer_type = node["type"]
    params = node["params"]

    if layer_type == "Conv2d":
        return nn.Conv2d(
            in_channels=params["in_channels"],
            out_channels=params["out_channels"],
            kernel_size=params["kernel_size"],
            stride=params.get("stride", 1),
            padding=params.get("padding", 0),
        )
    elif layer_type == "Linear":
        return nn.Linear(params["in_features"], params["out_features"])
    elif layer_type == "BatchNorm2d":
        return nn.BatchNorm2d(params["num_features"])
    elif layer_type == "ReLU":
        return nn.ReLU(inplace=True)
    elif layer_type == "MaxPool2d":
        return nn.MaxPool2d(
            kernel_size=params["kernel_size"],
            stride=params.get("stride", params["kernel_size"]),
            padding=params.get("padding", 0),
        )
    elif layer_type == "AdaptiveAvgPool2d":
        return nn.AdaptiveAvgPool2d(tuple(params["output_size"]))
    elif layer_type == "Flatten":
        return nn.Flatten(params.get("start_dim", 1), params.get("end_dim", -1))
    elif layer_type == "Dropout":
        return nn.Dropout(params["p"])
    elif layer_type == "MultiHeadAttention":
        return nn.MultiheadAttention(
            embed_dim=params["embed_dim"],
            num_heads=params["num_heads"],
            dropout=params.get("dropout", 0.0),
            batch_first=True,
        )
    # ... v2 新增层
    elif layer_type == "GELU":
        return nn.GELU()
    elif layer_type == "SiLU":
        return nn.SiLU()
    elif layer_type == "LayerNorm":
        return nn.LayerNorm(params["normalized_shape"])
    elif layer_type == "GroupNorm":
        return nn.GroupNorm(params["num_groups"], params["num_channels"])
    elif layer_type == "ConvTranspose2d":
        return nn.ConvTranspose2d(
            params["in_channels"], params["out_channels"],
            params["kernel_size"], stride=params.get("stride", 1),
            padding=params.get("padding", 0),
        )
    else:
        raise ValueError(f"Unknown layer type: {layer_type}")
```

> 注：DAG 结构（Split/Merge/ResidualAdd）需要在 `forward` 中按 edges 走，loader 比上面更复杂。完整实现见代码仓库。

## 5. UI 集成

```tsx
// src/components/ExportDialog.tsx
const TARGETS = [
  { id: "coreml", name: "CoreML (iOS/macOS)", icon: "🍎" },
  { id: "tflite", name: "TensorFlow Lite (Android)", icon: "🤖" },
  { id: "tensorrt", name: "TensorRT (NVIDIA)", icon: "🟢" },
  { id: "openvino", name: "OpenVINO (Intel)", icon: "🔵" },
  { id: "onnx", name: "ONNX (通用)", icon: "📦" },
];

export function ExportDialog({ graph }: Props) {
  const [target, setTarget] = useState("coreml");
  const [quantize, setQuantize] = useState<"none" | "fp16" | "int8">("none");

  const handleDownload = () => {
    const json = JSON.stringify(graph, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "model.json";
    anchor.click();
  };

  const command = `nn-architect-cli compile --target ${target} --input model.json --output model.${EXT[target]}${quantize !== "none" ? ` --quantize ${quantize}` : ""}`;

  return (
    <div>
      <h2>导出到端侧</h2>
      <select value={target} onChange={e => setTarget(e.target.value)}>
        {TARGETS.map(t => <option key={t.id} value={t.id}>{t.icon} {t.name}</option>)}
      </select>

      <select value={quantize} onChange={e => setQuantize(e.target.value as any)}>
        <option value="none">FP32（不量化）</option>
        <option value="fp16">FP16</option>
        <option value="int8">INT8</option>
      </select>

      <h3>步骤</h3>
      <ol>
        <li>
          <button onClick={handleDownload}>下载 model.json</button>
        </li>
        <li>
          安装 CLI（首次）：
          <code>pip install nn-architect-cli[{target}]</code>
        </li>
        <li>
          运行命令：
          <pre><code>{command}</code></pre>
          <button onClick={() => navigator.clipboard.writeText(command)}>复制命令</button>
        </li>
      </ol>
    </div>
  );
}
```

## 6. 依赖矩阵

CLI 包用 extras 安装，避免不需要的人也装一堆 ML 库：

```toml
# pyproject.toml
[project]
name = "nn-architect-cli"
dependencies = [
  "typer>=0.9",
  "torch>=2.0",
  "onnx>=1.15",
]

[project.optional-dependencies]
coreml = ["coremltools>=7.0"]
tflite = ["tensorflow>=2.15"]
tensorrt = ["tensorrt"]   # 用户自己处理（NVIDIA SDK）
openvino = ["openvino>=2024.0"]
all = ["nn-architect-cli[coreml,tflite,openvino]"]
```

## 7. 测试

CLI 测试用 pytest：

```python
# tests/test_coreml.py
import json
from pathlib import Path
import pytest

@pytest.fixture
def simple_cnn_json():
    return {
        "inputShape": [1, 3, 32, 32],
        "nodes": [
            {"id": "c1", "type": "Conv2d", "params": {"in_channels": 3, "out_channels": 16, "kernel_size": 3, "padding": 1}},
            {"id": "r1", "type": "ReLU", "params": {}},
            {"id": "p1", "type": "AdaptiveAvgPool2d", "params": {"output_size": [1, 1]}},
            {"id": "f1", "type": "Flatten", "params": {"start_dim": 1, "end_dim": -1}},
            {"id": "l1", "type": "Linear", "params": {"in_features": 16, "out_features": 10}},
        ],
        "edges": [],
    }

def test_compile_coreml(simple_cnn_json, tmp_path):
    from nn_architect_cli.compilers.coreml import compile_coreml
    output = tmp_path / "model.mlmodel"
    compile_coreml(simple_cnn_json, output)
    assert output.exists()
    assert output.stat().st_size > 0

# 类似测试 tflite / onnx / openvino
```

集成测试：在浏览器端 mock UI 流程，CLI 端跑真实命令。

## 8. 性能预算

| 操作 | 目标 |
|---|---|
| UI 生成 model.json | < 100ms |
| CLI 启动 + load JSON | < 2s |
| CoreML 编译（ResNet18） | < 30s |
| TFLite 编译（ResNet18） | < 20s |
| 输出文件大小（INT8 量化后） | < 25% 原始 |

## 9. 错误处理

| 错误 | 处理 |
|---|---|
| 用户没装 CLI | UI 提供安装指引 + 链接到 PyPI |
| 缺 extras（如没装 coremltools） | CLI 报错并提示 `pip install nn-architect-cli[coreml]` |
| 未知层类型 | CLI 报错指出具体不支持的层名 |
| 量化精度损失太大 | CLI warn 但仍输出 |
| Tracing 失败（动态 shape） | 提示用户简化网络 / 改用 onnx |

## 10. 文件清单

- `nn-architect-cli/pyproject.toml`
- `nn-architect-cli/src/nn_architect_cli/cli.py`
- `nn-architect-cli/src/nn_architect_cli/loaders/from_json.py`
- `nn-architect-cli/src/nn_architect_cli/compilers/coreml.py`
- `nn-architect-cli/src/nn_architect_cli/compilers/tflite.py`
- `nn-architect-cli/src/nn_architect_cli/compilers/tensorrt.py`
- `nn-architect-cli/src/nn_architect_cli/compilers/openvino.py`
- `nn-architect-cli/src/nn_architect_cli/compilers/onnx.py`
- `nn-architect-cli/tests/test_*.py`
- `src/components/ExportDialog.tsx`（前端）
- `src/exporters/jsonExporter.ts`（前端）
- 文档：`docs/v2-roadmap/phase-4-ecosystem/cli-user-guide.md`
