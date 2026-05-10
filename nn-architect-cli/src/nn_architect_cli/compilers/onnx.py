from __future__ import annotations

from pathlib import Path
from typing import Any

from ..loaders.from_json import load_pytorch_model, normalize_graph
from ..utils import ensure_parent_dir, require_module


def compile_onnx(graph: dict[str, Any], output_path: Path, opset: int = 17) -> None:
    require_module("torch", "pip install nn-architect-cli[onnx]")
    require_module("onnx", "pip install nn-architect-cli[onnx]")
    import torch

    normalized = normalize_graph(graph)
    model = load_pytorch_model(graph)
    model.eval()
    dummy = torch.randn(*normalized.input_shape)

    ensure_parent_dir(output_path)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
