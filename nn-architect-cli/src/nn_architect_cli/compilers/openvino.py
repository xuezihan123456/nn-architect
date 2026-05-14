from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from .onnx import compile_onnx
from ..utils import ensure_parent_dir, require_module


def compile_openvino(graph: dict[str, Any], output_path: Path, opset: int = 17) -> None:
    require_module("openvino", "pip install nn-architect-cli[openvino]")
    import openvino as ov

    ensure_parent_dir(output_path)
    with tempfile.TemporaryDirectory() as temp_dir:
        onnx_path = Path(temp_dir) / "model.onnx"
        compile_onnx(graph, onnx_path, opset=opset)
        model = ov.convert_model(str(onnx_path))
        ov.save_model(model, str(output_path))
