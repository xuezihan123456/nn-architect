from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .onnx import compile_onnx
from ..utils import ensure_parent_dir


def compile_tensorrt(graph: dict[str, Any], output_path: Path, opset: int = 17) -> None:
    trtexec = shutil.which("trtexec")
    if trtexec is None:
        raise RuntimeError("TensorRT requires NVIDIA trtexec on PATH. Install TensorRT SDK first.")

    ensure_parent_dir(output_path)
    with tempfile.TemporaryDirectory() as temp_dir:
        onnx_path = Path(temp_dir) / "model.onnx"
        compile_onnx(graph, onnx_path, opset=opset)
        subprocess.run(
            [trtexec, f"--onnx={onnx_path}", f"--saveEngine={output_path}"],
            check=True,
        )
