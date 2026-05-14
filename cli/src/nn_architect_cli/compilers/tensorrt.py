# -*- coding: utf-8 -*-
"""TensorRT compiler stub.

Activate by installing the ``tensorrt`` extra and the NVIDIA SDK:

    pip install "nn-architect-cli[tensorrt]"
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from torch import nn

PathLike = Union[str, Path]


def compile_tensorrt(
    model: nn.Module,
    input_shape: Sequence[int],
    out_path: PathLike,
) -> Path:
    """Compile ``model`` to a TensorRT engine plan file."""
    try:
        import tensorrt as trt  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "tensorrt is not installed. Install nn-architect-cli[tensorrt] "
            "and the NVIDIA TensorRT SDK to enable engine export."
        ) from exc

    raise NotImplementedError(
        "TensorRT engine build is not yet implemented in this MVP."
    )


__all__ = ["compile_tensorrt"]
