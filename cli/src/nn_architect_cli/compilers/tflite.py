# -*- coding: utf-8 -*-
"""TensorFlow Lite compiler stub.

Activate by installing the ``tflite`` extra:

    pip install "nn-architect-cli[tflite]"
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from torch import nn

PathLike = Union[str, Path]


def compile_tflite(
    model: nn.Module,
    input_shape: Sequence[int],
    out_path: PathLike,
) -> Path:
    """Compile ``model`` to a TensorFlow Lite ``.tflite`` file."""
    try:
        import tensorflow as tf  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "tensorflow is not installed. Install nn-architect-cli[tflite] "
            "to enable TFLite export."
        ) from exc

    # Real implementation would route PyTorch -> ONNX -> TF -> TFLite or use
    # an equivalent converter. This stub fails loudly until that lands.
    raise NotImplementedError(
        "TFLite conversion pipeline is not yet implemented in this MVP."
    )


__all__ = ["compile_tflite"]
