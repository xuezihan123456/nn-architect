# -*- coding: utf-8 -*-
"""ONNX compiler backend.

Uses ``torch.onnx.export`` with opset 17 by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import torch
from torch import nn

PathLike = Union[str, Path]


def compile_onnx(
    model: nn.Module,
    input_shape: Sequence[int],
    out_path: PathLike,
    *,
    opset: int = 17,
    input_name: str = "input",
    output_name: str = "output",
) -> Path:
    """Export ``model`` to ONNX at ``out_path``.

    Parameters
    ----------
    model:
        A PyTorch module produced by :func:`nn_architect_cli.builder.build_pytorch_model`.
    input_shape:
        Concrete input shape, e.g. ``[1, 3, 224, 224]``. The first dimension
        is treated as a dynamic batch axis in the resulting ONNX graph.
    out_path:
        Destination file path (``.onnx``). Parent directory is created.
    opset:
        ONNX opset version. Defaults to 17 (broad runtime support).
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    example = torch.zeros(*input_shape)

    dynamic_axes = None
    if len(input_shape) >= 1:
        dynamic_axes = {
            input_name: {0: "batch"},
            output_name: {0: "batch"},
        }

    with torch.no_grad():
        torch.onnx.export(
            model,
            example,
            str(out),
            input_names=[input_name],
            output_names=[output_name],
            opset_version=opset,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
        )

    return out


__all__ = ["compile_onnx"]
