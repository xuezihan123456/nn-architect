# -*- coding: utf-8 -*-
"""OpenVINO compiler stub.

Activate by installing the ``openvino`` extra:

    pip install "nn-architect-cli[openvino]"
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from torch import nn

PathLike = Union[str, Path]


def compile_openvino(
    model: nn.Module,
    input_shape: Sequence[int],
    out_path: PathLike,
) -> Path:
    """Compile ``model`` to an OpenVINO IR directory."""
    try:
        import openvino  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "openvino is not installed. Install nn-architect-cli[openvino] "
            "to enable OpenVINO export."
        ) from exc

    raise NotImplementedError(
        "OpenVINO conversion pipeline is not yet implemented in this MVP."
    )


__all__ = ["compile_openvino"]
