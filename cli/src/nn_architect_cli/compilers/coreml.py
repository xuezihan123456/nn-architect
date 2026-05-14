# -*- coding: utf-8 -*-
"""CoreML compiler stub.

Activate by installing the ``coreml`` extra:

    pip install "nn-architect-cli[coreml]"

CoreML conversion requires macOS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from torch import nn

PathLike = Union[str, Path]


def compile_coreml(
    model: nn.Module,
    input_shape: Sequence[int],
    out_path: PathLike,
) -> Path:
    """Compile ``model`` to a CoreML ``.mlpackage`` file."""
    try:
        import coremltools as ct  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised by stub test
        raise RuntimeError(
            "coremltools is not installed. Install nn-architect-cli[coreml] "
            "to enable CoreML export."
        ) from exc

    import torch  # noqa: F401  # local import keeps base import light

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    example = torch.zeros(*input_shape)
    traced = torch.jit.trace(model, example)
    mlmodel = ct.convert(  # type: ignore[name-defined]
        traced,
        inputs=[ct.TensorType(shape=tuple(input_shape))],  # type: ignore[name-defined]
        minimum_deployment_target=ct.target.iOS16,  # type: ignore[name-defined]
    )
    mlmodel.save(str(out))
    return out


__all__ = ["compile_coreml"]
