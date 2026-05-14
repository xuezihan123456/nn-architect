from __future__ import annotations

from pathlib import Path
from typing import Any

from ..loaders.from_json import load_pytorch_model, normalize_graph
from ..utils import ensure_parent_dir, require_module, validate_quantize


def compile_coreml(graph: dict[str, Any], output_path: Path, quantize: str | None = None) -> None:
    require_module("torch", "pip install nn-architect-cli[coreml]")
    require_module("coremltools", "pip install nn-architect-cli[coreml]")
    import coremltools as ct
    import torch

    quantize = validate_quantize(quantize)
    normalized = normalize_graph(graph)
    model = load_pytorch_model(graph)
    model.eval()
    traced = torch.jit.trace(model, torch.randn(*normalized.input_shape))

    converted = ct.convert(
        traced,
        inputs=[ct.TensorType(shape=normalized.input_shape)],
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.iOS16,
    )

    if quantize == "fp16":
        converted = ct.compression_utils.convert_neural_network_weights_to_fp16(converted)
    elif quantize == "int8":
        raise ValueError("CoreML int8 quantization requires calibration data and is not supported by this CLI skeleton.")

    ensure_parent_dir(output_path)
    converted.save(str(output_path))
