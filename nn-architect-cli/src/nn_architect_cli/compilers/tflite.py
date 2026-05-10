from __future__ import annotations

from pathlib import Path
from typing import Any

from ..loaders.from_json import load_tf_model
from ..utils import ensure_parent_dir, require_module, validate_quantize


def compile_tflite(graph: dict[str, Any], output_path: Path, quantize: str | None = None) -> None:
    require_module("tensorflow", "pip install nn-architect-cli[tflite]")
    import tensorflow as tf

    quantize = validate_quantize(quantize)
    model = load_tf_model(graph)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quantize == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

    ensure_parent_dir(output_path)
    output_path.write_bytes(converter.convert())
