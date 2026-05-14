from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..utils import require_module


@dataclass(frozen=True)
class NormalizedGraph:
    input_shape: list[int]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]


def normalize_graph(payload: dict[str, Any]) -> NormalizedGraph:
    graph = payload
    if payload.get("schema") == "nn-architect/network-graph":
        graph = payload

    input_shape = graph.get("inputShape")
    nodes = graph.get("nodes")
    edges = graph.get("edges", [])

    if not isinstance(input_shape, list) or not all(isinstance(dim, int) and dim > 0 for dim in input_shape):
        raise ValueError("model JSON must contain a positive integer inputShape array")
    if not isinstance(nodes, list):
        raise ValueError("model JSON must contain a nodes array")
    if not isinstance(edges, list):
        raise ValueError("model JSON edges must be an array")

    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError(f"node {index} must be an object")
        if not isinstance(node.get("type"), str):
            raise ValueError(f"node {index} is missing string type")
        if not isinstance(node.get("params", {}), dict):
            raise ValueError(f"node {index} params must be an object")

    return NormalizedGraph(input_shape=input_shape, nodes=nodes, edges=edges)


def _pair(value: int | list[int] | tuple[int, int]) -> int | tuple[int, int]:
    if isinstance(value, list):
        return tuple(value)
    return value


def load_pytorch_model(payload: dict[str, Any]):
    require_module("torch", "pip install nn-architect-cli[onnx]")
    import torch
    import torch.nn as nn

    graph = normalize_graph(payload)

    class GeneratedNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([self._build_layer(node) for node in graph.nodes])

        def forward(self, x):
            for layer in self.layers:
                if isinstance(layer, nn.MultiheadAttention):
                    x, _ = layer(x, x, x)
                else:
                    x = layer(x)
            return x

        def _build_layer(self, node: dict[str, Any]):
            layer_type = node["type"]
            params = node.get("params", {})

            if layer_type == "Conv2d":
                return nn.Conv2d(
                    params["in_channels"],
                    params["out_channels"],
                    kernel_size=_pair(params.get("kernel_size", 3)),
                    stride=_pair(params.get("stride", 1)),
                    padding=_pair(params.get("padding", 0)),
                )
            if layer_type == "Linear":
                return nn.Linear(params["in_features"], params["out_features"])
            if layer_type == "BatchNorm2d":
                return nn.BatchNorm2d(params["num_features"])
            if layer_type == "ReLU":
                return nn.ReLU()
            if layer_type == "MaxPool2d":
                return nn.MaxPool2d(
                    kernel_size=_pair(params.get("kernel_size", 2)),
                    stride=_pair(params.get("stride", params.get("kernel_size", 2))),
                    padding=_pair(params.get("padding", 0)),
                )
            if layer_type == "AdaptiveAvgPool2d":
                return nn.AdaptiveAvgPool2d(tuple(params.get("output_size", [1, 1])))
            if layer_type == "Flatten":
                return nn.Flatten(params.get("start_dim", 1), params.get("end_dim", -1))
            if layer_type == "Dropout":
                return nn.Dropout(params.get("p", 0.5))
            if layer_type == "MultiHeadAttention":
                return nn.MultiheadAttention(
                    embed_dim=params["embed_dim"],
                    num_heads=params["num_heads"],
                    dropout=params.get("dropout", 0.0),
                    batch_first=True,
                )
            if layer_type in {"Split", "Merge"}:
                return nn.Identity()

            raise ValueError(f"Unsupported layer type for PyTorch loader: {layer_type}")

    return GeneratedNetwork()


def load_tf_model(payload: dict[str, Any]):
    require_module("tensorflow", "pip install nn-architect-cli[tflite]")
    import tensorflow as tf

    graph = normalize_graph(payload)
    model = tf.keras.Sequential(name="nn_architect_generated")
    input_shape = graph.input_shape[1:]
    if len(input_shape) == 3:
        input_shape = [input_shape[1], input_shape[2], input_shape[0]]
    model.add(tf.keras.layers.Input(shape=tuple(input_shape)))

    for node in graph.nodes:
        params = node.get("params", {})
        layer_type = node["type"]
        if layer_type == "Conv2d":
            model.add(tf.keras.layers.Conv2D(params["out_channels"], params.get("kernel_size", 3), strides=params.get("stride", 1), padding="same" if params.get("padding", 0) else "valid"))
        elif layer_type == "Linear":
            model.add(tf.keras.layers.Dense(params["out_features"]))
        elif layer_type == "BatchNorm2d":
            model.add(tf.keras.layers.BatchNormalization())
        elif layer_type == "ReLU":
            model.add(tf.keras.layers.ReLU())
        elif layer_type == "MaxPool2d":
            model.add(tf.keras.layers.MaxPool2D(pool_size=params.get("kernel_size", 2), strides=params.get("stride", params.get("kernel_size", 2)), padding="same" if params.get("padding", 0) else "valid"))
        elif layer_type == "AdaptiveAvgPool2d":
            model.add(tf.keras.layers.GlobalAveragePooling2D(keepdims=True))
        elif layer_type == "Flatten":
            model.add(tf.keras.layers.Flatten())
        elif layer_type == "Dropout":
            model.add(tf.keras.layers.Dropout(params.get("p", 0.5)))
        elif layer_type in {"Split", "Merge"}:
            continue
        else:
            raise ValueError(f"Unsupported layer type for TensorFlow loader: {layer_type}")

    return model
