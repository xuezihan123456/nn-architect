# -*- coding: utf-8 -*-
"""Build a ``torch.nn.Module`` from a :class:`NetworkGraph`.

The MVP supports a deliberately small subset of layer types. Anything else
raises :class:`NotImplementedError` so calling code can surface clear errors
to users.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import torch
from torch import nn

from .ir import NetworkGraph, Node

# Mapping of supported layer-type names to factories returning ``nn.Module``.
LayerFactory = Callable[[Dict[str, Any]], nn.Module]


def _build_conv2d(params: Dict[str, Any]) -> nn.Module:
    return nn.Conv2d(
        in_channels=int(params["in_channels"]),
        out_channels=int(params["out_channels"]),
        kernel_size=int(params["kernel_size"]),
        stride=int(params.get("stride", 1)),
        padding=int(params.get("padding", 0)),
    )


def _build_linear(params: Dict[str, Any]) -> nn.Module:
    return nn.Linear(
        in_features=int(params["in_features"]),
        out_features=int(params["out_features"]),
    )


def _build_relu(_: Dict[str, Any]) -> nn.Module:
    return nn.ReLU(inplace=False)


def _build_batchnorm2d(params: Dict[str, Any]) -> nn.Module:
    return nn.BatchNorm2d(num_features=int(params["num_features"]))


def _build_maxpool2d(params: Dict[str, Any]) -> nn.Module:
    kernel_size = int(params["kernel_size"])
    return nn.MaxPool2d(
        kernel_size=kernel_size,
        stride=int(params.get("stride", kernel_size)),
        padding=int(params.get("padding", 0)),
    )


def _build_adaptive_avg_pool2d(params: Dict[str, Any]) -> nn.Module:
    output_size = params.get("output_size", [1, 1])
    if isinstance(output_size, (list, tuple)):
        size: Tuple[int, ...] = tuple(int(v) for v in output_size)
    else:
        size = (int(output_size), int(output_size))
    return nn.AdaptiveAvgPool2d(size)


def _build_flatten(params: Dict[str, Any]) -> nn.Module:
    return nn.Flatten(
        start_dim=int(params.get("start_dim", 1)),
        end_dim=int(params.get("end_dim", -1)),
    )


def _build_dropout(params: Dict[str, Any]) -> nn.Module:
    return nn.Dropout(p=float(params.get("p", 0.5)))


SUPPORTED_LAYERS: Dict[str, LayerFactory] = {
    "Conv2d": _build_conv2d,
    "Linear": _build_linear,
    "ReLU": _build_relu,
    "BatchNorm2d": _build_batchnorm2d,
    "MaxPool2d": _build_maxpool2d,
    "AdaptiveAvgPool2d": _build_adaptive_avg_pool2d,
    "Flatten": _build_flatten,
    "Dropout": _build_dropout,
}


def supported_layer_types() -> Tuple[str, ...]:
    """Return the tuple of layer type names the builder currently supports."""
    return tuple(SUPPORTED_LAYERS.keys())


def build_layer(node: Node) -> nn.Module:
    """Build a single ``nn.Module`` for the given node."""
    factory = SUPPORTED_LAYERS.get(node.type)
    if factory is None:
        raise NotImplementedError(
            f"Layer type {node.type!r} is not yet supported by "
            f"nn-architect-cli builder. Supported: "
            f"{', '.join(sorted(SUPPORTED_LAYERS))}"
        )
    return factory(node.params)


class SequentialFromGraph(nn.Module):
    """Sequential wrapper that runs layers in topological order."""

    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        for layer in self.layers:
            x = layer(x)
        return x


def build_pytorch_model(graph: NetworkGraph) -> nn.Module:
    """Build a ``torch.nn.Module`` from a :class:`NetworkGraph`.

    The MVP treats the graph as a single sequential chain after topological
    sorting. Split/Merge/Residual support will arrive in a later milestone.
    """
    ordered_nodes = graph.topological_order()
    modules = nn.ModuleList([build_layer(node) for node in ordered_nodes])
    return SequentialFromGraph(modules)


__all__ = [
    "SUPPORTED_LAYERS",
    "SequentialFromGraph",
    "build_layer",
    "build_pytorch_model",
    "supported_layer_types",
]
