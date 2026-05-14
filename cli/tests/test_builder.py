# -*- coding: utf-8 -*-
"""Tests for the PyTorch model builder."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from nn_architect_cli.builder import build_pytorch_model, supported_layer_types
from nn_architect_cli.ir import NetworkGraph


def _mlp_graph_dict() -> dict:
    return {
        "inputShape": [1, 16],
        "nodes": [
            {
                "id": "l1",
                "type": "Linear",
                "params": {"in_features": 16, "out_features": 32},
                "position": {"x": 0, "y": 0},
            },
            {
                "id": "r1",
                "type": "ReLU",
                "params": {},
                "position": {"x": 1, "y": 0},
            },
            {
                "id": "l2",
                "type": "Linear",
                "params": {"in_features": 32, "out_features": 10},
                "position": {"x": 2, "y": 0},
            },
        ],
        "edges": [
            {"id": "e1", "sourceId": "l1", "targetId": "r1"},
            {"id": "e2", "sourceId": "r1", "targetId": "l2"},
        ],
    }


def test_build_pytorch_model_returns_module() -> None:
    graph = NetworkGraph.from_dict(_mlp_graph_dict())
    model = build_pytorch_model(graph)

    assert isinstance(model, nn.Module)


def test_build_pytorch_model_parameter_count() -> None:
    graph = NetworkGraph.from_dict(_mlp_graph_dict())
    model = build_pytorch_model(graph)

    # Linear(16,32): 16*32 + 32 = 544
    # Linear(32,10): 32*10 + 10 = 330
    expected = (16 * 32 + 32) + (32 * 10 + 10)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == expected


def test_build_pytorch_model_forward_shape() -> None:
    graph = NetworkGraph.from_dict(_mlp_graph_dict())
    model = build_pytorch_model(graph)
    model.eval()

    x = torch.zeros(4, 16)
    with torch.no_grad():
        y = model(x)

    assert y.shape == (4, 10)


def test_unsupported_layer_raises_not_implemented() -> None:
    graph_dict = {
        "inputShape": [1, 3, 32, 32],
        "nodes": [
            {
                "id": "x1",
                "type": "MultiHeadAttention",
                "params": {"embed_dim": 64, "num_heads": 4, "dropout": 0.0},
                "position": {"x": 0, "y": 0},
            }
        ],
        "edges": [],
    }
    graph = NetworkGraph.from_dict(graph_dict)
    with pytest.raises(NotImplementedError, match="MultiHeadAttention"):
        build_pytorch_model(graph)


def test_supported_layer_types_contains_mvp_set() -> None:
    supported = set(supported_layer_types())
    expected = {
        "Conv2d",
        "Linear",
        "ReLU",
        "BatchNorm2d",
        "MaxPool2d",
        "AdaptiveAvgPool2d",
        "Flatten",
        "Dropout",
    }
    assert expected.issubset(supported)
