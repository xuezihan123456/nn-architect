from __future__ import annotations

import pytest

from nn_architect_cli.loaders.from_json import normalize_graph
from nn_architect_cli.utils import validate_quantize


def test_normalize_v2_graph() -> None:
    graph = normalize_graph({
        "version": 2,
        "schema": "nn-architect/network-graph",
        "inputShape": [1, 3, 32, 32],
        "nodes": [{"id": "conv1", "type": "Conv2d", "params": {}}],
        "edges": [],
    })
    assert graph.input_shape == [1, 3, 32, 32]
    assert graph.nodes[0]["type"] == "Conv2d"


def test_rejects_invalid_input_shape() -> None:
    with pytest.raises(ValueError):
        normalize_graph({"inputShape": [1, 0], "nodes": [], "edges": []})


@pytest.mark.parametrize("value", [None, "none", "fp16", "int8"])
def test_quantize_valid_values(value: str | None) -> None:
    assert validate_quantize(value) in {None, "fp16", "int8"}


def test_quantize_rejects_unknown_value() -> None:
    with pytest.raises(ValueError):
        validate_quantize("int4")
