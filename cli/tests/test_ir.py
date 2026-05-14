# -*- coding: utf-8 -*-
"""Tests for the NetworkGraph IR loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nn_architect_cli.ir import NetworkGraph, load_graph

FIXTURE = Path(__file__).parent / "fixtures" / "mlp.json"


def test_load_graph_parses_fixture() -> None:
    graph = load_graph(FIXTURE)

    assert isinstance(graph, NetworkGraph)
    assert graph.input_shape == [1, 16]
    assert len(graph.nodes) == 3
    assert [n.type for n in graph.nodes] == ["Linear", "ReLU", "Linear"]
    assert len(graph.edges) == 2


def test_node_by_id_roundtrip() -> None:
    graph = load_graph(FIXTURE)
    node = graph.node_by_id("r1")
    assert node.type == "ReLU"
    assert node.params == {}

    with pytest.raises(KeyError):
        graph.node_by_id("does-not-exist")


def test_topological_order_respects_edges() -> None:
    graph = load_graph(FIXTURE)
    ordered = graph.topological_order()
    ids = [n.id for n in ordered]
    assert ids == ["l1", "r1", "l2"]


def test_missing_input_shape_raises() -> None:
    bad = {"nodes": []}
    with pytest.raises(ValueError, match="inputShape"):
        NetworkGraph.from_dict(bad)


def test_missing_nodes_raises() -> None:
    bad = {"inputShape": [1, 16]}
    with pytest.raises(ValueError, match="nodes"):
        NetworkGraph.from_dict(bad)


def test_metadata_preserved() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    graph = NetworkGraph.from_dict(raw)
    assert graph.metadata is not None
    assert graph.metadata.get("source") == "manual"
