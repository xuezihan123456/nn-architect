# -*- coding: utf-8 -*-
"""In-memory representation of the NN-Architect NetworkGraph schema.

This module deliberately uses plain ``dataclasses`` + ``json.loads`` rather
than pydantic so the base install stays light and free of extra runtime
dependencies. The shapes mirror ``src/types/index.ts`` in the TypeScript app.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Shape is 1-4D in the UI but we accept any list of ints here.
Shape = List[int]

JsonDict = Dict[str, Any]


@dataclass(frozen=True)
class Position:
    """Canvas position metadata (informational only)."""

    x: float = 0.0
    y: float = 0.0


@dataclass
class Node:
    """A single layer in the network."""

    id: str
    type: str
    params: Dict[str, Any] = field(default_factory=dict)
    input_shape: Optional[Shape] = None
    output_shape: Optional[Shape] = None
    position: Position = field(default_factory=Position)

    @classmethod
    def from_dict(cls, data: JsonDict) -> "Node":
        pos_raw = data.get("position") or {}
        return cls(
            id=str(data["id"]),
            type=str(data["type"]),
            params=dict(data.get("params") or {}),
            input_shape=list(data["inputShape"]) if data.get("inputShape") else None,
            output_shape=list(data["outputShape"]) if data.get("outputShape") else None,
            position=Position(
                x=float(pos_raw.get("x", 0.0)),
                y=float(pos_raw.get("y", 0.0)),
            ),
        )


@dataclass
class Edge:
    """A directed edge between two nodes."""

    id: str
    source_id: str
    target_id: str

    @classmethod
    def from_dict(cls, data: JsonDict) -> "Edge":
        return cls(
            id=str(data["id"]),
            source_id=str(data["sourceId"]),
            target_id=str(data["targetId"]),
        )


@dataclass
class NetworkGraph:
    """Full network graph: nodes, edges, input shape, optional metadata."""

    nodes: List[Node]
    edges: List[Edge]
    input_shape: Shape
    metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: JsonDict) -> "NetworkGraph":
        if "nodes" not in data:
            raise ValueError("NetworkGraph JSON missing 'nodes' field")
        if "inputShape" not in data:
            raise ValueError("NetworkGraph JSON missing 'inputShape' field")

        nodes = [Node.from_dict(n) for n in data["nodes"]]
        edges = [Edge.from_dict(e) for e in (data.get("edges") or [])]
        input_shape = [int(d) for d in data["inputShape"]]
        metadata = data.get("metadata")

        return cls(
            nodes=nodes,
            edges=edges,
            input_shape=input_shape,
            metadata=metadata,
        )

    def node_by_id(self, node_id: str) -> Node:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(f"No node with id={node_id!r}")

    def topological_order(self) -> List[Node]:
        """Return nodes in topological order based on edges.

        Falls back to insertion order when there are no edges (a common case
        for the simple sequential graphs the MVP emits)."""
        if not self.edges:
            return list(self.nodes)

        in_degree: Dict[str, int] = {n.id: 0 for n in self.nodes}
        adjacency: Dict[str, List[str]] = {n.id: [] for n in self.nodes}
        for edge in self.edges:
            if edge.target_id not in in_degree or edge.source_id not in in_degree:
                raise ValueError(
                    f"Edge {edge.id} references unknown node "
                    f"({edge.source_id} -> {edge.target_id})"
                )
            in_degree[edge.target_id] += 1
            adjacency[edge.source_id].append(edge.target_id)

        # Stable Kahn's algorithm using insertion order.
        order_index = {n.id: i for i, n in enumerate(self.nodes)}
        ready = sorted(
            [nid for nid, deg in in_degree.items() if deg == 0],
            key=lambda nid: order_index[nid],
        )
        ordered: List[Node] = []
        while ready:
            nid = ready.pop(0)
            ordered.append(self.node_by_id(nid))
            successors = sorted(adjacency[nid], key=lambda x: order_index[x])
            for succ in successors:
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    ready.append(succ)
            ready.sort(key=lambda x: order_index[x])

        if len(ordered) != len(self.nodes):
            raise ValueError("NetworkGraph has cycles or disconnected nodes")
        return ordered


def load_graph(path: Union[str, Path]) -> NetworkGraph:
    """Load a NetworkGraph JSON file from disk (UTF-8)."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw)
    return NetworkGraph.from_dict(data)


__all__ = [
    "Edge",
    "NetworkGraph",
    "Node",
    "Position",
    "Shape",
    "load_graph",
]
