"""Declarative decision-tree schema with strict DAG validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

NodeType = Literal["binary", "multiclass"]

_NODE_TYPES = get_args(NodeType)


@dataclass
class NodeSpec:
    """One decision node.

    ``parent_trigger`` is the parent class that activates this node, and
    ``threshold`` is both the hard-routing gate for this node's children and the
    minimum score for emitting events from this node.
    """

    id: str
    type: NodeType
    classes: list[str]
    parent: str | None = None
    parent_trigger: str | None = None
    threshold: float = 0.5
    lookahead_windows: int = 0
    description: str = ""


@dataclass
class TreeSpec:
    """A validated decision tree; construction raises ``ValueError`` if malformed."""

    name: str
    version: str
    backbone: str
    window_s: float
    stride_s: float
    nodes: dict[str, NodeSpec]
    root_id: str

    def __post_init__(self) -> None:
        for field_name in ("window_s", "stride_s"):
            value = getattr(self, field_name)
            if not _is_number(value) or value <= 0:
                raise ValueError(f"{field_name} must be a positive number, got {value!r}.")
        if not self.nodes:
            raise ValueError("Tree must define at least one node in 'nodes'.")
        for key, node in self.nodes.items():
            if key != node.id:
                raise ValueError(f"Node key {key!r} does not match node id {node.id!r}.")
            _validate_node(node)
        for node in self.nodes.values():
            _validate_link(node, self.nodes)
        # Checked before the root count so a fully cyclic graph is reported as a cycle.
        _check_acyclic(self.nodes)
        if self.root_id != _find_root(self.nodes):
            raise ValueError(f"root_id {self.root_id!r} is not the parentless root node.")

    def topological_order(self) -> list[NodeSpec]:
        """Return nodes parents-first (breadth-first, siblings in declaration order)."""
        order = [self.nodes[self.root_id]]
        for current in order:  # Grows while iterating: a BFS queue.
            order.extend(n for n in self.nodes.values() if n.parent == current.id)
        return order

    def path_to_root(self, node_id: str) -> list[NodeSpec]:
        """Return the chain from ``node_id`` up to and including the root."""
        if node_id not in self.nodes:
            raise ValueError(f"Unknown node {node_id!r}.")
        path = [self.nodes[node_id]]
        while path[-1].parent is not None:
            path.append(self.nodes[path[-1].parent])
        return path


def load_tree_spec(path: str | Path) -> TreeSpec:
    """Load and validate a YAML tree spec."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return tree_spec_from_dict(data)


def tree_spec_from_dict(data: dict[str, Any]) -> TreeSpec:
    """Build a validated ``TreeSpec`` from a plain dict.

    ``nodes`` may be a list of node mappings with an ``id`` key, or a mapping of
    id to node fields. ``root_id`` is optional and inferred when omitted.

    Raises:
        ValueError: If fields are missing, unknown, or invalid, or if the nodes do
            not form a single acyclic tree.
    """
    _check_keys(data, TreeSpec, optional={"root_id"}, where="tree spec")
    nodes = _parse_nodes(data["nodes"])
    root_id = data.get("root_id")
    if root_id is None:
        # Placeholder when there is no root; TreeSpec validation reports why.
        root_id = next((n.id for n in nodes.values() if n.parent is None), "")
    return TreeSpec(
        name=str(data["name"]),
        version=str(data["version"]),
        backbone=str(data["backbone"]),
        window_s=data["window_s"],
        stride_s=data["stride_s"],
        nodes=nodes,
        root_id=root_id,
    )


def _parse_nodes(raw: Any) -> dict[str, NodeSpec]:
    if isinstance(raw, Mapping):
        items = []
        for node_id, body in raw.items():
            if not isinstance(body, Mapping):
                raise ValueError(f"Node {node_id!r} must be a mapping.")
            if body.get("id", node_id) != node_id:
                raise ValueError(f"Node key {node_id!r} does not match node id {body['id']!r}.")
            items.append({"id": node_id, **body})
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("'nodes' must be a list or a mapping of nodes.")

    nodes: dict[str, NodeSpec] = {}
    optional = {"parent", "parent_trigger", "threshold", "lookahead_windows", "description"}
    for i, item in enumerate(items):
        where = f"node {item.get('id', i)!r}" if isinstance(item, Mapping) else f"node #{i}"
        _check_keys(item, NodeSpec, optional=optional, where=where)
        node = NodeSpec(**item)
        if isinstance(node.classes, (list, tuple)):
            node.classes = list(node.classes)  # Do not alias the caller's data.
        if node.id in nodes:
            raise ValueError(f"Duplicate node id {node.id!r}.")
        nodes[node.id] = node
    return nodes


def _check_keys(data: Any, cls: type, optional: set[str], where: str) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(data).__name__}.")
    allowed = {f.name for f in fields(cls)}
    missing = sorted(allowed - optional - set(data))
    if missing:
        raise ValueError(f"{where} is missing required fields: {missing}.")
    unknown = sorted(str(k) for k in set(data) - allowed)
    if unknown:
        raise ValueError(f"{where} has unknown fields: {unknown}.")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_node(node: NodeSpec) -> None:
    where = f"Node {node.id!r}"
    if not isinstance(node.id, str) or not node.id:
        raise ValueError(f"{where}: id must be a non-empty string.")
    if node.type not in _NODE_TYPES:
        raise ValueError(f"{where}: type must be one of {_NODE_TYPES}, got {node.type!r}.")
    if not isinstance(node.classes, list) or not all(isinstance(c, str) for c in node.classes):
        raise ValueError(
            f"{where}: classes must be a list of strings, got {node.classes!r} "
            "(quote YAML values such as 'yes', 'no', and numbers)."
        )
    if len(set(node.classes)) != len(node.classes):
        raise ValueError(f"{where}: duplicate classes in {node.classes!r}.")
    if node.type == "binary" and len(node.classes) != 2:
        raise ValueError(f"{where}: binary nodes need exactly 2 classes.")
    if len(node.classes) < 2:
        raise ValueError(f"{where}: at least 2 classes are required.")
    if not _is_number(node.threshold) or not 0.0 <= node.threshold <= 1.0:
        raise ValueError(f"{where}: threshold must be in [0, 1], got {node.threshold!r}.")
    lookahead = node.lookahead_windows
    if not isinstance(lookahead, int) or isinstance(lookahead, bool) or lookahead < 0:
        raise ValueError(f"{where}: lookahead_windows must be an int >= 0, got {lookahead!r}.")


def _validate_link(node: NodeSpec, nodes: dict[str, NodeSpec]) -> None:
    if node.parent is None:
        if node.parent_trigger is not None:
            raise ValueError(f"Node {node.id!r}: parent_trigger is set but parent is not.")
        return
    if node.parent not in nodes:
        raise ValueError(f"Node {node.id!r}: unknown parent {node.parent!r}.")
    parent_classes = nodes[node.parent].classes
    if node.parent_trigger not in parent_classes:
        raise ValueError(
            f"Node {node.id!r}: parent_trigger {node.parent_trigger!r} is not a class of "
            f"parent {node.parent!r} {parent_classes!r}."
        )


def _check_acyclic(nodes: dict[str, NodeSpec]) -> None:
    # Each node has at most one parent, so the DFS is a walk along parent links.
    done: set[str] = set()
    for start in nodes:
        path: list[str] = []
        current: str | None = start
        while current is not None and current not in done:
            if current in path:
                cycle = path[path.index(current) :] + [current]
                raise ValueError(f"Cycle detected in tree: {' -> '.join(cycle)}.")
            path.append(current)
            current = nodes[current].parent
        done.update(path)


def _find_root(nodes: dict[str, NodeSpec]) -> str:
    roots = [n.id for n in nodes.values() if n.parent is None]
    if len(roots) != 1:
        raise ValueError(f"Tree must have exactly one root node, found {roots}.")
    return roots[0]
