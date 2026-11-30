"""JSON Canvas import with diff detection and TOON encoding for LLM context.

Imports edited JSON Canvas files and detects changes vs a baseline:
- Node additions/deletions/modifications
- Edge changes
- Position-based priority inference (central = important)

TOON encoding provides 40-65% token reduction when passing canvas context to LLMs.
Files on disk remain in standard JSON for Obsidian compatibility.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# JSON Canvas 1.0 specification enums and color grammar
VALID_NODE_TYPES = frozenset({"text", "file", "link", "group"})
VALID_EDGE_SIDES = frozenset({"top", "right", "bottom", "left"})
VALID_EDGE_ENDS = frozenset({"none", "arrow"})
VALID_BACKGROUND_STYLES = frozenset({"cover", "ratio", "repeat"})
VALID_COLOR_PRESETS = frozenset({"1", "2", "3", "4", "5", "6"})
_GROUP_ONLY_FIELDS = ("label", "background", "backgroundStyle")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


def _is_strict_int(value: Any) -> bool:
    """Return True only for exact Python integers (rejects float and bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_canvas_color(value: Any) -> bool:
    """Validate JSON Canvas 1.0 canvasColor (presets '1'..'6' or hex string)."""
    if not isinstance(value, str):
        return False
    return value in VALID_COLOR_PRESETS or bool(_HEX_COLOR_RE.match(value))


class ChangeType(str, Enum):
    """Types of changes detected in a canvas."""

    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    MOVED = "moved"


@dataclass
class NodeChange:
    """A change to a canvas node."""

    node_id: str
    change_type: ChangeType
    old_value: dict[str, Any] | None = None
    new_value: dict[str, Any] | None = None
    field_changes: dict[str, tuple[Any, Any]] = field(default_factory=dict)


@dataclass
class EdgeChange:
    """A change to a canvas edge."""

    edge_id: str
    change_type: ChangeType
    old_value: dict[str, Any] | None = None
    new_value: dict[str, Any] | None = None


@dataclass
class CanvasDiff:
    """Differences between two canvas states."""

    node_changes: list[NodeChange] = field(default_factory=list)
    edge_changes: list[EdgeChange] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        """Whether any changes were detected."""
        return bool(self.node_changes or self.edge_changes)

    @property
    def summary(self) -> str:
        """Human-readable summary of changes."""
        parts = []
        by_type = {}
        for nc in self.node_changes:
            by_type.setdefault(nc.change_type, []).append(nc.node_id)

        for ct, ids in by_type.items():
            parts.append(f"{ct.value}: {len(ids)} nodes")

        edge_by_type = {}
        for ec in self.edge_changes:
            edge_by_type.setdefault(ec.change_type, []).append(ec.edge_id)

        for ct, ids in edge_by_type.items():
            parts.append(f"{ct.value}: {len(ids)} edges")

        return "; ".join(parts) if parts else "No changes"


@dataclass
class CanvasConstraints:
    """Constraints inferred from canvas edits for use in planning.

    When a user edits a canvas, their changes encode priorities:
    - Central position = high importance
    - Larger nodes = more detail expected
    - Connected nodes = dependencies
    - Deleted nodes = not relevant
    - Added nodes = new requirements
    """

    priority_nodes: list[str] = field(default_factory=list)
    removed_nodes: list[str] = field(default_factory=list)
    added_requirements: list[str] = field(default_factory=list)
    dependency_edges: list[tuple[str, str]] = field(default_factory=list)
    position_weights: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "priority_nodes": self.priority_nodes,
            "removed_nodes": self.removed_nodes,
            "added_requirements": self.added_requirements,
            "dependency_edges": self.dependency_edges,
            "position_weights": self.position_weights,
        }


def parse_canvas(path: str | Path) -> dict[str, Any]:
    """Parse a JSON Canvas file.

    Args:
        path: Path to .canvas file

    Returns:
        Parsed canvas dict with 'nodes' and 'edges' keys

    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file is not valid JSON
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Canvas file not found: {path}")

    content = path.read_text()
    canvas = json.loads(content)

    # Validate basic structure
    if "nodes" not in canvas:
        canvas["nodes"] = []
    if "edges" not in canvas:
        canvas["edges"] = []

    return canvas


def compute_canvas_diff(baseline: dict[str, Any], current: dict[str, Any]) -> CanvasDiff:
    """Compute differences between two canvas states.

    Args:
        baseline: Original canvas state
        current: Current (edited) canvas state

    Returns:
        CanvasDiff with all detected changes
    """
    diff = CanvasDiff()

    # Index nodes by ID
    base_nodes = {n["id"]: n for n in baseline.get("nodes", [])}
    curr_nodes = {n["id"]: n for n in current.get("nodes", [])}

    # Find node changes
    all_node_ids = set(base_nodes.keys()) | set(curr_nodes.keys())

    for node_id in all_node_ids:
        base_node = base_nodes.get(node_id)
        curr_node = curr_nodes.get(node_id)

        if base_node is None:
            # New node added
            diff.node_changes.append(
                NodeChange(
                    node_id=node_id,
                    change_type=ChangeType.ADDED,
                    new_value=curr_node,
                )
            )
        elif curr_node is None:
            # Node removed
            diff.node_changes.append(
                NodeChange(
                    node_id=node_id,
                    change_type=ChangeType.REMOVED,
                    old_value=base_node,
                )
            )
        else:
            # Check for modifications
            field_changes = {}
            position_changed = False

            for key in set(base_node.keys()) | set(curr_node.keys()):
                old_val = base_node.get(key)
                new_val = curr_node.get(key)
                if old_val != new_val:
                    field_changes[key] = (old_val, new_val)
                    if key in ("x", "y"):
                        position_changed = True

            if field_changes:
                # Determine if it's a move or content modification
                content_keys = {
                    "text",
                    "file",
                    "subpath",
                    "url",
                    "color",
                    "label",
                    "background",
                    "backgroundStyle",
                    "width",
                    "height",
                }
                has_content_change = any(k in field_changes for k in content_keys)

                if has_content_change:
                    change_type = ChangeType.MODIFIED
                elif position_changed:
                    change_type = ChangeType.MOVED
                else:
                    change_type = ChangeType.MODIFIED

                diff.node_changes.append(
                    NodeChange(
                        node_id=node_id,
                        change_type=change_type,
                        old_value=base_node,
                        new_value=curr_node,
                        field_changes=field_changes,
                    )
                )

    # Index edges by ID
    base_edges = {e["id"]: e for e in baseline.get("edges", [])}
    curr_edges = {e["id"]: e for e in current.get("edges", [])}

    all_edge_ids = set(base_edges.keys()) | set(curr_edges.keys())

    for edge_id in all_edge_ids:
        base_edge = base_edges.get(edge_id)
        curr_edge = curr_edges.get(edge_id)

        if base_edge is None:
            diff.edge_changes.append(
                EdgeChange(
                    edge_id=edge_id,
                    change_type=ChangeType.ADDED,
                    new_value=curr_edge,
                )
            )
        elif curr_edge is None:
            diff.edge_changes.append(
                EdgeChange(
                    edge_id=edge_id,
                    change_type=ChangeType.REMOVED,
                    old_value=base_edge,
                )
            )
        elif base_edge != curr_edge:
            diff.edge_changes.append(
                EdgeChange(
                    edge_id=edge_id,
                    change_type=ChangeType.MODIFIED,
                    old_value=base_edge,
                    new_value=curr_edge,
                )
            )

    return diff


def extract_constraints(canvas: dict[str, Any], diff: CanvasDiff | None = None) -> CanvasConstraints:
    """Extract planning constraints from a canvas and optional diff.

    Args:
        canvas: Current canvas state
        diff: Optional diff from baseline (enables change-based constraints)

    Returns:
        CanvasConstraints for use in planning
    """
    constraints = CanvasConstraints()

    nodes = canvas.get("nodes", [])
    edges = canvas.get("edges", [])

    if not nodes:
        return constraints

    # Calculate canvas center
    xs = [n.get("x", 0) for n in nodes]
    ys = [n.get("y", 0) for n in nodes]
    center_x = sum(xs) / len(xs)
    center_y = sum(ys) / len(ys)

    # Calculate position weights (closer to center = higher weight)
    max_dist = max(
        ((n.get("x", 0) - center_x) ** 2 + (n.get("y", 0) - center_y) ** 2) ** 0.5
        for n in nodes
    ) or 1

    for node in nodes:
        node_id = node.get("id", "")
        x = node.get("x", 0)
        y = node.get("y", 0)
        dist = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5

        # Normalize: 1.0 = at center, 0.0 = furthest
        weight = 1.0 - (dist / max_dist) if max_dist > 0 else 1.0
        constraints.position_weights[node_id] = round(weight, 3)

    # Top priority = high weight nodes
    sorted_nodes = sorted(
        constraints.position_weights.items(),
        key=lambda x: x[1],
        reverse=True,
    )
    constraints.priority_nodes = [nid for nid, _ in sorted_nodes[:5]]

    # Extract dependencies from edges
    for edge in edges:
        from_id = edge.get("fromNode", "")
        to_id = edge.get("toNode", "")
        if from_id and to_id:
            constraints.dependency_edges.append((from_id, to_id))

    # Process diff if available
    if diff:
        for nc in diff.node_changes:
            if nc.change_type == ChangeType.REMOVED:
                constraints.removed_nodes.append(nc.node_id)
            elif nc.change_type == ChangeType.ADDED:
                # Extract text from new node as requirement
                text = nc.new_value.get("text", "") if nc.new_value else ""
                if text:
                    constraints.added_requirements.append(text[:200])

    return constraints


def load_canvas_for_llm(
    path: str | Path,
    baseline_path: str | Path | None = None,
    use_toon: bool = True,
) -> str:
    """Load a canvas and encode for LLM context.

    This is the primary entry point for getting canvas data into LLM context.
    Uses TOON encoding for 40-65% token reduction when available.

    Args:
        path: Path to current canvas file
        baseline_path: Optional path to baseline canvas (enables diff)
        use_toon: Whether to use TOON encoding (falls back to JSON if unavailable)

    Returns:
        Encoded string (TOON or JSON) suitable for LLM context
    """
    canvas = parse_canvas(path)

    diff = None
    if baseline_path:
        baseline = parse_canvas(baseline_path)
        diff = compute_canvas_diff(baseline, canvas)

    constraints = extract_constraints(canvas, diff)

    # Build context object
    context = {
        "canvas_summary": {
            "node_count": len(canvas.get("nodes", [])),
            "edge_count": len(canvas.get("edges", [])),
        },
        "constraints": constraints.to_dict(),
    }

    if diff and diff.has_changes:
        context["changes"] = diff.summary

    # Include high-priority nodes
    nodes_by_id = {n["id"]: n for n in canvas.get("nodes", [])}
    context["priority_nodes"] = []
    for node_id in constraints.priority_nodes[:5]:
        if node_id in nodes_by_id:
            node = nodes_by_id[node_id]
            context["priority_nodes"].append({
                "id": node_id,
                "text": node.get("text", "")[:300],
                "weight": constraints.position_weights.get(node_id, 0),
            })

    # Try TOON encoding
    if use_toon:
        try:
            from src.services.toon_encoder import encode, should_use_toon

            if should_use_toon(context):
                return encode(context)
        except ImportError:
            logger.debug("TOON not available, using JSON")

    # Fallback to compact JSON
    return json.dumps(context, separators=(",", ":"))


def apply_constraints_to_plan(
    plan: dict[str, Any],
    constraints: CanvasConstraints,
) -> dict[str, Any]:
    """Apply canvas-derived constraints to a task plan.

    Modifies plan priorities and filters based on canvas edits.

    Args:
        plan: Task plan dict (with 'steps' list)
        constraints: Constraints from canvas

    Returns:
        Modified plan with constraints applied
    """
    if "steps" not in plan:
        return plan

    # Remove steps for removed nodes
    if constraints.removed_nodes:
        plan["steps"] = [
            s for s in plan["steps"]
            if s.get("id") not in constraints.removed_nodes
        ]

    # Boost priority of high-weight steps
    for step in plan["steps"]:
        step_id = step.get("id", "")
        if step_id in constraints.position_weights:
            weight = constraints.position_weights[step_id]
            step["priority_boost"] = weight

    # Add new requirements as steps
    for i, req in enumerate(constraints.added_requirements):
        plan["steps"].append({
            "id": f"canvas_req_{i}",
            "description": req,
            "source": "canvas_edit",
            "priority_boost": 1.0,  # User-added = high priority
        })

    return plan


def validate_canvas_schema(canvas: dict[str, Any]) -> list[str]:
    """Validate a canvas strictly against JSON Canvas 1.0 specification.

    Enforces:
    - Top-level dict with optional list `nodes` and `edges`
    - Unique non-empty string `id` on all nodes and edges
    - Strict integer (non-bool, non-float) `x`, `y`, `width`, `height` (width/height >= 0)
    - Node `type` in {'text', 'file', 'link', 'group'} with type-required fields:
      - text: required string `text`
      - file: required non-empty string `file`, optional `#`-prefixed string `subpath`
      - link: required non-empty string `url`
      - group: optional string `label`, string `background`,
        `backgroundStyle` in {'cover', 'ratio', 'repeat'}
      - non-group nodes must not carry group-only fields (`label`, `background`, `backgroundStyle`)
    - Edge `fromNode`/`toNode` referencing declared nodes, optional `fromSide`/`toSide`
      in {'top', 'right', 'bottom', 'left'}, optional `fromEnd`/`toEnd` in {'none', 'arrow'},
      optional string `label`
    - Optional `color` matching JSON Canvas 1.0 `canvasColor` ('1'..'6' or hex)

    Args:
        canvas: Canvas dict to validate

    Returns:
        List of validation errors (empty if valid)
    """
    errors: list[str] = []

    if not isinstance(canvas, dict):
        return ["Canvas must be a dict"]

    nodes = canvas.get("nodes", [])
    edges = canvas.get("edges", [])

    nodes_valid_list = isinstance(nodes, list)
    edges_valid_list = isinstance(edges, list)
    if not nodes_valid_list:
        errors.append("'nodes' must be a list")
    if not edges_valid_list:
        errors.append("'edges' must be a list")

    # Validate nodes
    node_ids: set[str] = set()
    if nodes_valid_list:
        for i, node in enumerate(nodes):
            if not isinstance(node, dict):
                errors.append(f"Node {i}: must be a dict")
                continue

            if "id" not in node:
                errors.append(f"Node {i}: missing 'id'")
            elif not isinstance(node["id"], str) or not node["id"]:
                errors.append(f"Node {i}: 'id' must be a non-empty string")
            else:
                if node["id"] in node_ids:
                    errors.append(f"Node {i}: duplicate id '{node['id']}'")
                node_ids.add(node["id"])

            node_type = node.get("type")
            if "type" not in node:
                errors.append(f"Node {i}: missing 'type'")
            elif not isinstance(node_type, str) or node_type not in VALID_NODE_TYPES:
                errors.append(
                    f"Node {i}: invalid 'type' {node_type!r} (expected one of {sorted(VALID_NODE_TYPES)})"
                )

            for required in ("x", "y", "width", "height"):
                if required not in node:
                    errors.append(f"Node {i}: missing '{required}'")
                elif not _is_strict_int(node[required]):
                    errors.append(f"Node {i}: '{required}' must be an integer")
                elif required in ("width", "height") and node[required] < 0:
                    errors.append(f"Node {i}: '{required}' must be non-negative")

            if "color" in node and not _is_valid_canvas_color(node["color"]):
                errors.append(f"Node {i}: invalid 'color' {node['color']!r}")

            if node_type == "text":
                if "text" not in node:
                    errors.append(f"Node {i}: text node missing required 'text'")
                elif not isinstance(node["text"], str):
                    errors.append(f"Node {i}: 'text' must be a string")
            elif node_type == "file":
                if "file" not in node:
                    errors.append(f"Node {i}: file node missing required 'file'")
                elif not isinstance(node["file"], str) or not node["file"]:
                    errors.append(f"Node {i}: 'file' must be a non-empty string")
                if "subpath" in node:
                    subpath = node["subpath"]
                    if not isinstance(subpath, str) or not subpath.startswith("#"):
                        errors.append(
                            f"Node {i}: 'subpath' must be a string starting with '#'"
                        )
            elif node_type == "link":
                if "url" not in node:
                    errors.append(f"Node {i}: link node missing required 'url'")
                elif not isinstance(node["url"], str) or not node["url"]:
                    errors.append(f"Node {i}: 'url' must be a non-empty string")
            elif node_type == "group":
                if "label" in node and not isinstance(node["label"], str):
                    errors.append(f"Node {i}: 'label' must be a string")
                if "background" in node and not isinstance(node["background"], str):
                    errors.append(f"Node {i}: 'background' must be a string")
                if "backgroundStyle" in node:
                    bg_style = node["backgroundStyle"]
                    if not isinstance(bg_style, str) or bg_style not in VALID_BACKGROUND_STYLES:
                        errors.append(
                            f"Node {i}: invalid 'backgroundStyle' {bg_style!r} "
                            f"(expected one of {sorted(VALID_BACKGROUND_STYLES)})"
                        )

            if node_type in ("text", "file", "link"):
                for group_field in _GROUP_ONLY_FIELDS:
                    if group_field in node:
                        errors.append(
                            f"Node {i}: '{group_field}' is only valid on 'group' nodes"
                        )

    # Validate edges
    edge_ids: set[str] = set()
    if edges_valid_list:
        for i, edge in enumerate(edges):
            if not isinstance(edge, dict):
                errors.append(f"Edge {i}: must be a dict")
                continue

            if "id" not in edge:
                errors.append(f"Edge {i}: missing 'id'")
            elif not isinstance(edge["id"], str) or not edge["id"]:
                errors.append(f"Edge {i}: 'id' must be a non-empty string")
            else:
                if edge["id"] in edge_ids:
                    errors.append(f"Edge {i}: duplicate id '{edge['id']}'")
                edge_ids.add(edge["id"])

            for required in ("fromNode", "toNode"):
                if required not in edge:
                    errors.append(f"Edge {i}: missing '{required}'")
                elif not isinstance(edge[required], str) or not edge[required]:
                    errors.append(f"Edge {i}: '{required}' must be a non-empty string")
                elif edge[required] not in node_ids:
                    errors.append(f"Edge {i}: {required} '{edge[required]}' not found in nodes")

            for side_field in ("fromSide", "toSide"):
                if side_field in edge:
                    side_val = edge[side_field]
                    if not isinstance(side_val, str) or side_val not in VALID_EDGE_SIDES:
                        errors.append(
                            f"Edge {i}: invalid '{side_field}' {side_val!r} "
                            f"(expected one of {sorted(VALID_EDGE_SIDES)})"
                        )

            for end_field in ("fromEnd", "toEnd"):
                if end_field in edge:
                    end_val = edge[end_field]
                    if not isinstance(end_val, str) or end_val not in VALID_EDGE_ENDS:
                        errors.append(
                            f"Edge {i}: invalid '{end_field}' {end_val!r} "
                            f"(expected one of {sorted(VALID_EDGE_ENDS)})"
                        )

            if "color" in edge and not _is_valid_canvas_color(edge["color"]):
                errors.append(f"Edge {i}: invalid 'color' {edge['color']!r}")

            if "label" in edge and not isinstance(edge["label"], str):
                errors.append(f"Edge {i}: 'label' must be a string")

    return errors
