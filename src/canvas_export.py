"""JSON Canvas export for HypothesisGraph and FailureGraph visualization.

Exports graphs to JSON Canvas format (https://jsoncanvas.org/) for visualization
in Obsidian and other compatible tools. Supports:
- HypothesisGraph: Hypotheses and evidence nodes with confidence-based coloring
- FailureGraph: Failures, symptoms, and mitigations
- Session context: Combined view of active reasoning state

Spatial layout uses deterministic non-overlapping grid positioning by node role.
Colors map to confidence (green=high, yellow=medium, red=low).
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Canvas directory is determined lazily to avoid import-time config access
_canvas_dir_cache: Path | None = None


def _get_canvas_dir() -> Path:
    """Get the canvas directory from config or fallback."""
    global _canvas_dir_cache
    if _canvas_dir_cache is None:
        try:
            from src.config import get_config

            _canvas_dir_cache = get_config().paths.log_dir / "canvases"
        except Exception:
            # Fallback if config not available
            _canvas_dir_cache = Path.cwd() / "logs" / "canvases"
    return _canvas_dir_cache

# Node dimensions
NODE_WIDTH = 250
NODE_HEIGHT = 100
GROUP_PADDING = 40

# Color palette based on confidence
COLORS = {
    "high": "#22c55e",      # Green - high confidence (>0.7)
    "medium": "#eab308",    # Yellow - medium confidence (0.3-0.7)
    "low": "#ef4444",       # Red - low confidence (<0.3)
    "neutral": "#6b7280",   # Gray - untested
    "evidence": "#3b82f6",  # Blue - evidence nodes
    "symptom": "#f97316",   # Orange - symptom nodes
    "mitigation": "#8b5cf6",  # Purple - mitigation nodes
}


@dataclass
class CanvasNode:
    """A node in the JSON Canvas (Spec 1.0)."""

    id: str
    type: str  # "text", "group", "file", "link"
    x: int
    y: int
    width: int
    height: int
    text: str = ""
    color: str | None = None
    label: str | None = None
    file: str | None = None
    subpath: str | None = None
    url: str | None = None
    background: str | None = None
    backgroundStyle: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON Canvas 1.0 node format without leaking cross-type fields."""
        node: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }
        if self.type == "text":
            node["text"] = self.text
        elif self.type == "file":
            if self.file is not None:
                node["file"] = self.file
            if self.subpath is not None:
                node["subpath"] = self.subpath
        elif self.type == "link":
            if self.url is not None:
                node["url"] = self.url
        elif self.type == "group":
            if self.label:
                node["label"] = self.label
            if self.background:
                node["background"] = self.background
            if self.backgroundStyle:
                node["backgroundStyle"] = self.backgroundStyle
        if self.color:
            node["color"] = self.color
        return node


@dataclass
class CanvasEdge:
    """An edge in the JSON Canvas (Spec 1.0)."""

    id: str
    fromNode: str
    toNode: str
    fromSide: str | None = "bottom"
    toSide: str | None = "top"
    color: str | None = None
    label: str | None = None
    fromEnd: str | None = None
    toEnd: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON Canvas 1.0 edge format."""
        edge: dict[str, Any] = {
            "id": self.id,
            "fromNode": self.fromNode,
            "toNode": self.toNode,
        }
        if self.fromSide:
            edge["fromSide"] = self.fromSide
        if self.fromEnd:
            edge["fromEnd"] = self.fromEnd
        if self.toSide:
            edge["toSide"] = self.toSide
        if self.toEnd:
            edge["toEnd"] = self.toEnd
        if self.color:
            edge["color"] = self.color
        if self.label:
            edge["label"] = self.label
        return edge


@dataclass
class Canvas:
    """A JSON Canvas document."""

    nodes: list[CanvasNode] = field(default_factory=list)
    edges: list[CanvasEdge] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON Canvas format."""
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> Path:
        """Save canvas to file.

        Args:
            path: Output path. Creates parent directories if needed.

        Returns:
            Path where canvas was saved.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        logger.info("Saved canvas to %s (%d nodes, %d edges)", path, len(self.nodes), len(self.edges))
        return path


def _confidence_to_color(confidence: float, tested: bool = True) -> str:
    """Map confidence value to color.

    Args:
        confidence: Confidence score 0.0-1.0
        tested: Whether the hypothesis has been tested

    Returns:
        Color hex code
    """
    if not tested:
        return COLORS["neutral"]
    if confidence >= 0.7:
        return COLORS["high"]
    if confidence >= 0.3:
        return COLORS["medium"]
    return COLORS["low"]


def _format_timestamp(dt: datetime | None) -> str:
    """Format timestamp for display."""
    if dt is None:
        return "N/A"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M")


def _layout_grid(count: int, start_x: int = 0, start_y: int = 0, cols: int = 3) -> list[tuple[int, int]]:
    """Generate grid layout positions.

    Args:
        count: Number of nodes to position
        start_x: Starting X coordinate
        start_y: Starting Y coordinate
        cols: Number of columns

    Returns:
        List of (x, y) positions
    """
    positions = []
    x_spacing = NODE_WIDTH + 50
    y_spacing = NODE_HEIGHT + 50

    for i in range(count):
        col = i % cols
        row = i // cols
        x = start_x + col * x_spacing
        y = start_y + row * y_spacing
        positions.append((x, y))

    return positions


def _layout_radial(
    count: int,
    center_x: int = 500,
    center_y: int = 500,
    radius: int = 300,
) -> list[tuple[int, int]]:
    """Generate radial layout positions around a center.

    Args:
        count: Number of nodes to position
        center_x: Center X coordinate
        center_y: Center Y coordinate
        radius: Distance from center

    Returns:
        List of (x, y) positions
    """
    if count == 0:
        return []

    positions = []
    angle_step = 2 * math.pi / count

    for i in range(count):
        angle = i * angle_step - math.pi / 2  # Start from top
        x = int(center_x + radius * math.cos(angle) - NODE_WIDTH / 2)
        y = int(center_y + radius * math.sin(angle) - NODE_HEIGHT / 2)
        positions.append((x, y))

    return positions


def export_hypothesis_graph(
    graph,  # HypothesisGraph
    output_path: str | Path | None = None,
    include_evidence: bool = True,
    max_hypotheses: int = 50,
) -> Canvas:
    """Export HypothesisGraph to JSON Canvas.

    Args:
        graph: HypothesisGraph instance
        output_path: Optional path to save canvas. If None, only returns Canvas object.
        include_evidence: Whether to include evidence nodes
        max_hypotheses: Maximum hypotheses to include (prevents canvas overload)

    Returns:
        Canvas object
    """
    canvas = Canvas()

    # Query all hypotheses
    result = graph.conn.execute(
        """
        MATCH (h:Hypothesis)
        RETURN h.id, h.claim, h.confidence, h.created_at, h.tested
        ORDER BY h.confidence DESC
        LIMIT $limit
        """,
        {"limit": max_hypotheses},
    )
    hypotheses = result.get_as_df()

    if hypotheses.empty:
        logger.info("No hypotheses found in graph")
        if output_path:
            canvas.save(output_path)
        return canvas

    # Create hypothesis nodes (deduplicated by ID)
    hyp_cols = 3
    hyp_start_x = 300
    hyp_start_y = 100
    unique_hyp_rows = []
    seen_node_ids: set[str] = set()
    for _, row in hypotheses.iterrows():
        h_id = str(row["h.id"])
        if h_id in seen_node_ids:
            continue
        seen_node_ids.add(h_id)
        unique_hyp_rows.append(row)

    positions = _layout_grid(
        len(unique_hyp_rows),
        start_x=hyp_start_x,
        start_y=hyp_start_y,
        cols=hyp_cols,
    )
    hypothesis_nodes: dict[str, CanvasNode] = {}

    for i, row in enumerate(unique_hyp_rows):
        h_id = str(row["h.id"])
        claim = row["h.claim"]
        confidence = float(row["h.confidence"])
        tested = bool(row["h.tested"])
        created_at = row["h.created_at"]

        # Parse claim (action|task_type format)
        parts = claim.split("|", 1) if "|" in claim else [claim, ""]
        action, task_type = parts[0], parts[1] if len(parts) > 1 else ""

        text = f"**{action}**\n\n"
        text += f"Task: {task_type}\n"
        text += f"Confidence: {confidence:.2f}\n"
        text += f"Tested: {'Yes' if tested else 'No'}\n"
        text += f"Created: {_format_timestamp(created_at)}"

        x, y = positions[i]
        node = CanvasNode(
            id=h_id,
            type="text",
            x=x,
            y=y,
            width=NODE_WIDTH,
            height=NODE_HEIGHT,
            text=text,
            color=_confidence_to_color(confidence, tested),
        )
        canvas.nodes.append(node)
        hypothesis_nodes[h_id] = node

    # Add evidence nodes if requested (deduplicated & placed strictly right of hypothesis grid)
    if include_evidence and hypothesis_nodes:
        actual_hyp_cols = min(len(hypothesis_nodes), hyp_cols)
        hyp_right_edge = (
            hyp_start_x + (actual_hyp_cols - 1) * (NODE_WIDTH + 50) + NODE_WIDTH
        )
        evidence_start_x = hyp_right_edge + 150

        evidence_meta: dict[str, dict[str, Any]] = {}
        seen_edge_ids: set[str] = set()
        pending_edges: list[CanvasEdge] = []

        for h_id in hypothesis_nodes:
            # Get supporting evidence
            result = graph.conn.execute(
                """
                MATCH (e:HypothesisEvidence)-[:SUPPORTS]->(h:Hypothesis {id: $id})
                RETURN e.id, e.source, e.timestamp
                LIMIT 3
                """,
                {"id": h_id},
            )
            supports = result.get_as_df()

            for _, ev_row in supports.iterrows():
                e_id = str(ev_row["e.id"])
                source = str(ev_row["e.source"])[:50]
                if e_id not in seen_node_ids:
                    if e_id not in evidence_meta:
                        evidence_meta[e_id] = {
                            "source": source,
                            "supports": True,
                            "contradicts": False,
                        }
                    else:
                        evidence_meta[e_id]["supports"] = True

                edge_id = f"edge_{e_id}_supports_{h_id}"
                if edge_id not in seen_edge_ids:
                    seen_edge_ids.add(edge_id)
                    pending_edges.append(
                        CanvasEdge(
                            id=edge_id,
                            fromNode=e_id,
                            toNode=h_id,
                            fromSide="left",
                            toSide="right",
                            color=COLORS["high"],
                            label="supports",
                        )
                    )

            # Get contradicting evidence
            result = graph.conn.execute(
                """
                MATCH (e:HypothesisEvidence)-[:CONTRADICTS]->(h:Hypothesis {id: $id})
                RETURN e.id, e.source, e.timestamp
                LIMIT 3
                """,
                {"id": h_id},
            )
            contradicts = result.get_as_df()

            for _, ev_row in contradicts.iterrows():
                e_id = str(ev_row["e.id"])
                source = str(ev_row["e.source"])[:50]
                if e_id not in seen_node_ids:
                    if e_id not in evidence_meta:
                        evidence_meta[e_id] = {
                            "source": source,
                            "supports": False,
                            "contradicts": True,
                        }
                    else:
                        evidence_meta[e_id]["contradicts"] = True

                edge_id = f"edge_{e_id}_contradicts_{h_id}"
                if edge_id not in seen_edge_ids:
                    seen_edge_ids.add(edge_id)
                    pending_edges.append(
                        CanvasEdge(
                            id=edge_id,
                            fromNode=e_id,
                            toNode=h_id,
                            fromSide="left",
                            toSide="right",
                            color=COLORS["low"],
                            label="contradicts",
                        )
                    )

        evidence_positions = _layout_grid(
            len(evidence_meta),
            start_x=evidence_start_x,
            start_y=hyp_start_y,
            cols=2,
        )
        for idx, (e_id, meta) in enumerate(evidence_meta.items()):
            x, y = evidence_positions[idx]
            if meta["supports"] and meta["contradicts"]:
                ev_text = f"+/-EVIDENCE\n{meta['source']}"
                ev_color = COLORS["medium"]
            elif meta["contradicts"]:
                ev_text = f"-CONTRADICTS\n{meta['source']}"
                ev_color = COLORS["low"]
            else:
                ev_text = f"+SUPPORTS\n{meta['source']}"
                ev_color = COLORS["evidence"]

            ev_node = CanvasNode(
                id=e_id,
                type="text",
                x=x,
                y=y,
                width=200,
                height=60,
                text=ev_text,
                color=ev_color,
            )
            canvas.nodes.append(ev_node)
            seen_node_ids.add(e_id)

        canvas.edges.extend(pending_edges)

    if output_path:
        canvas.save(output_path)

    return canvas


def export_failure_graph(
    graph,  # FailureGraph
    output_path: str | Path | None = None,
    include_mitigations: bool = True,
    max_failures: int = 30,
) -> Canvas:
    """Export FailureGraph to JSON Canvas.

    Args:
        graph: FailureGraph instance
        output_path: Optional path to save canvas
        include_mitigations: Whether to include mitigation nodes
        max_failures: Maximum failures to include

    Returns:
        Canvas object
    """
    canvas = Canvas()

    # Query failures
    result = graph.conn.execute(
        """
        MATCH (f:FailureMode)
        RETURN f.id, f.description, f.severity, f.first_seen, f.last_seen
        ORDER BY f.last_seen DESC
        LIMIT $limit
        """,
        {"limit": max_failures},
    )
    failures = result.get_as_df()

    if failures.empty:
        logger.info("No failures found in graph")
        if output_path:
            canvas.save(output_path)
        return canvas

    # Layout failures in center (deduplicated by ID)
    failure_cols = 2
    failure_start_x = 400
    unique_failure_rows = []
    seen_node_ids: set[str] = set()
    for _, row in failures.iterrows():
        f_id = str(row["f.id"])
        if f_id in seen_node_ids:
            continue
        seen_node_ids.add(f_id)
        unique_failure_rows.append(row)

    failure_positions = _layout_grid(
        len(unique_failure_rows),
        start_x=failure_start_x,
        start_y=200,
        cols=failure_cols,
    )
    failure_nodes: dict[str, CanvasNode] = {}

    for i, row in enumerate(unique_failure_rows):
        f_id = str(row["f.id"])
        desc = str(row["f.description"])[:100]
        severity = int(row["f.severity"])
        last_seen = row["f.last_seen"]

        text = f"**Failure (Sev {severity})**\n\n"
        text += f"{desc}\n"
        text += f"Last seen: {_format_timestamp(last_seen)}"

        # Severity-based color
        if severity >= 4:
            color = COLORS["low"]
        elif severity >= 2:
            color = COLORS["medium"]
        else:
            color = COLORS["high"]

        x, y = failure_positions[i]
        node = CanvasNode(
            id=f_id,
            type="text",
            x=x,
            y=y,
            width=NODE_WIDTH,
            height=NODE_HEIGHT + 20,
            text=text,
            color=color,
        )
        canvas.nodes.append(node)
        failure_nodes[f_id] = node

    seen_edge_ids: set[str] = set()

    # Add symptoms (deduplicated across failures)
    symptom_idx = 0
    for f_id in failure_nodes:
        result = graph.conn.execute(
            """
            MATCH (f:FailureMode {id: $id})-[:HAS_SYMPTOM]->(s:Symptom)
            RETURN s.id, s.pattern, s.detection_method
            LIMIT 5
            """,
            {"id": f_id},
        )
        symptoms = result.get_as_df()

        for _, s_row in symptoms.iterrows():
            s_id = str(s_row["s.id"])
            pattern = str(s_row["s.pattern"])[:60]

            if s_id not in seen_node_ids:
                x = 50
                y = 100 + symptom_idx * 80
                symptom_idx += 1

                s_node = CanvasNode(
                    id=s_id,
                    type="text",
                    x=x,
                    y=y,
                    width=200,
                    height=60,
                    text=f"Symptom\n`{pattern}`",
                    color=COLORS["symptom"],
                )
                canvas.nodes.append(s_node)
                seen_node_ids.add(s_id)

            edge_id = f"edge_f_{f_id}_s_{s_id}"
            if edge_id not in seen_edge_ids:
                seen_edge_ids.add(edge_id)
                edge = CanvasEdge(
                    id=edge_id,
                    fromNode=f_id,
                    toNode=s_id,
                    fromSide="left",
                    toSide="right",
                    label="has_symptom",
                )
                canvas.edges.append(edge)

    # Add mitigations (deduplicated & placed strictly right of failure grid)
    if include_mitigations and failure_nodes:
        actual_failure_cols = min(len(failure_nodes), failure_cols)
        failure_right_edge = (
            failure_start_x + (actual_failure_cols - 1) * (NODE_WIDTH + 50) + NODE_WIDTH
        )
        mitigation_x = failure_right_edge + 100
        mitigation_idx = 0

        for f_id in failure_nodes:
            result = graph.conn.execute(
                """
                MATCH (f:FailureMode {id: $id})-[:MITIGATED_BY]->(m:Mitigation)
                RETURN m.id, m.action, m.success_rate
                LIMIT 3
                """,
                {"id": f_id},
            )
            mitigations = result.get_as_df()

            for _, m_row in mitigations.iterrows():
                m_id = str(m_row["m.id"])
                action = str(m_row["m.action"])[:60]
                success_rate = float(m_row["m.success_rate"])

                if m_id not in seen_node_ids:
                    y = 100 + mitigation_idx * 90
                    mitigation_idx += 1

                    m_node = CanvasNode(
                        id=m_id,
                        type="text",
                        x=mitigation_x,
                        y=y,
                        width=220,
                        height=70,
                        text=f"Mitigation ({success_rate:.0%})\n{action}",
                        color=COLORS["mitigation"],
                    )
                    canvas.nodes.append(m_node)
                    seen_node_ids.add(m_id)

                edge_id = f"edge_f_{f_id}_m_{m_id}"
                if edge_id not in seen_edge_ids:
                    seen_edge_ids.add(edge_id)
                    edge = CanvasEdge(
                        id=edge_id,
                        fromNode=f_id,
                        toNode=m_id,
                        fromSide="right",
                        toSide="left",
                        color=COLORS["mitigation"],
                        label="mitigated_by",
                    )
                    canvas.edges.append(edge)

    if output_path:
        canvas.save(output_path)

    return canvas


def export_session_context(
    hypothesis_graph,
    failure_graph,
    output_path: str | Path | None = None,
    session_id: str | None = None,
) -> Canvas:
    """Export combined session context with both graphs.

    Creates a canvas with two regions:
    - Top: Hypothesis graph (reasoning state)
    - Bottom: Failure graph (anti-patterns)

    Args:
        hypothesis_graph: HypothesisGraph instance
        failure_graph: FailureGraph instance
        output_path: Optional path to save canvas
        session_id: Optional session identifier for title

    Returns:
        Canvas object
    """
    canvas = Canvas()
    session_id = session_id or str(uuid.uuid4())[:8]

    # Title node
    title = CanvasNode(
        id=f"title_{session_id}",
        type="text",
        x=400,
        y=10,
        width=300,
        height=50,
        text=f"**Session Context: {session_id}**\n{_format_timestamp(datetime.now(timezone.utc))}",
        color=COLORS["neutral"],
    )
    canvas.nodes.append(title)

    # Export hypothesis graph (top region)
    hyp_canvas = export_hypothesis_graph(
        hypothesis_graph,
        include_evidence=True,
        max_hypotheses=20,
    )

    # Offset hypothesis nodes
    for node in hyp_canvas.nodes:
        node.y += 80
        node.id = f"hyp_{node.id}"
        canvas.nodes.append(node)

    for edge in hyp_canvas.edges:
        edge.fromNode = f"hyp_{edge.fromNode}"
        edge.toNode = f"hyp_{edge.toNode}"
        edge.id = f"hyp_{edge.id}"
        canvas.edges.append(edge)

    # Export failure graph (bottom region)
    fail_canvas = export_failure_graph(
        failure_graph,
        include_mitigations=True,
        max_failures=15,
    )

    # Offset failure nodes safely below hypothesis region
    hyp_bottom = max((n.y + n.height for n in hyp_canvas.nodes), default=180)
    y_offset = max(600, hyp_bottom + 120)
    for node in fail_canvas.nodes:
        node.y += y_offset
        node.id = f"fail_{node.id}"
        canvas.nodes.append(node)

    for edge in fail_canvas.edges:
        edge.fromNode = f"fail_{edge.fromNode}"
        edge.toNode = f"fail_{edge.toNode}"
        edge.id = f"fail_{edge.id}"
        canvas.edges.append(edge)

    # Add separator strictly between hypothesis bottom and failure region
    separator = CanvasNode(
        id="separator",
        type="text",
        x=0,
        y=y_offset - 70,
        width=1200,
        height=30,
        text="--- Failure Patterns (Anti-Memory) ---",
        color=COLORS["neutral"],
    )
    canvas.nodes.append(separator)

    if output_path:
        canvas.save(output_path)

    return canvas


def get_default_canvas_path(graph_type: str = "hypothesis") -> Path:
    """Get default path for a canvas type.

    Args:
        graph_type: "hypothesis", "failure", or "session"

    Returns:
        Path to default canvas location
    """
    canvas_dir = _get_canvas_dir()
    canvas_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return canvas_dir / f"{graph_type}_{timestamp}.canvas"
