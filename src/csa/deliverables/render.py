"""PNG and SVG renders of diagram views with the official GCP icons (via `diagrams`)."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from diagrams import Diagram, Edge
from diagrams.gcp.analytics import BigQuery, Dataflow, PubSub
from diagrams.gcp.api import APIGateway
from diagrams.gcp.compute import GKE, ComputeEngine, Functions, Run
from diagrams.gcp.database import SQL, Bigtable, Firestore, Memorystore, Spanner
from diagrams.gcp.devtools import Build
from diagrams.gcp.ml import AIPlatform
from diagrams.gcp.network import CDN, Armor, LoadBalancing
from diagrams.gcp.operations import Monitoring
from diagrams.gcp.security import KMS, Iam, SecretManager
from diagrams.gcp.storage import GCS
from diagrams.onprem.client import User

from csa.deliverables.mermaid import view_stem
from csa.schemas.diagram import DiagramNode, DiagramView

NOTE_FILE = "RENDER_NOTE.txt"
GRAPHVIZ_NOTE = (
    "Diagram images (PNG/SVG) were not rendered because Graphviz (`dot`) is not on PATH. "
    "Install Graphviz and re-run to produce them; the .mmd and .drawio sources are complete."
)
# First keyword found in a node label picks the icon; unmatched nodes get a Compute Engine icon.
ICONS: tuple[tuple[str, type], ...] = (
    ("spanner", Spanner), ("cloud sql", SQL), ("bigtable", Bigtable),
    ("firestore", Firestore), ("memorystore", Memorystore), ("bigquery", BigQuery),
    ("pub/sub", PubSub), ("dataflow", Dataflow), ("cloud run", Run), ("gke", GKE),
    ("kubernetes", GKE), ("functions", Functions), ("storage", GCS), ("vertex", AIPlatform),
    ("gemini", AIPlatform), ("load balanc", LoadBalancing), ("cdn", CDN), ("armor", Armor),
    ("api gateway", APIGateway), ("apigee", APIGateway), ("kms", KMS), ("iam", Iam),
    ("secret", SecretManager), ("monitoring", Monitoring), ("build", Build),
)  # fmt: skip


def _icon(node: DiagramNode) -> Any:
    if node.external:
        return User
    label = node.label.lower()
    return next((icon for keyword, icon in ICONS if keyword in label), ComputeEngine)


def _render_one(view: DiagramView, out: Path) -> list[Path]:
    stem = view_stem(view.id)
    with Diagram(
        view.title, filename=str(out / stem), outformat=["png", "svg"], show=False, direction="LR"
    ):
        nodes = {n.id: _icon(n)(n.label) for n in view.nodes}
        for edge in view.edges:
            nodes[edge.src] >> Edge(label=edge.label) >> nodes[edge.dst]
    return [out / f"{stem}.png", out / f"{stem}.svg"]


def render_views(views: Sequence[DiagramView], out_dir: str | Path) -> list[Path]:
    """Render every view to PNG and SVG in `out_dir`. Without Graphviz nothing is rendered: a
    note file is written and returned instead, and the call does not fail. A view that fails to
    render is skipped and named, one per line, in the returned note file."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.which("dot") is None:
        note = out / NOTE_FILE
        note.write_text(GRAPHVIZ_NOTE + "\n", encoding="utf-8")
        return [note]
    paths: list[Path] = []
    failures: list[str] = []
    for view in views:
        try:
            paths += _render_one(view, out)
        except Exception as err:  # a failed render must not cost the run its package
            failures.append(f"{view.id}: not rendered ({err})")
    if failures:
        note = out / NOTE_FILE
        note.write_text("\n".join(failures) + "\n", encoding="utf-8")
        paths.append(note)
    return paths
