"""PNG and SVG renders of diagram views with each cloud's official icons, clean text wrapping,
cluster boxing, and dedicated UML sequence diagram rendering."""

from __future__ import annotations

import html
import os
import re
import shutil
import sys
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from diagrams import Cluster, Diagram, Edge
from diagrams.aws.analytics import Kinesis
from diagrams.aws.compute import EC2, ECS, EKS, Lambda
from diagrams.aws.database import RDS, Dynamodb, ElastiCache
from diagrams.aws.devtools import Codebuild
from diagrams.aws.integration import SNS, SQS
from diagrams.aws.management import Cloudwatch
from diagrams.aws.ml import Bedrock, Sagemaker
from diagrams.aws.network import ELB, CloudFront
from diagrams.aws.network import APIGateway as AwsApiGateway
from diagrams.aws.security import IAM, WAF, SecretsManager
from diagrams.aws.security import KMS as AwsKMS
from diagrams.aws.storage import S3
from diagrams.azure.aimachinelearning import MachineLearning
from diagrams.azure.analytics import EventHubs
from diagrams.azure.compute import AKS, VM, ContainerApps, FunctionApps
from diagrams.azure.database import BlobStorage, CacheForRedis, CosmosDb, SQLDatabases
from diagrams.azure.devops import Devops
from diagrams.azure.identity import ActiveDirectory
from diagrams.azure.integration import APIManagement, ServiceBus
from diagrams.azure.ml import AzureOpenAI
from diagrams.azure.monitor import Monitor
from diagrams.azure.network import ApplicationGateway, FrontDoors, LoadBalancers
from diagrams.azure.security import KeyVaults
from diagrams.gcp.analytics import BigQuery, Dataflow, PubSub
from diagrams.gcp.api import APIGateway
from diagrams.gcp.compute import GKE, Functions, Run
from diagrams.gcp.database import SQL, Bigtable, Firestore, Memorystore, Spanner
from diagrams.gcp.devtools import Build
from diagrams.gcp.ml import AIPlatform
from diagrams.gcp.network import CDN, Armor, LoadBalancing
from diagrams.gcp.operations import Monitoring
from diagrams.gcp.security import KMS, Iam, SecretManager
from diagrams.gcp.storage import GCS
from diagrams.generic.blank import Blank
from diagrams.onprem.client import User
from PIL import Image, ImageDraw, ImageFont

from csa.deliverables.mermaid import view_stem
from csa.schemas.cloud import Cloud
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView, is_async

NOTE_FILE = "RENDER_NOTE.txt"
GRAPHVIZ_NOTE = (
    "Diagram images (PNG/SVG) were not rendered because Graphviz (`dot`) is not on PATH. "
    "Install Graphviz and re-run to produce them; the .mmd and .drawio sources are complete."
)
GCP_ICONS: tuple[tuple[str, type], ...] = (
    ("spanner", Spanner), ("cloud sql", SQL), ("alloydb", SQL), ("postgres", SQL),
    ("bigtable", Bigtable), ("firestore", Firestore), ("memorystore", Memorystore),
    ("redis", Memorystore), ("bigquery", BigQuery), ("pub/sub", PubSub), ("pubsub", PubSub),
    ("eventarc", PubSub), ("dataflow", Dataflow), ("cloud run", Run), ("gke", GKE),
    ("kubernetes", GKE), ("functions", Functions), ("storage", GCS), ("gcs", GCS),
    ("bucket", GCS), ("vertex", AIPlatform), ("gemini", AIPlatform), ("vector", AIPlatform),
    ("embedding", AIPlatform), ("load balanc", LoadBalancing), ("cdn", CDN),
    ("cloud armor", Armor), ("armor", Armor), ("waf", Armor),
    ("api gateway", APIGateway), ("apigee", APIGateway), ("kms", KMS), ("cmek", KMS),
    ("iam", Iam), ("workload identity", Iam), ("identity", Iam), ("oauth", Iam),
    ("secret", SecretManager), ("monitoring", Monitoring), ("logging", Monitoring),
    ("observability", Monitoring), ("cloud build", Build), ("build", Build),
)  # fmt: skip
AWS_ICONS: tuple[tuple[str, type], ...] = (
    ("lambda", Lambda), ("fargate", ECS), ("ecs", ECS), ("eks", EKS), ("kubernetes", EKS),
    ("ec2", EC2), ("s3", S3), ("aurora", RDS), ("rds", RDS), ("postgres", RDS),
    ("dynamodb", Dynamodb), ("elasticache", ElastiCache), ("redis", ElastiCache),
    ("api gateway", AwsApiGateway), ("cloudfront", CloudFront), ("waf", WAF),
    ("load balanc", ELB), ("alb", ELB), ("elb", ELB), ("sqs", SQS), ("sns", SNS),
    ("kinesis", Kinesis), ("bedrock", Bedrock), ("sagemaker", Sagemaker), ("iam", IAM),
    ("kms", AwsKMS), ("secret", SecretsManager), ("cloudwatch", Cloudwatch),
    ("codebuild", Codebuild),
)  # fmt: skip
AZURE_ICONS: tuple[tuple[str, type], ...] = (
    ("functions", FunctionApps), ("container apps", ContainerApps), ("aks", AKS),
    ("kubernetes", AKS), ("virtual machine", VM), ("vm", VM), ("blob", BlobStorage),
    ("storage", BlobStorage), ("sql", SQLDatabases), ("cosmos", CosmosDb),
    ("redis", CacheForRedis), ("api management", APIManagement), ("front door", FrontDoors),
    ("application gateway", ApplicationGateway), ("load balanc", LoadBalancers),
    ("service bus", ServiceBus), ("event hub", EventHubs), ("openai", AzureOpenAI),
    ("foundry", AzureOpenAI), ("machine learning", MachineLearning), ("entra", ActiveDirectory),
    ("active directory", ActiveDirectory), ("key vault", KeyVaults), ("monitor", Monitor),
    ("devops", Devops),
)  # fmt: skip
# First keyword found at a word start in a node's service name (its label's first line) picks
# the icon; an unmatched node gets a neutral icon, never a guessed one. Unknown clouds use GCP's.
ICON_TABLES: dict[Cloud, tuple[tuple[str, type], ...]] = {
    "gcp": GCP_ICONS,
    "aws": AWS_ICONS,
    "azure": AZURE_ICONS,
}

_CLUSTER_PALETTE: tuple[tuple[str, str], ...] = (
    ("#F4F7FA", "#90A4AE"),
    ("#EEF6FF", "#64B5F6"),
    ("#F1F8E9", "#81C784"),
    ("#FFF8E1", "#FFB74D"),
    ("#F3E5F5", "#BA68C8"),
    ("#FCE4EC", "#F06292"),
)


def _plain(text: str) -> str:
    """Text Graphviz shows literally: backslashes are not escape sequences (`\\N` is not the
    node name) and a `<...>` label is not read as HTML; line breaks are kept."""
    escaped = text.replace("\\", "\\\\")
    return f"{escaped} " if escaped.startswith("<") and escaped.endswith(">") else escaped


def _wrap_label(text: str, width: int = 22) -> str:
    """Wrap each explicit line cleanly so long service/record titles do not collide
    horizontally, as text Graphviz shows literally."""
    lines: list[str] = []
    for raw in str(text).splitlines():
        wrapped = textwrap.fill(raw.strip(), width=width) if raw.strip() else ""
        if wrapped:
            lines.append(wrapped)
    return _plain("\n".join(lines) or str(text))


def _icon(node: DiagramNode, cloud: Cloud) -> Any:
    if node.external:
        return User
    icons = ICON_TABLES.get(cloud, ICON_TABLES["gcp"])
    label = node.label.splitlines()[0].lower() if node.label else ""
    return next(
        (icon for keyword, icon in icons if re.search(rf"\b{re.escape(keyword)}", label)),
        Blank,
    )


def _edge_attrs(edge: DiagramEdge) -> Edge:
    text = f"{edge.label}\n({edge.protocol})" if edge.protocol else edge.label
    label = _wrap_label(text, width=20)
    if is_async(edge):
        return Edge(label=label, style="dashed", color="#E65100", fontcolor="#BF360C")
    return Edge(label=label, color="#37474F", fontcolor="#263238")


SEQ_FONT = 12
SEQ_LINE_H = 16
SEQ_LABEL_CHARS = 22
SEQ_MESSAGE_CHARS = 34
SEQ_COL_W = 230
SEQ_BOX_W = 190
SEQ_PAD_X = 60
SEQ_TITLE_H = 48
SEQ_SELF_LOOP_W = 44
SEQ_SELF_LOOP_H = 22
SEQ_ARROW = 8
SYNC_COLOR = "#37474F"
ASYNC_COLOR = "#E65100"
INK = "#0f172a"


@dataclass(frozen=True)
class _Text:
    x: float
    y: float
    text: str
    color: str = INK
    bold: bool = False
    anchor: str = "middle"
    size: int = SEQ_FONT


@dataclass(frozen=True)
class _Box:
    x0: float
    y0: float
    x1: float
    y1: float
    fill: str
    stroke: str


@dataclass(frozen=True)
class _Path:
    points: tuple[tuple[float, float], ...]
    color: str
    dashed: bool
    arrow: bool


_Shape = _Text | _Box | _Path


def _message_lines(edge: DiagramEdge) -> list[str]:
    text = f"{edge.label} ({edge.protocol})" if edge.protocol else edge.label
    return textwrap.wrap(text, SEQ_MESSAGE_CHARS) or [text]


def _sequence_shapes(view: DiagramView) -> tuple[int, int, list[_Shape]]:
    """Every shape of a sequence diagram, drawn identically to SVG and PNG. Labels are wrapped,
    never cut; a self-call is a loop on its own lifeline."""
    names = {n.id: _wrap_label(n.label, SEQ_LABEL_CHARS).splitlines() for n in view.nodes}
    box_h = 16 + SEQ_LINE_H * max((len(v) for v in names.values()), default=1)
    box_y = SEQ_TITLE_H
    centers = {n.id: SEQ_PAD_X + SEQ_BOX_W // 2 + i * SEQ_COL_W for i, n in enumerate(view.nodes)}
    shapes: list[_Shape] = []
    y = box_y + box_h + 28
    steps: list[_Shape] = []
    for edge in view.edges:
        if edge.src not in centers or edge.dst not in centers:
            continue
        lines = _message_lines(edge)
        color = ASYNC_COLOR if is_async(edge) else SYNC_COLOR
        sx, dx = centers[edge.src], centers[edge.dst]
        y += SEQ_LINE_H * len(lines) + 6
        points: tuple[tuple[float, float], ...]
        text_x: float
        if sx == dx:
            loop = sx + SEQ_SELF_LOOP_W
            points = ((sx, y), (loop, y), (loop, y + SEQ_SELF_LOOP_H), (sx, y + SEQ_SELF_LOOP_H))
            text_x, anchor = sx + 6, "start"
            y_after = y + SEQ_SELF_LOOP_H
        else:
            points = ((sx, y), (dx, y))
            text_x, anchor = (sx + dx) / 2, "middle"
            y_after = y
        steps.append(_Path(points, color, is_async(edge), arrow=True))
        top = y - SEQ_LINE_H * len(lines) - 2
        steps += [
            _Text(text_x, top + SEQ_LINE_H * (i + 1) - 4, line, color=color, anchor=anchor)
            for i, line in enumerate(lines)
        ]
        y = y_after + 14
    width = max(560, SEQ_PAD_X * 2 + max(0, len(view.nodes) - 1) * SEQ_COL_W + SEQ_BOX_W)
    width = max(width, max((int(c) for c in centers.values()), default=0) + 260)
    height = y + 40
    shapes.append(_Text(width / 2, 30, view.title, bold=True, size=16))
    for n in view.nodes:
        cx = centers[n.id]
        shapes.append(_Path(((cx, box_y + box_h), (cx, height - 20)), "#cbd5e1", True, False))
        fill, stroke = ("#f1f5f9", "#64748b") if n.external else ("#e0f2fe", "#0284c7")
        shapes.append(
            _Box(cx - SEQ_BOX_W / 2, box_y, cx + SEQ_BOX_W / 2, box_y + box_h, fill, stroke)
        )
        shapes += [
            _Text(cx, box_y + 20 + i * SEQ_LINE_H, line, bold=True)
            for i, line in enumerate(names[n.id])
        ]
    return width, height, [*shapes, *steps]


def _arrow_head(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    (x0, _), (x1, y1) = points[-2], points[-1]
    step = -SEQ_ARROW if x1 > x0 else SEQ_ARROW
    if x1 == x0:
        return [(x1, y1), (x1 - 5, y1 - step), (x1 + 5, y1 - step)]
    return [(x1, y1), (x1 + step, y1 - 5), (x1 + step, y1 + 5)]


def _svg(width: int, height: int, shapes: Sequence[_Shape]) -> str:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for s in shapes:
        if isinstance(s, _Box):
            out.append(
                f'<rect x="{s.x0}" y="{s.y0}" width="{s.x1 - s.x0}" height="{s.y1 - s.y0}" '
                f'rx="8" fill="{s.fill}" stroke="{s.stroke}" stroke-width="1.8"/>'
            )
        elif isinstance(s, _Path):
            pts = " ".join(f"{x},{y}" for x, y in s.points)
            dash = ' stroke-dasharray="6,4"' if s.dashed else ""
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{s.color}" '
                f'stroke-width="1.8"{dash}/>'
            )
            if s.arrow:
                head = " ".join(f"{x},{y}" for x, y in _arrow_head(s.points))
                out.append(f'<polygon points="{head}" fill="{s.color}"/>')
        else:
            anchor = "middle" if s.anchor == "middle" else "start"
            weight = ' font-weight="bold"' if s.bold else ""
            out.append(
                f'<text x="{s.x}" y="{s.y}" text-anchor="{anchor}" font-size="{s.size}"'
                f'{weight} fill="{s.color}">{html.escape(s.text)}</text>'
            )
    return "\n".join([*out, "</svg>"])


def _dashes(points: Sequence[tuple[float, float]]) -> list[tuple[tuple[float, float], ...]]:
    segments: list[tuple[tuple[float, float], ...]] = []
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        length = max(abs(x1 - x0), abs(y1 - y0))
        for start in range(0, int(length), 10):
            a, b = start / length, min(start + 6, length) / length
            segments.append(((x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                             (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)))  # fmt: skip
    return segments


def _png(width: int, height: int, shapes: Sequence[_Shape], path: Path) -> None:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for s in shapes:
        if isinstance(s, _Box):
            draw.rounded_rectangle(
                [s.x0, s.y0, s.x1, s.y1], radius=8, fill=s.fill, outline=s.stroke, width=2
            )
        elif isinstance(s, _Path):
            for seg in _dashes(s.points) if s.dashed else [s.points]:
                draw.line(list(seg), fill=s.color, width=2)
            if s.arrow:
                draw.polygon(_arrow_head(s.points), fill=s.color)
        else:
            font = ImageFont.load_default(size=s.size)
            anchor = "ms" if s.anchor == "middle" else "ls"
            draw.text((s.x, s.y), s.text, fill=s.color, font=font, anchor=anchor)
    img.save(path, format="PNG")


def _render_sequence(view: DiagramView, out: Path, stem: str) -> list[Path]:
    """A UML-style sequence diagram as SVG and PNG drawn from the same shapes."""
    width, height, shapes = _sequence_shapes(view)
    svg_path, png_path = out / f"{stem}.svg", out / f"{stem}.png"
    svg_path.write_text(_svg(width, height, shapes), encoding="utf-8")
    _png(width, height, shapes, png_path)
    return [png_path, svg_path]


def _render_one(view: DiagramView, out: Path, cloud: Cloud) -> list[Path]:
    stem = view_stem(view.id)
    if view.kind == "sequence":
        return _render_sequence(view, out, stem)
    graph_attr = {
        "nodesep": "0.95",
        "ranksep": "1.3",
        "pad": "0.55",
        "splines": "polyline",
        "fontsize": "15",
        "fontname": "Sans-Serif",
        "bgcolor": "white",
        "compound": "true",
        # Unconnected parts sit in a grid instead of one tall column.
        "pack": "true",
        "packmode": "array_c4",
    }
    node_attr = {"fontsize": "11", "fontname": "Sans-Serif", "margin": "0.18,0.12"}
    edge_attr = {"fontsize": "9", "fontname": "Sans-Serif"}
    with Diagram(
        _plain(view.title),
        filename=str(out / stem),
        outformat=["png", "svg"],
        show=False,
        direction=view.direction,
        graph_attr=graph_attr,
        node_attr=node_attr,
        edge_attr=edge_attr,
    ):
        nodes: dict[str, Any] = {}
        grouped: dict[str, list[DiagramNode]] = {}
        for n in view.nodes:
            if n.group:
                grouped.setdefault(n.group, []).append(n)
            else:
                nodes[n.id] = _icon(n, cloud)(_wrap_label(n.label))
        for g_idx, (group_name, members) in enumerate(grouped.items()):
            bg, border = _CLUSTER_PALETTE[g_idx % len(_CLUSTER_PALETTE)]
            with Cluster(
                _plain(group_name),
                graph_attr={
                    "bgcolor": bg,
                    "pencolor": border,
                    "style": "rounded",
                    "margin": "18",
                    "fontsize": "12",
                },
            ):
                for n in members:
                    nodes[n.id] = _icon(n, cloud)(_wrap_label(n.label))
        for edge in view.edges:
            nodes[edge.src] >> _edge_attrs(edge) >> nodes[edge.dst]
    return [out / f"{stem}.png", out / f"{stem}.svg"]


def _ensure_exe_dir_on_path() -> None:
    exe_dir = str(Path(sys.executable).parent)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if exe_dir not in parts:
        os.environ["PATH"] = f"{exe_dir}{os.pathsep}{os.environ['PATH']}" if parts[0] else exe_dir


def render_views(
    views: Sequence[DiagramView], out_dir: str | Path, cloud: Cloud = "gcp"
) -> list[Path]:
    """Render every view to PNG and SVG in `out_dir`. Without Graphviz nothing is rendered: a
    note file is written and returned instead, and the call does not fail. A view that fails to
    render is skipped and named, one per line, in the returned note file."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _ensure_exe_dir_on_path()
    if shutil.which("dot") is None:
        note = out / NOTE_FILE
        note.write_text(GRAPHVIZ_NOTE + "\n", encoding="utf-8")
        return [note]
    paths: list[Path] = []
    failures: list[str] = []
    for view in views:
        try:
            paths += _render_one(view, out, cloud)
        except Exception as err:  # a failed render must not cost the run its package
            failures.append(f"{view.id}: not rendered ({err})")
    if failures:
        note = out / NOTE_FILE
        note.write_text("\n".join(failures) + "\n", encoding="utf-8")
        paths.append(note)
    return paths
