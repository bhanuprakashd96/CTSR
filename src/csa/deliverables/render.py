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
from diagrams.gcp.compute import GKE, ComputeEngine, Functions, Run
from diagrams.gcp.database import SQL, Bigtable, Firestore, Memorystore, Spanner
from diagrams.gcp.devtools import Build
from diagrams.gcp.ml import AIPlatform
from diagrams.gcp.network import CDN, Armor, LoadBalancing
from diagrams.gcp.operations import Monitoring
from diagrams.gcp.security import KMS, Iam, SecretManager
from diagrams.gcp.storage import GCS
from diagrams.onprem.client import User
from PIL import Image, ImageDraw, ImageFont

from csa.deliverables.mermaid import view_stem
from csa.schemas.cloud import Cloud
from csa.schemas.diagram import DiagramNode, DiagramView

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
# First keyword found at a word start in a node label picks the icon; unmatched nodes get the
# cloud's generic compute icon. Unknown clouds render with GCP's.
ICON_TABLES: dict[Cloud, tuple[tuple[tuple[str, type], ...], type]] = {
    "gcp": (GCP_ICONS, ComputeEngine),
    "aws": (AWS_ICONS, EC2),
    "azure": (AZURE_ICONS, VM),
}

_ASYNC_PROTOS = frozenset(
    {"async", "pubsub", "event", "sqs", "sns", "kafka", "servicebus", "eventhub"}
)
_CLUSTER_PALETTE: tuple[tuple[str, str], ...] = (
    ("#F4F7FA", "#90A4AE"),
    ("#EEF6FF", "#64B5F6"),
    ("#F1F8E9", "#81C784"),
    ("#FFF8E1", "#FFB74D"),
    ("#F3E5F5", "#BA68C8"),
    ("#FCE4EC", "#F06292"),
)


def _wrap_label(text: str, width: int = 22) -> str:
    """Wrap each explicit line cleanly so long service/record titles do not collide horizontally."""
    lines: list[str] = []
    for raw in str(text).splitlines():
        wrapped = textwrap.fill(raw.strip(), width=width) if raw.strip() else ""
        if wrapped:
            lines.append(wrapped)
    return "\n".join(lines) or str(text)


def _icon(node: DiagramNode, cloud: Cloud) -> Any:
    if node.external:
        return User
    icons, fallback = ICON_TABLES.get(cloud, ICON_TABLES["gcp"])
    label = node.label.lower()
    return next(
        (icon for keyword, icon in icons if re.search(rf"\b{re.escape(keyword)}", label)),
        fallback,
    )


def _edge_attrs(edge_label: str, protocol: str | None) -> Edge:
    label = _wrap_label(f"{edge_label}\n({protocol})" if protocol else edge_label, width=20)
    proto = (protocol or "").lower()
    if any(p in proto for p in _ASYNC_PROTOS) or "async" in edge_label.lower():
        return Edge(label=label, style="dashed", color="#E65100", fontcolor="#BF360C")
    return Edge(label=label, color="#37474F", fontcolor="#263238")


def _render_sequence(view: DiagramView, out: Path, stem: str) -> list[Path]:
    """Render a clean vertical UML-style sequence diagram as both crisp SVG and PNG."""
    participants = view.nodes
    col_w = 210
    pad_x = 55
    top_title = 44
    box_y, box_h, box_w = top_title + 16, 72, 174
    step_start_y = box_y + box_h + 44
    step_h = 56
    width = max(540, pad_x * 2 + max(1, len(participants) - 1) * col_w + box_w)
    height = max(280, step_start_y + max(1, len(view.edges)) * step_h + 64)

    centers = {n.id: pad_x + box_w // 2 + idx * col_w for idx, n in enumerate(participants)}
    bottom_y = height - 34

    # 1. Build crisp vector SVG
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:sans-serif">',
        "<defs>"
        '<marker id="arrow" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">'
        '<polygon points="0 0, 10 3.5, 0 7" fill="#37474F"/></marker>'
        '<marker id="async-arrow" markerWidth="10" markerHeight="7" '
        'refX="9" refY="3.5" orient="auto">'
        '<polygon points="0 0, 10 3.5, 0 7" fill="#E65100"/></marker>'
        "</defs>",
        f'<text x="{width // 2}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="bold" fill="#1e293b">{html.escape(view.title)}</text>',
    ]
    for n in participants:
        cx = centers[n.id]
        bx = cx - box_w // 2
        fill = "#f1f5f9" if n.external else "#e0f2fe"
        stroke = "#64748b" if n.external else "#0284c7"
        svg.append(
            f'<line x1="{cx}" y1="{box_y + box_h}" x2="{cx}" y2="{bottom_y}" '
            'stroke="#cbd5e1" stroke-width="2" stroke-dasharray="6,4"/>'
        )
        svg.append(
            f'<rect x="{bx}" y="{box_y}" width="{box_w}" height="{box_h}" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>'
        )
        lines = _wrap_label(n.label, 22).splitlines()[:4]
        for li, line in enumerate(lines):
            ty = box_y + 18 + li * 14
            svg.append(
                f'<text x="{cx}" y="{ty}" text-anchor="middle" font-size="11" '
                f'font-weight="600" fill="#0f172a">{html.escape(line)}</text>'
            )

    for idx, edge in enumerate(view.edges):
        if edge.src not in centers or edge.dst not in centers:
            continue
        sx, dx = centers[edge.src], centers[edge.dst]
        y = step_start_y + idx * step_h
        is_async = bool(edge.protocol and any(p in edge.protocol.lower() for p in _ASYNC_PROTOS))
        stroke = "#E65100" if is_async else "#37474F"
        marker = "url(#async-arrow)" if is_async else "url(#arrow)"
        dash = ' stroke-dasharray="6,4"' if is_async else ""
        svg.append(
            f'<line x1="{sx}" y1="{y}" x2="{dx}" y2="{y}" stroke="{stroke}" '
            f'stroke-width="1.8"{dash} marker-end="{marker}"/>'
        )
        mid = (sx + dx) // 2
        text = f"{edge.label} ({edge.protocol})" if edge.protocol else edge.label
        svg.append(
            f'<rect x="{mid - 110}" y="{y - 20}" width="220" height="17" rx="4" fill="#ffffff" '
            'fill-opacity="0.92"/>'
        )
        svg.append(
            f'<text x="{mid}" y="{y - 8}" text-anchor="middle" font-size="11" '
            f'fill="{stroke}">{html.escape(text[:44])}</text>'
        )
    svg.append("</svg>")
    svg_path = out / f"{stem}.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")

    # 2. Rasterize crisp PNG via Pillow
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((width // 2 - len(view.title) * 3, 14), view.title, fill="#1e293b", font=font)
    for n in participants:
        cx = centers[n.id]
        bx = cx - box_w // 2
        for ly in range(box_y + box_h, bottom_y, 12):
            draw.line([(cx, ly), (cx, min(ly + 6, bottom_y))], fill="#cbd5e1", width=2)
        fill = "#f1f5f9" if n.external else "#e0f2fe"
        stroke = "#64748b" if n.external else "#0284c7"
        draw.rounded_rectangle(
            [bx, box_y, bx + box_w, box_y + box_h], radius=8, fill=fill, outline=stroke, width=2
        )
        for li, line in enumerate(_wrap_label(n.label, 22).splitlines()[:4]):
            draw.text((bx + 10, box_y + 8 + li * 14), line, fill="#0f172a", font=font)
    for idx, edge in enumerate(view.edges):
        if edge.src not in centers or edge.dst not in centers:
            continue
        sx, dx = centers[edge.src], centers[edge.dst]
        y = step_start_y + idx * step_h
        is_async = bool(edge.protocol and any(p in edge.protocol.lower() for p in _ASYNC_PROTOS))
        color = "#E65100" if is_async else "#37474F"
        draw.line([(sx, y), (dx, y)], fill=color, width=2)
        tip = -8 if dx > sx else 8
        draw.polygon([(dx, y), (dx + tip, y - 5), (dx + tip, y + 5)], fill=color)
        text = f"{edge.label} ({edge.protocol})" if edge.protocol else edge.label
        mid = (sx + dx) // 2
        draw.text((mid - min(len(text), 40) * 3, y - 16), text[:44], fill=color, font=font)

    png_path = out / f"{stem}.png"
    img.save(png_path, format="PNG")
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
    }
    node_attr = {"fontsize": "11", "fontname": "Sans-Serif", "margin": "0.18,0.12"}
    edge_attr = {"fontsize": "9", "fontname": "Sans-Serif"}
    with Diagram(
        view.title,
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
                group_name,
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
            nodes[edge.src] >> _edge_attrs(edge.label, edge.protocol) >> nodes[edge.dst]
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
