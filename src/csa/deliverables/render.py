"""PNG and SVG renders of diagram views with each cloud's official icons (via `diagrams`)."""

from __future__ import annotations

import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from diagrams import Diagram, Edge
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

from csa.deliverables.mermaid import view_stem
from csa.schemas.cloud import Cloud
from csa.schemas.diagram import DiagramNode, DiagramView

NOTE_FILE = "RENDER_NOTE.txt"
GRAPHVIZ_NOTE = (
    "Diagram images (PNG/SVG) were not rendered because Graphviz (`dot`) is not on PATH. "
    "Install Graphviz and re-run to produce them; the .mmd and .drawio sources are complete."
)
GCP_ICONS: tuple[tuple[str, type], ...] = (
    ("spanner", Spanner), ("cloud sql", SQL), ("bigtable", Bigtable),
    ("firestore", Firestore), ("memorystore", Memorystore), ("bigquery", BigQuery),
    ("pub/sub", PubSub), ("dataflow", Dataflow), ("cloud run", Run), ("gke", GKE),
    ("kubernetes", GKE), ("functions", Functions), ("storage", GCS), ("vertex", AIPlatform),
    ("gemini", AIPlatform), ("load balanc", LoadBalancing), ("cdn", CDN), ("armor", Armor),
    ("api gateway", APIGateway), ("apigee", APIGateway), ("kms", KMS), ("iam", Iam),
    ("secret", SecretManager), ("monitoring", Monitoring), ("build", Build),
)  # fmt: skip
AWS_ICONS: tuple[tuple[str, type], ...] = (
    ("lambda", Lambda), ("fargate", ECS), ("ecs", ECS), ("eks", EKS), ("kubernetes", EKS),
    ("ec2", EC2), ("s3", S3), ("aurora", RDS), ("rds", RDS), ("dynamodb", Dynamodb),
    ("elasticache", ElastiCache), ("api gateway", AwsApiGateway), ("cloudfront", CloudFront),
    ("waf", WAF), ("load balanc", ELB), ("alb", ELB), ("elb", ELB), ("sqs", SQS), ("sns", SNS),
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


def _icon(node: DiagramNode, cloud: Cloud) -> Any:
    if node.external:
        return User
    icons, fallback = ICON_TABLES.get(cloud, ICON_TABLES["gcp"])
    label = node.label.lower()
    return next(
        (icon for keyword, icon in icons if re.search(rf"\b{re.escape(keyword)}", label)),
        fallback,
    )


def _render_one(view: DiagramView, out: Path, cloud: Cloud) -> list[Path]:
    stem = view_stem(view.id)
    with Diagram(
        view.title, filename=str(out / stem), outformat=["png", "svg"], show=False, direction="LR"
    ):
        nodes = {n.id: _icon(n, cloud)(n.label) for n in view.nodes}
        for edge in view.edges:
            nodes[edge.src] >> Edge(label=edge.label) >> nodes[edge.dst]
    return [out / f"{stem}.png", out / f"{stem}.svg"]


def render_views(
    views: Sequence[DiagramView], out_dir: str | Path, cloud: Cloud = "gcp"
) -> list[Path]:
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
            paths += _render_one(view, out, cloud)
        except Exception as err:  # a failed render must not cost the run its package
            failures.append(f"{view.id}: not rendered ({err})")
    if failures:
        note = out / NOTE_FILE
        note.write_text("\n".join(failures) + "\n", encoding="utf-8")
        paths.append(note)
    return paths
