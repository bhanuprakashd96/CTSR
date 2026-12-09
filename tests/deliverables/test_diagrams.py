from __future__ import annotations

import base64
import re
import shutil
import zlib
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET

import pytest

from csa.deliverables.drawio import drawio_mismatches, to_drawio
from csa.deliverables.mermaid import to_mermaid, view_stem
from csa.deliverables.render import GRAPHVIZ_NOTE, NOTE_FILE, render_views
from csa.schemas.diagram import DiagramEdge, DiagramNode, DiagramView
from tests.deliverables.conftest import make_design


def test_mermaid_marks_external_and_expandable_nodes_and_labels_edges() -> None:
    overview = next(v for v in make_design().views if v.id == "overview")

    text = to_mermaid(overview)

    assert text.startswith("%% overview view\nflowchart LR")
    assert 'n0(["User"])' in text
    assert 'n1[["API Gateway"]]' in text
    assert "n1 -->|gRPC (grpc)| n2" in text


def test_mermaid_rejects_an_edge_to_an_unknown_node() -> None:
    overview = next(v for v in make_design().views if v.id == "overview")
    broken = overview.model_copy(
        update={"edges": [DiagramEdge(src="user", dst="ghost", label="x")]}
    )

    with pytest.raises(ValueError, match="unknown node"):
        to_mermaid(broken)


def test_view_stem_is_file_safe() -> None:
    assert view_stem("overview") == "overview"
    stems = {view_stem(v) for v in ("data/flow", "data flow", "data_flow")}
    assert len(stems) == 3 and all(re.fullmatch(r"[\w-]+", s) for s in stems)


def test_drawio_has_one_page_per_view_overview_first_with_page_links() -> None:
    views = make_design().views

    pages = ET.fromstring(to_drawio(views)).findall("diagram")

    assert [p.get("id") for p in pages] == ["overview", "request", "ctx"]
    links = [o.get("link") for o in pages[0].iter("object") if o.get("link")]
    assert links == ["data:page/id,request"]
    assert len(list(pages[0].iter("mxCell"))) == 2 + 3 + 2  # reserved, nodes, edges


def test_render_without_graphviz_writes_a_note_and_does_not_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    out = render_views(make_design().views, tmp_path)

    assert out == [tmp_path / NOTE_FILE]
    assert GRAPHVIZ_NOTE in (tmp_path / NOTE_FILE).read_text()


@pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz not installed")
def test_render_produces_png_and_svg_per_view(tmp_path: Path) -> None:
    views = make_design().views

    out = render_views(views, tmp_path)

    assert sorted(p.name for p in out) == sorted(
        f"{v.id}.{ext}" for v in views for ext in ("png", "svg")
    )
    assert all(p.stat().st_size > 0 for p in out)


@pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz not installed")
def test_aws_view_uses_aws_icons(tmp_path: Path) -> None:
    view = DiagramView(
        id="aws",
        title="AWS",
        kind="overview",
        nodes=[
            DiagramNode(id="fn", label="Lambda", record_ids=[]),
            DiagramNode(id="bucket", label="S3 bucket", record_ids=[]),
        ],
        edges=[DiagramEdge(src="fn", dst="bucket", label="writes")],
    )

    render_views([view], tmp_path, cloud="aws")

    svg = (tmp_path / "aws.svg").read_text()
    assert "resources/aws/compute/lambda.png" in svg
    assert "resources/aws/storage/simple-storage-service-s3.png" in svg
    assert "resources/gcp" not in svg


@pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz not installed")
def test_azure_view_uses_azure_icons(tmp_path: Path) -> None:
    view = DiagramView(
        id="az",
        title="Azure",
        kind="overview",
        nodes=[
            DiagramNode(id="fn", label="Azure Functions", record_ids=[]),
            DiagramNode(id="db", label="Cosmos DB", record_ids=[]),
        ],
        edges=[DiagramEdge(src="fn", dst="db", label="writes")],
    )

    render_views([view], tmp_path, cloud="azure")

    svg = (tmp_path / "az.svg").read_text()
    assert "resources/azure/compute/function-apps.png" in svg
    assert "resources/azure/database/cosmos-db.png" in svg
    assert "resources/gcp" not in svg


def test_mermaid_renders_sequence_view_as_sequence_diagram_and_groups_flowchart() -> None:
    seq = DiagramView(
        id="seq-job",
        title="Async Video Job",
        kind="sequence",
        nodes=[
            DiagramNode(id="u", label="Marketer", record_ids=[], external=True),
            DiagramNode(id="api", label="Job API", record_ids=["r1"]),
            DiagramNode(id="q", label="Pub/Sub", record_ids=["r2"]),
        ],
        edges=[
            DiagramEdge(src="u", dst="api", label="POST /jobs", protocol="HTTPS"),
            DiagramEdge(src="api", dst="q", label="publish async job", protocol="pubsub"),
        ],
    )
    seq_text = to_mermaid(seq)
    assert seq_text.startswith("%% Async Video Job\nsequenceDiagram")
    assert 'actor n0 as "Marketer"' in seq_text
    assert 'participant n1 as "Job API"' in seq_text
    assert "n0->>n1: POST /jobs (HTTPS)" in seq_text
    assert "n1-)n2: publish async job (pubsub)" in seq_text

    grouped = DiagramView(
        id="sec",
        title="Security",
        kind="security",
        nodes=[
            DiagramNode(id="u", label="User", record_ids=[], external=True),
            DiagramNode(id="api", label="Cloud Run", record_ids=["r1"], group="VPC Perimeter"),
        ],
        edges=[DiagramEdge(src="u", dst="api", label="IAP")],
    )
    sec_text = to_mermaid(grouped)
    assert 'subgraph g0["VPC Perimeter"]' in sec_text
    assert 'n1["Cloud Run"]' in sec_text


def _views() -> list[DiagramView]:
    return [
        DiagramView(
            id="overview",
            title="Overview",
            kind="overview",
            nodes=[
                DiagramNode(id="u", label="User", record_ids=[], external=True),
                DiagramNode(id="api", label="API", record_ids=["r1"], expands_to="seq"),
            ],
            edges=[DiagramEdge(src="u", dst="api", label="POST /x", protocol="https")],
        ),
        DiagramView(
            id="seq",
            title="Seq",
            kind="sequence",
            nodes=[DiagramNode(id="api", label="API", record_ids=["r1"])],
            edges=[DiagramEdge(src="api", dst="api", label="1. validate")],
        ),
    ]


def test_drawio_drawn_from_views_matches_them() -> None:
    views = _views()
    assert drawio_mismatches(to_drawio(views), views) == []


def test_an_empty_or_rewired_drawio_page_is_a_mismatch() -> None:
    views = _views()
    empty = to_drawio([v.model_copy(update={"nodes": [], "edges": []}) for v in views])
    assert any("node n:api missing" in m for m in drawio_mismatches(empty, views))
    rewired = to_drawio(views).replace('source="n:u" target="n:api"', 'source="n:api" target="n:u"')
    assert any("connection" in m for m in drawio_mismatches(rewired, views))


def test_compressed_drawio_pages_are_read() -> None:
    views = _views()
    root = ET.fromstring(to_drawio(views))
    for page in root.findall("diagram"):
        model = page.find("mxGraphModel")
        assert model is not None
        raw = quote(ET.tostring(model, encoding="unicode"), safe="")
        packer = zlib.compressobj(9, zlib.DEFLATED, -15)
        page.text = base64.b64encode(packer.compress(raw.encode()) + packer.flush()).decode()
        page.remove(model)
    assert drawio_mismatches(ET.tostring(root, encoding="unicode"), views) == []
