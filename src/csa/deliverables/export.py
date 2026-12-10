"""Exports of a written package for circulation: Word, self-contained HTML and, when a PDF
engine is configured, PDF."""

from __future__ import annotations

from pathlib import Path

import pypandoc

from csa.config import Settings

DESIGN_FILE = "design.md"
EXPORT_STEM = "design"


def missing_template(settings: Settings) -> str | None:
    """The configured DOCX template when its file does not exist, else None."""
    ref = settings.export.reference_docx
    return ref if ref and not Path(ref).is_file() else None


def export_package(path: str | Path, settings: Settings) -> list[Path]:
    """Convert the package's `design.md` to DOCX and HTML (PDF only when
    `export.pdf_engine` is set). Images resolve relative to the package directory."""
    package = Path(path)
    source = package / DESIGN_FILE
    resources = ["--resource-path", str(package)]
    docx_args = list(resources)
    if (ref := settings.export.reference_docx) and not missing_template(settings):
        docx_args.append(f"--reference-doc={ref}")
    jobs: list[tuple[str, list[str]]] = [
        ("docx", docx_args),
        ("html", [*resources, "--standalone", "--embed-resources", "--toc", "--toc-depth=2"]),
    ]
    if settings.export.pdf_engine:
        jobs.append(("pdf", [*resources, f"--pdf-engine={settings.export.pdf_engine}"]))
    outputs: list[Path] = []
    for fmt, args in jobs:
        target = package / f"{EXPORT_STEM}.{fmt}"
        pypandoc.convert_file(str(source), fmt, outputfile=str(target), extra_args=args)
        outputs.append(target)
    return outputs
