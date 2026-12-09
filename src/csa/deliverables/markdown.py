"""Markdown building blocks for the design package. Text from a model or a user is written as
literal text: characters Markdown (and pandoc) would read as markup are escaped, so paths such as
`/v1/<tenant_id>/jobs` survive every export unchanged."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence

NONE = "_None._"
# `_` and `@` are markup only at a word edge, so snake_case and user@host stay readable.
_SPECIAL = re.compile(r"([\\`*{}\[\]<>#|~^$])|(?<![A-Za-z0-9])([_@])|(_)(?![A-Za-z0-9])")
_ANCHOR_UNSAFE = re.compile(r"[^a-z0-9]+")


class Md(str):
    """Markdown the package built itself: written as is, never escaped."""


def lit(value: object) -> str:
    """`value` as literal text."""
    if isinstance(value, Md):
        return str(value)
    return _SPECIAL.sub(lambda m: "\\" + m.group(0), str(value))


def code(value: object) -> Md:
    """`value` as an inline code span (for paths, schemas and other implementation syntax)."""
    text = " ".join(str(value).split())
    if not text:
        return Md("")
    fence = "`" * (max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return Md(f"{fence}{pad}{text}{pad}{fence}")


def anchor(prefix: str, ident: str) -> str:
    """A heading identifier for `ident` that pandoc keeps as given. Distinct ids always get
    distinct anchors: an id that needs characters replaced also gets a short digest."""
    slug = _ANCHOR_UNSAFE.sub("-", ident.lower()).strip("-")
    if slug != ident.lower():
        slug = f"{slug}-{hashlib.sha256(ident.encode()).hexdigest()[:6]}"
    return f"{prefix}-{slug}"


def link(text: object, target: str) -> Md:
    return Md(f"[{lit(text)}](#{target})")


def cell(value: object) -> str:
    return " ".join(lit(value).split())


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    body = [f"| {' | '.join(cell(c) for c in row)} |" for row in rows]
    if not body:
        return NONE
    head = [f"| {' | '.join(headers)} |", f"|{'---|' * len(headers)}"]
    return "\n".join([*head, *body])


def bullets(items: Iterable[object]) -> str:
    lines = [f"- {' '.join(lit(i).split())}" for i in items]
    return "\n".join(lines) if lines else NONE


def fields(pairs: Iterable[tuple[str, object]]) -> str:
    """A record laid out as labelled lines, for entries too wide for a table row."""
    lines = [
        f"**{name}:** {lit(value) if value not in ('', None) else 'not stated'}"
        for name, value in pairs
    ]
    return "\\\n".join(lines)


def section(title: str, *parts: str, level: int = 2, ident: str | None = None) -> str:
    attr = f" {{#{ident}}}" if ident else ""
    return "\n\n".join([f"{'#' * level} {title}{attr}", *[p for p in parts if p]])


def sub(title: str, body: str, *, ident: str | None = None) -> str:
    return section(title, body, level=3, ident=ident)
