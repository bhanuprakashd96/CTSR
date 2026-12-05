"""The clouds a design can target."""

from __future__ import annotations

from typing import Literal

Cloud = Literal["gcp", "aws", "azure"]
CLOUDS: tuple[Cloud, ...] = ("gcp", "aws", "azure")
DEFAULT_CLOUD: Cloud = "gcp"
