"""The clouds a design can target."""

from __future__ import annotations

from typing import Literal

Cloud = Literal["gcp", "aws", "azure"]
CLOUDS: tuple[Cloud, ...] = ("gcp", "aws", "azure")
DEFAULT_CLOUD: Cloud = "gcp"
# Clouds that have a profile and backend; a cloud outside this tuple is never selected.
DESIGNABLE_CLOUDS: tuple[Cloud, ...] = ("gcp", "aws")
