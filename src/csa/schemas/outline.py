"""The architecture outline the design lead fixes before any specialist starts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from csa.schemas.base import Frozen
from csa.schemas.decision import CoverageArea


class OutlineComponent(Frozen):
    name: str
    service: str  # the managed service or product, e.g. "Cloud Run"
    area: CoverageArea
    purpose: str = ""
    product: str = ""  # the slug filling `{product}` in the source map's page patterns
    query: str = ""  # the fact to confirm on the service's official pages


class ArchitectureOutline(Frozen):
    components: list[OutlineComponent] = Field(min_length=1)
    regions: list[str] = []
    integration_style: Literal["sync", "async", "mixed"]
    flows: list[str] = []  # main request and data flows, one line each

    def markdown(self) -> str:
        """The outline as the prompt section specialists design against."""
        rows = [
            f"- {c.area.value}: {c.service} ({c.name})" + (f": {c.purpose}" if c.purpose else "")
            for c in self.components
        ]
        return "\n".join(
            [
                "## Architecture outline (fixed by the lead)",
                *rows,
                f"Regions: {', '.join(self.regions) or 'not fixed'}",
                f"Integration style: {self.integration_style}",
                *(f"Flow: {f}" for f in self.flows),
                "Design your areas on these services. To depart from the outline, start the "
                "record's `why` with 'Outline change:' and the reason.",
            ]
        )
