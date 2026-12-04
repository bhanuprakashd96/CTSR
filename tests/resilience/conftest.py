"""Fixtures shared with the graph and grounding suites, so the fault-injection tests run the
same real graph and grounding tools with fakes at the model and network edges."""

from tests.graph.conftest import graph_for, make_ctx, settings, store  # noqa: F401
from tests.grounding.conftest import client, make_tools, router, source_maps  # noqa: F401
