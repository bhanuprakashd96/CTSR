"""Post-model structured-output validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from pydantic import BaseModel

Validator = Callable[[BaseModel], list[str]]


class OutputInvalid(Exception):
    """A structured output parsed but broke a validator; the runner revises it once."""

    def __init__(self, violations: list[str]) -> None:
        super().__init__("; ".join(violations))
        self.violations = violations


class OutputValidationMiddleware(AgentMiddleware):
    """Runs every validator over the agent's structured response and raises `OutputInvalid`
    with all violations. It never revises by itself."""

    def __init__(self, validators: Sequence[Validator] = ()) -> None:
        super().__init__()
        self._validators = tuple(validators)

    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        response = state.get("structured_response")
        if isinstance(response, BaseModel):
            violations = [v for check in self._validators for v in check(response)]
            if violations:
                raise OutputInvalid(violations)
        return None
