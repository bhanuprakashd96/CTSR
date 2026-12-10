"""Implementation-level design schemas: APIs, events, state machines, data stores, IAM, SLOs, and
verification tests."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from csa.schemas.base import Frozen

HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE", "GRPC", "WS"]
TestKind = Literal["unit", "integration", "e2e", "load", "security", "dr", "ai_eval", "acceptance"]
AlertSeverity = Literal["page", "ticket", "warn"]


class ApiEndpoint(Frozen):
    id: str
    method: HttpMethod
    path: str
    auth: str
    request_schema: str
    response_schema: str
    error_codes: list[str] = []
    idempotency: str = ""
    rate_limit: str = ""
    record_ids: list[str] = Field(
        default=[],
        description="Decision records on the request path, in order from the entry point.",
    )
    requirement_ids: list[str] = []


class EventContract(Frozen):
    id: str
    channel: str
    producer: str
    consumer: str
    payload_schema: str
    ordering_key: str = ""
    retry_policy: str = ""
    dlq: str = ""
    record_ids: list[str] = Field(
        default=[], description="The decision record of the channel the event travels on."
    )
    requirement_ids: list[str] = []


class StateTransition(Frozen):
    entity: str
    from_state: str
    trigger: str
    to_state: str
    guard: str = ""
    record_ids: list[str] = []


class DataStoreSpec(Frozen):
    id: str
    store: str
    entity_or_prefix: str
    keys_and_indexes: str
    encryption: str
    retention_and_deletion: str
    record_ids: list[str] = []
    requirement_ids: list[str] = []


class IamBinding(Frozen):
    principal: str
    resource: str
    roles: list[str]
    condition: str = ""
    trust_boundary: str = ""
    record_ids: list[str] = []


class ComponentLink(Frozen):
    """A stated dependency between two components outside any API or event path: one record
    uses, deploys to, logs to or reads keys from another."""

    src: str
    dst: str
    purpose: str
    protocol: str = "https"


class SloTarget(Frozen):
    id: str
    service: str
    sli: str
    slo: str
    alert_threshold: str
    severity: AlertSeverity = "ticket"
    runbook_ref: str = ""
    owner_role: str = "sre"
    record_ids: list[str] = []
    requirement_ids: list[str] = []


class VerificationCase(Frozen):
    id: str
    kind: TestKind
    target: str
    scenario: str
    expected_result: str
    acceptance_criteria: str = ""
    requirement_ids: list[str]
    record_ids: list[str] = []
