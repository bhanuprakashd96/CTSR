"""Shared base for immutable schema models; updates go through ``model_copy``."""

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

_EMPTY: tuple[Any, ...] = (None, "", [], {})


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _tidy_model_output(cls, data: Any) -> Any:
        """Models filling a large schema sometimes write a field one level too deep, inside a
        sibling object, or add an unknown field left empty. A key the child does not define but
        the parent lacks moves up; an unknown empty key is dropped. Unknown keys with content
        still fail, so a misspelt field is never lost silently."""
        if not isinstance(data, dict):
            return data
        fields = cls.model_fields
        out = {k: v for k, v in data.items() if k in fields or not _is_empty(v)}
        missing = set(fields) - out.keys()
        for name, field in fields.items():
            value, child = out.get(name), field.annotation
            if not missing or not isinstance(value, dict) or not isinstance(child, type):
                continue
            if not issubclass(child, BaseModel):
                continue
            strays = {k: value[k] for k in value.keys() & missing if k not in child.model_fields}
            if strays:
                out[name] = {k: v for k, v in value.items() if k not in strays}
                out |= strays
                missing -= strays.keys()
        return out


def _is_empty(value: Any) -> bool:
    return any(value == e and type(value) is type(e) for e in _EMPTY)
