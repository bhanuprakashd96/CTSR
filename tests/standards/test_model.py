import pytest
from pydantic import ValidationError

from tests.standards.conftest import control, pack


def test_unknown_check_type_is_rejected() -> None:
    with pytest.raises(ValidationError, match="check type"):
        control("c1", "must", check={"type": "vibes"})


def test_unknown_coverage_area_is_rejected() -> None:
    with pytest.raises(ValidationError):
        control("c1", applies_to=["not_an_area"])


def test_duplicate_control_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate control ids"):
        pack("p", [control("c1"), control("c1")])


def test_severity_defaults_to_should() -> None:
    assert control("c1").severity == "should"


@pytest.mark.parametrize(
    "check",
    [{"type": "banned_service"}, {"type": "banned_license", "licenses": []},
     {"type": "required_area", "area": "nonsense"}],
)  # fmt: skip
def test_check_missing_its_operand_is_rejected(check: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        control("c1", "must", check=check)
