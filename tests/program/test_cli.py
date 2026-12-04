from __future__ import annotations

import pytest
from langgraph.store.memory import InMemoryStore

from csa import cli
from csa.config import Settings


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> InMemoryStore:
    shared = InMemoryStore()
    monkeypatch.setattr(cli, "make_store", lambda _settings: shared)
    return shared


def test_program_create_add_show_and_remove(
    s: Settings, store: InMemoryStore, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["program", "create", "--goal", "Media platform", "--id", "prog-1"], s) == 0
    assert capsys.readouterr().out.strip() == "prog-1"
    add = ["program", "add-project", "--program", "prog-1", "--title", "Ingest", "--scope",
           "load events", "--project-id", "p1"]  # fmt: skip
    assert cli.main(add, s) == 0
    portal = ["program", "add-project", "--program", "prog-1", "--title", "Portal",
              "--project-id", "p2", "--depends-on", "p1"]  # fmt: skip
    assert cli.main(portal, s) == 0
    capsys.readouterr()

    assert cli.main(["program", "show", "--program", "prog-1"], s) == 0
    shown = capsys.readouterr().out
    assert "Program prog-1: Media platform" in shown
    assert shown.index("Ingest") < shown.index("Portal") and "depends on p1" in shown

    assert cli.main(["program", "remove-project", "--program", "prog-1", "--project", "p1"], s) == 0
    assert "removed p1" in capsys.readouterr().out
    assert cli.main(["program", "show", "--program", "missing"], s) == 1
    assert "no program missing" in capsys.readouterr().out
    assert cli.main(["program", "add-project", "--program", "missing", "--title", "x"], s) == 1
    assert cli.main(["program", "remove-project", "--program", "missing", "--project", "x"], s) == 1
    assert "no program 'missing'" in capsys.readouterr().out
