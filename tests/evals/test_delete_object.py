"""Phase 14, Step 1: delete_freecad_object, and the mock's FreeCAD-style
default names.

Phase 13's live runs found two dead ends behind the loose-solid guard:
* the model rebuilt a part correctly from scratch, but nothing could remove
  the abandoned first attempt, so the guard asked for a cut or fuse it could
  not give;
* run A's repair cut, sent with no name, came back as "Cut" again (FreeCAD
  says "Cut001"), which put a cycle in the topology graph, and the strict
  fillet then refused the live solid as "consumed" four times.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from eval_harness import Run, Scenario, ScriptedModel, Step, install, run_scenario  # noqa: E402

from dana.core import react_dispatch as rd  # noqa: E402
from dana.plugins.freecad import engine  # noqa: E402
from dana.plugins.freecad.call_log import CadCallLog, loose_solids  # noqa: E402
from dana.session_context import DEFAULT_SESSION_ID, set_session_id  # noqa: E402
from dana.tools.schema import ToolCall  # noqa: E402


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    set_session_id(f"delete-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _run(cad: Any, log: CadCallLog, tool: str, args: dict[str, Any]) -> Any:
    return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)


def _mock() -> Any:
    from dana.platform.mock import MockFreeCADEngine

    return MockFreeCADEngine()


_PLATE = {"name": "Plate", "length": 60, "width": 40, "height": 5}
_HOLE = {"name": "Hole", "radius": 3, "height": 7, "placement_x": 15, "placement_y": 20, "placement_z": -1}


def test_a_stray_solid_is_deleted(session: None) -> None:
    cad, log = _mock(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_box", {"name": "Stray", "length": 5, "width": 5, "height": 5,
                                                 "placement_x": 100}).ok
    result = _run(cad, log, "delete_freecad_object", {"object_name": "Stray"})
    assert result.ok, result.payload
    assert result.payload["deleted"] == ["Stray"] and "Deleted 'Stray'." == result.payload["message"]
    assert [s["name"] for s in loose_solids(log.records)] == ["Plate"]
    assert "Stray" not in rd._object_registry() and "Stray" not in rd.get_topology_dag()["nodes"]


def test_a_solid_something_was_built_on_is_refused_with_its_dependents(session: None) -> None:
    cad, log = _mock(), CadCallLog()
    for tool, args in (("create_freecad_box", _PLATE), ("create_freecad_cylinder", _HOLE),
                       ("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate", "tool_object": "Hole",
                                                    "name": "Drilled"})):
        assert _run(cad, log, tool, args).ok, tool
    refused = _run(cad, log, "delete_freecad_object", {"object_name": "Plate"})
    assert refused.ok is False
    assert "'Plate' is part of ['Drilled']" in refused.payload["reason"]
    assert "Delete the standing solid instead: 'Drilled'" in refused.payload["reason"]
    assert [s["name"] for s in loose_solids(log.records)] == ["Drilled"]  # nothing changed


def test_an_abandoned_attempt_goes_with_its_own_history(session: None) -> None:
    """Deleting a boolean's result alone would un-hide its plate and cutter
    in FreeCAD; its exclusive history goes with it, and a fresh build stays."""
    from dana.platform import mock

    cad, log = _mock(), CadCallLog()
    for tool, args in (("create_freecad_box", _PLATE), ("create_freecad_cylinder", _HOLE),
                       ("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate", "tool_object": "Hole",
                                                    "name": "FirstTry"}),
                       ("create_freecad_box", {**_PLATE, "name": "Plate2"})):
        assert _run(cad, log, tool, args).ok, tool
    result = _run(cad, log, "delete_freecad_object", {"object_name": "FirstTry"})
    assert result.ok, result.payload
    assert result.payload["deleted"] == ["FirstTry", "Hole", "Plate"]
    assert "and its build history" in result.payload["message"]
    assert [s["name"] for s in loose_solids(log.records)] == ["Plate2"]
    assert set(mock._mock_object_registry()) == {"Plate2"}
    assert log.records[-1].arguments["object_names"] == ["FirstTry", "Plate", "Hole"]  # leaf first; what a rebuild replays


def test_a_rebuild_replays_the_deletion(session: None) -> None:
    from dana.platform import mock
    from dana.plugins.freecad.rebuild import parameter_table, rebuild_mock
    from dana.session_context import get_session_id

    cad, log = _mock(), CadCallLog()
    for tool, args in (("create_freecad_box", _PLATE),
                       ("create_freecad_box", {"name": "Stray", "length": 5, "width": 5, "height": 5}),
                       ("delete_freecad_object", {"object_name": "Stray"})):
        assert _run(cad, log, tool, args).ok, tool
    geometry = frozenset({"create_freecad_box", "delete_freecad_object"})
    assert parameter_table(log.records, geometry)["unsupported"] == []
    result = rebuild_mock(log, {"0.length": 80}, session_id=get_session_id(), engine=cad, handlers=rd.TOOL_HANDLERS,
                          geometry_tool_ids=geometry)
    assert result["ok"], result
    assert set(mock._mock_object_registry()) == {"Plate"}


def test_the_ir_renders_the_deletion_for_freecad_and_macros(session: None) -> None:
    from dana.plugins.freecad import ir
    from dana.plugins.freecad.call_log import CadCallRecord

    rec = CadCallRecord("delete_freecad_object", {"object_name": "FirstTry", "object_names": ["FirstTry", "Hole"]},
                        ok=True, result={"ok": True, "deleted": ["FirstTry", "Hole"]})
    step = ir.get_ir_kind("delete_freecad_object").from_record(rec, 3)
    assert step["kind"] == "delete_objects" and step["names"] == ["FirstTry", "Hole"]
    box = ir.get_ir_kind("create_freecad_box").from_args(name="Plate", length=10, width=10, height=2, var="plate", index=1)
    script = ir.render_ir_script([box, {**step, "index": 2}], doc_mode="new", final_var="plate", marker="OK")
    assert "doc.removeObject('FirstTry')" in script and "doc.removeObject('Hole')" in script


# --- default names, run A's dead end ----------------------------------------------------


def test_default_names_are_made_unique_like_freecad(session: None) -> None:
    """Run A's own calls: cut Hole1 (no name), fillet, then the guard's
    repair cut of Hole2 (no name) and a fillet on the result."""
    cad, log = _mock(), CadCallLog()
    calls = [
        ("create_freecad_box", {"length": 120, "width": 50, "height": 8, "name": "Plate"}),
        ("create_freecad_cylinder", {"radius": 4, "height": 8, "name": "Hole1", "placement_x": 20, "placement_y": 25}),
        ("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate", "tool_object": "Hole1"}),
        ("create_freecad_cylinder", {"radius": 4, "height": 8, "name": "Hole2", "placement_x": 100, "placement_y": 25}),
        ("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "Cut", "value": 2}),
        ("perform_freecad_boolean", {"operation": "cut", "base_object": "Fillet", "tool_object": "Hole2"}),
    ]
    names = []
    for tool, args in calls:
        result = _run(cad, log, tool, args)
        assert result.ok, (tool, result.payload)
        names.append(result.payload.get("name"))
    assert names[2] == "Cut" and names[5] == "Cut001"  # was "Cut" again
    # The fillet the model then retried four times now lands on the live solid.
    refillet = _run(cad, log, "perform_freecad_edge_operation",
                    {"operation": "fillet", "target_object": "Cut001", "value": 2})
    assert refillet.ok, refillet.payload
    assert refillet.payload["name"] == "Fillet001"
    assert [s["name"] for s in loose_solids(log.records)] == ["Fillet001"]


# --- the loose-solid guard, end to end ---------------------------------------------------


@pytest.fixture
def run_ref(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    ref: list[Run] = []
    install(monkeypatch.setattr, monkeypatch.setenv, ref)
    return ref


def test_after_a_delete_the_guard_lets_the_reply_through(run_ref: list[Run]) -> None:
    scenario = Scenario(
        key="delete", title="delete", prompt="A 60 x 40 x 5 mm plate.",
        tasks=[{"description": "Create the plate", "expected_tools": ["create_freecad_box"]},
               {"description": "Create it again", "expected_tools": ["create_freecad_box"]}],
        steps=[Step("create_freecad_box", _PLATE), Step("create_freecad_box", {**_PLATE, "name": "PlateAgain"})],
        reply="The plate is done.",
        checks=lambda _run: [],
        # Played after the guard's nudge.
        turn2_steps=[Step("delete_freecad_object", {"object_name": "Plate"})],
        turn2_reply="Removed the abandoned first plate; one plate is left.",
    )
    run = run_scenario(scenario, run_ref)
    assert run.error is None, run.error
    deletes = [e for e in run.tool_events if e["tool_id"] == "delete_freecad_object"]
    assert [e["status"] for e in deletes] == ["success"]
    assert run.final_reply == "Removed the abandoned first plate; one plate is left."  # no loose-solid note


# --- real FreeCAD ------------------------------------------------------------------------


@pytest.mark.e2e
@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_freecad_deletes_an_abandoned_attempt_and_its_history(session: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    cad, log = RealFreeCADEngine(), CadCallLog()
    for tool, args in (("create_freecad_box", _PLATE), ("create_freecad_cylinder", _HOLE),
                       ("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate", "tool_object": "Hole",
                                                    "name": "FirstTry"}),
                       ("create_freecad_box", {**_PLATE, "name": "Plate2"}),
                       ("delete_freecad_object", {"object_name": "FirstTry"})):
        result = _run(cad, log, tool, args)
        assert result.ok, (tool, result.payload)
    objects = engine.list_document_objects(engine._session_document_path()) or set()
    assert "Plate2" in objects and not {"FirstTry", "Hole", "Plate"} & objects
