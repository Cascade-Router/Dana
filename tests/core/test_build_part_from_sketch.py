"""build_part_from_sketch (Phase 16): the stored Sketch Constraint Graph,
resolved by code, run as ordinary recorded calls on the mock engine."""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

import dana.api.server as server  # noqa: E402
import dana.core.react_dispatch as rd  # noqa: E402
from dana.platform.mock import MockFreeCADEngine  # noqa: E402
from dana.plugins.freecad.call_log import CadCallLog, final_solids  # noqa: E402
from dana.plugins.freecad.rebuild import parameter_table  # noqa: E402
from dana.session_context import set_session_id  # noqa: E402
from dana.tools.schema import ToolCall  # noqa: E402

PLATE = {
    "base": {"kind": "plate", "name": "MountPlate"},
    "features": [{"id": "holes", "kind": "hole", "pattern": "symmetric_4_corner"},
                 {"id": "round", "kind": "fillet"}],
    "callouts": [{"target": "base.length", "text": "100"}, {"target": "base.width", "text": "60"},
                 {"target": "base.thickness", "text": "5"}, {"target": "holes.diameter", "text": "4x M4"},
                 {"target": "holes.edge_margin", "text": "8"}, {"target": "round.radius", "text": "R1"}],
}


@pytest.fixture
def sid() -> Any:
    sid = "sketch-build-test"
    set_session_id(sid)
    rd._PLAN_STATE_REGISTRY[sid] = {
        "has_plan": True, "plan_text": "plan", "fsm_state": "executing",
        "tasks": [{"id": 1, "description": "Build it", "status": "active",
                   "expected_tool_ids": frozenset({rd.SKETCH_BUILD_TOOL_ID})},
                  {"id": 2, "description": "Export", "status": "pending",
                   "expected_tool_ids": frozenset({"create_freecad_box"})}],
    }
    rd._PLAN_GATE_REGISTRY.pop(sid, None)
    yield sid
    for registry in (rd._PLAN_STATE_REGISTRY, rd._SKETCH_GRAPH_REGISTRY, rd._PLAN_GATE_REGISTRY):
        registry.pop(sid, None)


def _build(log: CadCallLog, **args: Any) -> Any:
    return rd.dispatch_tool_call(ToolCall(rd.SKETCH_BUILD_TOOL_ID, args), MockFreeCADEngine(), None, call_log=log)


def test_no_sketch_read_yet_is_refused(sid: str) -> None:
    result = _build(CadCallLog())
    assert not result.ok and "analyze_reference_design first" in result.message


def test_the_build_runs_the_resolved_calls_as_recorded_geometry(sid: str) -> None:
    rd._SKETCH_GRAPH_REGISTRY[sid] = PLATE
    log = CadCallLog()
    result = _build(log)
    assert result.ok, result.payload
    # Box, fillet, 4 hole cylinders, their union, the cut: each recorded
    # like a call the model made; the build itself is not.
    assert [r.tool_id for r in log.records] == [
        "create_freecad_box", "perform_freecad_edge_operation", *["create_freecad_cylinder"] * 4,
        "perform_freecad_boolean", "perform_freecad_boolean",
    ]
    assert rd.SKETCH_BUILD_TOOL_ID not in {r.tool_id for r in log.records}
    # The cut used the fillet's engine-given name in place of "$1".
    cut = log.records[-1].arguments
    assert cut["base_object"] == log.records[1].result["name"] and cut["name"] == "MountPlate"
    assert list(final_solids(log.records)) == ["MountPlate"]
    assert result.payload["name"] == "MountPlate" and result.payload["calls"] == 8
    assert result.payload["parameters"]["holes.diameter"] == 4.5
    # Editable like any part: the cylinders' sizes and places, the plate's size.
    labels = {p["label"] for p in parameter_table(log.records, server._REBUILD_GEOMETRY_TOOLS)["params"]}
    assert {"Stock.height", "Holes1.radius", "Holes4.placement_x"} <= labels


def test_the_plan_advances_once_for_the_build_not_per_sub_call(sid: str) -> None:
    rd._SKETCH_GRAPH_REGISTRY[sid] = PLATE
    assert _build(CadCallLog()).ok
    tasks = rd._PLAN_STATE_REGISTRY[sid]["tasks"]
    # Task 2 declares create_freecad_box; the build's own box did not credit it.
    assert [t["status"] for t in tasks] == ["completed", "active"]
    assert rd._plan_gate_count(sid) == 0


def test_clarifications_stop_the_build_and_answers_resume_it(sid: str) -> None:
    sketch = {**PLATE, "callouts": [c for c in PLATE["callouts"] if c["target"] != "holes.edge_margin"]}
    rd._SKETCH_GRAPH_REGISTRY[sid] = sketch
    log = CadCallLog()
    refused = _build(log)
    assert not refused.ok and "1 answer(s)" in refused.message and log.records == []
    built = _build(log, answers={"holes.edge_margin": "10"})
    assert built.ok and built.payload["positions"]["holes"][0] == [10.0, 10.0, 5.0]
    # The answer is now part of the stored sketch.
    stored = rd._SKETCH_GRAPH_REGISTRY[sid]["callouts"]
    assert {"target": "holes.edge_margin", "text": "10", "confidence": "high"} in stored


def test_answers_are_parsed_by_code_and_bad_ones_refused(sid: str) -> None:
    rd._SKETCH_GRAPH_REGISTRY[sid] = PLATE
    bad = _build(CadCallLog(), answers={"holes.edge_margin": "eight-ish"})
    assert not bad.ok and "not a dimension callout" in bad.message
    stringified = _build(CadCallLog(), answers='{"holes.edge_margin": "9"}')
    assert stringified.ok and stringified.payload["positions"]["holes"][0] == [9.0, 9.0, 5.0]


def test_a_vision_result_stores_the_sketch_for_the_build(sid: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rd, "_vision_analyze_reference_design", lambda paths, api_keys=None: {"ok": True, "sketch": PLATE})
    rd._tool_analyze_reference_design({"file_paths": ["a.png"]}, None, None)
    assert rd._SKETCH_GRAPH_REGISTRY[sid] is PLATE


def test_a_clarifying_question_after_a_refused_build_ends_the_turn() -> None:
    refused = {"role": "tool", "content": '{"tool_id": "build_part_from_sketch", "reason": "needs 1 answer(s)"}'}
    assert rd._asks_for_sketch_answers([refused], "How far are the holes from the edges?")
    assert not rd._asks_for_sketch_answers([refused], "Done, the plate is built.")
    other = {"role": "tool", "content": '{"tool_id": "create_freecad_box", "reason": "failed"}'}
    assert not rd._asks_for_sketch_answers([other], "Shall I retry?")
    assert server._asks_for_sketch_answers((rd.SKETCH_BUILD_TOOL_ID, "needs 2 answer(s)", 1), "Which margin?")
    assert not server._asks_for_sketch_answers(("create_freecad_box", "needs 2 answer(s)", 1), "Which margin?")


def test_the_mock_plate_has_the_resolved_volume_without_its_fillet(sid: str) -> None:
    rd._SKETCH_GRAPH_REGISTRY[sid] = {**PLATE, "features": PLATE["features"][:1],
                                      "callouts": [c for c in PLATE["callouts"] if c["target"] != "round.radius"]}
    log = CadCallLog()
    assert _build(log).ok
    import trimesh

    from dana.platform import mock

    mesh = trimesh.load(mock._MOCK_OBJECT_REGISTRY[sid]["MountPlate"], force="mesh")
    polygon = (32 / (2 * math.pi)) * math.sin(2 * math.pi / 32)  # the mock's 32-gon cylinders
    assert mesh.volume == pytest.approx(100 * 60 * 5 - 4 * math.pi * 2.25**2 * 5 * polygon, rel=1e-6)
