"""Turn 2+ continuity: the system prompt's "Current CAD model" block
(server._cad_state_block) and update_cad_parameters' id resolution."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

import dana.api.server as server
import dana.core.react_dispatch as rd
from dana.plugins.freecad.call_log import CadCallLog
from dana.session_context import set_session_id


def _box(log: CadCallLog, name: str, length: float, width: float = 30, height: float = 10) -> None:
    log.record(
        "create_freecad_box",
        {"name": name, "length": length, "width": width, "height": height},
        ok=True,
        result={
            "ok": True, "name": name, "type": "Part::Box", "placement": [0, 0, 0],
            "dimensions": {"length": length, "width": width, "height": height},
            "bounding_box": [0, 0, 0, length, width, height],
        },
    )


def _session(log: CadCallLog) -> dict[str, Any]:
    return {"session_id": "cad-state-test", "call_log": log}


def test_no_model_no_block() -> None:
    assert server._cad_state_block(_session(CadCallLog())) == ""


def test_block_lists_objects_and_current_parameter_values() -> None:
    log = CadCallLog()
    _box(log, "Plate", 40)
    block = server._cad_state_block(_session(log))
    assert "Solids: Plate 40×30×10 from (0, 0, 0) to (40, 30, 10)" in block
    # One line per call; ids are <call>.<field>; a zero placement is implied.
    assert block.endswith("\n[0] Plate: length=40 width=30 height=10")
    assert "placement_x/y/z, 0 if unlisted" in block
    assert "update_cad_parameters" in block


def test_a_large_model_stays_within_200_tokens() -> None:
    log = CadCallLog()
    for i in range(40):
        _box(log, f"Block{i:02d}", 10 + i)
    block = server._cad_state_block(_session(log))
    assert rd._count_tokens(block) <= server._CAD_STATE_MAX_TOKENS
    assert "Block39" in block  # the newest object survives the trim
    assert "[39] Block39" in block and "[0] Block00" in block  # newest call and base stock kept
    assert "[1] Block01" not in block  # the oldest after the base went first
    assert "+39 older;" in block and "older calls" in block  # and the trim says so


def _cylinder(log: CadCallLog, name: str, radius: float, height: float, x: float = 0, y: float = 0) -> None:
    log.record(
        "create_freecad_cylinder",
        {"name": name, "radius": radius, "height": height, "placement_x": x, "placement_y": y, "placement_z": 0},
        ok=True,
        result={
            "ok": True, "name": name, "type": "Part::Cylinder", "placement": [x, y, 0],
            "dimensions": {"radius": radius, "height": height},
            "bounding_box": [x - radius, y - radius, 0, x + radius, y + radius, height],
        },
    )


def _cut(log: CadCallLog, base: str, tool: str, name: str) -> None:
    log.record(
        "perform_freecad_boolean",
        {"operation": "cut", "base_object": base, "tool_object": tool, "name": name},
        ok=True,
        result={"ok": True, "name": name, "type": "Part::Cut", "bounding_box": [-40, -40, 0, 40, 40, 10]},
    )


_BOLT_CIRCLE = [(30, 0), (15, 25.98), (-15, 25.98), (-30, 0), (-15, -25.98), (15, -25.98)]


def _phase15_flange() -> CadCallLog:
    """The call sequence of Phase 15's failed t3 flange run: a disc, a bore,
    four holes cut one by one, then two more added in turn 2."""
    log = CadCallLog()
    _cylinder(log, "FlangeBase", 40, 10)
    _cylinder(log, "CenterBore", 15, 10)
    _cut(log, "FlangeBase", "CenterBore", "FlangeWithBore")
    prev = "FlangeWithBore"
    for i, (x, y) in enumerate(_BOLT_CIRCLE[:4], 1):
        _cylinder(log, f"BoltHole{i}", 4, 10, x, y)
        _cut(log, prev, f"BoltHole{i}", f"FlangeWithHole{i}")
        prev = f"FlangeWithHole{i}"
    _cylinder(log, "BoltHole5", 4, 10, *_BOLT_CIRCLE[4])
    _cylinder(log, "BoltHole6", 4, 10, *_BOLT_CIRCLE[5])
    _cut(log, prev, "BoltHole5", "Cut")
    _cut(log, "Cut", "BoltHole6", "Cut001")
    return log


def test_alike_calls_share_one_line_so_every_bolt_hole_stays_visible() -> None:
    """Phase 15: "every hole still through" raised only holes 1-2; the
    block had cut holes 3-6 as "+4 more calls"."""
    block = server._cad_state_block(_session(_phase15_flange()))
    assert rd._count_tokens(block) <= server._CAD_STATE_MAX_TOKENS
    assert "[0] FlangeBase: radius=40 height=10" in block
    assert "[1] CenterBore: radius=15 height=10" in block
    assert (
        "[3,5,7,9,11,12] BoltHole1..6: radius=4 height=10 "
        "at x,y=(30,0) (15,25.98) (-15,25.98) (-30,0) (-15,-25.98) (15,-25.98)"
    ) in block
    assert "older calls" not in block


def test_a_grouped_id_edits_every_call_on_the_line() -> None:
    overrides, error = server._resolve_parameter_overrides(
        _session(_phase15_flange()), {"overrides": {"0.height": 12, "3,5,7,9,11,12.height": 12, "[1].radius": 9}}
    )
    assert error is not None and "'[1].radius'" in error  # a one-call bracket is not a group
    overrides, error = server._resolve_parameter_overrides(
        _session(_phase15_flange()), {"overrides": {"0.height": 12, "[3, 5,7,9,11,12].height": 12}}
    )
    assert error is None
    assert overrides == {f"{c}.height": 12.0 for c in (0, 3, 5, 7, 9, 11, 12)}
    _, error = server._resolve_parameter_overrides(_session(_phase15_flange()), {"overrides": {"3,4.height": 1}})
    assert "unknown parameter '3,4.height'" in error  # call 4 is a cut, not a hole: no partial edit


def test_differing_sizes_are_not_grouped() -> None:
    log = CadCallLog()
    _cylinder(log, "Pin1", 3, 10, 5, 5)
    _cylinder(log, "Pin2", 4, 10, 15, 5)
    _cylinder(log, "Pin3", 3, 10, 25, 5)
    lines = [line for line, _short in server._parameter_groups(
        __import__("dana.plugins.freecad.rebuild", fromlist=["x"]).parameter_table(
            log.records, server._REBUILD_GEOMETRY_TOOLS
        )["params"]
    )]
    assert lines == [
        "[0,2] Pin{1,3}: radius=3 height=10 placement_y=5 at x=5 25",
        "[1] Pin2: radius=4 height=10 placement_x=15 placement_y=5",
    ]


def test_a_crowded_block_shortens_spot_lists_before_hiding_newer_calls() -> None:
    log = _phase15_flange()
    for i in range(8):  # eight later ribs, all different
        _box(log, f"Rib{i}", 10 + i)
    block = server._cad_state_block(_session(log))
    assert rd._count_tokens(block) <= server._CAD_STATE_MAX_TOKENS
    assert "[0] FlangeBase" in block and "Rib7" in block  # base stock and newest kept
    assert "older calls" in block


def test_labels_resolve_to_ids_and_unknown_names_list_the_options() -> None:
    log = CadCallLog()
    _box(log, "Plate", 40)
    overrides, error = server._resolve_parameter_overrides(
        _session(log), {"overrides": {"plate.LENGTH": 120, "0.width": "35 mm"}}
    )
    assert error is None and overrides == {"0.length": 120, "0.width": 35.0}
    _, error = server._resolve_parameter_overrides(_session(log), {"overrides": {"Hole.radius": 6}})
    assert "unknown parameter 'Hole.radius'" in error and "Plate.length [0.length]" in error
    _, error = server._resolve_parameter_overrides(_session(log), {"overrides": "length=120"})
    assert 'overrides={"<id or label>": <number>}' in error and "Plate.length [0.length]" in error


def test_the_modify_parameter_shape_a_live_model_sent_is_understood() -> None:
    """nemotron-3.5-lightning:free called it like modify_freecad_parameter."""
    log = CadCallLog()
    _box(log, "Plate", 40)
    overrides, error = server._resolve_parameter_overrides(
        _session(log), {"object_name": "Plate", "parameter_name": "length", "new_value": "6 mm"}
    )
    assert error is None and overrides == {"0.length": 6.0}


@pytest.mark.parametrize("has_geometry", [False, True])
def test_the_edit_tool_is_offered_only_once_there_is_geometry(
    has_geometry: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = f"edit-tool-offer-{has_geometry}"
    set_session_id(sid)
    if has_geometry:
        rd._OBJECT_PATH_REGISTRY[sid] = {"Plate": "plate.glb"}
    captured: list[list[dict]] = []

    class _Fake:
        def complete_with_tool_calls(self, messages: Any, *, tools: Any, **_k: Any) -> dict:
            captured.append(tools)
            return {"content": "ok", "tool_calls": [], "provider": "test"}

    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: _Fake())
    asyncio.run(
        rd.next_react_turn(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "make it longer"}],
            None,
            raw_text="make it longer",
            active_plugins=frozenset({"freecad"}),
            session_id=sid,
        )
    )
    offered = {t["function"]["name"] for t in captured[-1]}
    assert ("update_cad_parameters" in offered) is has_geometry
    assert rd._count_tokens(json.dumps(captured[-1])) <= rd._TOOL_TOKEN_BUDGET


def test_dispatching_it_outside_the_server_explains_itself() -> None:
    result = rd.TOOL_HANDLERS["update_cad_parameters"]({"overrides": {"0.length": 1}}, None, None)
    assert result["ok"] is False and "call log" in result["error"]


def test_the_edit_tool_is_offered_mid_plan_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan parked in VALIDATING used to offer it only after a blind call."""
    sid = "edit-tool-validating"
    set_session_id(sid)
    rd._OBJECT_PATH_REGISTRY[sid] = {"Plate": "plate.glb"}
    rd._PLAN_STATE_REGISTRY[sid] = {
        "has_plan": True, "plan_text": "plan", "fsm_state": "validating",
        "tasks": [{"id": 1, "description": "Check the plate", "status": "active", "expected_tool_ids": frozenset()}],
    }
    captured: list[list[dict]] = []

    class _Fake:
        def complete_with_tool_calls(self, messages: Any, *, tools: Any, **_k: Any) -> dict:
            captured.append(tools)
            return {"content": "ok", "tool_calls": [], "provider": "test"}

    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: _Fake())
    asyncio.run(
        rd.next_react_turn(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "make it longer"}],
            None, raw_text="make it longer", active_plugins=frozenset({"freecad"}), session_id=sid,
        )
    )
    assert "update_cad_parameters" in {t["function"]["name"] for t in captured[-1]}
    assert rd._count_tokens(json.dumps(captured[-1])) <= rd._TOOL_TOKEN_BUDGET


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)


@pytest.mark.parametrize(("reply", "closed"), [("Done: the plate is built.", True), ("Which material should it be?", False)])
def test_a_final_reply_closes_an_unfinished_plan_unless_it_asks(reply: str, closed: bool) -> None:
    from dana.plugins.planning import task_board

    sid = f"stale-plan-{closed}"
    task_board.create_plan(objective="plate", tasks=["Create the plate", "Cut the hole"], session_id=sid)
    rd._PLAN_STATE_REGISTRY[sid] = {"has_plan": True, "plan_text": "plan", "fsm_state": "validating", "tasks": []}
    socket = _Socket()
    asyncio.run(server._close_unfinished_plan(socket, {"session_id": sid}, reply))
    assert (not task_board.get_active_plan(session_id=sid).get("tasks")) is closed
    assert (sid not in rd._PLAN_STATE_REGISTRY) is closed
    assert [e["type"] for e in socket.sent] == (["plan_update"] if closed else [])
