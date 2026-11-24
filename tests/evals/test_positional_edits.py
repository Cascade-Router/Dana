"""Phase 13, failure pattern 3 from the live baseline: turn 1 of
t3_hole_spacing_fillets was exact, but its holes were placed cylinders, and
"change the hole spacing to 90 mm" had no zero-token route:
update_cad_parameters exposed sizes, not positions, and the 200-token state
block showed a few parameters and "+7 more". The model looped on
modify_freecad_parameter(Placement) and left three solids.

* Boxes and cylinders expose placement_x/y/z, so the re-spacing is one
  update_cad_parameters call; the rebuild replays every boolean and the
  fillet downstream of the moved cylinders.
* The state block lists every editable parameter of that model, grouped by
  call, within its 200 tokens.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")
pytest.importorskip("shapely")

from eval_harness import Run, ScriptedModel, Step, _cad_state_section, _prompt_parameters, install  # noqa: E402
from live_harness import Expect, Feature, Holes, LiveCase, LiveTurn, around, run_case  # noqa: E402

from dana.plugins.freecad.call_log import CadCallLog, CadCallRecord  # noqa: E402
from dana.plugins.freecad.rebuild import PLACEMENT_FIELDS, parameter_table, rebuild_mock  # noqa: E402

_POLYGON_32 = (32 / (2 * math.pi)) * math.sin(2 * math.pi / 32)
_VOLUME = 120 * 50 * 8 - 2 * math.pi * 16 * 8  # two 8 mm through-holes; the mock leaves fillets sharp
_FILLET = Feature("2 mm fillet kept", "perform_freecad_edge_operation", {"operation": "fillet"}, value_range=(1.9, 2.1))

# What the live model sent in turn 1 (its own names), and the 90 mm edit.
_TURN1 = [
    Step("create_freecad_box", {"name": "plate_base", "length": 120, "width": 50, "height": 8}),
    Step("create_freecad_cylinder", {"name": "hole_cylinder_1", "radius": 4, "height": 10,
                                     "placement_x": 20, "placement_y": 25, "placement_z": -1}),
    Step("perform_freecad_boolean", {"operation": "cut", "base_object": "plate_base",
                                     "tool_object": "hole_cylinder_1", "name": "plate_with_first_hole"}),
    Step("create_freecad_cylinder", {"name": "hole_cylinder_2", "radius": 4, "height": 10,
                                     "placement_x": 100, "placement_y": 25, "placement_z": -1}),
    Step("perform_freecad_boolean", {"operation": "cut", "base_object": "plate_with_first_hole",
                                     "tool_object": "hole_cylinder_2", "name": "plate_with_two_holes"}),
    Step("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "plate_with_two_holes", "value": 2}),
]
_SEEN: list[str] = []


def _respace(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """A model's turn 2: read both holes' placement ids off the state block."""
    prompt = str(messages[0].get("content") or "")
    _SEEN.append(_cad_state_section(prompt))
    params = _prompt_parameters(prompt)
    return {"overrides": {params["hole_cylinder_1.placement_x"][1]: 15, params["hole_cylinder_2.placement_x"][1]: 105}}


CASE = LiveCase(
    id="t3_respace_placed_cylinders",
    tier=3,
    title="Re-space cylinder-cut holes 80 -> 90 mm, keep the fillet",
    turns=(
        LiveTurn(
            prompt=("Make a 120 x 50 x 8 mm plate with two 8 mm diameter through-holes on its long centre line, "
                    "80 mm apart and centred, then put 2 mm fillets on all edges."),
            expect=Expect(extents=(120, 50, 8), volume=around(_VOLUME, 1.0), through_holes=2,
                          holes=(Holes(count=2, diameters={8.0: 2}, span=(80, 0)),), features=(_FILLET,)),
            reference=_TURN1,
            reference_reply="The plate has two 8 mm holes 80 mm apart and 2 mm fillets.",
        ),
        LiveTurn(
            prompt="Change the hole spacing to 90 mm, keeping the holes centred and keeping the fillets.",
            expect=Expect(extents=(120, 50, 8), volume=around(_VOLUME, 1.0), through_holes=2,
                          holes=(Holes(count=2, diameters={8.0: 2}, span=(90, 0)),), features=(_FILLET,)),
            reference=[Step("update_cad_parameters", _respace)],
            reference_reply="The holes are now 90 mm apart; the fillets are unchanged.",
        ),
    ),
    reference_tasks=[
        {"description": "Create the plate", "expected_tools": ["create_freecad_box"]},
        {"description": "Create the first hole cylinder", "expected_tools": ["create_freecad_cylinder"]},
        {"description": "Cut the first hole", "expected_tools": ["perform_freecad_boolean"]},
        {"description": "Create the second hole cylinder", "expected_tools": ["create_freecad_cylinder"]},
        {"description": "Cut the second hole", "expected_tools": ["perform_freecad_boolean"]},
        {"description": "Fillet all edges", "expected_tools": ["perform_freecad_edge_operation"]},
    ],
)


@pytest.fixture
def run_ref(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    ref: list[Run] = []
    install(monkeypatch.setattr, monkeypatch.setenv, ref)
    _SEEN.clear()
    return ref


def test_respacing_placed_cylinders_is_one_parameter_update(run_ref: list[Run]) -> None:
    result = run_case(CASE, run_ref, ScriptedModel)
    assert result.error is None, result.error
    report = "\n".join(f"turn {t.index}: {c.name}: {c.detail}" for t in result.turns for c in t.checks if not c.passed)
    assert result.passed, report
    turn2 = result.turns[1]
    assert [e["tool_id"] for e in turn2.tool_events] == ["update_cad_parameters"]
    assert all(e["status"] == "success" for e in turn2.tool_events)
    # Exact hole centres: 15 and 105 on the long centre line, one solid, the fillet's call in its lineage.
    [section] = turn2.measured["sections"]
    assert sorted((round(h[0], 3), round(h[1], 3)) for h in section["holes"]) == [(15.0, 25.0), (105.0, 25.0)]
    assert turn2.measured["solids"] == 1 and turn2.measured["final_solids"] == ["Fillet"]
    assert turn2.measured["volume"] == pytest.approx(120 * 50 * 8 - 2 * math.pi * 16 * 8 * _POLYGON_32, rel=1e-6)


def test_turn_two_sees_every_hole_parameter_without_guessing(run_ref: list[Run]) -> None:
    run_case(CASE, run_ref, ScriptedModel)
    [block] = _SEEN
    from dana.core import react_dispatch as rd

    assert rd._count_tokens(block) <= 200, rd._count_tokens(block)
    assert "more calls" not in block and "older" not in block  # nothing hidden
    assert "Solids: Fillet 120×50×8" in block and "hole_cylinder_1 " not in block.split("\n")[1]
    assert "] hole_cylinder_1: radius=4 height=10 placement_x=20 placement_y=25 placement_z=-1" in block
    assert "] hole_cylinder_2: radius=4 height=10 placement_x=100 placement_y=25 placement_z=-1" in block
    assert "Fillet radius: value=2" in block
    assert "Placement" not in block  # the field the live model guessed is never suggested


# --- the rebuild layer on its own -------------------------------------------------------------


def _cylinder_record(name: str, x: float) -> CadCallRecord:
    return CadCallRecord(
        tool_id="create_freecad_cylinder",
        arguments={"name": name, "radius": 4, "height": 10, "placement_x": x, "placement_y": 25},
        ok=True,
        result={"ok": True, "name": name, "type": "Part::Cylinder", "placement": [x, 25, 0],
                "dimensions": {"radius": 4, "height": 10}},
    )


def test_placements_are_signed_parameters_written_back_to_both_replays() -> None:
    from dana.plugins.freecad import rebuild as rb

    records = [_cylinder_record("Pin", 20)]
    table = {p["id"]: p for p in parameter_table(records, frozenset({"create_freecad_cylinder"}))["params"]}
    assert {f"0.{f}" for f in PLACEMENT_FIELDS} <= set(table)
    assert table["0.placement_x"]["value"] == 20 and table["0.placement_x"]["min"] is None  # may go negative
    patched = rb._write_back(records[0], "placement_x", -5.0, 20.0)
    assert patched.arguments["placement_x"] == -5.0  # the mock replays arguments
    assert patched.result["placement"] == [-5.0, 25, 0]  # FreeCAD's IR replays the result
    assert patched.baseline == {"placement_x": 20.0}


def test_a_mock_rebuild_moves_the_cylinder_and_recuts(monkeypatch: pytest.MonkeyPatch) -> None:
    import uuid

    import trimesh

    from dana.core import react_dispatch as rd
    from dana.platform import mock
    from dana.platform.mock import MockFreeCADEngine
    from dana.session_context import set_session_id
    from dana.tools.schema import ToolCall

    sid = f"placement-{uuid.uuid4().hex[:8]}"
    set_session_id(sid)
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    cad, log = MockFreeCADEngine(), CadCallLog()
    for tool, args in (
        ("create_freecad_box", {"name": "Plate", "length": 60, "width": 40, "height": 5}),
        ("create_freecad_cylinder", {"name": "Hole", "radius": 3, "height": 7, "placement_x": 10, "placement_y": 20,
                                     "placement_z": -1}),
        ("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate", "tool_object": "Hole", "name": "Cut"}),
    ):
        assert rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log).ok, tool
    geometry = frozenset({"create_freecad_box", "create_freecad_cylinder", "perform_freecad_boolean"})
    result = rebuild_mock(log, {"1.placement_x": 45}, session_id=sid, engine=cad, handlers=rd.TOOL_HANDLERS,
                          geometry_tool_ids=geometry)
    assert result["ok"], result
    mesh = trimesh.load(mock._MOCK_OBJECT_REGISTRY[sid]["Cut"], force="mesh")
    loops = mesh.section(plane_origin=[0, 0, 2.5], plane_normal=[0, 0, 1]).discrete
    bore = min(loops, key=lambda loop: float(loop[:, 0].max() - loop[:, 0].min()))  # the 6 mm hole, not the 60 mm outline
    assert len(loops) == 2 and round(float(bore[:, 0].max() + bore[:, 0].min()) / 2, 3) == 45.0  # the hole moved; the cut was redone
    assert log.records[1].arguments["placement_x"] == 45
