"""Phase 14, Step 2: strict naming kept, the churn around it removed.

Phase 13's live runs cut holes one create_freecad_feature_on_face at a time;
each call consumes its target and returns a new name, and the model kept
naming the original plate. Strict refusal stays (no silent redirect), but:

* ``positions`` cuts the same profile at several centres in one call: a
  4-hole bolt pattern is one boolean and one result name. It is the
  COMPLETE list (u, v are then ignored): the first live run sent u = v = 0
  as placeholders beside four corners and got a fifth hole in the middle;
* a successful call that consumed its input says ``active_body``;
* a superseded name is refused naming the CURRENT descendant and the exact
  retry, not just the next hop.
"""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import pytest

from dana.core import react_dispatch as rd
from dana.plugins.freecad import engine
from dana.plugins.freecad.call_log import CadCallLog
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

_POLYGON_32 = (32 / (2 * math.pi)) * math.sin(2 * math.pi / 32)
_BOLTS = [[-42, -22], [42, -22], [42, 22], [-42, 22]]
_PLATE = {"name": "Plate", "length": 100, "width": 60, "height": 5}
_PATTERN = {"object_name": "Plate", "face": "top", "shape": "circle", "u": -42, "v": -22, "extent": 5,
            "operation": "cut", "radius": 2.5, "positions": _BOLTS, "name": "Drilled"}


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    set_session_id(f"positions-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _run(cad: Any, log: CadCallLog, tool: str, args: dict[str, Any]) -> Any:
    return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)


def _mock_mesh(name: str) -> Any:
    from dana.platform import mock

    mesh = trimesh.load(mock._mock_object_registry()[name], force="mesh")
    mesh.merge_vertices()
    return mesh


def test_a_bolt_pattern_is_one_call_and_one_solid() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", _PATTERN)
    assert result.ok, result.payload
    assert result.payload["name"] == result.payload["active_body"] == "Drilled"
    mesh = _mock_mesh("Drilled")
    assert (2 - mesh.euler_number) // 2 == 4  # four through-holes
    assert float(mesh.volume) == pytest.approx(30000 - 4 * math.pi * 2.5**2 * 5 * _POLYGON_32, rel=1e-6)
    assert log.records[-1].arguments["positions"] == _BOLTS  # what a rebuild replays


def test_positions_sent_as_a_json_string_work_and_bad_ones_say_how() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    bad = _run(cad, log, "create_freecad_feature_on_face", {**_PATTERN, "positions": [[1, 2, 3]]})
    assert bad.ok is False and "positions must be a list of [u, v] pairs" in bad.payload["reason"]
    good = _run(cad, log, "create_freecad_feature_on_face", {**_PATTERN, "positions": json.dumps(_BOLTS)})
    assert good.ok, good.payload
    assert (2 - _mock_mesh("Drilled").euler_number) // 2 == 4


def test_a_rebuild_moves_every_hole_of_the_pattern() -> None:
    from dana.platform.mock import MockFreeCADEngine
    from dana.plugins.freecad.rebuild import parameter_table, rebuild_mock
    from dana.session_context import get_session_id

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_feature_on_face", _PATTERN).ok
    geometry = frozenset({"create_freecad_box", "create_freecad_feature_on_face"})
    ids = {p["label"]: p["id"] for p in parameter_table(log.records, geometry)["params"]}
    assert "Plate top feature.u" not in ids  # positions gave every centre; u and v do nothing
    result = rebuild_mock(log, {ids["Plate top feature.radius"]: 3}, session_id=get_session_id(), engine=cad,
                          handlers=rd.TOOL_HANDLERS, geometry_tool_ids=geometry)
    assert result["ok"], result
    assert float(_mock_mesh("Drilled").volume) == pytest.approx(30000 - 4 * math.pi * 9 * 5 * _POLYGON_32, rel=1e-6)


def test_a_superseded_name_is_refused_naming_the_current_descendant() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    one = {**_PATTERN, "positions": None, "name": "Hole1"}
    assert _run(cad, log, "create_freecad_feature_on_face", one).ok
    assert _run(cad, log, "create_freecad_feature_on_face", {**one, "object_name": "Hole1", "u": 42,
                                                             "name": "Hole2"}).ok
    stale = _run(cad, log, "create_freecad_feature_on_face", {**one, "u": 0, "name": "Hole3"})
    assert stale.ok is False
    # Two hops on: the plate is now Hole2, not Hole1.
    assert "'Plate' was superseded by 'Hole2'. Retry using object_name='Hole2'" in stale.payload["reason"]


def test_the_ir_renders_one_tool_for_every_centre() -> None:
    from dana.plugins.freecad import ir

    steps = ir.unroll_composite(ir.get_composite_ir("create_freecad_feature_on_face"), dict(_PATTERN))
    assert steps[0]["centres"] == _BOLTS
    script = ir.render_ir_script(steps, doc_mode="new", final_var=steps[-1]["var"], marker="OK")
    assert "for _du, _dv in _centres_" in script and ".fuse(_one_" in script


@pytest.mark.e2e
@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_freecad_cuts_the_whole_pattern_in_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    cad, log = RealFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", {**_PATTERN, "countersink_diameter": 9})
    assert result.ok, result.payload
    # Each 90° countersink: a frustum 9 -> 5 mm across over 2 mm, less the hole's share of it.
    exact = 30000 - 4 * math.pi * 2.5**2 * 5 - 4 * (math.pi * 2 / 3 * (4.5**2 + 4.5 * 2.5 + 2.5**2) - math.pi * 2.5**2 * 2)
    assert result.payload["geometry"]["volume"] == pytest.approx(exact, rel=1e-6)
    assert result.payload["active_body"] == "Drilled"


def test_placeholder_u_v_beside_positions_add_no_hole() -> None:
    """Phase 14's first live run: u = v = 0 beside the four corners."""
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", {**_PATTERN, "u": 0, "v": 0})
    assert result.ok, result.payload
    assert (2 - _mock_mesh("Drilled").euler_number) // 2 == 4  # not 5


def test_a_name_a_standing_object_has_is_refused() -> None:
    """Phase 14's second live run named a face feature after its own helper
    cylinder; FreeCAD would make "countersink1001", the mock overwrote it."""
    from dana.platform import mock
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_cylinder", {"name": "countersink1", "radius": 4.5, "height": 3,
                                                      "placement_x": 10, "placement_y": 15, "placement_z": 6}).ok
    clash = _run(cad, log, "create_freecad_feature_on_face", {**_PATTERN, "positions": None, "name": "countersink1"})
    assert clash.ok is False
    assert "'countersink1' is already a standing object in this session" in clash.payload["reason"]
    assert {"Plate", "countersink1"} <= set(mock._mock_object_registry())  # nothing overwritten


@pytest.mark.e2e
@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_freecad_drills_a_radial_hole_from_a_cylinders_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 15, found by running the live benchmark's references on real
    FreeCAD: the mock always cut from the bounding-box plane, FreeCAD
    refused any face that is not flat, so the shaft collar's set-screw hole
    (a radial hole from the side of a cylinder) could only be built on the
    mock. A cut now starts from the bounding-box plane on both engines; an
    add (a boss) still needs a flat face."""
    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    cad, log = RealFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_cylinder", {"name": "Ring", "radius": 15, "height": 10}).ok
    hole = {"object_name": "Ring", "face": "right", "shape": "circle", "u": 0, "v": 0, "extent": 10,
            "operation": "cut", "radius": 1.65, "name": "Drilled"}
    result = _run(cad, log, "create_freecad_feature_on_face", hole)
    assert result.ok, result.payload
    removed = math.pi * 15**2 * 10 - result.payload["geometry"]["volume"]
    assert math.pi * 1.65**2 * 9.9 < removed < math.pi * 1.65**2 * 10.1  # 10 mm in from the side
    boss = _run(cad, log, "create_freecad_feature_on_face", {**hole, "object_name": "Drilled", "operation": "add",
                                                             "name": "Boss"})
    assert boss.ok is False and "an 'add' needs a flat face" in boss.payload["reason"]
