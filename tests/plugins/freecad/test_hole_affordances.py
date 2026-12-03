"""Phase 13, failure pattern 2 from the live baseline: on a plain Part box
the model sketched a circle and called create_freecad_pocket (a PartDesign
feature that needs a Body); the pocket error told it to pad first, so it
padded a second plate, and 30 iterations later there was still no hole.
And with no countersink tool it floated cylinders on the plate.

* A pocket with no Body fails fast, naming the Part solid and the one-call
  create_freecad_feature_on_face; a real PartDesign pad -> pocket still works.
* create_freecad_feature_on_face cuts a 90° countersink
  (``countersink_diameter``) the same way on the mock and on FreeCAD.
* The tool's first sentence, the only one a model sees, says hole/slot/
  countersink, and the schema did not grow past +5 tokens for it.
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


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    set_session_id(f"holes-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _run(cad: Any, log: CadCallLog, tool: str, args: dict[str, Any]) -> Any:
    return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)


_CIRCLE = [{"type": "circle", "center": [20, 15], "radius": 3}]
_RECTANGLE = [{"type": "line", "start": [0, 0], "end": [40, 0]}, {"type": "line", "start": [40, 0], "end": [40, 30]},
              {"type": "line", "start": [40, 30], "end": [0, 30]}, {"type": "line", "start": [0, 30], "end": [0, 0]}]


def test_a_pocket_on_a_plain_part_box_points_at_the_one_call_tool() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", {"name": "Plate", "length": 40, "width": 30, "height": 5}).ok
    assert _run(cad, log, "create_freecad_sketch", {"name": "HoleSketch", "plane": "XY", "geometry": _CIRCLE}).ok
    pocket = _run(cad, log, "create_freecad_pocket", {"sketch_name": "HoleSketch", "depth": 5, "through_all": True})
    assert pocket.ok is False
    reason = pocket.payload["reason"]
    assert "'Plate' is a plain Part solid" in reason
    assert "create_freecad_feature_on_face(object_name='Plate', face='top', shape='circle'" in reason
    assert "no new pad" in reason


def test_a_partdesign_pad_then_pocket_still_works() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_sketch", {"name": "Outline", "plane": "XY", "geometry": _RECTANGLE}).ok
    assert _run(cad, log, "create_freecad_pad", {"sketch_name": "Outline", "length": 5}).ok
    assert _run(cad, log, "create_freecad_sketch", {"name": "HoleSketch", "plane": "XY", "geometry": _CIRCLE}).ok
    pocket = _run(cad, log, "create_freecad_pocket", {"sketch_name": "HoleSketch", "depth": 5, "through_all": True})
    assert pocket.ok, pocket.payload


def test_a_pocket_with_nothing_built_says_to_pad_first() -> None:
    assert "create_freecad_pad first" in (rd._pocket_without_body_error(CadCallLog()) or "")


# --- countersinks -------------------------------------------------------------------------

# A 70 x 30 x 6 plate, a 4.5 mm hole countersunk 90° to 9 mm: the cone adds a
# frustum 2.25 deep (9 -> 4.5 mm across) less the hole's own share of it.
_PLATE = {"name": "Plate", "length": 70, "width": 30, "height": 6}
_CSK = {"object_name": "Plate", "face": "top", "shape": "circle", "u": 0, "v": 0, "extent": 6, "operation": "cut",
        "radius": 2.25, "countersink_diameter": 9, "name": "Bracket"}
_CONE_EXTRA = math.pi * 2.25 / 3 * (4.5**2 + 4.5 * 2.25 + 2.25**2) - math.pi * 2.25**2 * 2.25
_EXACT = 70 * 30 * 6 - math.pi * 2.25**2 * 6 - _CONE_EXTRA


def _hole_diameter_at(mesh: Any, z: float) -> float:
    from shapely.geometry import Polygon

    loops = [Polygon(p[:, :2]) for p in mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]).discrete]
    inner = min(loops, key=lambda p: p.area)
    return 2 * math.sqrt(inner.area / math.pi)


def test_mock_countersink_geometry() -> None:
    from dana.platform import mock
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", _CSK)
    assert result.ok, result.payload
    mesh = trimesh.load(mock._mock_object_registry()["Bracket"], force="mesh")
    assert mesh.is_watertight
    assert float(mesh.volume) == pytest.approx(_EXACT, rel=2e-3)  # 32/64-gon facets
    assert _hole_diameter_at(mesh, 5.5) == pytest.approx(8.0, abs=0.1)  # 0.5 below the face: 9 - 2·0.5
    assert _hole_diameter_at(mesh, 2.0) == pytest.approx(4.5, abs=0.05)  # below the cone: the plain hole
    # The call log keeps it, so a rebuild or macro replays the countersink.
    assert log.records[-1].arguments["countersink_diameter"] == 9


@pytest.mark.parametrize("bad, message", [
    ({"shape": "rectangle", "width": 4, "length": 4}, "only to shape='circle', operation='cut'"),
    ({"operation": "add"}, "only to shape='circle', operation='cut'"),
    ({"countersink_diameter": 4}, "countersink_diameter (4) must be > 2 x radius = 4.5"),
    ({"countersink_diameter": 4.5}, "countersink_diameter (4.5) must be > 2 x radius = 4.5"),  # the boundary
])
def test_countersink_arguments_are_checked(bad: dict[str, Any], message: str) -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", {**_CSK, **bad})
    assert result.ok is False and message in result.payload["reason"]


@pytest.mark.parametrize("radius", [None, 0, -1])
def test_a_countersink_without_a_radius_names_the_missing_field(radius: Any) -> None:
    """v1.1 issue #1: RC4's 7b sent a countersink without radius 29 times;
    the refusal called that a hole diameter of 0. It now says radius is the
    required through-hole field and how it relates to the cone, and nothing
    is built."""
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    args = {k: v for k, v in _CSK.items() if k != "radius"}
    if radius is not None:
        args["radius"] = radius
    result = _run(cad, log, "create_freecad_feature_on_face", args)
    reason = result.payload["reason"]
    assert result.ok is False
    assert "needs a positive radius" in reason
    assert "radius is the through-hole's radius (mm) and is required" in reason
    assert "countersink_diameter is the cone's diameter at the face and must be > 2 x radius" in reason
    assert "e.g. radius=2.2, countersink_diameter=9" in reason
    assert "(0)" not in reason
    assert [r.tool_id for r in log.records if r.ok] == ["create_freecad_box"]


def test_a_valid_countersink_is_unchanged_by_the_radius_check() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", {**_CSK, "countersink_diameter": 4.6})
    assert result.ok, result.payload  # just above the 4.5 boundary
    assert log.records[-1].arguments["countersink_diameter"] == 4.6


def test_the_ir_step_renders_a_cone_for_freecad() -> None:
    from dana.plugins.freecad import ir

    steps = ir.unroll_composite(ir.get_composite_ir("create_freecad_feature_on_face"), dict(_CSK))
    assert steps[0]["countersink_diameter"] == 9.0
    script = ir.render_ir_script(steps, doc_mode="new", final_var=steps[-1]["var"], marker="OK")
    assert ".fuse(Part.makeCone(" in script
    plain = ir.unroll_composite(ir.get_composite_ir("create_freecad_feature_on_face"),
                                {k: v for k, v in _CSK.items() if k != "countersink_diameter"})
    assert "makeCone" not in ir.render_ir_script(plain, doc_mode="new", final_var=plain[-1]["var"], marker="OK")


@pytest.mark.e2e
@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_freecad_countersink_matches_the_exact_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    cad, log = RealFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    result = _run(cad, log, "create_freecad_feature_on_face", _CSK)
    assert result.ok, result.payload
    # FreeCAD's own Shape.Volume of the result: exact circles and cone.
    assert result.payload["geometry"]["volume"] == pytest.approx(_EXACT, rel=1e-6)


# --- the schema the model sees ---------------------------------------------------------------


def test_the_first_sentence_names_holes_and_the_schema_stays_lean() -> None:
    from dana.tools.schema_minify import minify_tool_schemas

    [schema] = minify_tool_schemas(list(rd._llm_tools_schema_cached(frozenset({"create_freecad_feature_on_face"}))))
    description = schema["function"]["description"]
    assert description.startswith("Cuts a hole, slot or countersink")
    assert "countersink_diameter" in schema["function"]["parameters"]["properties"]
    # 557 before Phase 13 (countersink_diameter paid for by shorter u/v text: 562); Phase 14's
    # positions (a whole bolt pattern in one call, the complete list of centres) and the countersink
    # radius hint add 59. Capped phases fill optional tools only to 1,850, so the turn budget holds.
    # RC4's origin ("center" | "corner") is paid for by shorter u/v/extent text: 619.
    assert rd._count_tokens(json.dumps([schema])) <= 621
