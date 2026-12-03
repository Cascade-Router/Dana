"""v1.1 issue #2: a turn-2 spacing edit on a positions-backed face feature.

RC4 made a positions-only face feature replayable, but the ``positions``
list itself was not an editable parameter, so "move the holes 90 mm apart"
had no zero-LLM route (RC4's local 7b sent ``positions`` to
update_cad_parameters and was refused). A face feature whose centres span
some distance along u or v now exposes ``spacing_u`` / ``spacing_v``: the
distance between its outermost centres on that axis. An edit rescales every
centre about the pattern's middle, so the count, the pattern's centre and its
symmetry hold, and dependent operations replay after it.
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

import pytest

from dana.core import react_dispatch as rd
from dana.plugins.freecad import engine
from dana.plugins.freecad import rebuild as rb
from dana.plugins.freecad.call_log import CadCallLog
from dana.session_context import DEFAULT_SESSION_ID, get_session_id, set_session_id
from dana.tools.schema import ToolCall

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

_POLYGON_32 = (32 / (2 * math.pi)) * math.sin(2 * math.pi / 32)
_PLATE = {"name": "Plate", "length": 120, "width": 40, "height": 6}
# The issue's reference case: two holes 80 mm apart from one call.
_PAIR = {"object_name": "Plate", "face": "top", "shape": "circle", "extent": 6, "operation": "cut", "radius": 3,
         "positions": [[-40, 0], [40, 0]], "name": "Drilled"}
_CHAMFER = {"target_object": "Drilled", "operation": "chamfer", "value": 0.5}
GEOMETRY = frozenset({"create_freecad_box", "create_freecad_feature_on_face", "perform_freecad_edge_operation"})


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    set_session_id(f"spacing-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _run(cad: Any, log: CadCallLog, tool: str, args: dict[str, Any]) -> Any:
    return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)


def _params(log: CadCallLog) -> dict[str, dict[str, Any]]:
    return {p["label"]: p for p in rb.parameter_table(log.records, GEOMETRY)["params"]}


# --- the rescale itself ----------------------------------------------------------------------


def test_respacing_keeps_count_middle_and_symmetry() -> None:
    assert rb.respace_centres([[-40, 0], [40, 0]], "spacing_u", 90) == [[-45, 0], [45, 0]]
    # An off-centre four-hole rectangle: only u changes, about the pattern's own middle (10).
    square = [[-20, -15], [40, -15], [40, 15], [-20, 15]]
    out = rb.respace_centres(square, "spacing_u", 80)
    assert out == [[-30, -15], [50, -15], [50, 15], [-30, 15]]
    assert len(out) == 4 and sum(c[0] for c in out) / 4 == pytest.approx(10)
    # Three in a row: the pitch scales evenly (40 -> 45).
    assert rb.respace_centres([[0, -40], [0, 0], [0, 40]], "spacing_v", 90) == [[0, -45], [0, 0], [0, 45]]
    with pytest.raises(ValueError, match="no spacing to change"):
        rb.respace_centres([[-40, 0], [40, 0]], "spacing_v", 10)


def test_the_table_exposes_spacing_only_where_the_pattern_spans() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_feature_on_face", _PAIR).ok
    params = _params(log)
    spacing = params["Plate top 2-hole pattern.spacing_u"]
    assert spacing["id"] == "1.spacing_u" and spacing["value"] == 80 and spacing["unit"] == "mm"
    assert spacing["min"] == 0 and spacing["modified"] is False
    assert "Plate top 2-hole pattern.spacing_v" not in params  # both holes on v = 0
    assert "Plate top feature.u" not in params  # positions gave every centre; u and v do nothing


def test_a_single_hole_has_no_spacing() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_feature_on_face", {**_PAIR, "positions": None, "u": 0, "v": 0}).ok
    assert not any(label.endswith((".spacing_u", ".spacing_v")) for label in _params(log))


# --- mock rebuild (CI, the Hugging Face Space) --------------------------------------------------


def test_turn_two_respacing_on_the_mock_keeps_holes_and_the_chamfer() -> None:
    from dana.platform import mock
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    for tool, args in (("create_freecad_box", _PLATE), ("create_freecad_feature_on_face", _PAIR),
                       ("perform_freecad_edge_operation", _CHAMFER)):
        assert _run(cad, log, tool, args).ok, tool

    result = rb.rebuild_mock(log, {"1.spacing_u": 90}, session_id=get_session_id(), engine=cad,
                             handlers=rd.TOOL_HANDLERS, geometry_tool_ids=GEOMETRY)
    assert result["ok"], result
    assert result["applied"] == {"1.spacing_u": 90.0}
    # Serialised record: the new centres, the agent's original spacing as baseline.
    rec = log.records[1]
    assert rec.arguments["positions"] == [[-45.0, 0.0], [45.0, 0.0]]
    spacing = _params(log)["Plate top 2-hole pattern.spacing_u"]
    assert spacing["value"] == 90 and spacing["baseline"] == 80 and spacing["modified"] is True
    # The chamfer replayed on the re-spaced part; still one solid with two through-holes.
    assert [r.tool_id for r in log.records] == ["create_freecad_box", "create_freecad_feature_on_face",
                                                "perform_freecad_edge_operation"]
    final = trimesh.load(mock._mock_object_registry()[log.records[2].result["name"]], force="mesh")
    final.merge_vertices()
    assert final.is_watertight and len(final.split(only_watertight=False)) == 1
    assert (2 - final.euler_number) // 2 == 2
    hole = math.pi * 3**2 * 6 * _POLYGON_32
    assert float(final.volume) == pytest.approx(120 * 40 * 6 - 2 * hole, rel=1e-6)
    # The holes are where they should be: box corner at the origin, face centre (60, 20).
    from shapely.geometry import Polygon

    loops = [Polygon(p[:, :2]) for p in final.section(plane_origin=[0, 0, 3], plane_normal=[0, 0, 1]).discrete]
    holes = sorted((round(lp.centroid.x, 3), round(lp.centroid.y, 3)) for lp in loops if lp.area < 100)
    assert holes == [(15.0, 20.0), (105.0, 20.0)]


def test_the_respaced_log_round_trips_and_replays() -> None:
    """Session persistence and macro export read the serialised record."""
    from dana.platform.mock import MockFreeCADEngine
    from dana.plugins.freecad.call_log import CadCallLog as Log

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_feature_on_face", _PAIR).ok
    assert rb.rebuild_mock(log, {"1.spacing_u": 90}, session_id=get_session_id(), engine=cad,
                           handlers=rd.TOOL_HANDLERS, geometry_tool_ids=GEOMETRY)["ok"]
    restored = Log.from_payload(log.to_payload())
    plan = rb.plan_rebuild(restored.records, GEOMETRY)
    profile = next(s for s in plan.steps if s["kind"] == "face_profile")
    assert profile["centres"] == [[-45.0, 0.0], [45.0, 0.0]] and profile["spacing_u"] == 90
    assert _params(restored)["Plate top 2-hole pattern.spacing_u"]["baseline"] == 80


def test_bad_spacing_values_are_refused_and_change_nothing() -> None:
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_feature_on_face", _PAIR).ok
    kwargs = dict(session_id=get_session_id(), engine=cad, handlers=rd.TOOL_HANDLERS, geometry_tool_ids=GEOMETRY)
    assert "must be greater than 0" in rb.rebuild_mock(log, {"1.spacing_u": 0}, **kwargs)["error"]
    assert "unknown parameter" in rb.rebuild_mock(log, {"1.spacing_v": 10}, **kwargs)["error"]
    # Past the plate's edge: the engine refuses the off-face centre, the log is untouched.
    assert rb.rebuild_mock(log, {"1.spacing_u": 130}, **kwargs)["ok"] is False
    assert log.records[1].arguments["positions"] == [[-40, 0], [40, 0]]


def test_update_cad_parameters_resolves_the_spacing_label_with_no_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent's turn-2 route: one update_cad_parameters, by label."""
    import dana.api.server as server
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_feature_on_face", _PAIR).ok
    overrides, error = server._resolve_parameter_overrides(
        {"call_log": log}, {"overrides": {"Plate top 2-hole pattern.spacing_u": "90 mm"}})
    assert error is None and overrides == {"1.spacing_u": 90.0}
    _none, error = server._resolve_parameter_overrides({"call_log": log}, {"overrides": {"1.positions": [[0, 0]]}})
    assert error and "spacing_u [1.spacing_u]" in error  # the refusal names the editable spacing


def test_a_direct_positions_edit_gets_the_spacing_hint_and_the_follow_up_succeeds() -> None:
    """The live 14b turn 2 sent {"2.positions": [...]}, got the whole
    editable list back and cut new holes. The refusal now names only the
    pattern's spacing parameters with their current values and a call to
    copy, worked out from the positions sent; that call then rebuilds."""
    import dana.api.server as server
    from dana.platform.mock import MockFreeCADEngine

    square = {**_PAIR, "radius": 2, "positions": [[-15.5, -15.5], [15.5, -15.5], [15.5, 15.5], [-15.5, 15.5]]}
    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", {**_PLATE, "width": 56}).ok
    assert _run(cad, log, "create_freecad_feature_on_face", square).ok
    session = {"call_log": log}
    wanted = [[-17, -17], [17, -17], [17, 17], [-17, 17]]
    _none, error = server._resolve_parameter_overrides(session, {"overrides": {"1.positions": wanted}})
    assert error == (
        "positions can't be edited directly: the hole centres are a pattern, edited through its spacing "
        "(centre-to-centre distance in mm, the pattern stays centred). Current: "
        "Plate top 4-hole pattern.spacing_u [1.spacing_u] = 31 mm, "
        "Plate top 4-hole pattern.spacing_v [1.spacing_v] = 31 mm. "
        'Call update_cad_parameters(overrides={"1.spacing_u": 34, "1.spacing_v": 34}) '
        "(worked out from the positions you sent)."
    )
    assert "Plate.length" not in error  # only the pattern's own parameters, not the whole list
    # By label, or with no new centres: still the hint, with the current values to start from.
    _none, by_label = server._resolve_parameter_overrides(session, {"overrides": {"Plate top feature.positions": 1}})
    assert '{"1.spacing_u": 31, "1.spacing_v": 31}) with the new spacing.' in by_label

    overrides, error = server._resolve_parameter_overrides(session, {"overrides": {"1.spacing_u": 34,
                                                                                   "1.spacing_v": 34}})
    assert error is None
    result = rb.rebuild_mock(log, overrides, session_id=get_session_id(), engine=cad, handlers=rd.TOOL_HANDLERS,
                             geometry_tool_ids=GEOMETRY)
    assert result["ok"], result
    assert log.records[1].arguments["positions"] == [[-17.0, -17.0], [17.0, -17.0], [17.0, 17.0], [-17.0, 17.0]]


def test_a_positions_edit_with_no_pattern_keeps_the_editable_list() -> None:
    import dana.api.server as server
    from dana.platform.mock import MockFreeCADEngine

    cad, log = MockFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    _none, error = server._resolve_parameter_overrides({"call_log": log}, {"overrides": {"0.positions": [[0, 0]]}})
    assert error.startswith("unknown parameter '0.positions'; editable: ")


# --- real FreeCAD B-rep ---------------------------------------------------------------------


_PROBE = """
import FreeCAD
doc = FreeCAD.openDocument({path!r})
shape = doc.getObject({name!r}).Shape
print("PROBE", shape.isValid(), len(shape.Solids), round(shape.Volume, 4),
      " ".join(str(int(shape.isInside(FreeCAD.Vector(x, 20, 3), 1e-6, True))) for x in (15, 20, 100, 105)))
print({marker!r})
"""


@pytest.mark.e2e
@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_turn_two_respacing_on_real_freecad(monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    cad, log = RealFreeCADEngine(), CadCallLog()
    for tool, args in (("create_freecad_box", _PLATE), ("create_freecad_feature_on_face", _PAIR),
                       ("perform_freecad_edge_operation", _CHAMFER)):
        assert _run(cad, log, tool, args).ok, tool
    before = log.records[2].result.get("geometry", {}).get("volume")

    live = engine._session_document_path()
    result = rb.rebuild(log, {"1.spacing_u": 90}, session_path=live, geometry_tool_ids=GEOMETRY,
                        run_script=engine._run_freecad_script, ok_marker=engine._OK_MARKER,
                        backup=engine._backup_session_document, timeout=180)
    assert result["ok"], result
    assert {"Plate", "Drilled", "Chamfer"} <= (engine.list_document_objects(live) or set())
    assert log.records[1].arguments["positions"] == [[-45.0, 0.0], [45.0, 0.0]]
    assert log.records[1].result["dimensions"]["positions"] == [[-45.0, 0.0], [45.0, 0.0]]

    probe = engine._run_freecad_script(_PROBE.format(path=str(live), name=result["name"], marker=engine._OK_MARKER),
                                       timeout=120)
    assert probe["ok"], probe
    line = next(ln for ln in probe["stdout"].splitlines() if ln.startswith("PROBE"))
    _tag, valid, solids, volume, *inside = line.split()
    assert valid == "True" and solids == "1"
    # Holes moved, not resized: the chamfered volume is unchanged by the re-spacing.
    if before:
        assert float(volume) == pytest.approx(float(before), rel=1e-6)
    assert inside == ["0", "1", "1", "0"]  # holes at x = 15 and 105, solid at 20 and 100
