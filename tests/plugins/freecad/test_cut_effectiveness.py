"""Phase 14, Step 3: cuts that miss or merely notch are no longer silent.

Phase 13's live run B put its 8 mm hole cylinders at x = +-40, y = 0 on a
120 x 50 x 8 plate (as if the plate were centred; a box is placed by its
corner). The cut of the first removed nothing, the second notched the edge
(half a hole), both "succeeded", and every later step built on that.

* A cut that removes no material is refused, by the engine, before anything
  is saved, naming both boxes and the placement convention.
* A cut that only partly overlaps the part along an axis it does not span
  succeeds with a warning naming both spans; a through-hole that overshoots
  the plate is not flagged.
* A face feature centre off the face is refused with the face's centre and
  the valid u and v ranges.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from dana.core import react_dispatch as rd
from dana.plugins.freecad import engine
from dana.plugins.freecad.call_log import CadCallLog
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

_PLATE = {"name": "Plate", "length": 120, "width": 50, "height": 8}


def _cylinder(name: str, x: float, y: float, z: float = 0, height: float = 8) -> dict[str, Any]:
    return {"name": name, "radius": 4, "height": height, "placement_x": x, "placement_y": y, "placement_z": z}


def _cut(tool: str, name: str) -> dict[str, Any]:
    return {"operation": "cut", "base_object": "Plate", "tool_object": tool, "name": name}


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    set_session_id(f"cuts-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _run(cad: Any, log: CadCallLog, tool: str, args: dict[str, Any]) -> Any:
    return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)


def _mock() -> Any:
    from dana.platform.mock import MockFreeCADEngine

    return MockFreeCADEngine()


def test_run_b_s_missed_cut_is_refused_with_both_boxes() -> None:
    from dana.platform import mock

    cad, log = _mock(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_cylinder", _cylinder("Hole1", -40, 0)).ok
    missed = _run(cad, log, "perform_freecad_boolean", _cut("Hole1", "Drilled"))
    assert missed.ok is False
    reason = missed.payload["reason"]
    assert "cutting 'Hole1' from 'Plate' removed no material" in reason
    assert "the cutter spans x -44..-36, y -4..4, z 0..8 and the part x 0..120, y 0..50, z 0..8" in reason
    assert "A box is placed by its minimum corner" in reason
    assert "Drilled" not in mock._mock_object_registry()  # nothing was created


def test_run_b_s_edge_notch_succeeds_with_a_warning() -> None:
    cad, log = _mock(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_cylinder", _cylinder("Hole2", 40, 0)).ok
    notched = _run(cad, log, "perform_freecad_boolean", _cut("Hole2", "Notched"))
    assert notched.ok, notched.payload
    warning = notched.payload["warning"]
    assert "only partly overlaps 'Plate' along y (cutter y -4..4, part y 0..50)" in warning
    assert "notched an edge, not a hole inside" in warning and "minimum corner" in warning


def test_a_through_hole_that_overshoots_the_plate_is_not_flagged() -> None:
    cad, log = _mock(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_cylinder", _cylinder("Hole", 20, 25, z=-1, height=10)).ok
    through = _run(cad, log, "perform_freecad_boolean", _cut("Hole", "Drilled"))
    assert through.ok and "warning" not in through.payload


def test_a_face_feature_off_the_face_is_refused_with_the_valid_ranges() -> None:
    cad, log = _mock(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    # Corner-based coordinates for a hole 8 mm in from a corner: (112, 42) is off a 120 x 50 face.
    bad = _run(cad, log, "create_freecad_feature_on_face", {
        "object_name": "Plate", "face": "top", "shape": "circle", "u": 112, "v": 42, "extent": 8, "operation": "cut",
        "radius": 4})
    assert bad.ok is False
    assert ("centre (u, v) = (112, 42) is off the top face of 'Plate' (120 x 50 mm). (u, v) are measured from the "
            "face CENTRE, not a corner") in bad.payload["reason"]
    assert "u in (-60, 60) and v in (-25, 25)" in bad.payload["reason"]
    # Every centre of a pattern is checked, not just (u, v).
    pattern = _run(cad, log, "create_freecad_feature_on_face", {
        "object_name": "Plate", "face": "top", "shape": "circle", "u": 52, "v": 17, "extent": 8, "operation": "cut",
        "radius": 4, "positions": [[52, -17], [52, 30]]})
    assert pattern.ok is False and "centre (u, v) = (52, 30)" in pattern.payload["reason"]


@pytest.mark.e2e
@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_freecad_refuses_the_same_cuts_and_leaves_the_document_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    cad, log = RealFreeCADEngine(), CadCallLog()
    assert _run(cad, log, "create_freecad_box", _PLATE).ok
    assert _run(cad, log, "create_freecad_cylinder", _cylinder("Hole1", -40, 0)).ok
    live = engine._session_document_path()
    before = hashlib.sha256(live.read_bytes()).hexdigest()
    missed = _run(cad, log, "perform_freecad_boolean", _cut("Hole1", "Drilled"))
    assert missed.ok is False
    assert "removed no material" in str(missed.payload) and "minimum corner" in str(missed.payload)
    assert hashlib.sha256(live.read_bytes()).hexdigest() == before  # restored, nothing saved
    off_face = _run(cad, log, "create_freecad_feature_on_face", {
        "object_name": "Plate", "face": "top", "shape": "circle", "u": 112, "v": 42, "extent": 8, "operation": "cut",
        "radius": 4})
    assert off_face.ok is False
    assert "u in (-60, 60) and v in (-25, 25)" in str(off_face.payload)
