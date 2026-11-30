"""RC3: the one sketch graph RC2's local VLM got accepted, on REAL FreeCAD.

RC2 and RC3's diagnostic re-run read the M4 mounting plate (four corner
holes, 8 mm from the edges) as ``"pattern": "linear", "count": 4`` with no
spacing and no edge margin. The graph is valid, so it was accepted; the
resolver then asked for ``holes.spacing`` instead of guessing one, and
nothing reached FreeCAD. These tests pin both halves: the misread graph is
asked about, never built, and the same graph builds a valid one-solid part
on FreeCADCmd as soon as its one question is answered, so the build path
itself has no defect. (The read is what RC3's pattern descriptions and
repair hints address; see tests/plugins/vision/test_rc3_sketch_repair.py.)

Skipped where FreeCADCmd is not installed (Linux CI).
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trimesh")

from eval_harness import install_mock_cad, standalone_environment  # noqa: E402
from live_harness import use_engine  # noqa: E402

from dana.plugins.freecad.engine import detect_freecadcmd  # noqa: E402

pytestmark = pytest.mark.skipif(not detect_freecadcmd(), reason="FreeCADCmd is not installed")

# Verbatim from the qwen2.5vl:latest read (RC3 diagnostic, same as RC2's).
RC3_READ = {
    "base": {"kind": "plate", "name": "Plate"},
    "features": [{"id": "holes", "kind": "hole", "pattern": "linear", "count": 4, "face": "top", "centered": True}],
    "callouts": [
        {"target": "base.length", "text": "100", "confidence": "high"},
        {"target": "base.width", "text": "60", "confidence": "high"},
        {"target": "base.thickness", "text": "t = 5", "confidence": "high"},
        {"target": "holes.diameter", "text": "4x M4", "confidence": "high"},
    ],
}


def _build(graph: dict[str, Any], answers: dict[str, str] | None, workspace: Path) -> dict[str, Any]:
    """Runs build_part_from_sketch on FreeCADCmd; exports the part as STL when built."""
    import dana.core.react_dispatch as rd
    from dana.platform.win32 import RealFreeCADEngine
    from dana.plugins.freecad.call_log import CadCallLog
    from dana.session_context import set_session_id
    from dana.tools.schema import ToolCall

    def installer(patch: Any, setenv: Any, _run_ref: list[Any]) -> None:
        install_mock_cad(patch, setenv)
        use_engine(patch, "freecad")
        patch(rd, "_get_has_plan", lambda *_a, **_k: True)  # the build is the task

    with standalone_environment(workspace, installer=installer):
        set_session_id(f"rc3-sketch-{uuid.uuid4().hex[:6]}")
        rd._SKETCH_GRAPH_REGISTRY[rd.get_session_id()] = graph
        cad, log = RealFreeCADEngine(), CadCallLog()
        args = {"answers": answers} if answers else {}
        result = rd.dispatch_tool_call(ToolCall(rd.SKETCH_BUILD_TOOL_ID, args), cad, None, call_log=log)
        out: dict[str, Any] = {"result": result, "log": log, "mesh": None}
        if result.ok:
            part = result.payload["name"]
            export = cad.export_model([rd._object_registry().get(part)], "stl", "rc3_plate", target_objects=[part])
            assert export.get("ok"), export
            import trimesh

            out["mesh"] = trimesh.load(export["path"], force="mesh")
        return out


def test_the_accepted_misread_is_asked_about_and_nothing_reaches_freecad(tmp_path: Path) -> None:
    out = _build(RC3_READ, None, tmp_path)
    assert out["result"].ok is False
    assert "The sketch gives no value for holes.spacing. What is it?" in out["result"].message
    assert out["log"].records == []  # no FreeCAD call: no unchecked number reached the kernel


def test_once_answered_the_same_graph_builds_one_valid_solid_on_freecad(tmp_path: Path) -> None:
    out = _build(RC3_READ, {"holes.spacing": "20"}, tmp_path)
    assert out["result"].ok, out["result"].message
    assert [r.tool_id for r in out["log"].records if not r.ok] == []
    mesh = out["mesh"]
    assert sorted(round(float(v), 2) for v in mesh.extents) == [5.0, 60.0, 100.0]
    assert mesh.is_watertight and mesh.body_count == 1
    hole = math.pi * 2.25**2 * 5  # M4 -> 4.5 mm (ISO 273, normal fit), through 5 mm
    assert math.isclose(abs(mesh.volume), 100 * 60 * 5 - 4 * hole, rel_tol=0.01)
