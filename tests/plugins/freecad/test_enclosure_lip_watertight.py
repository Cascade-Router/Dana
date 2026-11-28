"""An enclosure lip whose boxes meet only corner to corner is refused (RC1).

Phase 17's live t2_enclosure fused four 1 mm lip boxes that touched only
along their vertical corner edges. OpenCASCADE called the union valid, but
each of those four edges was shared by four faces, so the exported STL was
not watertight and the DFM gate failed the part. A boolean that leaves an
edge with more than two faces now fails, naming the edges; a lip whose
front and back boxes run through the corners exports watertight and
passes the DFM gate's integrity checks."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

import trimesh  # noqa: E402

from dana.core import react_dispatch as rd  # noqa: E402
from dana.plugins.freecad import engine  # noqa: E402
from dana.plugins.freecad.call_log import CadCallLog  # noqa: E402
from dana.plugins.manufacturing import dfm  # noqa: E402
from dana.session_context import DEFAULT_SESSION_ID, set_session_id  # noqa: E402
from dana.tools.schema import ToolCall  # noqa: E402


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setattr(dfm.shutil, "which", lambda _name: None)
    monkeypatch.setattr("dana.plugins.hardware.slicer.windows_prusa_installs", lambda: [])
    monkeypatch.delenv("DANA_SLICER_PATH", raising=False)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    set_session_id(f"enclosure-lip-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _cad(kind: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    if kind == "mock":
        from dana.platform.mock import MockFreeCADEngine

        return MockFreeCADEngine()
    if engine.detect_freecadcmd() is None:
        pytest.skip("real FreeCADCmd not found")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    from dana.platform.win32 import RealFreeCADEngine

    return RealFreeCADEngine()


def _box(name: str, size: tuple[float, float, float], at: tuple[float, float, float]) -> dict[str, Any]:
    return {"name": name, "length": size[0], "width": size[1], "height": size[2],
            "placement_x": at[0], "placement_y": at[1], "placement_z": at[2]}


def _hollow(run: Any) -> None:
    assert run("create_freecad_box", _box("Outer", (80, 60, 30), (0, 0, 0))).ok
    assert run("create_freecad_box", _box("Cavity", (76, 56, 28), (2, 2, 2))).ok
    assert run("perform_freecad_boolean", {"operation": "cut", "base_object": "Outer", "tool_object": "Cavity",
                                           "name": "Hollow"}).ok


def _fuse_lips(run: Any, lips: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]) -> Any:
    base = "Hollow"
    result = None
    for i, (name, size, at) in enumerate(lips):
        assert run("create_freecad_box", _box(name, size, at)).ok
        result = run("perform_freecad_boolean", {"operation": "union", "base_object": base, "tool_object": name,
                                                 "name": f"WithLip{i}"})
        if not result.ok:
            return result
        base = f"WithLip{i}"
    return result


def test_phase_17_corner_touching_lips_are_refused_on_freecad(monkeypatch: pytest.MonkeyPatch) -> None:
    cad, log = _cad("freecad", monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    _hollow(run)
    # Phase 17's exact lips: front/back x 2..78, left/right y 2..58 -- corners touch along an edge.
    refused = _fuse_lips(run, [("LipFront", (76, 1, 3), (2, 1, 30)), ("LipBack", (76, 1, 3), (2, 58, 30)),
                               ("LipLeft", (1, 56, 3), (1, 2, 30)), ("LipRight", (1, 56, 3), (78, 2, 30))])
    assert refused.ok is False
    message = str(refused.payload)
    assert "edge(s) shared by more than two faces" in message, message
    assert "x 2..2, y 2..2, z 30..33" in message and "overlap by at least 0.1 mm" in message


@pytest.mark.parametrize("kind", ["mock", "freecad"])
def test_a_lip_run_through_the_corners_exports_watertight_and_passes_dfm_integrity(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    _hollow(run)
    # The fix the error asks for: front/back lips span x 1..79, so every joint is a shared face.
    fused = _fuse_lips(run, [("LipFront", (78, 1, 3), (1, 1, 30)), ("LipBack", (78, 1, 3), (1, 58, 30)),
                             ("LipLeft", (1, 56, 3), (1, 2, 30)), ("LipRight", (1, 56, 3), (78, 2, 30))])
    assert fused.ok, fused.payload
    export = cad.export_model([rd._object_registry()["WithLip3"]], "stl", f"lip_{kind}", target_objects=["WithLip3"])
    mesh = trimesh.load(export["path"], force="mesh")
    assert mesh.is_watertight and mesh.body_count == 1
    report = export["dfm"]
    assert report["failures"] == [], report
    assert report["status"] == "warn"  # the lip is 1 mm thick: under the 1.2 mm wall, as it should warn
    assert report["min_wall_mm"] == pytest.approx(1.0, abs=0.01)
    watertight = next(c for c in report["checks"] if c["name"] == "Watertight mesh")
    assert watertight["status"] == "pass"
