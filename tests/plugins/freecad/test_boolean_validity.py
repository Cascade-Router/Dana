"""A boolean whose result OpenCASCADE calls invalid fails at once (Phase 16).

Phase 16's targeted live run on t2_enclosure fused four lip boxes onto a
hollowed box; FreeCAD's MultiFuse returned a shape with isValid() False,
the engine reported success, and every later cut failed with "Base shape
is not valid for boolean operation" until the 30-step cap. The boolean now
refuses an invalid result, the session document is restored, and the
error says what to change."""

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

pytestmark = pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    set_session_id(f"boolean-validity-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _box(name: str, size: tuple[float, float, float], at: tuple[float, float, float]) -> dict[str, Any]:
    return {"name": name, "length": size[0], "width": size[1], "height": size[2],
            "placement_x": at[0], "placement_y": at[1], "placement_z": at[2]}


def test_an_invalid_union_is_refused_and_the_document_kept() -> None:
    from dana.platform.win32 import RealFreeCADEngine

    cad, log = RealFreeCADEngine(), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    assert run("create_freecad_box", _box("OuterBox", (80, 60, 30), (0, 0, 0))).ok
    assert run("create_freecad_box", _box("InnerCavity", (76, 56, 28), (2, 2, 2))).ok
    assert run("perform_freecad_boolean", {"operation": "cut", "base_object": "OuterBox",
                                           "tool_object": "InnerCavity", "name": "Hollow"}).ok
    lips = [("LipFront", (80, 1, 3), (0, 2, 30)), ("LipLeft", (1, 56, 3), (2, 2, 30)),
            ("LipBack", (80, 1, 3), (0, 57, 30)), ("LipRight", (1, 56, 3), (77, 2, 30))]
    for name, size, at in lips:
        assert run("create_freecad_box", _box(name, size, at)).ok
    fused = run("perform_freecad_boolean", {"operation": "union", "objects": ["Hollow", *[n for n, _s, _a in lips]],
                                            "name": "WithLip"})
    assert fused.ok is False
    assert "invalid" in fused.message.lower() and "overlap" in fused.message.lower(), fused.message
    # The document was restored: the hollow box is still there to retry with.
    probe = run("get_freecad_bounding_box", {"target_object": "Hollow"})
    assert probe.ok, probe.payload


def test_a_valid_union_still_succeeds() -> None:
    from dana.platform.win32 import RealFreeCADEngine

    cad, log = RealFreeCADEngine(), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    assert run("create_freecad_box", _box("A", (20, 20, 10), (0, 0, 0))).ok
    assert run("create_freecad_box", _box("B", (20, 20, 10), (10, 0, 5))).ok
    fused = run("perform_freecad_boolean", {"operation": "union", "base_object": "A", "tool_object": "B",
                                            "name": "AB"})
    assert fused.ok, fused.payload
    assert fused.payload["geometry"]["volume"] == pytest.approx(2 * 4000 - 10 * 20 * 5, rel=1e-9)
