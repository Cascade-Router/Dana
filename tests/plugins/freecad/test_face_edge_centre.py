"""A face feature centred on the face's edge or corner is refused (Phase 18).

Phase 17's live run put a 10 x 6 pocket at u, v = (25, 10) on a 50 x 20
front face, three times across two cases: the model read (u, v) as corner
coordinates. The centre sat exactly on the corner, so the old off-face
check (strictly beyond the edge) let it through and a quarter pocket was
cut. Now the call is refused with the face size, the open interior range
and a reminder that (u, v) are measured from the face centre."""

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


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    set_session_id(f"face-edge-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _cad(kind: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    if kind == "mock":
        pytest.importorskip("manifold3d")
        from dana.platform.mock import MockFreeCADEngine

        return MockFreeCADEngine()
    if engine.detect_freecadcmd() is None:
        pytest.skip("real FreeCADCmd not found")
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    from dana.platform.win32 import RealFreeCADEngine

    return RealFreeCADEngine()


def _pocket(u: float, v: float) -> dict[str, Any]:
    return {"object_name": "Block", "face": "front", "shape": "rectangle", "u": u, "v": v,
            "width": 10, "length": 6, "extent": 5, "operation": "cut"}


@pytest.mark.parametrize("kind", ["mock", "freecad"])
def test_a_centre_on_the_corner_or_edge_is_refused_and_the_centre_works(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    assert run("create_freecad_box", {"name": "Block", "length": 50, "width": 50, "height": 20}).ok
    corner = run("create_freecad_feature_on_face", _pocket(25, 10))  # Phase 17's exact call
    assert corner.ok is False
    reason = str(corner.payload)
    assert "is on the edge of the front face of 'Block' (50 x 20 mm)" in reason, reason
    assert "measured from the face CENTRE, not a corner" in reason
    assert "u in (-25, 25) and v in (-10, 10)" in reason
    edge = run("create_freecad_feature_on_face", _pocket(0, -10))  # on the bottom edge only
    assert edge.ok is False and "on the edge of" in str(edge.payload)
    beyond = run("create_freecad_feature_on_face", _pocket(30, 0))
    assert beyond.ok is False and "is off the front face" in str(beyond.payload)
    centred = run("create_freecad_feature_on_face", _pocket(0, 0))
    assert centred.ok, centred.payload
    volume = centred.payload.get("geometry", {}).get("volume")
    if volume is not None:  # FreeCAD reports the exact B-rep volume
        assert volume == pytest.approx(50 * 50 * 20 - 10 * 6 * 5, abs=1e-6)
