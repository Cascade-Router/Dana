"""The hybrid parametric API (Phase 18): a live session's parameter table
and DFM report, and edits applied with zero LLM calls.

``GET /api/parametric/{session_id}`` and ``POST .../rebuild`` drive the same
rebuild the Parameters tab and ``update_cad_parameters`` use: call log ->
rebuild -> export -> DFM gate. The model is never asked anything."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from fastapi.testclient import TestClient  # noqa: E402

import dana.api.server as server  # noqa: E402
import dana.core.react_dispatch as rd  # noqa: E402
from dana.core.model_provider import ModelProvider  # noqa: E402
from dana.platform.mock import MockFreeCADEngine  # noqa: E402
from dana.plugins.freecad import engine as freecad_engine  # noqa: E402
from dana.plugins.freecad.call_log import CadCallLog  # noqa: E402
from dana.session_context import DEFAULT_SESSION_ID, set_session_id  # noqa: E402
from dana.tools.schema import ToolCall  # noqa: E402


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, event: dict[str, Any]) -> None:
        self.sent.append(event)


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(freecad_engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(server, "get_cad_engine", lambda: MockFreeCADEngine())
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")

    def _no_llm(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a parametric edit must not call the model")

    monkeypatch.setattr(ModelProvider, "complete_with_tool_calls", _no_llm)
    sid = f"parametric-{uuid.uuid4().hex[:8]}"
    set_session_id(sid)
    log = CadCallLog()
    cad = MockFreeCADEngine()
    for tool, args in [
        ("create_freecad_box", {"name": "Plate", "length": 60, "width": 40, "height": 5}),
        ("create_freecad_feature_on_face", {"object_name": "Plate", "face": "top", "shape": "circle", "u": 0,
                                            "v": 0, "radius": 4, "extent": 5, "operation": "cut"}),
    ]:
        assert rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log).ok
    session = {"session_id": sid, "call_log": log, "session_title": None}
    socket = _FakeSocket()
    server._active_sessions[socket] = session  # type: ignore[index]
    yield sid, session, socket
    server._active_sessions.pop(socket, None)  # type: ignore[arg-type]
    set_session_id(DEFAULT_SESSION_ID)


def test_get_returns_the_parameter_table(live: Any) -> None:
    sid, _session, _socket = live
    body = TestClient(server.app).get(f"/api/parametric/{sid}").json()
    labels = {p["label"]: p for p in body["parameters"]["params"]}
    assert labels["Plate.length"]["value"] == 60 and labels["Plate.length"]["unit"] == "mm"
    assert body["llm_calls"] == 0 and body["zero_token_rebuilds"] == 0


def test_an_edit_rebuilds_exports_and_checks_dfm_with_zero_llm_calls(live: Any) -> None:
    sid, session, socket = live
    client = TestClient(server.app)
    body = client.post(f"/api/parametric/{sid}/rebuild", json={"overrides": {"Plate.length": 80}}).json()
    assert body["ok"], body
    assert body["llm_calls"] == 0 and body["zero_token_rebuilds"] == 1
    assert body["mesh_url"] and body["mesh_url"].startswith("/api/mesh/")
    labels = {p["label"]: p for p in body["parameters"]["params"]}
    assert labels["Plate.length"]["value"] == 80 and labels["Plate.length"]["baseline"] == 60
    dfm = body["dfm"]
    assert dfm["status"] == "pass", dfm
    assert dfm["size_mm"] == pytest.approx([80, 40, 5], abs=1e-6)
    names = [c["name"] for c in dfm["checks"]]
    assert names == ["B-rep valid and closed", "Single solid", "Watertight mesh", "Minimum wall", "Overhang",
                     "Build volume", "Slicer dry run"]
    walls = next(c for c in dfm["checks"] if c["name"] == "Minimum wall")
    assert walls["status"] == "pass" and "5 mm at (" in walls["detail"]
    # The open UI is told too: a rebuild_result with the DFM, then the new table.
    assert [e["type"] for e in socket.sent] == ["rebuild_result", "parameters"]
    assert socket.sent[0]["dfm"]["status"] == "pass"
    # And the GET now reports the same DFM.
    assert client.get(f"/api/parametric/{sid}").json()["dfm"]["size_mm"] == dfm["size_mm"]


def test_a_too_large_edit_turns_the_dfm_to_warn(live: Any) -> None:
    sid, _session, _socket = live
    body = TestClient(server.app).post(f"/api/parametric/{sid}/rebuild",
                                       json={"overrides": {"Plate.length": 300}}).json()
    assert body["ok"] and body["dfm"]["status"] == "warn"
    volume = next(c for c in body["dfm"]["checks"] if c["name"] == "Build volume")
    assert volume["status"] == "warn" and "300 x 40 x 5 mm in 220 x 220 x 250 mm" in volume["detail"]


def test_bad_requests_are_refused(live: Any) -> None:
    sid, _session, _socket = live
    client = TestClient(server.app)
    assert client.get("/api/parametric/no-such-session").status_code == 404
    assert client.post(f"/api/parametric/{sid}/rebuild", json={}).status_code == 400
    unknown = client.post(f"/api/parametric/{sid}/rebuild", json={"overrides": {"Nope.length": 3}})
    assert unknown.status_code == 400 and "Plate.length" in unknown.json()["detail"]
