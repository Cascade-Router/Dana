"""A cut that splits a part into disconnected pieces fails at once (Phase 17).

Phase 16's live t2_enclosure ended with one valid ``Part::Cut`` holding two
disconnected solids. Every check that counted objects saw one part, so it
was exported as one. Now the cut itself is refused with each piece's box
and volume, on real FreeCAD and on the mock, and the wrap-up guard counts
the pieces inside each standing object."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

import dana.api.server as server
from dana.core import react_dispatch as rd
from dana.plugins.freecad import engine
from dana.plugins.freecad.call_log import CadCallLog, loose_solids
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall


def _box(name: str, size: tuple[float, float, float], at: tuple[float, float, float]) -> dict[str, Any]:
    return {"name": name, "length": size[0], "width": size[1], "height": size[2],
            "placement_x": at[0], "placement_y": at[1], "placement_z": at[2]}


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    set_session_id(f"split-cut-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _engines() -> list[Any]:
    params = [pytest.param("mock", id="mock")]
    params.append(pytest.param("freecad", id="freecad", marks=pytest.mark.skipif(
        engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")))
    return params


def _cad(kind: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    if kind == "mock":
        pytest.importorskip("manifold3d")
        from dana.platform.mock import MockFreeCADEngine

        return MockFreeCADEngine()
    monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
    from dana.platform.win32 import RealFreeCADEngine

    return RealFreeCADEngine()


@pytest.mark.parametrize("kind", _engines())
def test_a_through_cut_that_splits_a_box_is_refused(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    assert run("create_freecad_box", _box("Bar", (60, 20, 10), (0, 0, 0))).ok
    # A 4 mm slot straight across the full width and height: two 28 mm halves.
    assert run("create_freecad_box", _box("Slot", (4, 30, 20), (28, -5, -5))).ok
    cut = run("perform_freecad_boolean", {"operation": "cut", "base_object": "Bar", "tool_object": "Slot",
                                          "name": "Halves"})
    assert cut.ok is False
    message = cut.message
    assert "split the part into 2 separate pieces" in message, message
    assert "piece 1" in message and "piece 2" in message
    assert message.count("5600 mm3") == 2, message  # each half: 28 x 20 x 10
    # The bar is still there, uncut, to retry with.
    probe = run("get_freecad_bounding_box", {"target_object": "Bar"})
    assert probe.ok, probe.payload
    # A cut that keeps the part in one piece still works.
    notch = run("create_freecad_box", _box("Notch", (4, 30, 5), (28, -5, 7)))
    assert notch.ok
    kept = run("perform_freecad_boolean", {"operation": "cut", "base_object": "Bar", "tool_object": "Notch",
                                           "name": "Notched"})
    assert kept.ok, kept.payload
    assert kept.payload["geometry"]["solids"] == 1


@pytest.mark.parametrize("kind", _engines())
def test_two_pieces_inside_one_object_count_as_loose(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    assert run("create_freecad_box", _box("A", (10, 10, 10), (0, 0, 0))).ok
    assert run("create_freecad_box", _box("B", (10, 10, 10), (30, 0, 0))).ok
    fused = run("perform_freecad_boolean", {"operation": "union", "base_object": "A", "tool_object": "B",
                                            "name": "NotJoined"})
    assert fused.ok and fused.payload["geometry"]["solids"] == 2
    standing = loose_solids(log.records)
    assert [s["name"] for s in standing] == ["NotJoined"] and standing[0]["solids"] == 2
    session = {"call_log": log, "turn_user_text": "make one block"}
    report = server._loose_solids_report(session)
    assert report and server._piece_count(report) == 2
    assert "2 disconnected pieces" in server._loose_solids_text(report)
    # The same two boxes, asked for as separate parts, are fine.
    assert server._loose_solids_report({"call_log": log, "turn_user_text": "two parts, please"}) == []
