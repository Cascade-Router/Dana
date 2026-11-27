"""batch_pattern_array's circular mode centres its circle on the source
object, and the schema says so (Phase 17).

Phase 16's live t3_flange_bolt_count put its seed hole on the 60 mm bolt
circle at (30, 0) and asked for radius 30: the copies went round (30, 0),
and only 2 of 6 landed in the disc. The behaviour is kept (existing
callers rely on it); the radius description, which reaches the model
whole, now states it."""

from __future__ import annotations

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
from dana.tools.schema_minify import minify_tool_schemas


def test_the_radius_description_that_reaches_the_model_names_the_centre() -> None:
    schema = minify_tool_schemas(list(rd._llm_tools_schema_cached(frozenset({"batch_pattern_array"}))))[0]
    radius = schema["function"]["parameters"]["properties"]["radius"]["description"]
    assert "centred on the source object" in radius and "not on it" in radius


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    set_session_id(f"pattern-centre-{uuid.uuid4().hex[:8]}")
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


@pytest.mark.parametrize("kind", ["mock", "freecad"])
@pytest.mark.parametrize(("seed_x", "centre_x"), [(0.0, 0.0), (30.0, 30.0)], ids=["seed-at-centre", "seed-on-circle"])
def test_a_flange_bolt_circle_goes_round_the_seed(
    kind: str, seed_x: float, centre_x: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        result = rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)
        assert result.ok, result.message
        return result

    run("create_freecad_cylinder", {"name": "Seed", "radius": 4, "height": 10, "placement_x": seed_x})
    pattern = run("batch_pattern_array", {"source_object": "Seed", "pattern_type": "circular", "count": 6,
                                          "radius": 30, "name": "Bolts"})
    x_min, y_min, _z0, x_max, y_max, _z1 = pattern.payload["bounding_box"]
    # Six copies at 0, 60, ..., 300 degrees on a 30 mm circle round the seed:
    # x spans centre +- 34, y spans +- (30 sin 60 + 4).
    assert (x_min + x_max) / 2 == pytest.approx(centre_x, abs=1e-6)
    assert x_max - x_min == pytest.approx(68, abs=0.05)
    assert y_max - y_min == pytest.approx(2 * (30 * math.sin(math.radians(60)) + 4), abs=0.05)
    assert (y_min + y_max) / 2 == pytest.approx(0, abs=1e-6)
