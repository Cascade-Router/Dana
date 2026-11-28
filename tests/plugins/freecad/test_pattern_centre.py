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
    props = schema["function"]["parameters"]["properties"]
    assert "default: the source object's own position" in props["radius"]["description"]
    assert "the circle goes round" in props["center"]["description"] and props["center"]["type"] == "array"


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


@pytest.mark.parametrize("kind", ["mock", "freecad"])
@pytest.mark.parametrize(("center", "expected"), [(None, [30.0, 0.0, 0.0]), ([0, 0], [0.0, 0.0, 0.0]),
                                                  ("[0, 0, 0]", [0.0, 0.0, 0.0])],
                         ids=["default", "explicit-xy", "json-string"])
def test_an_explicit_center_and_the_echoed_pattern_center(
    kind: str, center: Any, expected: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 18: the flange's seed sits on the bolt circle at (30, 0); center
    [0, 0] puts the circle round the axis, and the result says which centre
    was used either way."""
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        result = rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)
        assert result.ok, result.message
        return result

    run("create_freecad_cylinder", {"name": "Seed", "radius": 4, "height": 10, "placement_x": 30})
    args = {"source_object": "Seed", "pattern_type": "circular", "count": 6, "radius": 30, "name": "Bolts"}
    if center is not None:
        args["center"] = center
    pattern = run("batch_pattern_array", args)
    assert pattern.payload["pattern_center"] == pytest.approx(expected, abs=1e-6)
    x_min, _y0, _z0, x_max, _y1, _z1 = pattern.payload["bounding_box"]
    assert (x_min + x_max) / 2 == pytest.approx(expected[0], abs=1e-6)


def test_center_is_refused_for_a_linear_pattern_and_kept_for_rebuilds() -> None:
    from dana.plugins.freecad import ir
    from dana.plugins.freecad.call_log import CadCallRecord

    with pytest.raises(ValueError, match="only to pattern_type='circular'"):
        ir._pattern_from_args(name="P", source_object="S", pattern_type="linear", count_x=3, center=[0, 0])
    with pytest.raises(ValueError, match=r"\[x, y\] or \[x, y, z\]"):
        ir.pattern_center_arg([1])
    rec = CadCallRecord("batch_pattern_array", {"source_object": "S", "pattern_type": "circular", "count": 4,
                                                "radius": 10, "center": [5, 5]}, True, {"name": "P"})
    assert ir._pattern_from_record(rec, 3)["center"] == [5.0, 5.0]


@pytest.mark.parametrize("kind", ["mock", "freecad"])
@pytest.mark.parametrize(("scalars", "expected"), [({"center_x": "0", "center_y": "0"}, [0.0, 0.0, 0.0]),
                                                   ({"center_x": 0, "center_y": 0, "center_z": 0}, [0.0, 0.0, 0.0])],
                         ids=["xy-strings", "xyz"])
def test_scalar_center_aliases_fold_into_center(
    kind: str, scalars: dict[str, Any], expected: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """RC1: Phase 18's live flange sent center_x/center_y/center_z."""
    cad, log = _cad(kind, monkeypatch), CadCallLog()

    def run(tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), cad, None, call_log=log)

    assert run("create_freecad_cylinder", {"name": "Seed", "radius": 4, "height": 10, "placement_x": 30}).ok
    pattern = run("batch_pattern_array", {"source_object": "Seed", "pattern_type": "circular", "count": 6,
                                          "radius": 30, "name": "Bolts", **scalars})
    assert pattern.ok, pattern.message
    assert pattern.payload["pattern_center"] == pytest.approx(expected, abs=1e-6)
    # Recorded as the array, so rebuilds and the macro replay it.
    assert "center" in log.records[-1].arguments and "center_x" not in log.records[-1].arguments


def test_alias_folding_rules() -> None:
    from dana.tools.schema import fold_array_aliases, load_tool_registry

    spec = load_tool_registry()["batch_pattern_array"]
    assert fold_array_aliases(spec, {"center_x": 1, "center_y": 2})["center"] == [1, 2]
    assert fold_array_aliases(spec, {"center_x": 1, "center_y": 2, "center_z": 3})["center"] == [1, 2, 3]
    only_x = {"center_x": 1}
    assert fold_array_aliases(spec, only_x) is only_x  # left for the unknown-argument error
    both = {"center": [0, 0], "center_x": 5, "center_y": 5}
    assert fold_array_aliases(spec, both) is both  # an explicit center wins; the scalars are reported
