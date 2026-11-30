"""RC4: create_freecad_feature_on_face takes origin='corner' (u in [0, W],
v in [0, H] from the face's minimum corner), and a refusal whose numbers fit
the other frame says so with the exact conversion.

RC3's local benchmark: every one of qwen2.5-coder:7b's 15 errors was a
coordinate frame. It gave hole centres from the plate's corner ((8, 52) on a
100 x 60 plate, (60, 25) meaning the middle of a 120 x 50 one) and the
refusal's "(u, v) are measured from the face CENTRE" never got it to
convert. The conversion (u - W/2, v - H/2) is now Python's, at run time
against the real face, so a rebuild that resizes the part keeps a corner
hole at its distance from the corner.

Each test runs on the mock and on real FreeCAD (skipped without FreeCADCmd).
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pytest

from dana.core import react_dispatch as rd
from dana.plugins.freecad import engine
from dana.plugins.freecad.call_log import CadCallLog
from dana.plugins.freecad.ir import face_frame_hint
from dana.plugins.freecad.rebuild import parameter_table, rebuild, rebuild_mock
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall

KINDS = ["mock", "freecad"]
PLATE = {"length": 100, "width": 60, "height": 5}
R = 2.5
CORNER_4 = [[8, 8], [92, 8], [8, 52], [92, 52]]
CENTRE_4 = [[-42, -22], [42, -22], [-42, 22], [42, 22]]
PLATE_VOLUME = 100 * 60 * 5


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    session = f"rc4-origin-{uuid.uuid4().hex[:8]}"
    set_session_id(session)
    yield session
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


class _Session:
    def __init__(self, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
        self.kind, self.cad, self.log = kind, _cad(kind, monkeypatch), CadCallLog()

    def run(self, tool: str, args: dict[str, Any]) -> Any:
        return rd.dispatch_tool_call(ToolCall(tool, args), self.cad, None, call_log=self.log)

    def plate(self, name: str, **extra: Any) -> None:
        assert self.run("create_freecad_box", {"name": name, **PLATE, **extra}).ok

    def holes(self, target: str, **args: Any) -> Any:
        return self.run("create_freecad_feature_on_face", {
            "object_name": target, "face": "top", "shape": "circle", "operation": "cut",
            "radius": R, "extent": 5, **args})


def _probe(doc: Path, script_body: str) -> dict[str, Any]:
    """Runs ``script_body`` in FreeCADCmd against ``doc`` (opened, never
    saved); the body sets ``out`` (a dict), printed behind a marker."""
    script = (
        "import json\nimport FreeCAD as App\n"
        f"doc = App.openDocument({str(doc)!r})\nout = {{}}\n{script_body}\n"
        "print('RC4_PROBE ' + json.dumps(out))\n"
    )
    with tempfile.TemporaryDirectory(prefix="dana-rc4-") as tmp:
        path = Path(tmp) / "probe.py"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.run([engine.detect_freecadcmd(), str(path)], capture_output=True, text=True, timeout=300)
    line = next((ln for ln in (proc.stdout or "").splitlines() if "RC4_PROBE " in ln), None)
    assert line, f"probe printed nothing: {proc.stdout[-2000:]} {proc.stderr[-2000:]}"
    return json.loads(line.split("RC4_PROBE ", 1)[1])


def _hole_check(names: list[str], centres: list[list[float]], z: float = 2.5) -> str:
    """Probe body: each named solid's volume, whether it is empty at every
    world-space hole centre, and solid 1 mm outside each hole's rim."""
    return (
        f"for name in {names!r}:\n"
        "    shape = doc.getObject(name).Shape\n"
        "    out[name] = {'volume': shape.Volume, 'valid': shape.isValid(),\n"
        f"        'empty_at_centres': [not shape.isInside(App.Vector(x, y, {z}), 1e-6, True) for x, y in {centres!r}],\n"
        f"        'solid_past_rim': [shape.isInside(App.Vector(x + {R + 1}, y, {z}), 1e-6, True) for x, y in {centres!r}]}}\n"
        "names = list(out)\n"
        "if len(names) == 2:\n"
        "    a, b = (doc.getObject(n).Shape for n in names)\n"
        "    out['symmetric_difference'] = a.cut(b).Volume + b.cut(a).Volume\n"
    )


def _mesh_volume(cad: Any, name: str) -> float:
    import trimesh

    from dana.platform.mock import _mock_object_registry

    return float(trimesh.load(_mock_object_registry()[name], force="mesh").volume)


# --------------------------------------------------------------------------
# origin='corner' builds exactly what the centred call builds
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("corner", "centre"),
    [
        pytest.param({"u": 8, "v": 8}, {"u": -42, "v": -22}, id="single-hole"),
        pytest.param({"positions": CORNER_4}, {"positions": CENTRE_4}, id="four-hole-plate"),
    ],
)
def test_corner_origin_matches_the_centred_call(
    kind: str, corner: dict[str, Any], centre: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _Session(kind, monkeypatch)
    s.plate("CornerPlate")
    s.plate("CentrePlate")
    by_corner = s.holes("CornerPlate", origin="corner", name="ByCorner", **corner)
    by_centre = s.holes("CentrePlate", name="ByCentre", **centre)
    assert by_corner.ok, by_corner.payload
    assert by_centre.ok, by_centre.payload
    assert by_corner.payload["dimensions"].get("origin") == "corner"
    holes = len(corner.get("positions") or [None])
    expected = PLATE_VOLUME - holes * math.pi * R * R * 5
    world = corner.get("positions") or [[corner["u"], corner["v"]]]  # the box sits at the origin
    if kind == "freecad":
        facts = _probe(engine._session_document_path(), _hole_check(["ByCorner", "ByCentre"], world))
        for name in ("ByCorner", "ByCentre"):
            assert facts[name]["valid"]
            assert facts[name]["volume"] == pytest.approx(expected, abs=1e-6)
            assert all(facts[name]["empty_at_centres"]), facts[name]
            assert all(facts[name]["solid_past_rim"]), facts[name]
        assert facts["symmetric_difference"] == pytest.approx(0.0, abs=1e-6)
    else:
        assert _mesh_volume(s.cad, "ByCorner") == pytest.approx(_mesh_volume(s.cad, "ByCentre"), rel=1e-9)
        assert _mesh_volume(s.cad, "ByCorner") == pytest.approx(expected, rel=0.01)  # 32-gon holes
        assert by_corner.payload["bounding_box"] == by_centre.payload["bounding_box"]


@pytest.mark.parametrize("kind", KINDS)
def test_corner_origin_off_the_face_names_the_corner_range(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.plate("Plate")
    res = s.holes("Plate", origin="corner", u=108, v=8)
    assert res.ok is False
    reason = str(res.payload)
    assert "centre (u, v) = (108, 8) is off the top face of 'Plate' (100 x 60 mm)" in reason, reason
    assert "With origin='corner', (u, v) are measured from the face's minimum corner" in reason
    assert "u in (0, 100) and v in (0, 60)" in reason
    assert "look centre-referenced" not in reason  # 108 fits neither frame


def test_an_unknown_origin_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session("mock", monkeypatch)
    s.plate("Plate")
    res = s.holes("Plate", origin="edge", u=0, v=0)
    assert res.ok is False and "origin must be 'center'" in str(res.payload)
    assert s.holes("Plate", origin="Centre", u=0, v=0).ok  # the British spelling, any case


# --------------------------------------------------------------------------
# The refusal's frame hint, identical on both engines
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("args", "size", "fix"),
    [
        # RC3 7b, t1: (8, 52) on the 100 x 60 plate.
        pytest.param({"u": 8, "v": 52}, (100, 60), "u=-42, v=22", id="rc3-t1-single"),
        # The whole corner bolt pattern given from the corner.
        pytest.param({"positions": CORNER_4}, (100, 60),
                     "positions=[[-42, -22], [42, -22], [-42, 22], [42, 22]]", id="corner-bolt-pattern"),
        # RC3 7b, t3: (60, 25), the middle of a 120 x 50 plate, on its edge as a centred value.
        pytest.param({"u": 60, "v": 25}, (120, 50), "u=0, v=0", id="rc3-t3-plate-middle"),
        # RC3 7b, t2: (32.5, 15) on 70 x 30.
        pytest.param({"u": 32.5, "v": 15}, (70, 30), "u=-2.5, v=0", id="rc3-t2-edge"),
    ],
)
def test_an_off_face_centre_that_fits_from_the_corner_gets_the_exact_conversion(
    kind: str, args: dict[str, Any], size: tuple[float, float], fix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _Session(kind, monkeypatch)
    s.plate("Plate", length=size[0], width=size[1])
    res = s.holes("Plate", **args)
    assert res.ok is False
    reason = str(res.payload)
    hint = (" These numbers look corner-referenced: either pass origin='corner' with these exact values, "
            f"or use the centred values {fix}.")
    assert hint in reason, reason
    given = args.get("positions") or [[args["u"], args["v"]]]
    assert face_frame_hint(given, size[0] / 2, size[1] / 2, "center", listed="positions" in args) == hint
    # ...and the hint's advice works, both ways.
    assert s.holes("Plate", origin="corner", name="AsCorner", **args).ok
    if "positions" in args:
        assert s.holes("AsCorner", positions=json.loads(fix.split("=", 1)[1])).ok is False  # same holes: no material
    else:
        u, v = (float(p.split("=")[1]) for p in fix.split(", "))
        s.plate("Plate2", length=size[0], width=size[1])
        assert s.holes("Plate2", u=u, v=v).ok


@pytest.mark.parametrize("kind", KINDS)
def test_a_corner_call_with_centred_numbers_is_told_to_drop_origin(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.plate("Plate")
    res = s.holes("Plate", origin="corner", positions=CENTRE_4)
    assert res.ok is False
    reason = str(res.payload)
    assert ("These numbers look centre-referenced: either drop origin='corner' (the default 'center' takes these "
            "exact values), or use the corner values positions=[[8, 8], [92, 8], [8, 52], [92, 52]].") in reason, reason


@pytest.mark.parametrize("kind", KINDS)
def test_no_hint_when_the_numbers_fit_neither_frame(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.plate("Plate")
    res = s.holes("Plate", u=130, v=10)
    assert res.ok is False and "look corner-referenced" not in str(res.payload)
    assert "measured from the face CENTRE" in str(res.payload)


@pytest.mark.parametrize("kind", KINDS)
def test_a_missed_cut_carries_the_hint_too(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """RC3's 7b repeated a cut on the part it had already cut (4 cuts that
    removed nothing). When those numbers also fit from the corner, the
    refusal offers the corner reading."""
    s = _Session(kind, monkeypatch)
    s.plate("Plate")
    first = s.holes("Plate", u=10, v=10, name="Once")
    assert first.ok, first.payload
    again = s.holes("Once", u=10, v=10)
    assert again.ok is False
    reason = str(again.payload)
    assert "removed no material" in reason, reason
    assert "look corner-referenced" in reason and "centred values u=-40, v=-20." in reason, reason


# --------------------------------------------------------------------------
# Turn 2: the rebuild keeps corner semantics, and positions-only records replay
# --------------------------------------------------------------------------


def _rebuild(s: _Session, overrides: dict[str, Any]) -> dict[str, Any]:
    from dana.api.server import _REBUILD_GEOMETRY_TOOLS

    if s.kind == "mock":
        from dana.session_context import get_session_id

        return rebuild_mock(s.log, overrides, session_id=get_session_id(), engine=s.cad,
                            handlers=rd.TOOL_HANDLERS, geometry_tool_ids=_REBUILD_GEOMETRY_TOOLS)
    return rebuild(s.log, overrides, session_path=engine._session_document_path(),
                   geometry_tool_ids=_REBUILD_GEOMETRY_TOOLS, run_script=engine._run_freecad_script,
                   ok_marker=engine._OK_MARKER, backup=engine._backup_session_document,
                   timeout=engine._HEAVY_ANALYSIS_TIMEOUT_S)


@pytest.mark.parametrize("kind", KINDS)
def test_turn2_edits_of_a_corner_hole_stay_in_the_corner_frame(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.api.server import _REBUILD_GEOMETRY_TOOLS

    s = _Session(kind, monkeypatch)
    s.plate("Plate")
    hole = s.holes("Plate", origin="corner", u=8, v=8, name="Holed")
    assert hole.ok, hole.payload
    table = parameter_table(s.log.records, _REBUILD_GEOMETRY_TOOLS)
    assert table["reason"] is None and not table["unsupported"]
    labels = {p["id"]: p["label"] for p in table["params"]}
    assert labels["1.u"] == "Plate top feature from corner.u", labels
    # Move the hole to 20 mm from the corner and lengthen the plate: a
    # corner-referenced hole keeps its distance from the corner.
    result = _rebuild(s, {"1.u": 20, "0.length": 120})
    assert result.get("ok"), result
    expected = 120 * 60 * 5 - math.pi * R * R * 5
    if kind == "freecad":
        facts = _probe(engine._session_document_path(), _hole_check(["Holed"], [[20, 8]]))["Holed"]
        assert facts["valid"] and all(facts["empty_at_centres"]) and all(facts["solid_past_rim"]), facts
        assert facts["volume"] == pytest.approx(expected, abs=1e-6)
    else:
        assert _mesh_volume(s.cad, "Holed") == pytest.approx(expected, rel=0.01)
    record = s.log.records[1]
    assert record.arguments["origin"] == "corner" and record.arguments["u"] == 20


@pytest.mark.parametrize("kind", KINDS)
def test_turn2_rebuilds_a_positions_only_hole_pattern(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """RC3's 7b turn 2: "can't rebuild: these steps have no replay
    (create_freecad_feature_on_face)". A positions-only call (no u, v, as
    the RC3 fix allows) failed to replay, so no parameter could be edited."""
    from dana.api.server import _REBUILD_GEOMETRY_TOOLS

    s = _Session(kind, monkeypatch)
    s.plate("Plate")
    assert s.holes("Plate", origin="corner", positions=CORNER_4, name="Bolted").ok
    table = parameter_table(s.log.records, _REBUILD_GEOMETRY_TOOLS)
    assert table["reason"] is None and not table["unsupported"], table
    ids = {p["id"] for p in table["params"]}
    assert "1.radius" in ids and "1.u" not in ids  # positions gave every centre
    result = _rebuild(s, {"1.radius": 3, "0.length": 120})
    assert result.get("ok"), result
    expected = 120 * 60 * 5 - 4 * math.pi * 9 * 5
    if kind == "freecad":
        facts = _probe(engine._session_document_path(), _hole_check(["Bolted"], CORNER_4))["Bolted"]
        assert facts["valid"] and all(facts["empty_at_centres"]), facts
        assert facts["volume"] == pytest.approx(expected, abs=1e-6)
    else:
        assert _mesh_volume(s.cad, "Bolted") == pytest.approx(expected, rel=0.01)
