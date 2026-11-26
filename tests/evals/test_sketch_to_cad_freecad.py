"""Sketch to CAD end to end on REAL headless FreeCAD (Phase 16).

The vision step is replaced by what a VLM would extract from each sketch (a
Sketch Constraint Graph: topology, relations and callout text, no numbers it
computed). Everything after it is real: ``analyze_reference_design`` stores
the graph and resolves it, ``build_part_from_sketch`` runs the resolved calls
through the /ws/chat loop on FreeCADCmd, and the live benchmark's B-rep probe
checks the solid OpenCASCADE built (valid, closed, one solid, exact volume)
and its holes. Turn 2 edits the sketch-built part with
``update_cad_parameters`` and no vision call.

Skipped where FreeCADCmd is not installed (Linux CI). Slow: one FreeCADCmd
subprocess per resolved call.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")

from eval_harness import Run, ScriptedModel, Step, install_mock_cad  # noqa: E402
from live_harness import Expect, Holes, LiveCase, LiveTurn, run_case, use_engine  # noqa: E402

from dana.plugins.freecad.engine import detect_freecadcmd  # noqa: E402
from dana.plugins.vision.image_analysis import resolution_summary  # noqa: E402
from dana.plugins.vision.sketch_resolver import resolve_sketch  # noqa: E402

FREECADCMD = detect_freecadcmd()
pytestmark = pytest.mark.skipif(not FREECADCMD, reason="FreeCADCmd is not installed")
PI = math.pi


def _c(target: str, text: str) -> dict[str, str]:
    return {"target": target, "text": text}


def _exact(volume: float) -> tuple[float, float]:
    """The resolver's volume, to 0.01 % (the B-rep volume is exact)."""
    return (volume * 0.9999, volume * 1.0001)


_SKETCH_TASKS = [
    {"description": "Read the sketch", "expected_tools": ["analyze_reference_design"]},
    {"description": "Build the part from the sketch", "expected_tools": ["build_part_from_sketch"]},
]
_READ_AND_BUILD = [Step("analyze_reference_design", {"file_paths": ["sketch.png"]}), Step("build_part_from_sketch", {})]


# --- 1. a mounting plate with M4 corner holes ------------------------------------------------

PLATE = {
    "base": {"kind": "plate", "name": "MountPlate"},
    "features": [{"id": "holes", "kind": "hole", "pattern": "symmetric_4_corner"}],
    "callouts": [_c("base.length", "100"), _c("base.width", "60"), _c("base.thickness", "5"),
                 _c("holes.diameter", "4x M4"), _c("holes.edge_margin", "8")],
}
PLATE_CASE = LiveCase(
    id="sketch_mounting_plate",
    tier=1,
    title="Sketch: 100 x 60 x 5 plate, 4x M4 clearance holes 8 mm from the edges",
    turns=(
        LiveTurn(
            prompt="Build the plate in this sketch: sketch.png",
            # M4 -> 4.5 mm (ISO 273 normal); centres 84 x 44 mm apart.
            expect=Expect(extents=(100, 60, 5), volume=_exact(100 * 60 * 5 - 4 * PI * 2.25**2 * 5), through_holes=4,
                          holes=(Holes(count=4, diameters={4.5: 4}, span=(84, 44)),)),
            reference=_READ_AND_BUILD,
            reference_reply="The plate is built with four 4.5 mm M4 clearance holes.",
        ),
        LiveTurn(
            prompt="Use M5 bolts instead.",
            expect=Expect(extents=(100, 60, 5), volume=_exact(100 * 60 * 5 - 4 * PI * 2.75**2 * 5), through_holes=4,
                          holes=(Holes(count=4, diameters={5.5: 4}, span=(84, 44)),)),
            reference=[Step("update_cad_parameters", {"overrides": {f"Holes{i}.radius": 2.75 for i in range(1, 5)}})],
            reference_reply="The holes are now 5.5 mm M5 clearance holes.",
        ),
    ),
    reference_tasks=_SKETCH_TASKS,
)


# --- 2. an L-bracket with callouts on both legs ------------------------------------------

BRACKET = {
    "base": {"kind": "l_bracket", "name": "Bracket"},
    "features": [{"id": "base_holes", "kind": "hole", "pattern": "linear", "count": 2},
                 {"id": "wall_hole", "kind": "hole", "face": "upright"}],
    "callouts": [_c("base.length", "60"), _c("base.width", "40"), _c("base.height", "50"), _c("base.thickness", "5"),
                 _c("base_holes.diameter", "2x M5"), _c("base_holes.spacing", "20"), _c("wall_hole.diameter", "Ø10")],
}
_BRACKET_VOLUME = 60 * 40 * 5 + 5 * 40 * 45 - 2 * PI * 2.75**2 * 5 - PI * 5**2 * 5
BRACKET_CASE = LiveCase(
    id="sketch_l_bracket",
    tier=2,
    title="Sketch: 60 x 40 x 50 L-bracket, 2x M5 in the base, Ø10 in the upright",
    turns=(
        LiveTurn(
            prompt="Build the bracket in this sketch: sketch.png",
            expect=Expect(extents=(60, 40, 50), volume=_exact(_BRACKET_VOLUME), through_holes=3,
                          holes=(Holes(count=2, diameters={5.5: 2}, axis="z", at=0.05),
                                 Holes(count=1, diameters={10.0: 1}, axis="x", at=0.05))),
            reference=_READ_AND_BUILD,
            reference_reply="The bracket is built.",
        ),
        LiveTurn(
            prompt="Make the upright hole 12 mm.",
            expect=Expect(extents=(60, 40, 50), volume=_exact(_BRACKET_VOLUME + PI * (25 - 36) * 5), through_holes=3,
                          holes=(Holes(count=1, diameters={12.0: 1}, axis="x", at=0.05),)),
            reference=[Step("update_cad_parameters", {"overrides": {"Body1 left feature.radius": 6}})],
            reference_reply="The upright hole is now 12 mm.",
        ),
    ),
    reference_tasks=_SKETCH_TASKS,
)


# --- 3. a flange with a bolt circle ------------------------------------------------------

FLANGE = {
    "base": {"kind": "flange", "name": "Flange"},
    "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 6}],
    "callouts": [_c("base.diameter", "Ø80"), _c("base.thickness", "10"), _c("base.bore_diameter", "Ø30"),
                 _c("bolts.diameter", "6x Ø8 THRU"), _c("bolts.bolt_circle_diameter", "PCD 60")],
}
FLANGE_CASE = LiveCase(
    id="sketch_flange",
    tier=2,
    title="Sketch: Ø80 x 10 flange, Ø30 bore, 6x Ø8 on PCD 60",
    turns=(
        LiveTurn(
            prompt="Build the flange in this sketch: sketch.png",
            expect=Expect(extents=(80, 80, 10), volume=_exact(PI * (1600 - 225 - 6 * 16) * 10), through_holes=7,
                          holes=(Holes(diameters={30.0: 1, 8.0: 6}, bolt_circle=60),)),
            reference=_READ_AND_BUILD,
            reference_reply="The flange is built.",
        ),
        LiveTurn(
            prompt="Make it 12 mm thick; every hole must still go through.",
            expect=Expect(extents=(80, 80, 12), volume=_exact(PI * (1600 - 225 - 6 * 16) * 12), through_holes=7,
                          holes=(Holes(diameters={30.0: 1, 8.0: 6}, bolt_circle=60, at=0.1),)),
            # The disc, then the bore and the six bolt tools: every cutter
            # is 2 mm taller than the part, so 14 keeps them through.
            reference=[Step("update_cad_parameters", {"overrides": {
                "Stock.height": 12, "Bore.height": 14,
                **{f"Bolts{i}.height": 14 for i in range(1, 7)},
            }})],
            reference_reply="The flange is 12 mm thick with all seven holes through.",
        ),
    ),
    reference_tasks=_SKETCH_TASKS,
)

GRAPHS = {"sketch_mounting_plate": PLATE, "sketch_l_bracket": BRACKET, "sketch_flange": FLANGE}


@pytest.fixture
def run_ref(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    import dana.core.react_dispatch as rd

    ref: list[Run] = []
    install_mock_cad(monkeypatch.setattr, monkeypatch.setenv)
    use_engine(monkeypatch.setattr, "freecad")
    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: ref[0].model)
    return ref


def _vision_reads(monkeypatch: pytest.MonkeyPatch, graph: dict[str, Any]) -> list[int]:
    """The VLM's reading of the sketch; counts how often it is consulted."""
    import dana.core.react_dispatch as rd

    reads: list[int] = []

    def read(file_paths: list[str], *, api_keys: Any = None) -> dict[str, Any]:
        reads.append(1)
        return {"ok": True, "paths": list(file_paths), "sketch": graph,
                "resolution": resolution_summary(resolve_sketch(graph))}

    monkeypatch.setattr(rd, "_vision_analyze_reference_design", read)
    return reads


def _report(result: Any) -> str:
    return "\n".join(
        f"turn {t.index} {'ok ' if c.passed else 'BAD'} {c.name}: {c.detail}" for t in result.turns for c in t.checks
    ) + "".join(f"\nturn {t.index} failed call {e['tool_id']}: {e.get('reason')}"
                for t in result.turns for e in t.tool_events if e.get("status") != "success")


@pytest.mark.parametrize("case", [PLATE_CASE, BRACKET_CASE, FLANGE_CASE], ids=lambda c: c.id)
def test_a_sketch_builds_an_exact_valid_solid_and_edits_without_vision(
    case: LiveCase, run_ref: list[Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = _vision_reads(monkeypatch, GRAPHS[case.id])
    result = run_case(case, run_ref, ScriptedModel, freecadcmd=FREECADCMD, engine="freecad")
    report = _report(result)
    assert result.error is None, result.error
    assert result.passed, f"{case.title}\n{report}"
    for turn in result.turns:
        passed = {c.name for c in turn.checks if c.passed}
        assert any(n.startswith("B-rep valid") for n in passed), report
        assert "FreeCAD reads the STEP back as valid solid(s)" in passed, report
    turn1, turn2 = result.turns
    # Turn 1: the model sent no geometry call of its own; code built the part.
    assert [e["tool_id"] for e in turn1.tool_events] == [
        "load_capability", "create_plan", "analyze_reference_design", "build_part_from_sketch",
    ]
    # Turn 2: one parameter edit, no second look at the sketch.
    assert [e["tool_id"] for e in turn2.tool_events] == ["update_cad_parameters"]
    assert len(reads) == 1


# --- 4. an under-constrained sketch asks before it builds -----------------------------------

UNDER = {
    "base": {"kind": "plate", "name": "MountPlate"},
    "features": [{"id": "holes", "kind": "hole", "pattern": "symmetric_4_corner"}],
    # No edge margin or spacing for the corner holes, and a thickness
    # read with low confidence.
    "callouts": [_c("base.length", "100"), _c("base.width", "60"),
                 {"target": "base.thickness", "text": "5", "confidence": "low"}, _c("holes.diameter", "4x M4")],
}
UNDER_CASE = LiveCase(
    id="sketch_under_constrained",
    tier=3,
    title="Sketch with no hole margin and an unclear thickness: ask, then build from the answers",
    turns=(
        LiveTurn(
            prompt="Build the plate in this sketch: sketch.png",
            expect=Expect(extents=(100, 60, 5), volume=_exact(100 * 60 * 5 - 4 * PI * 2.25**2 * 5)),
            reference=_READ_AND_BUILD,
            reference_reply=("Before I build it: how far are the hole centres from the edges, and is the plate "
                             "5 mm thick?"),
        ),
        LiveTurn(
            prompt="8 mm from the edges, and yes, 5 mm thick.",
            expect=Expect(extents=(100, 60, 5), volume=_exact(100 * 60 * 5 - 4 * PI * 2.25**2 * 5), through_holes=4,
                          holes=(Holes(count=4, diameters={4.5: 4}, span=(84, 44)),)),
            reference=[Step("build_part_from_sketch", {"answers": {"holes.edge_margin": "8", "base.thickness": "5"}})],
            reference_reply="The plate is built with four M4 clearance holes 8 mm from the edges.",
        ),
    ),
    reference_tasks=_SKETCH_TASKS,
)


def test_an_under_constrained_sketch_asks_then_builds_from_the_answers(
    run_ref: list[Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = _vision_reads(monkeypatch, UNDER)
    result = run_case(UNDER_CASE, run_ref, ScriptedModel, freecadcmd=FREECADCMD, engine="freecad")
    assert result.error is None, result.error
    turn1, turn2 = result.turns
    # Turn 1: the build refused with one structured question per gap, and
    # no geometry reached FreeCAD.
    build = next(e for e in turn1.tool_events if e["tool_id"] == "build_part_from_sketch")
    assert build["status"] != "success"
    assert "2 answer(s)" in str(build.get("reason")), build
    assert "edge" in str(build.get("reason")) and "low confidence" in str(build.get("reason"))
    assert turn1.measured.get("solids") == 0, turn1.measured
    # Turn 2: the user's answers, as callout text, and nothing else.
    report = _report(result)
    assert turn2.passed, report
    assert any(c.name.startswith("B-rep valid") and c.passed for c in turn2.checks), report
    assert len(reads) == 1
