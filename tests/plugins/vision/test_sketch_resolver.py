"""The Sketch Constraint Graph and its deterministic resolver
(dana.plugins.vision.sketch_constraints / sketch_resolver). Pure Python: no
model, no CAD engine."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from dana.plugins.vision.sketch_constraints import SketchGraph, parse_callout
from dana.plugins.vision.sketch_resolver import ISO_273_CLEARANCE, resolve_sketch


def _c(target: str, text: str, **extra: Any) -> dict[str, Any]:
    return {"target": target, "text": text, **extra}


def _plate(*features: dict[str, Any], callouts: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    return {
        "base": {"kind": "plate", "name": "MountPlate"},
        "features": list(features),
        "callouts": [_c("base.length", "100"), _c("base.width", "60"), _c("base.thickness", "5"), *callouts],
    }


_CORNER_HOLES = {"id": "holes", "kind": "hole", "pattern": "symmetric_4_corner"}


def _issues(result: Any) -> list[tuple[str, str]]:
    return [(c.target, c.issue) for c in result.clarifications]


# --- clean sketches resolve to exact numbers -----------------------------------------


def test_a_fully_constrained_plate_resolves_to_exact_coordinates_and_calls() -> None:
    result = resolve_sketch(_plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "4x Ø5"), _c("holes.edge_margin", "8"))))
    assert result.ok and result.clarifications == []
    assert result.positions["holes"] == [(8.0, 8.0, 5.0), (92.0, 8.0, 5.0), (92.0, 52.0, 5.0), (8.0, 52.0, 5.0)]
    assert [s["tool_id"] for s in result.steps] == [
        "create_freecad_box", *["create_freecad_cylinder"] * 4, "perform_freecad_boolean", "perform_freecad_boolean",
    ]
    stock, *holes, fuse, cut = result.steps
    assert stock["arguments"] == {"name": "Stock", "length": 100.0, "width": 60.0, "height": 5.0,
                                  "placement_x": 0.0, "placement_y": 0.0, "placement_z": 0.0}
    # Each hole tool starts 1 mm under the plate and ends 1 mm above it.
    assert {(h["arguments"]["radius"], h["arguments"]["height"], h["arguments"]["placement_z"]) for h in holes} == {
        (2.5, 7.0, -1.0)
    }
    assert fuse["arguments"]["objects"] == ["Holes1", "Holes2", "Holes3", "Holes4"]
    assert cut["arguments"] == {"operation": "cut", "base_object": "Stock", "tool_object": "HolesTools",
                                "name": "MountPlate"}
    assert result.name == "MountPlate" and result.extents == (100.0, 60.0, 5.0)
    assert result.volume == pytest.approx(100 * 60 * 5 - 4 * math.pi * 2.5**2 * 5, abs=1e-5)
    assert result.parameters == {"base.length": 100.0, "base.width": 60.0, "base.thickness": 5.0,
                                 "holes.diameter": 5.0, "holes.edge_margin": 8.0}


def test_resolving_is_deterministic() -> None:
    graph = _plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "Ø5"), _c("holes.edge_margin", "8")))
    assert resolve_sketch(graph).to_dict() == resolve_sketch(graph).to_dict()


@pytest.mark.parametrize(("thread", "fit", "expected"), [
    ("M4", "normal", 4.5), ("M4", "close", 4.3), ("M4", "loose", 4.8), ("M3", "normal", 3.4),
    ("M5", "normal", 5.5), ("M6", "normal", 6.6), ("M8", "normal", 9.0), ("4x M4", "normal", 4.5),
])
def test_a_metric_thread_callout_becomes_the_iso_273_clearance_hole(thread: str, fit: str, expected: float) -> None:
    hole = {**_CORNER_HOLES, "fit": fit}
    result = resolve_sketch(_plate(hole, callouts=(_c("holes.diameter", thread), _c("holes.edge_margin", "12"))))
    assert result.ok
    assert result.parameters["holes.diameter"] == expected
    assert {s["arguments"]["radius"] for s in result.steps if s["tool_id"] == "create_freecad_cylinder"} == {expected / 2}
    assert any("ISO 273" in note for note in result.notes)


def test_the_clearance_table_grows_with_the_thread_and_the_fit() -> None:
    sizes = sorted(ISO_273_CLEARANCE)
    for nominal in sizes:
        close, normal, loose = ISO_273_CLEARANCE[nominal]
        assert nominal < close < normal < loose
    assert [ISO_273_CLEARANCE[n][1] for n in sizes] == sorted(ISO_273_CLEARANCE[n][1] for n in sizes)


def test_a_bolt_circle_is_derived_symmetrically_around_the_axis() -> None:
    graph = {
        "base": {"kind": "flange", "name": "Flange"},
        "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 6}],
        "callouts": [_c("base.diameter", "Ø80"), _c("base.thickness", "10"), _c("base.bore_diameter", "Ø30"),
                     _c("bolts.diameter", "6x Ø8"), _c("bolts.bolt_circle_diameter", "PCD 60")],
    }
    result = resolve_sketch(graph)
    assert result.ok
    points = result.positions["bolts"]
    assert len(points) == 6
    for i, (x, y, z) in enumerate(points):
        assert math.hypot(x, y) == pytest.approx(30, abs=1e-6)
        assert math.degrees(math.atan2(y, x)) % 360 == pytest.approx(60 * i, abs=1e-6)
        assert z == 10.0
    assert sum(x for x, _y, _z in points) == pytest.approx(0, abs=1e-5)  # centred on the axis
    assert sum(y for _x, y, _z in points) == pytest.approx(0, abs=1e-5)
    assert result.volume == pytest.approx(math.pi * (40**2 - 15**2 - 6 * 4**2) * 10, abs=1e-4)
    bore = next(s for s in result.steps if s["arguments"].get("name") == "Bore")
    assert bore["arguments"]["radius"] == 15.0


def test_a_bolt_circle_start_angle_rotates_the_pattern() -> None:
    graph = {
        "base": {"kind": "flange"},
        "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 4, "start_angle_deg": 45}],
        "callouts": [_c("base.diameter", "80"), _c("base.thickness", "10"), _c("bolts.diameter", "8"),
                     _c("bolts.bolt_circle_diameter", "60")],
    }
    first = resolve_sketch(graph).positions["bolts"][0]
    assert first[:2] == pytest.approx((30 * math.cos(math.pi / 4), 30 * math.sin(math.pi / 4)))


def test_corner_spacing_and_margin_agree_or_are_refused() -> None:
    agreed = _plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "5"), _c("holes.edge_margin", "8"),
                                             _c("holes.spacing_x", "84"), _c("holes.spacing_y", "44")))
    assert resolve_sketch(agreed).ok
    spacing_only = _plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "5"), _c("holes.spacing_x", "84"),
                                                   _c("holes.spacing_y", "44")))
    assert resolve_sketch(spacing_only).positions["holes"][0] == (8.0, 8.0, 5.0)
    clash = _plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "5"), _c("holes.edge_margin", "8"),
                                            _c("holes.spacing_x", "80")))
    result = resolve_sketch(clash)
    assert not result.ok and result.steps == [] and _issues(result) == [("holes.spacing_x", "conflict")]


def test_units_are_converted_and_r_reads_as_twice_the_radius() -> None:
    result = resolve_sketch({
        "base": {"kind": "plate"},
        "features": [{"id": "hole", "kind": "hole"}],
        "callouts": [_c("base.length", "4 in"), _c("base.width", "6", unit="cm"), _c("base.thickness", '1/4"'),
                     _c("hole.diameter", "R5")],
    })
    assert result.ok
    assert result.extents == (101.6, 60.0, 6.35)
    assert result.parameters["hole.diameter"] == 10.0
    assert result.positions["hole"] == [(50.8, 30.0, 6.35)]


def test_an_l_bracket_places_base_holes_clear_of_the_upright_and_wall_holes_above_the_base() -> None:
    result = resolve_sketch({
        "base": {"kind": "l_bracket", "name": "Bracket"},
        "features": [{"id": "base_holes", "kind": "hole", "pattern": "linear", "count": 2},
                     {"id": "wall_hole", "kind": "hole", "face": "upright"}],
        "callouts": [_c("base.length", "60"), _c("base.width", "40"), _c("base.height", "50"),
                     _c("base.thickness", "5"), _c("base_holes.diameter", "M5"), _c("base_holes.spacing", "20"),
                     _c("wall_hole.diameter", "Ø10")],
    })
    assert result.ok
    # The base leg's free top runs x = 5..60, centre 32.5.
    assert result.positions["base_holes"] == [(22.5, 20.0, 5.0), (42.5, 20.0, 5.0)]
    # The upright's free face runs z = 5..50, centre 27.5, on the x = 0 face.
    assert result.positions["wall_hole"] == [(0.0, 20.0, 27.5)]
    side = result.steps[-1]
    assert side["tool_id"] == "create_freecad_feature_on_face"
    assert side["arguments"] | {} == {"object_name": "Body1", "face": "left", "u": 0.0, "v": 2.5, "extent": 6.0,
                                      "operation": "cut", "name": "Bracket", "shape": "circle", "radius": 5.0}
    assert result.volume == pytest.approx(60 * 40 * 5 + 5 * 40 * 45 - 2 * math.pi * 2.75**2 * 5 - math.pi * 25 * 5)


def test_an_enclosure_gets_a_cavity_standoffs_and_a_side_cutout() -> None:
    result = resolve_sketch({
        "base": {"kind": "enclosure", "name": "Box"},
        "features": [{"id": "posts", "kind": "standoff", "pattern": "symmetric_4_corner"},
                     {"id": "port", "kind": "cutout", "face": "front"}],
        "callouts": [_c("base.length", "80"), _c("base.width", "60"), _c("base.height", "30"), _c("base.wall", "2"),
                     _c("posts.diameter", "Ø6"), _c("posts.height", "8"), _c("posts.edge_margin", "6"),
                     _c("port.length", "12"), _c("port.width", "8")],
    })
    assert result.ok, result.clarifications
    # Standoffs stand on the 2 mm floor, 6 mm in from the inner walls.
    assert result.positions["posts"] == [(8.0, 8.0, 2.0), (72.0, 8.0, 2.0), (72.0, 52.0, 2.0), (8.0, 52.0, 2.0)]
    port = result.steps[-1]["arguments"]
    assert port["face"] == "front" and (port["width"], port["length"]) == (12.0, 8.0)
    assert (port["u"], port["v"]) == (0.0, 1.0)  # centred on the wall above the floor
    cavity = 80 * 60 * 30 - 76 * 56 * 28
    assert result.volume == pytest.approx(cavity + 4 * math.pi * 9 * 8 - 12 * 8 * 2, abs=1e-4)


def test_a_fillet_is_clamped_below_the_thinnest_wall_and_noted() -> None:
    result = resolve_sketch(_plate({"id": "round", "kind": "fillet"}, callouts=(_c("round.radius", "R4"),)))
    assert result.ok
    edge = next(s for s in result.steps if s["tool_id"] == "perform_freecad_edge_operation")
    assert edge["arguments"] == {"operation": "fillet", "target_object": "Stock", "value": 2.2}
    assert result.parameters["round.radius"] == 2.2
    assert any("clamped to 2.2 mm" in note for note in result.notes)
    assert result.volume is None  # no longer an exact prism
    # The edge operation takes no name, so the part keeps the engine's.
    assert result.name == ""


def test_features_after_an_edge_break_refer_to_its_result_by_step() -> None:
    result = resolve_sketch(_plate({"id": "round", "kind": "chamfer"}, {"id": "hole", "kind": "hole"},
                                   callouts=(_c("round.size", "1"), _c("hole.diameter", "Ø6"))))
    cut = result.steps[-1]["arguments"]
    assert cut["base_object"] == "$1" and cut["name"] == "MountPlate"


# --- what the resolver refuses ---------------------------------------------------------


def test_a_missing_dimension_is_asked_for_not_guessed() -> None:
    graph = _plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "5"),))
    graph["callouts"] = [c for c in graph["callouts"] if c["target"] != "base.width"]
    result = resolve_sketch(graph)
    assert not result.ok and result.steps == []
    assert ("base.width", "missing") in _issues(result)
    question = next(c for c in result.clarifications if c.target == "base.width").question
    assert "base.width" in question and question.endswith("?")


def test_under_constrained_patterns_are_asked_for() -> None:
    no_margin = resolve_sketch(_plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "5"),)))
    assert _issues(no_margin) == [("holes.edge_margin", "missing")]
    no_count = resolve_sketch({
        "base": {"kind": "flange"},
        "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle"}],
        "callouts": [_c("base.diameter", "80"), _c("base.thickness", "10"), _c("bolts.diameter", "8"),
                     _c("bolts.bolt_circle_diameter", "60")],
    })
    assert _issues(no_count) == [("bolts.count", "missing")]
    no_pcd = resolve_sketch({
        "base": {"kind": "flange"},
        "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 4}],
        "callouts": [_c("base.diameter", "80"), _c("base.thickness", "10"), _c("bolts.diameter", "8")],
    })
    assert _issues(no_pcd) == [("bolts.bolt_circle_diameter", "missing")]


def test_two_readings_of_one_dimension_that_disagree_are_a_conflict() -> None:
    result = resolve_sketch(_plate(callouts=(_c("base.length", "110"),)))
    assert not result.ok and _issues(result) == [("base.length", "conflict")]
    assert result.clarifications[0].readings == ("100", "110")
    agreeing = resolve_sketch(_plate(callouts=(_c("base.length", "100 mm"),)))
    assert agreeing.ok


def test_a_count_that_contradicts_the_pattern_is_a_conflict() -> None:
    result = resolve_sketch(_plate(_CORNER_HOLES, callouts=(_c("holes.diameter", "6x Ø5"), _c("holes.edge_margin", "8"))))
    assert _issues(result) == [("holes.count", "conflict")]


def test_low_confidence_is_confirmed_first_and_medium_is_used_with_a_note() -> None:
    low = _plate(callouts=())
    low["callouts"][2] = _c("base.thickness", "5", confidence="low")
    result = resolve_sketch(low)
    assert _issues(result) == [("base.thickness", "low_confidence")]
    medium = _plate()
    medium["callouts"][2] = _c("base.thickness", "5", confidence="medium")
    result = resolve_sketch(medium)
    assert result.ok and any("medium confidence" in n for n in result.notes)
    # A low reading next to a trusted one is set aside, not averaged.
    both = _plate(callouts=(_c("base.thickness", "8", confidence="low"),))
    result = resolve_sketch(both)
    assert result.ok and result.parameters["base.thickness"] == 5.0 and any("ignored" in n for n in result.notes)


@pytest.mark.parametrize(("margin", "diameter", "ok"), [
    ("8", "5", True),     # 5.5 mm of material between the hole and the edge
    ("5", "5", True),     # 2.5 mm: exactly half the hole, the minimum
    ("4", "5", False),    # 1.5 mm: less than half the hole
    ("2.5", "5", False),  # the hole touches the edge
    ("8", "M10", False),  # an 11 mm clearance hole leaves 2.5 mm; it needs 5.5
])
def test_edge_margin_violations_are_detected(margin: str, diameter: str, ok: bool) -> None:
    result = resolve_sketch(_plate(_CORNER_HOLES, callouts=(_c("holes.diameter", diameter),
                                                            _c("holes.edge_margin", margin))))
    assert result.ok is ok, result.clarifications
    if not ok:
        assert _issues(result) == [("holes.edge_margin", "violation")] and result.steps == []
        assert "edge" in result.clarifications[0].question


def test_a_fillet_shrinks_the_room_for_corner_holes() -> None:
    callouts = (_c("holes.diameter", "5"), _c("holes.edge_margin", "5.5"))
    assert resolve_sketch(_plate(_CORNER_HOLES, callouts=callouts)).ok
    rounded = resolve_sketch(_plate({"id": "round", "kind": "fillet"}, _CORNER_HOLES,
                                    callouts=(*callouts, _c("round.radius", "R2"))))
    assert _issues(rounded) == [("holes.edge_margin", "violation")]


def test_a_bolt_circle_that_hits_the_rim_or_the_bore_is_refused() -> None:
    def flange(pcd: str, bore: str = "30") -> Any:
        return resolve_sketch({
            "base": {"kind": "flange"},
            "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 4}],
            "callouts": [_c("base.diameter", "80"), _c("base.thickness", "10"), _c("base.bore_diameter", bore),
                         _c("bolts.diameter", "8"), _c("bolts.bolt_circle_diameter", pcd)],
        })
    assert flange("60").ok
    assert _issues(flange("74")) == [("bolts.position", "violation")]  # 41 mm reach past a 40 mm rim
    assert _issues(flange("40")) == [("bolts.position", "violation")]  # 16 mm from centre: into the bore
    assert _issues(flange("60", bore="78")) == [("base.bore_diameter", "violation")]


def test_overlapping_holes_are_refused() -> None:
    result = resolve_sketch(_plate({"id": "row", "kind": "hole", "pattern": "linear", "count": 3},
                                   callouts=(_c("row.diameter", "8"), _c("row.spacing", "10"))))
    assert _issues(result) == [("row.spacing", "violation")]


def test_a_thread_size_on_a_length_is_refused() -> None:
    graph = _plate()
    graph["callouts"][0] = _c("base.length", "M100")
    result = resolve_sketch(graph)
    assert _issues(result) == [("base.length", "violation")]


def test_a_feature_on_a_face_the_part_lacks_is_unsupported() -> None:
    result = resolve_sketch(_plate({"id": "side", "kind": "hole", "face": "front"}, callouts=(_c("side.diameter", "5"),)))
    assert _issues(result) == [("side.face", "unsupported")]


# --- the schema keeps the vision step out of the arithmetic ------------------------------


@pytest.mark.parametrize("smuggled", [
    {"features": [{"id": "h", "kind": "hole", "x": 8, "y": 8}]},                  # a coordinate
    {"features": [{"id": "h", "kind": "hole", "placement": [8, 8, 0]}]},          # a placement
    {"base": {"kind": "plate", "script": "import FreeCAD"}},                      # a script
    {"steps": [{"tool_id": "create_freecad_box"}]},                               # pre-made tool calls
    {"callouts": [{"target": "base.length", "text": "100", "value": 100.0}]},     # a pre-parsed number
    {"callouts": [{"target": "base.length", "text": "__import__('os')"}]},        # code as a callout
    {"callouts": [{"target": "base.length", "text": "100; x=5"}]},
    {"callouts": [{"target": "base.origin_x", "text": "8"}]},                     # a field the base lacks
    {"callouts": [{"target": "ghost.diameter", "text": "8"}]},                    # an unknown feature
    {"base": {"kind": "gearbox"}},                                                # an unknown body
])
def test_the_schema_forbids_anything_but_topology_relations_and_callout_text(smuggled: dict[str, Any]) -> None:
    graph = {"base": {"kind": "plate"}, "features": [], "callouts": [], **smuggled}
    with pytest.raises(ValidationError):
        SketchGraph.model_validate(graph)


def test_callout_text_is_parsed_by_code() -> None:
    assert parse_callout("4x Ø8 THRU") == {"count": 4, "symbol": "Ø", "number": 8.0, "unit": None}
    assert parse_callout("PCD 60")["number"] == 60.0
    assert parse_callout('1/4"') == {"count": None, "symbol": None, "number": 0.25, "unit": "in"}
    assert parse_callout("M4")["symbol"] == "M"
    assert parse_callout("about sixty") is None


def test_one_round_of_questions_covers_the_whole_sketch() -> None:
    """An unresolvable base still lets every feature ask its questions, so
    the user answers once, not once per layer."""
    graph = _plate(_CORNER_HOLES, {"id": "round", "kind": "fillet"}, callouts=(_c("holes.diameter", "M4"),))
    graph["callouts"] = [c for c in graph["callouts"] if c["target"] != "base.width"]
    result = resolve_sketch(graph)
    assert _issues(result) == [("base.width", "missing"), ("holes.edge_margin", "missing"), ("round.radius", "missing")]
    assert result.steps == []


# --- RC2: "t = N" thickness shorthand -------------------------------------------------


@pytest.mark.parametrize(("text", "number", "unit"), [
    ("t = 5", 5.0, None), ("t=10", 10.0, None), ("t = 5 mm", 5.0, "mm"), ("T=2.5mm", 2.5, "mm"), ("THK 3", 3.0, None),
])
def test_thickness_shorthand_parses_as_a_thickness(text: str, number: float, unit: str | None) -> None:
    assert parse_callout(text) == {"count": None, "symbol": "T", "number": number, "unit": unit}


@pytest.mark.parametrize("text", ["t5", "tea", "T = ", "t = five", "thickness 5"])
def test_text_that_only_resembles_a_thickness_is_still_refused(text: str) -> None:
    assert parse_callout(text) is None


def test_a_thickness_callout_sets_the_plate_thickness() -> None:
    graph = _plate()
    graph["callouts"][2] = _c("base.thickness", "t = 6 mm")
    result = resolve_sketch(graph)
    assert result.ok and result.parameters["base.thickness"] == 6.0


def test_a_thickness_callout_on_a_length_is_asked_about_not_used() -> None:
    graph = _plate()
    graph["callouts"][0] = _c("base.length", "t = 5")
    result = resolve_sketch(graph)
    assert not result.ok
    assert ("base.length", "violation") in _issues(result)
    assert "base.length" not in result.parameters
