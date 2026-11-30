"""RC3: why local qwen2.5vl sketch reads failed, and the deterministic fixes.

The graphs below are verbatim from the RC3 diagnostic re-run of
``sketch_eval --live --local-only --vision-model qwen2.5vl:latest`` (RC2
failed the same three ways):

* plate_m4 -- accepted, then not built: four corner holes read as a
  ``linear`` row with no spacing (the prompt named each pattern's fields but
  never said what it looks like; its one worked example was a linear row).
* l_bracket -- refused twice: ``hole2.spacing`` on a ``single`` hole; the
  hint listed allowed targets but not that spacing needs pattern "linear".
* flange_pcd60 -- refused twice: a bare ``"6x"`` callout on ``holes.count``
  (the hint only said "text is only the printed dimension"), and ``Ø80``
  on ``base.length`` of a "plate", which the schema let through.

Every fix is advice in the repair prompt or a stricter schema check: no
number is supplied, guessed or remapped, and the graph is validated again.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dana.plugins.vision import image_analysis as ia
from dana.plugins.vision.sketch_constraints import PROBLEM_SEPARATOR, SketchGraph
from dana.plugins.vision.sketch_resolver import resolve_sketch


def _errors(data: dict) -> str:
    with pytest.raises(ValidationError) as exc:
        SketchGraph.model_validate(data)
    return ia._schema_errors(exc.value, data)


def _c(target: str, text: str) -> dict:
    return {"target": target, "text": text, "confidence": "high"}


L_BRACKET = {
    "base": {"kind": "l_bracket", "name": "Bracket"},
    "features": [{"id": "hole1", "kind": "hole", "pattern": "single", "face": "upright"},
                 {"id": "hole2", "kind": "hole", "pattern": "single", "face": "upright"}],
    "callouts": [_c("base.length", "60"), _c("base.width", "40"), _c("base.height", "50"), _c("base.thickness", "t = 5"),
                 _c("hole1.diameter", "Ø10"), _c("hole2.diameter", "Ø5"), _c("hole2.spacing", "20")],
}
FLANGE = {
    "base": {"kind": "plate", "name": "Plate"},
    "features": [{"id": "holes", "kind": "hole", "pattern": "bolt_circle", "count": 6, "face": "front"}],
    "callouts": [_c("base.length", "Ø80"), _c("base.width", "Ø80"), _c("base.thickness", "t = 10"),
                 _c("holes.diameter", "Ø8"), _c("holes.count", "6x")],
}


def test_the_prompt_says_what_each_pattern_looks_like() -> None:
    guide = ia._field_guide()
    assert "symmetric_4_corner = four, one near each corner, placed by edge_margin" in guide
    assert "linear = a straight row, placed by spacing" in guide
    assert "bolt_circle = evenly spaced on a circle, placed by bolt_circle_diameter (PCD)" in guide


def test_a_field_on_the_wrong_pattern_names_the_pattern_that_has_it() -> None:
    text = _errors(L_BRACKET)
    assert "callout '20' targets 'hole2.spacing'" in text
    assert 'spacing belongs to pattern "linear": set hole2\'s "pattern": "linear" and its "count"' in text


def test_pcd_notation_names_the_exact_corrected_callout() -> None:
    """RC2's flange: 'PCD 60' on holes.spacing."""
    data = {**FLANGE, "base": {"kind": "flange", "name": "Flange"},
            "callouts": [_c("base.diameter", "Ø80"), _c("base.thickness", "10"), _c("holes.diameter", "6x Ø8"),
                         _c("holes.spacing", "PCD 60")]}
    text = _errors(data)
    assert ('"PCD 60" is a bolt-circle diameter: {"target": "holes.bolt_circle_diameter", "text": "PCD 60"}, '
            'with holes\'s "pattern": "bolt_circle" and its "count"') in text


def test_a_bare_count_is_sent_to_the_features_count() -> None:
    text = _errors(FLANGE)
    assert "callouts.4.text" in text
    assert '"6x" is a count, not a dimension: put it in the feature\'s "count" and leave this callout out' in text
    assert "Ø8" not in text.split('"6x" is a count')[1]  # the hint hands over no number from the drawing


def test_a_diameter_on_a_length_is_refused_and_a_round_base_suggested() -> None:
    data = {**FLANGE, "callouts": FLANGE["callouts"][:4]}  # without the bare count, the targets are checked
    text = _errors(data)
    assert "callout 'Ø80' targets 'base.length'; it is a diameter, and length is a length" in text
    assert 'a round base is kind "flange" or "spacer" (base.diameter)' in text


def test_every_wrong_target_is_reported_in_one_pass() -> None:
    data = {**L_BRACKET, "callouts": [*L_BRACKET["callouts"], _c("hole1.spacing", "30"), _c("nope.diameter", "Ø3")]}
    with pytest.raises(ValidationError) as exc:
        SketchGraph.model_validate(data)
    problems = str(exc.value.errors()[0]["msg"]).split(PROBLEM_SEPARATOR)
    assert len(problems) == 3
    lines = ia._schema_errors(exc.value, data).splitlines()
    assert len(lines) == 3 and any("hole1" in line and '"pattern": "linear"' in line for line in lines)


def test_the_accepted_misread_still_asks_rather_than_guesses() -> None:
    """The plate_m4 read: valid, so accepted; the resolver must not invent a spacing."""
    graph = SketchGraph.model_validate({
        "base": {"kind": "plate", "name": "Plate"},
        "features": [{"id": "holes", "kind": "hole", "pattern": "linear", "count": 4, "face": "top"}],
        "callouts": [_c("base.length", "100"), _c("base.width", "60"), _c("base.thickness", "t = 5"),
                     _c("holes.diameter", "4x M4")],
    })
    resolution = resolve_sketch(graph)
    assert not resolution.ok and not resolution.steps
    assert [c.target for c in resolution.clarifications] == ["holes.spacing"]


def test_the_worked_example_still_validates() -> None:
    import json

    SketchGraph.model_validate(json.loads(ia._GRAPH_EXAMPLE))
