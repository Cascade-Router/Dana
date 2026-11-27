"""Phase 13, failure pattern 1 from the live baseline: turns ended with 2-4
separate solids (uncut countersink cylinders on a plate, stray helper
primitives) and the reply never said so; and re-using a consumed name left
a new helper loose.

* The wrap-up guard (dana.api.server, ``_loose_solids_report``) sends a
  final reply back while the session holds several solids nobody asked
  for, naming each with its type and box; it lets several bodies through
  when the user asked for them (or assembled/mated them), or when the
  model, told about them, says they are meant to be separate.
* The stale-target guard (react_dispatch ``_reject_lossy_references``)
  refuses the boolean references a silent redirect would get wrong, naming
  the current solid; the useful redirect of a superseded base stays.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from eval_harness import Run, Scenario, ScriptedModel, Step, install, run_scenario  # noqa: E402

from dana.plugins.freecad.call_log import CadCallRecord, final_solids, has_assembly, loose_solids  # noqa: E402


class _Recording(ScriptedModel):
    """The scripted model, keeping every message list it was sent."""

    def __init__(self, run: Run) -> None:
        super().__init__(run)
        self.seen: list[list[dict[str, Any]]] = []

    def complete_with_tool_calls(self, messages: Any, **kwargs: Any) -> dict:
        self.seen.append(list(messages or []))
        return super().complete_with_tool_calls(messages, **kwargs)


@pytest.fixture
def run_ref(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    import eval_harness

    ref: list[Run] = []
    install(monkeypatch.setattr, monkeypatch.setenv, ref)
    monkeypatch.setattr(eval_harness, "ScriptedModel", _Recording)  # run_scenario builds this one
    return ref


def _play(scenario: Scenario, run_ref: list[Run]) -> tuple[Run, _Recording]:
    run = run_scenario(scenario, run_ref)
    assert run.error is None, run.error
    return run, run.model


def _scenario(prompt: str, tasks: list[tuple[str, str]], steps: list[Step], reply: str, **kw: Any) -> Scenario:
    return Scenario(
        key="guard", title="guard", prompt=prompt,
        tasks=[{"description": d, "expected_tools": [t]} for d, t in tasks],
        steps=steps, reply=reply, checks=lambda _run: [], **kw,
    )


def _validations(model: _Recording) -> list[str]:
    """The guard's messages. Histories are pruned as a turn grows, so this
    takes the largest set any one history the model was sent contains."""
    found = [
        [m["content"] for m in msgs if m.get("role") == "system" and "VALIDATION FAILED" in str(m.get("content"))]
        for msgs in model.seen
    ]
    return max(found, key=len, default=[])


_PLATE = Step("create_freecad_box", {"name": "Plate", "length": 70, "width": 30, "height": 6})
_HOLE = Step("create_freecad_feature_on_face", {"object_name": "Plate", "face": "top", "shape": "circle", "u": -25,
                                                "v": 0, "extent": 6, "operation": "cut", "radius": 2.25, "name": "Holed"})
# What the live model built: a countersink as a cylinder sitting in the
# plate's top, never cut.
_COUNTERSINK = Step("create_freecad_cylinder", {"name": "Countersink", "radius": 4.5, "height": 2.25,
                                                "placement_x": 10, "placement_y": 15, "placement_z": 3.75})


def test_an_uncut_countersink_is_sent_back_and_then_cut(run_ref: list[Run]) -> None:
    scenario = _scenario(
        "A 70 x 30 x 6 mm plate with a countersunk 4.5 mm hole.",
        [("Create the plate", "create_freecad_box"), ("Drill the hole", "create_freecad_feature_on_face"),
         ("Make the countersink cutter", "create_freecad_cylinder")],
        [_PLATE, _HOLE, _COUNTERSINK],
        "The plate is done.",
        # Played after the guard's nudge (the scripted model moves to its
        # next script once it has replied).
        turn2_steps=[Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Holed",
                                                      "tool_object": "Countersink", "name": "Bracket"})],
        turn2_reply="The countersink is now cut into the plate.",
    )
    run, model = _play(scenario, run_ref)
    [validation] = _validations(model)
    assert "2 separate solids" in validation
    assert "'Holed' (Part::Cut, 70×30×6 from (0, 0, 0) to (70, 30, 6))" in validation
    assert "'Countersink' (Part::Cylinder, 9×9×2.25 from (5.5, 10.5, 3.75) to (14.5, 19.5, 6))" in validation
    assert ("perform_freecad_boolean", "success") in [(e["tool_id"], e["status"]) for e in run.tool_events]
    # Exactly one validation, then the reply was accepted: one solid left.
    assert run.final_reply == "The countersink is now cut into the plate."


def test_a_stray_helper_box_is_reported_when_the_model_will_not_fix_it(run_ref: list[Run]) -> None:
    scenario = _scenario(
        "A 70 x 30 x 6 mm plate.",
        [("Create the plate", "create_freecad_box"), ("Make a helper", "create_freecad_box")],
        [_PLATE, Step("create_freecad_box", {"name": "Helper", "length": 5, "width": 5, "height": 5,
                                             "placement_x": 100})],
        "The plate is done.",
    )
    run, model = _play(scenario, run_ref)
    assert len(_validations(model)) == 2  # nudged twice, then let through
    assert "'Helper' (Part::Box, 5×5×5 from (100, 0, 0) to (105, 5, 5))" in _validations(model)[0]
    assert run.final_reply.startswith("The plate is done.\n\nNote: the CAD session still holds 2 separate solids")
    assert "'Plate'" in run.final_reply and "'Helper'" in run.final_reply


def test_separate_parts_on_request_pass_untouched(run_ref: list[Run]) -> None:
    scenario = _scenario(
        "Make two separate parts: a 10 mm cube and a 4 mm radius rod.",
        [("Create the cube", "create_freecad_box"), ("Create the rod", "create_freecad_cylinder")],
        [Step("create_freecad_box", {"name": "Cube", "length": 10, "width": 10, "height": 10}),
         Step("create_freecad_cylinder", {"name": "Rod", "radius": 4, "height": 20, "placement_x": 30})],
        "Both parts are built.",
    )
    run, model = _play(scenario, run_ref)
    assert _validations(model) == [] and run.final_reply == "Both parts are built."


def test_told_about_them_the_model_may_keep_bodies_separate(run_ref: list[Run]) -> None:
    scenario = _scenario(
        "A 10 mm cube and a 4 mm radius rod.",
        [("Create the cube", "create_freecad_box"), ("Create the rod", "create_freecad_cylinder")],
        [Step("create_freecad_box", {"name": "Cube", "length": 10, "width": 10, "height": 10}),
         Step("create_freecad_cylinder", {"name": "Rod", "radius": 4, "height": 20, "placement_x": 30})],
        "Both are built.",
        # A second script is only played when it has a call: a measurement.
        turn2_steps=[Step("query_topology", {"part_name": "Rod"})],
        turn2_reply="The cube and the rod are two separate parts, as you asked.",
    )
    run, model = _play(scenario, run_ref)
    assert len(_validations(model)) == 1
    assert run.final_reply == "The cube and the rod are two separate parts, as you asked."


# --- the solid accounting itself -------------------------------------------------------


def _rec(tool_id: str, ok: bool = True, **result: Any) -> CadCallRecord:
    return CadCallRecord(tool_id=tool_id, arguments=result.pop("args", {}), ok=ok, result=result)


def test_loose_solids_and_assembly_intent() -> None:
    records = [
        _rec("create_freecad_box", name="Plate", type="Part::Box", bounding_box=[0, 0, 0, 10, 10, 2]),
        _rec("create_freecad_cylinder", name="Pin", type="Part::Cylinder", bounding_box=[4, 4, 2, 6, 6, 8]),
        _rec("perform_freecad_edge_operation", name="Fillet", type="Part::Fillet", bounding_box=[0, 0, 0, 10, 10, 2],
             args={"target_object": "Plate", "operation": "fillet", "value": 0.5}),
    ]
    assert loose_solids(records) == [
        {"name": "Pin", "type": "Part::Cylinder", "bounding_box": [4, 4, 2, 6, 6, 8], "solids": 1},
        {"name": "Fillet", "type": "Part::Fillet", "bounding_box": [0, 0, 0, 10, 10, 2], "solids": 1},
    ]
    assert set(final_solids(records)) == {"Pin", "Fillet"} and not has_assembly(records)
    assert has_assembly([*records, _rec("create_assembly_mate", name="Mate")])


def test_a_pattern_replaces_its_source() -> None:
    """The Kobayashi checkerboard: one tile, then an 8 x 8 compound of it."""
    records = [
        _rec("create_freecad_box", name="Tile", type="Part::Box", bounding_box=[0, 0, 0, 10, 10, 2]),
        _rec("batch_pattern_array", name="Board", type="Part::Compound", bounding_box=[0, 0, 0, 80, 80, 2],
             args={"source_object": "Tile", "pattern_type": "grid", "count_x": 8, "count_y": 8}),
    ]
    assert [s["name"] for s in loose_solids(records)] == ["Board"]


# --- the stale-target guard -------------------------------------------------------------


@pytest.fixture
def dag() -> dict[str, Any]:
    from dana.core import react_dispatch as rd
    from dana.session_context import set_session_id

    set_session_id("lossy-reference-test")
    graph = rd.get_topology_dag()
    graph["nodes"].clear()
    graph["edges"].clear()
    for name in ("Plate", "HoleA", "Cut1", "HoleB", "Cut2"):
        graph["nodes"][name] = {"id": name, "label": name, "type": "geometry"}
    graph["edges"] += [{"source": "Plate", "target": "Cut1"}, {"source": "HoleA", "target": "Cut1"},
                       {"source": "Cut1", "target": "Cut2"}, {"source": "HoleB", "target": "Cut2"}]
    return graph


def _redirect(tool_id: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None]:
    from dana.core import react_dispatch as rd

    return rd._apply_topology_redirects(tool_id, args)


def test_a_superseded_base_still_redirects_to_the_current_solid(dag: dict[str, Any]) -> None:
    dag["nodes"]["Slot"] = {"id": "Slot", "label": "Slot", "type": "geometry"}
    args, inputs, warning = _redirect("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate",
                                                                  "tool_object": "Slot", "name": "Cut3"})
    assert args["base_object"] == "Cut2" and inputs == ["Cut2", "Slot"]
    assert "from 'Plate' to 'Cut2'" in (warning or "")


def test_reusing_a_consumed_name_is_refused_with_the_current_solid(dag: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError, match=r"the name 'HoleB' .*now part of 'Cut2'.*new name"):
        _redirect("create_freecad_cylinder", {"name": "HoleB", "radius": 2, "height": 6})


def test_cutting_with_an_already_used_tool_is_refused(dag: dict[str, Any]) -> None:
    dag["nodes"]["Other"] = {"id": "Other", "label": "Other", "type": "geometry"}
    with pytest.raises(RuntimeError, match=r"tool_object 'HoleA' resolves to 'Cut2', the current solid.*already combined"):
        _redirect("perform_freecad_boolean", {"operation": "cut", "base_object": "Other", "tool_object": "HoleA"})


def test_combining_the_current_solid_with_itself_is_refused(dag: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError, match=r"resolve to the current solid 'Cut2'"):
        _redirect("perform_freecad_boolean", {"operation": "union", "objects": ["Plate", "Cut1", "Cut2"]})


def test_the_refusal_reaches_the_model_verbatim(run_ref: list[Run]) -> None:
    """The live baseline's stray 'hole_right': a helper re-created under a
    name an earlier cut consumed. Refused, naming the current solid."""
    scenario = _scenario(
        "A 40 x 40 x 10 mm block with two 6 mm holes.",
        [("Create the block", "create_freecad_box"), ("Create hole cutter", "create_freecad_cylinder"),
         ("Cut the hole", "perform_freecad_boolean"), ("Create second cutter", "create_freecad_cylinder"),
         ("Cut the second hole", "perform_freecad_boolean")],
        [Step("create_freecad_box", {"name": "Block", "length": 40, "width": 40, "height": 10}),
         Step("create_freecad_cylinder", {"name": "Hole", "radius": 3, "height": 12, "placement_x": 10,
                                          "placement_y": 20, "placement_z": -1}),
         Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Block", "tool_object": "Hole",
                                          "name": "Bored"}),
         Step("create_freecad_cylinder", {"name": "Hole", "radius": 3, "height": 12, "placement_x": 30,
                                          "placement_y": 20, "placement_z": -1}, expect_error=True),
         Step("create_freecad_cylinder", {"name": "Hole2", "radius": 3, "height": 12, "placement_x": 30,
                                          "placement_y": 20, "placement_z": -1}),
         Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Bored", "tool_object": "Hole2",
                                          "name": "Block2"})],
        "The block has both holes.",
    )
    run, model = _play(scenario, run_ref)
    refused = [e for e in run.tool_events if e["status"] != "success" and e["tool_id"].startswith(("create_", "perform_"))]
    assert [e["tool_id"] for e in refused] == ["create_freecad_cylinder"]
    reason = (refused[0].get("output") or {}).get("reason", "")
    assert "the name 'Hole' belongs to an object already used up" in reason and "now part of 'Bored'" in reason
    assert _validations(model) == [] and run.final_reply == "The block has both holes."
