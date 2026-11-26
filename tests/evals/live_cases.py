"""The live-model benchmark: 12 cases in three tiers, run by
``scripts/live_check.py`` against a real model and scored by
``live_harness.geometry_checks`` and ``export_checks``.

* Tier 1, baseline parts: one prompt, a few features.
* Tier 2, multi-feature engineering parts: shells, standoffs, slots,
  countersinks, cross-drilled channels, dressed edges.
* Tier 3, multi-turn revisions: a valid part, then 1-2 realistic edits; each
  turn re-checks the edited dimensions *and* what the edit had to leave
  alone (wall symmetry, fillets, a pocket, through-holes).

Every number below is worked out by hand from the prompt. Volumes are
exact-circle values; the ranges allow for the mock engine's 32-gon circles
(0.64 % less area) and, where a prompt asks for a fillet or chamfer, the
material a real kernel removes (the mock leaves edges sharp). Extents are
compared sorted, so a part may be laid out along any axis; probes are in
bounding-box fractions, so they use only the symmetric or face-defined
directions a prompt fixes (open top = +Z, "front" = Dana's -Y face).

Each case's ``reference`` is a correct solution as tool calls: played by
the scripted model offline (``tests/evals/test_live_harness.py``), it must
pass every check, so no assertion here is unsatisfiable.
"""

from __future__ import annotations

import math
from typing import Any

from eval_harness import Step
from live_harness import Expect, Feature, Holes, LiveCase, LiveTurn, Probe, around

PI = math.pi


def _face_cut(base: str, name: str, face: str, u: float, v: float, extent: float, *, radius: float | None = None,
              width: float | None = None, length: float | None = None,
              countersink_diameter: float | None = None) -> Step:
    args: dict[str, Any] = {"object_name": base, "face": face, "u": u, "v": v, "extent": extent, "operation": "cut",
                            "name": name}
    if radius is not None:
        args.update(shape="circle", radius=radius)
        if countersink_diameter is not None:
            args["countersink_diameter"] = countersink_diameter
    else:
        args.update(shape="rectangle", width=width, length=length)
    return Step("create_freecad_feature_on_face", args)


def _task(description: str, *tools: str) -> dict[str, Any]:
    return {"description": description, "expected_tools": list(tools)}


def _override(changes: dict[str, float]) -> dict[str, Any]:
    """``update_cad_parameters`` by label (``Plate.length``, ``Plate top
    feature.u``), which the server resolves like an id. The prompt's state
    block lists only the parameters that fit its 200 tokens; an unknown
    key's error lists every label and id."""
    return {"overrides": dict(changes)}


def _walls(t: float, *, top_open: bool = True) -> tuple[Probe, ...]:
    """Material just inside each wall of thickness ``t`` (and the floor),
    nothing just past it: catches a wall thickened on one side only."""
    inside, past = t - 0.5, t + 0.5
    probes = [
        Probe("cavity is empty", (0.5, 0.5, 0.6), solid=False),
        # Off-centre: Tier 3's last turn drills the floor's centre.
        Probe("floor", (0.25, 0.5, 0.0), (0, 0, inside)),
        Probe("above the floor", (0.25, 0.5, 0.0), (0, 0, past), solid=False),
    ]
    for label, at, sign in (("-x", (0.0, 0.5, 0.6), (1, 0, 0)), ("+x", (1.0, 0.5, 0.6), (-1, 0, 0)),
                            ("-y", (0.5, 0.0, 0.6), (0, 1, 0)), ("+y", (0.5, 1.0, 0.6), (0, -1, 0))):
        probes.append(Probe(f"{label} wall", at, tuple(s * inside for s in sign)))
        probes.append(Probe(f"inside the {label} wall", at, tuple(s * past for s in sign), solid=False))
    return tuple(probes)


# --- Tier 1: baseline parts --------------------------------------------------------------

_PLATE_HOLES = [(-42, -22), (42, -22), (42, 22), (-42, 22)]

T1_MOUNTING_PLATE = LiveCase(
    id="t1_mounting_plate",
    tier=1,
    title="Mounting plate, 4-hole bolt pattern",
    turns=(LiveTurn(
        prompt=("Make a 100 x 60 x 5 mm mounting plate with four 5 mm diameter through-holes, "
                "each 8 mm in from both edges at a corner (an 84 x 44 mm bolt pattern)."),
        expect=Expect(
            extents=(100, 60, 5),
            volume=around(100 * 60 * 5 - 4 * PI * 2.5**2 * 5, 1.0),
            through_holes=4,
            holes=(Holes(count=4, diameters={5.0: 4}, span=(84, 44)),),
        ),
        reference=[
            Step("create_freecad_box", {"name": "Plate", "length": 100, "width": 60, "height": 5}),
            *(_face_cut("Plate" if i == 1 else f"Hole{i - 1}", f"Hole{i}", "top", u, v, 5, radius=2.5)
              for i, (u, v) in enumerate(_PLATE_HOLES, start=1)),
        ],
        reference_reply="The plate has four 5 mm holes on an 84 x 44 mm pattern.",
    ),),
    reference_tasks=[_task("Create the plate", "create_freecad_box"),
                     *(_task(f"Cut hole {i}", "create_freecad_feature_on_face") for i in range(1, 5))],
)

T1_L_BRACKET = LiveCase(
    id="t1_l_bracket_gusset",
    tier=1,
    title="L-bracket with a gusset",
    turns=(LiveTurn(
        prompt=("Make an L-bracket from 5 mm thick plate, 30 mm wide: one leg 60 mm long and the other 40 mm "
                "(outside dimensions), at 90 degrees, with one 5 mm thick triangular gusset with 20 mm legs "
                "filling the inside corner. It must be a single solid."),
        # Legs: 60·5·30 + (40-5)·5·30 = 14,250; gusset ½·20·20·5 = 1,000.
        expect=Expect(
            extents=(60, 40, 30),
            volume=around(14250 + 1000, 1.0),
            through_holes=0,
        ),
        reference=[
            Step("create_freecad_box", {"name": "LegA", "length": 60, "width": 5, "height": 30}),
            Step("create_freecad_box", {"name": "LegB", "length": 5, "width": 40, "height": 30}),
            Step("create_freecad_sketch_extrude", {"name": "Gusset", "start": [5, 5], "height": 5, "segments": [
                {"type": "line", "to": [25, 5]}, {"type": "line", "to": [5, 25]}, {"type": "line", "to": [5, 5]}]}),
            Step("perform_freecad_boolean", {"operation": "union", "objects": ["LegA", "LegB", "Gusset"],
                                             "name": "Bracket"}),
        ],
        reference_reply="The L-bracket and its gusset are one solid.",
    ),),
    reference_tasks=[_task("Create the long leg", "create_freecad_box"),
                     _task("Create the short leg", "create_freecad_box"),
                     _task("Create the gusset", "create_freecad_sketch_extrude"),
                     _task("Fuse legs and gusset", "perform_freecad_boolean")],
)

T1_FLANGED_SPACER = LiveCase(
    id="t1_flanged_spacer",
    tier=1,
    title="Flanged spacer",
    turns=(LiveTurn(
        prompt=("Make a flanged spacer, 35 mm long overall: a 20 mm diameter tube with a 40 mm diameter, "
                "5 mm thick flange at one end, and an 8.5 mm bore through its whole length."),
        # π(20²·5 + 10²·30 - 4.25²·35)
        expect=Expect(
            extents=(40, 40, 35),
            volume=around(PI * (400 * 5 + 100 * 30 - 4.25**2 * 35), 1.2),
            through_holes=1,
            holes=(Holes(count=1, diameters={8.5: 1}, axis="thin", at=0.6),),
        ),
        reference=[
            Step("create_freecad_cylinder", {"name": "Flange", "radius": 20, "height": 5}),
            Step("create_freecad_cylinder", {"name": "Tube", "radius": 10, "height": 35}),
            Step("create_freecad_cylinder", {"name": "Bore", "radius": 4.25, "height": 45, "placement_z": -5}),
            Step("perform_freecad_boolean", {"operation": "union", "base_object": "Flange", "tool_object": "Tube",
                                             "name": "Body"}),
            Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Body", "tool_object": "Bore",
                                             "name": "Spacer"}),
        ],
        reference_reply="The flanged spacer is 35 mm long with an 8.5 mm bore.",
    ),),
    reference_tasks=[_task("Create the flange", "create_freecad_cylinder"),
                     _task("Create the tube", "create_freecad_cylinder"),
                     _task("Create the bore", "create_freecad_cylinder"),
                     _task("Fuse flange and tube", "perform_freecad_boolean"),
                     _task("Cut the bore", "perform_freecad_boolean")],
)

T1_SHAFT_COLLAR = LiveCase(
    id="t1_shaft_collar",
    tier=1,
    title="Shaft collar with radial clamp hole",
    turns=(LiveTurn(
        prompt=("Make a shaft collar: 30 mm outside diameter, 12 mm bore, 10 mm long, with a 3.3 mm "
                "diameter radial hole (for an M4 set screw) drilled from the outside into the bore, "
                "halfway along its length."),
        # π(15² - 6²)·10 less the radial hole ≈ π·1.65²·9.
        expect=Expect(
            extents=(30, 30, 10),
            volume=around(PI * (225 - 36) * 10 - PI * 1.65**2 * 9, 1.5),
            through_holes=2,
            holes=(Holes(count=1, diameters={12.0: 1}, axis="thin", at=0.15),),
        ),
        reference=[
            Step("create_freecad_cylinder", {"name": "Ring", "radius": 15, "height": 10}),
            Step("create_freecad_cylinder", {"name": "Bore", "radius": 6, "height": 20, "placement_z": -5}),
            Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Ring", "tool_object": "Bore",
                                             "name": "Collar"}),
            _face_cut("Collar", "SetScrew", "right", 0, 0, 10, radius=1.65),
        ],
        reference_reply="The collar has a 12 mm bore and a 3.3 mm radial set-screw hole.",
    ),),
    reference_tasks=[_task("Create the ring", "create_freecad_cylinder"),
                     _task("Create the bore", "create_freecad_cylinder"),
                     _task("Cut the bore", "perform_freecad_boolean"),
                     _task("Drill the set-screw hole", "create_freecad_feature_on_face")],
)

# --- Tier 2: multi-feature engineering parts ------------------------------------------------

_STANDOFFS = [(8, 8), (72, 8), (72, 52), (8, 52)]

T2_ENCLOSURE = LiveCase(
    id="t2_enclosure",
    tier=2,
    title="Electronics enclosure: standoffs, lip, side cutout",
    turns=(LiveTurn(
        prompt=("Make an electronics enclosure base as one solid: an open-top box 80 x 60 x 30 mm outside with "
                "2 mm walls and a 2 mm floor; four 6 mm diameter standoffs, 10 mm tall, standing on the floor "
                "with their centres 6 mm from the inner walls at each corner; a lip 1 mm thick and 3 mm tall "
                "rising from the inner half of the wall top (overall height 33 mm); and a 12 x 8 mm "
                "rectangular cutout through the middle of one of the 60 mm side walls."),
        # Shell 80·60·30 - 76·56·28 = 24,832; lip (78·58 - 76·56)·3 = 804;
        # standoffs 4·π·3²·10; cutout 2·12·8 = 192.
        expect=Expect(
            extents=(80, 60, 33),
            volume=around(24832 + 804 + 4 * PI * 9 * 10 - 192, 1.0),
            through_holes=1,
            probes=(
                Probe("cavity is empty", (0.5, 0.5, 0.5), solid=False),
                Probe("floor", (0.5, 0.5, 0.0), (0, 0, 1)),
                *(Probe(f"standoff {i}", (fx, fy, 0.0), (8 * (1 - 2 * fx), 8 * (1 - 2 * fy), 6))
                  for i, (fx, fy) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)], start=1)),
                Probe("lip on the inner half of the wall", (0.0, 0.5, 1.0), (1.5, 0, -1.5)),
                Probe("no lip on the outer half", (0.0, 0.5, 1.0), (0.5, 0, -1.5), solid=False),
            ),
        ),
        reference=[
            Step("create_freecad_box", {"name": "Outer", "length": 80, "width": 60, "height": 30}),
            Step("create_freecad_box", {"name": "Cavity", "length": 76, "width": 56, "height": 30,
                                        "placement_x": 2, "placement_y": 2, "placement_z": 2}),
            Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Outer", "tool_object": "Cavity",
                                             "name": "Shell"}),
            Step("create_freecad_box", {"name": "LipOuter", "length": 78, "width": 58, "height": 4,
                                        "placement_x": 1, "placement_y": 1, "placement_z": 29}),
            Step("create_freecad_box", {"name": "LipInner", "length": 76, "width": 56, "height": 6,
                                        "placement_x": 2, "placement_y": 2, "placement_z": 28}),
            Step("perform_freecad_boolean", {"operation": "cut", "base_object": "LipOuter",
                                             "tool_object": "LipInner", "name": "Lip"}),
            *(Step("create_freecad_cylinder", {"name": f"Standoff{i}", "radius": 3, "height": 11,
                                               "placement_x": x, "placement_y": y, "placement_z": 1})
              for i, (x, y) in enumerate(_STANDOFFS, start=1)),
            Step("perform_freecad_boolean", {"operation": "union", "name": "Base", "objects": [
                "Shell", "Lip", "Standoff1", "Standoff2", "Standoff3", "Standoff4"]}),
            Step("create_freecad_box", {"name": "Window", "length": 6, "width": 12, "height": 8,
                                        "placement_x": -2, "placement_y": 24, "placement_z": 12}),
            Step("perform_freecad_boolean", {"operation": "cut", "base_object": "Base", "tool_object": "Window",
                                             "name": "Enclosure"}),
        ],
        reference_reply="The enclosure base has its standoffs, lip and side cutout.",
    ),),
    reference_tasks=[
        _task("Create the outer block", "create_freecad_box"),
        _task("Create the cavity", "create_freecad_box"),
        _task("Hollow the shell", "perform_freecad_boolean"),
        _task("Create the lip's outer block", "create_freecad_box"),
        _task("Create the lip's inner block", "create_freecad_box"),
        _task("Cut the lip ring", "perform_freecad_boolean"),
        *(_task(f"Create standoff {i}", "create_freecad_cylinder") for i in range(1, 5)),
        _task("Fuse shell, lip and standoffs", "perform_freecad_boolean"),
        _task("Create the cutout block", "create_freecad_box"),
        _task("Cut the side cutout", "perform_freecad_boolean"),
    ],
)

T2_SENSOR_BRACKET = LiveCase(
    id="t2_sensor_bracket",
    tier=2,
    title="Sensor bracket: countersunk holes and a slot",
    turns=(LiveTurn(
        prompt=("Make a sensor mounting bracket: a 70 x 30 x 6 mm plate with two 4.5 mm through-holes on its "
                "long centre line, 10 mm from each end, countersunk 90 degrees to 9 mm diameter on the top "
                "face, and a 20 x 6 mm rectangular through-slot in the middle, its long side along the "
                "plate's length."),
        # 70·30·6 - 2·π·2.25²·6 - 20·6·6; each countersink removes ≤ 47.7 more.
        expect=Expect(
            extents=(70, 30, 6),
            volume=(0.99 * (12600 - 2 * PI * 2.25**2 * 6 - 720 - 2 * 47.7), 1.01 * (12600 - 2 * PI * 2.25**2 * 6 - 720)),
            through_holes=3,
            holes=(Holes(count=3, span=(50, 0)),),
            # Either route: a chamfer on the hole edges, or (since Phase 13) the face
            # feature's own 90° countersink_diameter.
            # On real FreeCAD a countersink must also exist as conical faces.
            features=(Feature("countersink", "perform_freecad_edge_operation", {"operation": "chamfer"},
                              brep_surface="Cone",
                              alternatives=(Feature("countersink", "create_freecad_feature_on_face", {"operation": "cut"},
                                                    has_args=("countersink_diameter",), brep_surface="Cone"),)),),
        ),
        # Phase 15: this reference used to chamfer EVERY edge of the part by
        # 2.25 mm. The mock does not model chamfers, so the volume passed;
        # real FreeCAD removed ~1,300 mm3 more and failed it. The real
        # countersinks are the face feature's own countersink_diameter.
        reference=[
            Step("create_freecad_box", {"name": "Plate", "length": 70, "width": 30, "height": 6}),
            _face_cut("Plate", "HoleA", "top", -25, 0, 6, radius=2.25, countersink_diameter=9),
            _face_cut("HoleA", "HoleB", "top", 25, 0, 6, radius=2.25, countersink_diameter=9),
            _face_cut("HoleB", "Slot", "top", 0, 0, 6, width=20, length=6),
        ],
        reference_reply="The bracket has two countersunk 4.5 mm holes and a 20 x 6 mm slot.",
    ),),
    reference_tasks=[_task("Create the plate", "create_freecad_box"),
                     _task("Drill and countersink hole A", "create_freecad_feature_on_face"),
                     _task("Drill and countersink hole B", "create_freecad_feature_on_face"),
                     _task("Cut the slot", "create_freecad_feature_on_face")],
)

T2_CABLE_CLAMP = LiveCase(
    id="t2_cable_clamp",
    tier=2,
    title="Cable-routing clamp: channel, mounting holes, fillets",
    turns=(LiveTurn(
        prompt=("Make a cable-routing clamp block, 50 x 20 x 15 mm (15 mm tall): a 10 mm diameter cable channel "
                "straight through the 20 mm width, centred along the 50 mm length with its axis 7.5 mm above the "
                "bottom; two 4.5 mm vertical mounting holes through the full height, on the centre line 8 mm "
                "from each end; and 1 mm fillets on all edges."),
        # 50·20·15 - π·5²·20 - 2·π·2.25²·15; fillets take ≲ 1 %. Phase 15: the axis was 7 mm,
        # leaving 2 mm under the channel, where the channel's and the bottom edge's 1 mm
        # fillets meet exactly; OpenCASCADE refuses that (the mock never modelled fillets).
        # Centred, 2.5 mm each side, real FreeCAD fillets it (-99 mm3).
        expect=Expect(
            extents=(50, 20, 15),
            volume=around(15000 - PI * 25 * 20 - 2 * PI * 2.25**2 * 15, 2.0, 1.0),
            through_holes=3,
            holes=(Holes(count=2, diameters={4.5: 2}, span=(34, 0), axis="z", at=0.9),),
            probes=(Probe("channel axis is empty", (0.5, 0.5, 0.0), (0, 0, 7.5), solid=False),
                    Probe("material under the channel", (0.5, 0.5, 0.0), (0, 0, 1))),
            features=(Feature("1 mm fillet", "perform_freecad_edge_operation", {"operation": "fillet"},
                              value_range=(0.9, 1.1)),),
        ),
        reference=[
            Step("create_freecad_box", {"name": "Block", "length": 50, "width": 20, "height": 15}),
            _face_cut("Block", "Channel", "front", 0, 0, 20, radius=5),
            _face_cut("Channel", "MountA", "top", -17, 0, 15, radius=2.25),
            _face_cut("MountA", "MountB", "top", 17, 0, 15, radius=2.25),
            Step("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "MountB", "value": 1}),
        ],
        reference_reply="The clamp has its channel, two mounting holes and 1 mm fillets.",
    ),),
    reference_tasks=[_task("Create the block", "create_freecad_box"),
                     _task("Cut the cable channel", "create_freecad_feature_on_face"),
                     _task("Drill mounting hole A", "create_freecad_feature_on_face"),
                     _task("Drill mounting hole B", "create_freecad_feature_on_face"),
                     _task("Fillet the edges", "perform_freecad_edge_operation")],
)

_NEMA = [(-15.5, -15.5), (15.5, -15.5), (15.5, 15.5), (-15.5, 15.5)]

T2_MOTOR_MOUNT = LiveCase(
    id="t2_motor_mount",
    tier=2,
    title="NEMA 17 motor plate: pilot bore, bolt square, chamfer",
    turns=(LiveTurn(
        prompt=("Make a NEMA 17 motor mounting plate, 60 x 60 x 5 mm: a 22.5 mm diameter centre bore for the "
                "motor's pilot, four 3.4 mm through-holes on a 31 mm square pattern around it, and a 0.5 mm "
                "chamfer on all edges."),
        # 60·60·5 - π·11.25²·5 - 4·π·1.7²·5; the chamfer takes ≲ 1 %.
        expect=Expect(
            extents=(60, 60, 5),
            volume=around(18000 - PI * 11.25**2 * 5 - 4 * PI * 1.7**2 * 5, 1.5, 1.0),
            through_holes=5,
            holes=(Holes(count=5, diameters={22.5: 1, 3.4: 4}, span=(31, 31)),),
            features=(Feature("0.5 mm chamfer", "perform_freecad_edge_operation", {"operation": "chamfer"},
                              value_range=(0.45, 0.55)),),
        ),
        reference=[
            Step("create_freecad_box", {"name": "Plate", "length": 60, "width": 60, "height": 5}),
            _face_cut("Plate", "Pilot", "top", 0, 0, 5, radius=11.25),
            *(_face_cut("Pilot" if i == 1 else f"Bolt{i - 1}", f"Bolt{i}", "top", u, v, 5, radius=1.7)
              for i, (u, v) in enumerate(_NEMA, start=1)),
            Step("perform_freecad_edge_operation", {"operation": "chamfer", "target_object": "Bolt4", "value": 0.5}),
        ],
        reference_reply="The motor plate has its pilot bore, four M3 clearance holes and chamfered edges.",
    ),),
    reference_tasks=[_task("Create the plate", "create_freecad_box"),
                     _task("Bore the pilot", "create_freecad_feature_on_face"),
                     *(_task(f"Drill bolt hole {i}", "create_freecad_feature_on_face") for i in range(1, 5)),
                     _task("Chamfer the edges", "perform_freecad_edge_operation")],
)

# --- Tier 3: multi-turn revisions ---------------------------------------------------------

T3_WALL_THICKNESS = LiveCase(
    id="t3_wall_thickness",
    tier=3,
    title="Open box: thicken walls, then drill the floor",
    turns=(
        LiveTurn(
            prompt="Make an open-top box, 60 x 40 x 25 mm outside, with 2 mm thick walls and a 2 mm thick floor.",
            # 60·40·25 - 56·36·23
            expect=Expect(extents=(60, 40, 25), volume=around(60000 - 56 * 36 * 23, 1.0), through_holes=0,
                          probes=_walls(2)),
            reference=[
                Step("create_freecad_box", {"name": "Box", "length": 60, "width": 40, "height": 25}),
                _face_cut("Box", "Cavity", "top", 0, 0, 23, width=56, length=36),
            ],
            reference_reply="The open box has 2 mm walls and floor.",
        ),
        LiveTurn(
            prompt="Increase the wall and floor thickness by 1.5 mm, keeping the outside dimensions the same.",
            # 60·40·25 - 53·33·21.5; every wall must grow, not just one side.
            expect=Expect(extents=(60, 40, 25), volume=around(60000 - 53 * 33 * 21.5, 1.0), through_holes=0,
                          probes=_walls(3.5)),
            reference=[Step("update_cad_parameters", _override({
                "Box top feature.width": 53, "Box top feature.length": 33, "Box top feature.extent": 21.5}))],
            reference_reply="The walls and floor are now 3.5 mm thick.",
        ),
        LiveTurn(
            prompt="Now add a 10 mm diameter hole through the centre of the floor.",
            expect=Expect(
                extents=(60, 40, 25),
                volume=around(60000 - 53 * 33 * 21.5 - PI * 25 * 3.5, 1.0),
                through_holes=1,
                holes=(Holes(count=1, diameters={10.0: 1}, axis="z", at=0.05),),
                probes=_walls(3.5),
            ),
            reference=[
                Step("create_plan", {"objective": "Drill the floor", "tasks": [
                    _task("Drill the floor hole", "create_freecad_feature_on_face")]}),
                _face_cut("Cavity", "FloorHole", "bottom", 0, 0, 5, radius=5),
            ],
            reference_reply="The floor has a 10 mm hole in its centre.",
        ),
    ),
    reference_tasks=[_task("Create the box", "create_freecad_box"),
                     _task("Hollow it from the top", "create_freecad_feature_on_face")],
)

T3_HOLE_SPACING = LiveCase(
    id="t3_hole_spacing_fillets",
    tier=3,
    title="Plate: re-space holes, keep the fillets",
    turns=(
        LiveTurn(
            prompt=("Make a 120 x 50 x 8 mm plate with two 8 mm diameter through-holes on its long centre line, "
                    "80 mm apart and centred on the plate, then put 2 mm fillets on all edges."),
            expect=Expect(
                extents=(120, 50, 8),
                volume=around(48000 - 2 * PI * 16 * 8, 2.5, 1.0),
                through_holes=2,
                holes=(Holes(count=2, diameters={8.0: 2}, span=(80, 0)),),
                features=(Feature("2 mm fillet", "perform_freecad_edge_operation", {"operation": "fillet"},
                                  value_range=(1.9, 2.1)),),
            ),
            reference=[
                Step("create_freecad_box", {"name": "Plate", "length": 120, "width": 50, "height": 8}),
                _face_cut("Plate", "HoleL", "top", -40, 0, 8, radius=4),
                _face_cut("HoleL", "HoleR", "top", 40, 0, 8, radius=4),
                Step("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "HoleR", "value": 2}),
            ],
            reference_reply="The plate has two 8 mm holes 80 mm apart and 2 mm fillets.",
        ),
        LiveTurn(
            prompt="Change the hole spacing to 90 mm, keeping the holes centred and keeping the fillets.",
            expect=Expect(
                extents=(120, 50, 8),
                volume=around(48000 - 2 * PI * 16 * 8, 2.5, 1.0),
                through_holes=2,
                holes=(Holes(count=2, diameters={8.0: 2}, span=(90, 0)),),
                features=(Feature("2 mm fillet kept", "perform_freecad_edge_operation", {"operation": "fillet"},
                                  value_range=(1.9, 2.1)),),
            ),
            reference=[Step("update_cad_parameters", _override({"Plate top feature.u": -45,
                                                                "HoleL top feature.u": 45}))],
            reference_reply="The holes are now 90 mm apart; the fillets are unchanged.",
        ),
    ),
    reference_tasks=[_task("Create the plate", "create_freecad_box"),
                     _task("Drill the left hole", "create_freecad_feature_on_face"),
                     _task("Drill the right hole", "create_freecad_feature_on_face"),
                     _task("Fillet all edges", "perform_freecad_edge_operation")],
)

_FRONT_POCKET = (Probe("front pocket is empty", (0.5, 0.0, 0.5), (0, 2.5, 0), solid=False),
                 Probe("back face untouched", (0.5, 1.0, 0.5), (0, -2.5, 0)),
                 Probe("left face untouched", (0.0, 0.5, 0.5), (2.5, 0, 0)))

T3_FACE_CUTOUT = LiveCase(
    id="t3_face_cutout",
    tier=3,
    title="Bored block: add a front-face pocket, then open the bore",
    turns=(
        LiveTurn(
            prompt="Make a 50 x 50 x 20 mm block with a 20 mm diameter bore straight through it from top to bottom, centred.",
            expect=Expect(extents=(50, 50, 20), volume=around(50000 - PI * 100 * 20, 0.4), through_holes=1,
                          holes=(Holes(count=1, diameters={20.0: 1}, axis="z"),)),
            reference=[
                Step("create_freecad_box", {"name": "Block", "length": 50, "width": 50, "height": 20}),
                _face_cut("Block", "Bored", "top", 0, 0, 20, radius=10),
            ],
            reference_reply="The block has a centred 20 mm through-bore.",
        ),
        LiveTurn(
            prompt=("Add a rectangular pocket 10 mm wide, 6 mm tall and 5 mm deep, centred on the front face "
                    "(the -Y face)."),
            expect=Expect(extents=(50, 50, 20), volume=around(50000 - PI * 100 * 20 - 300, 0.4), through_holes=1,
                          holes=(Holes(count=1, diameters={20.0: 1}, axis="z"),), probes=_FRONT_POCKET),
            reference=[
                Step("create_plan", {"objective": "Pocket the front face", "tasks": [
                    _task("Cut the front pocket", "create_freecad_feature_on_face")]}),
                _face_cut("Bored", "Pocket", "front", 0, 0, 5, width=10, length=6),
            ],
            reference_reply="The front face has a 10 x 6 x 5 mm pocket.",
        ),
        LiveTurn(
            prompt="Open the bore up to 24 mm diameter, keeping the pocket.",
            expect=Expect(extents=(50, 50, 20), volume=around(50000 - PI * 144 * 20 - 300, 0.4), through_holes=1,
                          holes=(Holes(count=1, diameters={24.0: 1}, axis="z"),), probes=_FRONT_POCKET),
            reference=[Step("update_cad_parameters", _override({"Block top feature.radius": 12}))],
            reference_reply="The bore is now 24 mm; the pocket is unchanged.",
        ),
    ),
    reference_tasks=[_task("Create the block", "create_freecad_box"),
                     _task("Bore it through", "create_freecad_feature_on_face")],
)


def _bolt(angle_deg: float) -> tuple[float, float]:
    return (round(30 * math.cos(math.radians(angle_deg)), 4), round(30 * math.sin(math.radians(angle_deg)), 4))


def _flange_holes(n: int) -> dict[float, int]:
    return {30.0: 1, 8.0: n}


T3_FLANGE = LiveCase(
    id="t3_flange_bolt_count",
    tier=3,
    title="Flange: four bolts to six, then thicker",
    turns=(
        LiveTurn(
            prompt=("Make a flange: an 80 mm diameter, 10 mm thick disc with a 30 mm centre bore and four 8 mm "
                    "bolt holes equally spaced on a 60 mm bolt circle."),
            expect=Expect(extents=(80, 80, 10), volume=around(PI * (1600 - 225 - 4 * 16) * 10, 1.2), through_holes=5,
                          holes=(Holes(diameters=_flange_holes(4), bolt_circle=60),)),
            reference=[
                Step("create_freecad_cylinder", {"name": "Disc", "radius": 40, "height": 10}),
                _face_cut("Disc", "Bore", "top", 0, 0, 10, radius=15),
                *(_face_cut("Bore" if i == 1 else f"Bolt{i - 1}", f"Bolt{i}", "top", *_bolt(a), 10, radius=4)
                  for i, a in enumerate((0, 90, 180, 270), start=1)),
            ],
            reference_reply="The flange has a 30 mm bore and four 8 mm bolt holes on a 60 mm circle.",
        ),
        LiveTurn(
            prompt="Change it to six bolt holes, equally spaced on the same 60 mm bolt circle.",
            expect=Expect(extents=(80, 80, 10), volume=around(PI * (1600 - 225 - 6 * 16) * 10, 1.2), through_holes=7,
                          holes=(Holes(diameters=_flange_holes(6), bolt_circle=60),)),
            reference=[
                Step("update_cad_parameters", _override({
                    **{f"{base} top feature.u": _bolt(a)[0] for base, a in (("Bore", 0), ("Bolt1", 60), ("Bolt2", 120), ("Bolt3", 180))},
                    **{f"{base} top feature.v": _bolt(a)[1] for base, a in (("Bore", 0), ("Bolt1", 60), ("Bolt2", 120), ("Bolt3", 180))},
                })),
                Step("create_plan", {"objective": "Add two bolt holes", "tasks": [
                    _task("Drill bolt hole 5", "create_freecad_feature_on_face"),
                    _task("Drill bolt hole 6", "create_freecad_feature_on_face")]}),
                _face_cut("Bolt4", "Bolt5", "top", *_bolt(240), 10, radius=4),
                _face_cut("Bolt5", "Bolt6", "top", *_bolt(300), 10, radius=4),
            ],
            reference_reply="The flange now has six bolt holes at 60 degree spacing.",
        ),
        LiveTurn(
            prompt="Make the flange 12 mm thick; every hole must still go all the way through.",
            expect=Expect(extents=(80, 80, 12), volume=around(PI * (1600 - 225 - 6 * 16) * 12, 1.2), through_holes=7,
                          holes=(Holes(diameters=_flange_holes(6), bolt_circle=60, at=0.1),)),
            reference=[Step("update_cad_parameters", _override({
                "Disc.height": 12,
                **{f"{base} top feature.extent": 12 for base in ("Disc", "Bore", "Bolt1", "Bolt2", "Bolt3", "Bolt4", "Bolt5")},
            }))],
            reference_reply="The flange is 12 mm thick with all seven holes through.",
        ),
    ),
    reference_tasks=[_task("Create the disc", "create_freecad_cylinder"),
                     _task("Bore the centre", "create_freecad_feature_on_face"),
                     *(_task(f"Drill bolt hole {i}", "create_freecad_feature_on_face") for i in range(1, 5))],
)


CASES: list[LiveCase] = [
    T1_MOUNTING_PLATE, T1_L_BRACKET, T1_FLANGED_SPACER, T1_SHAFT_COLLAR,
    T2_ENCLOSURE, T2_SENSOR_BRACKET, T2_CABLE_CLAMP, T2_MOTOR_MOUNT,
    T3_WALL_THICKNESS, T3_HOLE_SPACING, T3_FACE_CUTOUT, T3_FLANGE,
]
