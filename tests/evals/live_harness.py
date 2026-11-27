"""Live-model evaluation: benchmark cases (``tests/evals/live_cases.py``) run
through Dana's real ``/ws/chat`` turn loop with a real model, then scored by
deterministic code.

What is shared with the offline evals (``eval_harness.py``): the mock CAD
engine wiring (``install_mock_cad``), the scratch-workspace environment
(``standalone_environment``), the ``Run`` record (tool-schema tokens and FSM
phase per LLM call, tool events), ``Check`` and the token counting itself
(``react_dispatch._count_tokens`` over the ``tools=`` payload, the measure
``_TOOL_TOKEN_BUDGET`` is defined in).

What is scored, after every user turn:

* **budget**: every LLM call's tool-schema payload must be within
  ``_TOOL_TOKEN_BUDGET`` (2,000 cl100k tokens); any call over it fails the case;
* **geometry**: the final solids are worked out from the session's
  ``CadCallLog`` (``final_solids``: an operand a boolean, fillet or face
  feature consumed is no longer a part), then measured on their meshes:
  sorted extents, volume range, solid count, through-holes (genus), hole
  sizes and positions in a cross-section, and point probes (is this point
  inside material?);
* **features the mock does not model geometrically** (fillets, chamfers):
  checked in the final solid's lineage, i.e. the call that applied them
  must be among the calls the solid was built from;
* **exports**: STEP and STL written through the engine's own
  ``export_model``; non-empty, the STL reloads watertight with the same
  volume, the STEP has one closed B-rep per solid. With FreeCADCmd
  available, FreeCAD reads the STEP back and must find valid solids of the
  same volume.

**Engines.** ``engine="mock"`` (the default) runs every CAD call on the
trimesh + manifold3d mock. ``engine="freecad"`` runs them on real headless
FreeCAD (``RealFreeCADEngine``, one FreeCADCmd subprocess per call) and
measures the session's real OpenCASCADE B-rep in one more FreeCADCmd call
per turn: each final solid must be valid, closed, a single solid of
non-zero volume; the volume check uses the exact B-rep volume; the mesh
checks run on a fine tessellation of that B-rep; and a fillet or chamfer
must also exist as geometry (curved faces of the fillet radius; oblique
planes or cones for a chamfer or countersink), not only as a call in the
lineage. Exports go through the real engine's ``export_model``.

Each case also carries a scripted reference solution; ``run_case`` with a
``ScriptedModel`` plays it offline, which is how ``test_live_harness.py``
proves every assertion is satisfiable without a network call.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval_harness import Check, Run, Scenario, Step

from dana.plugins.freecad.call_log import final_solids

# --- case schema ----------------------------------------------------------------------

Vec3 = tuple[float, float, float]
_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class Holes:
    """Holes seen in a cross-section perpendicular to ``axis`` (``"x"``,
    ``"y"``, ``"z"`` or ``"thin"``, the smallest extent) at fraction ``at``
    of the part's extent along it. A hole is a material-free loop enclosed
    by material. ``diameters`` maps a nominal diameter to how many holes
    have it (from each loop's area, so a 32-gon reads 0.3 % small);
    ``span`` is the sorted in-plane extent of the hole centres (a bolt
    pattern's pitch); ``bolt_circle`` is the diameter every off-centre hole
    centre lies on, measured from the section's centroid."""

    count: int | None = None
    diameters: dict[float, int] | None = None
    span: tuple[float, float] | None = None
    bolt_circle: float | None = None
    axis: str = "thin"
    at: float = 0.5
    tol: float = 0.3


@dataclass(frozen=True)
class Probe:
    """A point given as fractions of the part's bounding box plus an offset
    in mm, which must be inside material (``solid``) or not."""

    name: str
    at: Vec3
    offset: Vec3 = (0.0, 0.0, 0.0)
    solid: bool = True


@dataclass(frozen=True)
class Feature:
    """A call that must be in the final solid's lineage: ``tool`` with the
    arguments in ``where``, and ``value_range`` bounding its ``value``
    argument (a fillet radius, a chamfer size). ``has_args`` must be present
    and non-empty; ``alternatives`` are other calls that count the same (a
    countersink cut by a chamfer or by a face feature's countersink_diameter)."""

    name: str
    tool: str
    where: dict[str, Any] = field(default_factory=dict)
    value_range: tuple[float, float] | None = None
    min_count: int = 1
    has_args: tuple[str, ...] = ()
    alternatives: tuple["Feature", ...] = ()
    # Real FreeCAD only: the B-rep surface type this feature must leave
    # (a countersink's "Cone"); None derives it from the tool.
    brep_surface: str | None = None


@dataclass(frozen=True)
class Expect:
    """What the part must be after a turn. ``extents`` are compared sorted
    (the model may lay a part out along any axis); ``volume`` is a range in
    mm³."""

    extents: Vec3
    volume: tuple[float, float]
    extents_tol: float = 0.3
    solids: int = 1
    through_holes: int | None = None
    holes: tuple[Holes, ...] = ()
    probes: tuple[Probe, ...] = ()
    features: tuple[Feature, ...] = ()


@dataclass(frozen=True)
class LiveTurn:
    prompt: str
    expect: Expect
    # The reference solution for this turn: the calls a correct model makes
    # (turn 1 gets load_capability + create_plan(reference_tasks) first) and
    # its final reply.
    reference: list[Step] = field(default_factory=list)
    reference_reply: str = "Done."


@dataclass(frozen=True)
class LiveCase:
    id: str
    tier: int
    title: str
    turns: tuple[LiveTurn, ...]
    reference_tasks: list[dict[str, Any]] = field(default_factory=list)

    def reference_scenario(self) -> Scenario:
        """The reference solution as an offline ``Scenario`` for
        ``eval_harness.ScriptedModel``."""
        first, *rest = self.turns
        return Scenario(
            key=self.id,
            title=self.title,
            prompt=first.prompt,
            tasks=self.reference_tasks,
            steps=list(first.reference),
            reply=first.reference_reply,
            checks=lambda _run: [],
            turn2_steps=list(rest[0].reference) if rest else [],
            turn2_reply=rest[0].reference_reply if rest else "",
            extra_turns=[(list(t.reference), t.reference_reply) for t in rest[1:]],
        )


def around(nominal: float, below_pct: float, above_pct: float | None = None) -> tuple[float, float]:
    """``(nominal - below_pct %, nominal + above_pct %)``."""
    above = below_pct if above_pct is None else above_pct
    return (nominal * (1 - below_pct / 100), nominal * (1 + above / 100))


# --- which solids the session ended with ---------------------------------------------
# final_solids (dana/plugins/freecad/call_log.py) is the same function the
# server's wrap-up guard uses, so the benchmark and Dana count solids alike.


def lineage_records(records: list[Any], solids: dict[str, frozenset[int]]) -> list[Any]:
    indices = sorted(set().union(*solids.values())) if solids else []
    return [records[i] for i in indices]


# --- measuring meshes -----------------------------------------------------------------


def _merged(mesh: Any) -> Any:
    copy = mesh.copy()
    copy.merge_vertices()
    return copy


def genus(mesh: Any) -> int:
    """Through-holes of a closed mesh: χ = V - E + F = 2 - 2g per shell."""
    merged = _merged(mesh)
    shells = max(1, len(merged.split(only_watertight=False)))
    return int(round((2 * shells - merged.euler_number) / 2))


def scene_bounds(meshes: list[Any]) -> tuple[list[float], list[float]]:
    import numpy as np

    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    return [float(v) for v in lo], [float(v) for v in hi]


def _section_loops(meshes: list[Any], axis: int, coord: float) -> list[Any]:
    """Closed section loops as shapely polygons in the plane's other two
    (global) axes."""
    from shapely.geometry import Polygon

    normal = [0.0, 0.0, 0.0]
    normal[axis] = 1.0
    origin = [0.0, 0.0, 0.0]
    origin[axis] = coord
    keep = [i for i in range(3) if i != axis]
    loops = []
    for mesh in meshes:
        section = mesh.section(plane_origin=origin, plane_normal=normal)
        if section is None:
            continue
        for points in section.discrete:
            if len(points) >= 4:
                polygon = Polygon(points[:, keep])
                if polygon.is_valid and polygon.area > 1e-6:
                    loops.append(polygon)
    return loops


def section_holes(meshes: list[Any], axis: int, coord: float) -> tuple[list[tuple[float, float, float]], Any]:
    """``[(cx, cy, diameter)]`` of the holes in the section, and the
    section's material centroid. A loop nested inside an odd number of
    others is a hole's boundary. (Loop-in-loop containment, not a point
    test: a disc's representative point can sit inside its own bore.)"""
    loops = _section_loops(meshes, axis, coord)
    holes, outers = [], []
    for i, loop in enumerate(loops):
        depth = sum(1 for j, other in enumerate(loops) if j != i and other.area > loop.area and other.contains(loop))
        if depth % 2:
            holes.append((loop.centroid.x, loop.centroid.y, 2 * math.sqrt(loop.area / math.pi)))
        else:
            outers.append(loop)
    centre = None
    if outers:
        area = sum(o.area for o in outers)
        centre = (sum(o.centroid.x * o.area for o in outers) / area, sum(o.centroid.y * o.area for o in outers) / area)
    return holes, centre


def point_in_material(meshes: list[Any], point: list[float]) -> bool:
    """Parity test in the z-section through ``point`` (needs no ray index)."""
    from shapely.geometry import Point

    loops = _section_loops(meshes, 2, point[2])
    return sum(1 for loop in loops if loop.contains(Point(point[0], point[1]))) % 2 == 1


def _feature_matches(rec: Any, feature: Feature) -> bool:
    if rec.tool_id != feature.tool or not rec.ok:
        return False
    args = rec.arguments or {}
    if any(str(args.get(k, "")).strip().lower() != str(v).lower() for k, v in feature.where.items()):
        return False
    if any(args.get(k) in (None, "", 0) for k in feature.has_args):
        return False
    if feature.value_range is not None:
        try:
            value = float(args.get("value"))
        except (TypeError, ValueError):
            return False
        return feature.value_range[0] <= value <= feature.value_range[1]
    return True


def geometry_checks(expect: Expect, meshes: list[Any], lineage: list[Any],
                    exact_volume: float | None = None) -> tuple[list[Check], dict[str, Any]]:
    """Every assertion in ``expect`` against the final ``meshes``; also
    returns what was measured, for the report. ``exact_volume`` (the real
    B-rep's) replaces the meshes' volume when given."""
    checks: list[Check] = []
    measured: dict[str, Any] = {"solids": len(meshes)}
    checks.append(Check("solid count", len(meshes) == expect.solids, f"{len(meshes)} (want {expect.solids})"))
    if not meshes:
        return checks, measured
    watertight = all(bool(m.is_watertight) and bool(m.is_volume) for m in meshes)
    checks.append(Check("closed, valid solid(s)", watertight))
    lo, hi = scene_bounds(meshes)
    extents = sorted(h - l for l, h in zip(lo, hi))
    volume = sum(abs(float(m.volume)) for m in meshes) if exact_volume is None else float(exact_volume)
    measured.update(extents=[round(e, 3) for e in extents], volume=round(volume, 2))
    want = sorted(expect.extents)
    checks.append(Check(
        "extents (sorted)",
        all(abs(a - b) <= expect.extents_tol for a, b in zip(extents, want)),
        f"{[round(e, 2) for e in extents]} vs {want} ±{expect.extents_tol}",
    ))
    v_lo, v_hi = expect.volume
    checks.append(Check("volume in range", v_lo <= volume <= v_hi, f"{volume:.1f} in [{v_lo:.1f}, {v_hi:.1f}]"))
    if expect.through_holes is not None:
        holes = sum(genus(m) for m in meshes)
        measured["through_holes"] = holes
        checks.append(Check("through-holes (genus)", holes == expect.through_holes, f"{holes} (want {expect.through_holes})"))
    for spec in expect.holes:
        checks.extend(_hole_checks(spec, meshes, lo, hi, extents, measured))
    for probe in expect.probes:
        point = [l + f * (h - l) + d for l, h, f, d in zip(lo, hi, probe.at, probe.offset)]
        inside = point_in_material(meshes, point)
        checks.append(Check(
            f"probe: {probe.name}", inside == probe.solid,
            f"{'material' if inside else 'empty'} at {[round(p, 2) for p in point]}",
        ))
    for feature in expect.features:
        found = sum(1 for rec in lineage if any(_feature_matches(rec, f) for f in (feature, *feature.alternatives)))
        checks.append(Check(f"feature: {feature.name}", found >= feature.min_count, f"{found} in the part's lineage"))
    return checks, measured


def _hole_checks(spec: Holes, meshes: list[Any], lo: list[float], hi: list[float], extents: list[float],
                 measured: dict[str, Any]) -> list[Check]:
    sizes = [h - l for l, h in zip(lo, hi)]
    axis = sizes.index(min(sizes)) if spec.axis == "thin" else _AXES[spec.axis]
    coord = lo[axis] + spec.at * sizes[axis]
    holes, centre = section_holes(meshes, axis, coord)
    label = f"holes @ {'xyz'[axis]}={coord:.2f}"
    measured.setdefault("sections", []).append(
        {"axis": "xyz"[axis], "at": round(coord, 3), "holes": [[round(v, 3) for v in h] for h in holes]}
    )
    checks = []
    if spec.count is not None:
        checks.append(Check(f"{label}: count", len(holes) == spec.count, f"{len(holes)} (want {spec.count})"))
    if spec.diameters is not None:
        remaining = [h[2] for h in holes]
        ok = len(remaining) == sum(spec.diameters.values())
        for nominal, count in spec.diameters.items():
            matched = [d for d in remaining if abs(d - nominal) <= spec.tol]
            ok = ok and len(matched) == count
            for d in matched[:count]:
                remaining.remove(d)
        checks.append(Check(
            f"{label}: diameters", ok,
            f"{sorted(round(h[2], 2) for h in holes)} vs {spec.diameters}",
        ))
    if spec.span is not None:
        if holes:
            span = sorted([max(h[0] for h in holes) - min(h[0] for h in holes),
                           max(h[1] for h in holes) - min(h[1] for h in holes)])
        else:
            span = [float("nan"), float("nan")]
        want = sorted(spec.span)
        checks.append(Check(
            f"{label}: centre span", all(abs(a - b) <= spec.tol for a, b in zip(span, want)),
            f"{[round(s, 2) for s in span]} vs {want}",
        ))
    if spec.bolt_circle is not None:
        radii = [math.dist((h[0], h[1]), centre) for h in holes] if centre else []
        ring = [r for r in radii if r > 1.0]
        ok = bool(ring) and all(abs(2 * r - spec.bolt_circle) <= spec.tol for r in ring)
        checks.append(Check(f"{label}: bolt circle", ok, f"{sorted(round(2 * r, 2) for r in ring)} vs {spec.bolt_circle}"))
    return checks


# --- exports --------------------------------------------------------------------------


_READBACK = """
import json, Part
shape = Part.Shape()
shape.read({path!r})
box = shape.BoundBox
print("\\nLIVECHECK " + json.dumps({{"valid": shape.isValid(), "solids": len(shape.Solids), "volume": shape.Volume,
                                  "extents": sorted([box.XLength, box.YLength, box.ZLength])}}))
"""


def freecad_readback(step_path: Path, freecadcmd: str, timeout_s: float = 180.0) -> dict[str, Any]:
    """FreeCAD reads the STEP file back: is it a valid solid, of what volume?"""
    with tempfile.TemporaryDirectory(prefix="dana-livecheck-") as tmp:
        script = Path(tmp) / "readback.py"
        script.write_text(_READBACK.format(path=str(step_path)), encoding="utf-8")
        try:
            proc = subprocess.run([freecadcmd, str(script)], capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
    return parse_marked_result(proc.stdout or "", "LIVECHECK", proc.returncode, proc.stderr or "")


def export_checks(engine: Any, paths: list[str], basename: str, volume: float, solids: int,
                  freecadcmd: str | None, target_objects: list[str] | None = None,
                  stl_rel_tol: float = 1e-3) -> tuple[list[Check], dict[str, Any]]:
    """STEP + STL through the engine's own ``export_model``. ``stl_rel_tol``
    is looser for a real B-rep, whose STL is a tessellation of curved faces."""
    import trimesh

    checks: list[Check] = []
    info: dict[str, Any] = {}
    extra = {"target_objects": target_objects} if target_objects else {}
    step = engine.export_model(paths, "step", f"{basename}_step", **extra)
    stl = engine.export_model(paths, "stl", f"{basename}_stl", **extra)
    step_path = Path(step["path"]) if step.get("ok") else None
    stl_path = Path(stl["path"]) if stl.get("ok") else None
    info["step_bytes"] = step_path.stat().st_size if step_path and step_path.is_file() else 0
    info["stl_bytes"] = stl_path.stat().st_size if stl_path and stl_path.is_file() else 0
    if isinstance(stl.get("dfm"), dict):
        info["dfm"] = stl["dfm"]  # Phase 17: the DFM gate's verdict, recorded, not scored
    checks.append(Check("STEP export non-empty", info["step_bytes"] > 0, str(step.get("error") or info["step_bytes"])))
    checks.append(Check("STL export non-empty", info["stl_bytes"] > 0, str(stl.get("error") or info["stl_bytes"])))
    if info["stl_bytes"]:
        mesh = trimesh.load(stl_path, force="mesh")
        # Several touching bodies share vertices once merged into one STL, so
        # only a single solid can be expected to reload watertight (a second
        # solid already fails "solid count").
        ok = (solids > 1 or bool(mesh.is_watertight)) and math.isclose(abs(float(mesh.volume)), volume, rel_tol=stl_rel_tol)
        checks.append(Check("STL reloads watertight, same volume", ok, f"{abs(float(mesh.volume)):.1f} vs {volume:.1f}"))
    if info["step_bytes"]:
        text = step_path.read_text(encoding="ascii", errors="replace")
        closed = text.count("FACETED_BREP(") + text.count("MANIFOLD_SOLID_BREP(")
        ok = text.startswith("ISO-10303-21;") and closed == solids and "OPEN_SHELL" not in text
        checks.append(Check("STEP has one closed B-rep per solid", ok, f"{closed} closed solid(s)"))
        if freecadcmd:
            back = freecad_readback(step_path, freecadcmd)
            info["freecad_readback"] = back
            ok = (not back.get("error") and back.get("valid") is True and back.get("solids") == solids
                  and math.isclose(float(back.get("volume") or 0), volume, rel_tol=2e-3))
            checks.append(Check("FreeCAD reads the STEP back as valid solid(s)", ok,
                                str(back.get("error") or {k: back.get(k) for k in ("valid", "solids", "volume")})))
    return checks, info


# --- real FreeCAD: the B-rep itself ---------------------------------------------------

ENGINES = ("mock", "freecad")

# One FreeCADCmd call per turn: every final solid's own B-rep facts, and a
# fine tessellation for the mesh checks (holes, probes, genus). Always
# prints exactly one result line, so a failure never triggers FreeCADCmd's
# re-run of a failing script as __main__.
_BREP_PROBE = r"""
import json, math
result = {{"solids": {{}}}}
try:
    import FreeCAD as App
    import MeshPart
    doc = App.openDocument({doc!r})
    for name in {names!r}:
        obj = doc.getObject(name) or next(iter(doc.getObjectsByLabel(name)), None)
        if obj is None or not hasattr(obj, "Shape"):
            result["solids"][name] = {{"error": "not in the session document"}}
            continue
        shape = obj.Shape
        faces = []
        for face in shape.Faces:
            surface = face.Surface
            kind = type(surface).__name__
            info = {{"type": kind, "area": round(face.Area, 4)}}
            if kind in ("Cylinder", "Sphere"):
                info["radius"] = surface.Radius
            elif kind == "Toroid":
                info["radius"] = surface.MinorRadius
            elif kind == "Plane":
                u0, u1, v0, v1 = face.ParameterRange
                n = face.normalAt((u0 + u1) / 2, (v0 + v1) / 2)
                info["normal"] = [n.x, n.y, n.z]
            faces.append(info)
        stl = {out!r} + "/" + name + ".stl"
        mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.01, AngularDeflection=0.05, Relative=False)
        mesh.write(stl)
        result["solids"][name] = {{
            "type": obj.TypeId, "valid": shape.isValid(), "closed": shape.isClosed(),
            "solids": len(shape.Solids), "volume": shape.Volume, "edges": len(shape.Edges),
            "faces": faces, "stl": stl,
        }}
    App.closeDocument(doc.Name)
except Exception as exc:
    result["error"] = type(exc).__name__ + ": " + str(exc)
print("\nLIVECHECK_BREP " + json.dumps(result))
"""


def freecad_brep_measure(doc_path: Path, names: list[str], out_dir: Path, freecadcmd: str,
                         timeout_s: float = 300.0) -> dict[str, Any]:
    """``{"solids": {name: facts}}`` for ``names`` in the FreeCAD document
    ``doc_path`` (read, never saved), each with a fine STL in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dana-livecheck-") as tmp:
        script = Path(tmp) / "brep_probe.py"
        script.write_text(_BREP_PROBE.format(doc=str(doc_path), names=list(names), out=out_dir.as_posix()),
                          encoding="utf-8")
        try:
            proc = subprocess.run([freecadcmd, str(script)], capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"solids": {}, "error": f"{type(exc).__name__}: {exc}"}
    return parse_marked_result(proc.stdout or "", "LIVECHECK_BREP", proc.returncode, proc.stderr or "",
                               empty={"solids": {}})


def parse_marked_result(stdout: str, marker: str, returncode: int = 0, stderr: str = "",
                        empty: dict[str, Any] | None = None) -> dict[str, Any]:
    """The JSON after ``marker`` anywhere in FreeCADCmd's stdout. Its mesher
    prints progress ("(79 %)") with no newline, so the marker can land
    mid-line (Phase 15: three live runs lost their B-rep result that way)."""
    found = re.findall(re.escape(marker) + r" (\{.*\})", stdout)
    if found:
        return json.loads(found[-1])
    return {**(empty or {}), "error": f"no result (exit {returncode}): {(stderr or stdout or '')[-300:]}"}


def _oblique(face: dict[str, Any]) -> bool:
    normal = face.get("normal") or [0.0, 0.0, 1.0]
    return face.get("type") == "Plane" and max(abs(c) for c in normal) < 0.999


def _brep_feature_faces(feature: Feature, faces: list[dict[str, Any]]) -> int:
    """Faces that ARE ``feature`` on the real B-rep: a fillet's cylinders,
    tori or spheres of its radius; a chamfer's oblique planes or (on a round
    edge) cones; a countersink's cones."""
    if feature.brep_surface:
        return sum(1 for f in faces if f.get("type") == feature.brep_surface)
    if feature.tool == "perform_freecad_edge_operation" and feature.where.get("operation") == "fillet":
        lo, hi = feature.value_range or (0.0, math.inf)
        return sum(1 for f in faces if f.get("type") in ("Cylinder", "Toroid", "Sphere")
                   and lo <= float(f.get("radius") or 0) <= hi)
    if feature.tool == "perform_freecad_edge_operation" and feature.where.get("operation") == "chamfer":
        return sum(1 for f in faces if _oblique(f) or f.get("type") == "Cone")
    return 0


def brep_checks(expect: Expect, solids: list[dict[str, Any]], error: str | None = None) -> list[Check]:
    """What only the real B-rep can show: validity, closure, one solid per
    part, real volume, and fillets/chamfers present as faces."""
    if error:
        return [Check("B-rep measured (FreeCAD)", False, error[:240])]
    checks = []
    for i, info in enumerate(solids):
        ok = (not info.get("error") and info.get("valid") is True and info.get("closed") is True
              and info.get("solids") == 1 and float(info.get("volume") or 0) > 1e-6)
        detail = info.get("error") or {k: info.get(k) for k in ("type", "valid", "closed", "solids", "volume")}
        checks.append(Check(f"B-rep valid, closed, one solid, volume > 0 (part {i + 1})", ok, str(detail)[:240]))
    faces = [f for info in solids for f in info.get("faces") or []]
    for feature in expect.features:
        found = max(_brep_feature_faces(f, faces) for f in (feature, *feature.alternatives))
        checks.append(Check(f"B-rep: {feature.name} faces", found >= 1, f"{found} matching face(s)"))
    return checks


def use_engine(patch: Callable[[Any, str, Any], None], engine: str) -> None:
    """After ``install_mock_cad``: point the server and the plugin factory at
    ``engine`` ("mock" leaves the mock in place)."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    if engine == "mock":
        return
    import importlib

    import dana.api.server as server
    from dana.platform import factory
    from dana.platform.win32 import RealFreeCADEngine

    patch(server, "get_cad_engine", lambda: RealFreeCADEngine())
    patch(factory, "get_cad_engine", lambda: RealFreeCADEngine())
    # DANA_OS_DRY_RUN stays on, so OS actuators (files, keyboard, screen)
    # remain dry; only the FreeCAD plugin's own geometry calls run for real.
    for module in ("engine", "mesh_ops", "standard_parts", "techdraw_export"):
        patch(importlib.import_module(f"dana.plugins.freecad.{module}"), "is_dry_run_enabled", lambda *_a: False)


# --- recording a real model -----------------------------------------------------------

_SECRETISH = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+\S+|key=[^&\s]+)")


def redact(text: str) -> str:
    """Error text goes into the report: drop anything shaped like a key."""
    return _SECRETISH.sub("[redacted]", text)


# A dropped connection, a 5xx or a timeout says nothing about the model or
# Dana (Phase 14: one turn ended on WinError 10054 from OpenRouter). A 4xx,
# including a 429 quota, is not retried: it would fail the same way.
_TRANSIENT_TEXT = re.compile(
    r"HTTP 5\d\d|WinError 1005[34]|connection (was )?reset|forcibly closed|RemoteDisconnected|IncompleteRead"
    r"|Connection aborted|BrokenPipe|timed out|unreachable or stalled|ECONNRESET",
    re.IGNORECASE,
)
TRANSIENT_RETRIES = 2
RETRY_BACKOFF_S = (2.0, 5.0)


def is_transient_provider_error(exc: BaseException) -> bool:
    """Worth retrying unchanged: a dropped connection, a 5xx, a timeout.
    Never the user's (or the watchdog's) Stop."""
    if type(exc).__name__ == "StreamAborted":
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return bool(_TRANSIENT_TEXT.search(f"{type(exc).__name__}: {exc}"))


class RecordingModel:
    """Wraps a real ``ModelProvider``: every ``complete_with_tool_calls`` is
    measured the way the offline evals measure the scripted one (tool-schema
    tokens, FSM phase) plus what the provider reports (provider, model,
    usage, cost, latency, the tool calls it chose).

    A transient provider failure (``is_transient_provider_error``) is
    retried up to ``TRANSIENT_RETRIES`` times with a short backoff, and the
    call records ``retries`` and the errors it rode out, so a network drop
    is told apart from a CAD failure in the report."""

    sleep: Callable[[float], None] = staticmethod(time.sleep)

    def __init__(self, inner: Any, run: Run) -> None:
        self._inner = inner
        self._run = run

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def complete_with_tool_calls(self, messages: Any, *, tools: Any, provider: Any = None, **kwargs: Any) -> dict:
        from dana.core import react_dispatch as rd

        run = self._run
        tokens = rd._count_tokens(json.dumps(tools or []))
        sid = run.session_id
        phase = rd._get_fsm_state(sid) if rd._get_has_plan(sid) else "planning"
        run.llm_calls += 1
        run.tool_tokens.append(tokens)
        run.tool_phases.append(phase)
        call: dict[str, Any] = {
            "user_turn": run.extra.get("user_turn", 1),
            "phase": phase,
            "tool_schema_tokens": tokens,
            "tools_offered": len(tools or []),
            "requested_provider": provider,
        }
        run.extra.setdefault("calls", []).append(call)
        started = time.perf_counter()
        retry_errors: list[str] = []
        while True:
            try:
                result = self._inner.complete_with_tool_calls(messages, tools=tools, provider=provider, **kwargs)
                break
            except Exception as exc:
                text = redact(f"{type(exc).__name__}: {exc}")[:400]
                if len(retry_errors) < TRANSIENT_RETRIES and is_transient_provider_error(exc):
                    retry_errors.append(text[:200])
                    self.sleep(RETRY_BACKOFF_S[min(len(retry_errors), len(RETRY_BACKOFF_S)) - 1])
                    continue
                call.update(latency_s=round(time.perf_counter() - started, 2), error=text,
                            retries=len(retry_errors), retry_errors=retry_errors,
                            transient=is_transient_provider_error(exc))
                raise
        call.update(retries=len(retry_errors), retry_errors=retry_errors)
        usage = result.get("usage") or {}
        call.update(
            latency_s=round(time.perf_counter() - started, 2),
            provider=result.get("provider"),
            model=result.get("model"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cost_usd=result.get("cost_usd"),
            finish_reason=result.get("finish_reason"),
            tool_calls=[getattr(tc, "tool_id", "?") for tc in result.get("tool_calls") or []],
            tool_args=[_args_text(getattr(tc, "arguments", None)) for tc in result.get("tool_calls") or []],
        )
        return result


def _args_text(arguments: Any, limit: int = 300) -> str:
    """A call's arguments for the report, cut to ``limit`` characters."""
    text = json.dumps(arguments, default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


# --- driving a case -------------------------------------------------------------------


@dataclass
class TurnResult:
    index: int
    prompt: str
    reply: str = ""
    checks: list[Check] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)
    exports: dict[str, Any] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    approvals_denied: list[str] = field(default_factory=list)
    timed_out: bool = False
    duration_s: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.timed_out and bool(self.checks) and all(c.passed for c in self.checks)


@dataclass
class CaseResult:
    case: LiveCase
    turns: list[TurnResult] = field(default_factory=list)
    error: str | None = None
    duration_s: float = 0.0

    @property
    def passed(self) -> bool:
        return self.error is None and len(self.turns) == len(self.case.turns) and all(t.passed for t in self.turns)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return [c for t in self.turns for c in t.calls]

    def failure_modes(self) -> list[str]:
        """A coarse taxonomy for the report, first failure first."""
        modes: list[str] = []
        if self.error:
            modes.append("harness error")
        for turn in self.turns:
            failed = [c.name for c in turn.checks if not c.passed]
            if turn.timed_out:
                modes.append(f"turn {turn.index}: timed out")
            modes.extend(f"turn {turn.index}: approval denied ({tool})" for tool in turn.approvals_denied)
            errors = [c for c in turn.calls if c.get("error")]
            if any(c.get("transient") for c in errors):
                # Still failing after the retries: the network, not the model or Dana.
                modes.append(f"turn {turn.index}: provider transport error")
            if any(not c.get("transient") for c in errors):
                modes.append(f"turn {turn.index}: provider error")
            for name in failed:
                modes.append(f"turn {turn.index}: {name}")
        return modes


def _event_record(event: dict[str, Any]) -> dict[str, Any]:
    """A tool event for the report; a failed call keeps what the model was
    told (Phase 13's first live rerun could not say why repairs failed)."""
    record = {"tool_id": event.get("tool_id"), "status": event.get("status")}
    if event.get("status") != "success":
        output = event.get("output") or {}
        reason = output.get("reason") or output.get("error") or event.get("error") or ""
        record["reason"] = redact(str(reason))[:240]
    return record


def _session(session_id: str) -> dict[str, Any] | None:
    import dana.api.server as server

    return next((s for s in list(server._active_sessions.values()) if s.get("session_id") == session_id), None)


def _receive_turn(ws: Any, run: Run, timeout_s: float, denied: list[str]) -> tuple[str, bool]:
    """Reads events until the turn's ``assistant_message``. Past
    ``timeout_s`` a watchdog sends ``abort_turn`` (the Stop button), which
    ends the turn with a reply of its own.

    Geometry tools run without asking (auto-approve), but a few tools ask
    every time (``ALWAYS_PROMPT_TOOL_IDS``: model-written FreeCAD scripts,
    printer jobs). Nobody is there to answer in a benchmark, so each such
    request is denied, the model is told, and ``denied`` records it; an
    unattended run never executes model-written code on the host."""
    timed_out = threading.Event()

    def abort() -> None:
        timed_out.set()
        ws.send_json({"type": "abort_turn"})

    watchdog = threading.Timer(timeout_s, abort)
    watchdog.daemon = True
    watchdog.start()
    try:
        while True:
            event = ws.receive_json()
            if event.get("type") == "tool_dispatch_end":
                run.tool_events.append(event)
            if event.get("type") == "hitl_approval_required":
                payload = event.get("payload") or {}
                denied.append(str(payload.get("action_name")))
                ws.send_json({"type": "hitl_response",
                              "payload": {"request_id": payload.get("request_id"), "approved": False}})
            if event.get("type") == "assistant_message":
                return str(event.get("content") or ""), timed_out.is_set()
    finally:
        watchdog.cancel()


def _measure_turn(case: LiveCase, turn: LiveTurn, index: int, run: Run, freecadcmd: str | None,
                  result: TurnResult, engine: str = "mock") -> None:
    if engine == "freecad":
        _measure_turn_freecad(case, turn, index, run, freecadcmd, result)
        return
    import trimesh

    from dana.platform import mock
    from dana.platform.mock import MockFreeCADEngine
    from dana.session_context import get_session_id, set_session_id

    session = _session(run.session_id)
    records = list(session["call_log"].records) if session else []
    solids = final_solids(records)
    registry = mock._MOCK_OBJECT_REGISTRY.get(run.session_id, {})
    names = [n for n in solids if n in registry and Path(registry[n]).is_file()]
    meshes = [trimesh.load(registry[n], force="mesh") for n in names]
    checks, measured = geometry_checks(turn.expect, meshes, lineage_records(records, {n: solids[n] for n in names}))
    measured["final_solids"] = names
    measured["call_log_records"] = len(records)
    result.checks.extend(checks)
    result.measured = measured
    if meshes:
        previous = get_session_id()
        set_session_id(run.session_id)  # exports land in this session's scratch folder
        try:
            more, info = export_checks(MockFreeCADEngine(), [registry[n] for n in names], f"{case.id}_t{index}",
                                       measured["volume"], len(meshes), freecadcmd)
        finally:
            set_session_id(previous)
        result.checks.extend(more)
        result.exports = info


def _measure_turn_freecad(case: LiveCase, turn: LiveTurn, index: int, run: Run, freecadcmd: str | None,
                          result: TurnResult) -> None:
    """``_measure_turn`` on real FreeCAD: the session document's B-rep."""
    import trimesh

    from dana.plugins.freecad.engine import session_document_path_for
    from dana.platform.win32 import RealFreeCADEngine
    from dana.session_context import get_session_id, set_session_id

    session = _session(run.session_id)
    records = list(session["call_log"].records) if session else []
    solids = final_solids(records)
    doc = session_document_path_for(run.session_id)
    if not freecadcmd:
        brep: dict[str, Any] = {"solids": {}, "error": "FreeCADCmd not found"}
    elif not solids:
        brep = {"solids": {}}
    elif not doc.is_file():
        brep = {"solids": {}, "error": f"no session document at {doc.name}"}
    else:
        brep = freecad_brep_measure(doc, list(solids), doc.parent / f"livecheck_{case.id}_t{index}", freecadcmd)
    infos = brep.get("solids") or {}
    names = [n for n in solids if Path(str((infos.get(n) or {}).get("stl") or "")).is_file()]
    meshes = [trimesh.load(infos[n]["stl"], force="mesh") for n in names]
    exact = sum(abs(float(infos[n].get("volume") or 0)) for n in names) if names else None
    lineage = lineage_records(records, {n: solids[n] for n in names})
    checks, measured = geometry_checks(turn.expect, meshes, lineage, exact_volume=exact)
    if len(names) < len(solids):  # a part the call log has but the document lacks still counts
        missing = [n for n in solids if n not in names]
        checks.append(Check("every final solid is in the FreeCAD document", False, f"missing: {missing}"))
    checks.extend(brep_checks(turn.expect, [infos[n] for n in names], brep.get("error")))
    measured["final_solids"] = names
    measured["call_log_records"] = len(records)
    measured["brep"] = {n: {k: infos[n].get(k) for k in ("type", "valid", "closed", "solids", "volume", "edges")}
                        | {"face_types": dict(_face_type_counts(infos[n].get("faces") or []))} for n in names}
    result.checks.extend(checks)
    result.measured = measured
    if names:
        previous = get_session_id()
        set_session_id(run.session_id)  # exports land in this session's scratch folder
        try:
            more, info = export_checks(RealFreeCADEngine(), [str(doc)] * len(names), f"{case.id}_t{index}",
                                       measured["volume"], len(names), freecadcmd, target_objects=names,
                                       stl_rel_tol=2e-2)
        finally:
            set_session_id(previous)
        result.checks.extend(more)
        result.exports = info


def _face_type_counts(faces: list[dict[str, Any]]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for face in faces:
        counts[str(face.get("type"))] = counts.get(str(face.get("type")), 0) + 1
    return sorted(counts.items())


def run_case(case: LiveCase, run_ref: list[Run], model_factory: Callable[[Run], Any] | None = None, *,
             turn_timeout_s: float = 600.0, freecadcmd: str | None = None, engine: str = "mock") -> CaseResult:
    """One case on a fresh ``/ws/chat`` session: each turn's prompt, its
    reply, then every check on what the session holds at that point.
    ``model_factory`` makes ``run.model`` (the scripted reference model);
    a live run leaves it ``None`` and wraps the real provider instead."""
    from fastapi.testclient import TestClient

    import dana.api.server as server
    from dana.core import react_dispatch as rd

    run = Run(case.reference_scenario())
    run.model = model_factory(run) if model_factory else None
    run_ref[:] = [run]
    outcome = CaseResult(case)
    started = time.perf_counter()
    try:
        # Not a context manager: that would run the server's lifespan
        # (voice, Whisper, printer watchdog), none of which a turn needs.
        client = TestClient(server.app)
        with client.websocket_connect("/ws/chat") as ws:
            while True:
                event = ws.receive_json()
                if event.get("type") == "ready":
                    run.session_id = event["session_id"]
                    break
            ws.send_json({"type": "update_context", "active_plugins": ["freecad"]})
            for index, turn in enumerate(case.turns, start=1):
                run.extra["user_turn"] = index
                result = TurnResult(index, turn.prompt)
                calls_before = len(run.extra.get("calls", []))
                tokens_before = len(run.tool_tokens)
                events_before = len(run.tool_events)
                turn_started = time.perf_counter()
                ws.send_json({"text": turn.prompt})
                result.reply, result.timed_out = _receive_turn(ws, run, turn_timeout_s, result.approvals_denied)
                result.duration_s = time.perf_counter() - turn_started
                result.calls = run.extra.get("calls", [])[calls_before:]
                result.tool_events = [_event_record(e) for e in run.tool_events[events_before:]]
                tokens = run.tool_tokens[tokens_before:]
                over = [t for t in tokens if t > rd._TOOL_TOKEN_BUDGET]
                result.checks.append(Check(
                    f"every call within the {rd._TOOL_TOKEN_BUDGET:,}-token tool budget", not over,
                    f"{len(over)}/{len(tokens)} over, max {max(tokens, default=0)}",
                ))
                result.checks.append(Check("model made at least one call", bool(tokens), f"{len(tokens)} calls"))
                _measure_turn(case, turn, index, run, freecadcmd, result, engine)
                outcome.turns.append(result)
    except Exception as exc:  # noqa: BLE001 — a crashed case is reported, not fatal to the suite
        outcome.error = redact(f"{type(exc).__name__}: {exc}")[:400]
    outcome.duration_s = time.perf_counter() - started
    return outcome
