"""Deterministic resolver: a Sketch Constraint Graph in, exact geometry out.

``resolve_sketch(graph)`` owns every number of a sketch-originated part:

- it reads each callout's text (``"Ø8"``, ``"M4"``, ``"R3"``, ``"2 in"``)
  into millimetres; a thread callout on a hole becomes the ISO 273
  clearance diameter for the requested fit;
- it places every feature from the base body's dimensions and the
  feature's qualitative pattern (centred, four corners, bolt circle,
  linear), with no model arithmetic;
- it checks the result: each hole keeps a minimum ligament to the part's
  edges, to the bore and to its neighbours, a bolt circle fits between the
  bore and the rim, an enclosure's walls leave a cavity, and a fillet or
  chamfer is clamped below the thinnest wall it rounds;
- it refuses, with one structured clarification per problem, when a
  dimension is missing, read with low confidence, given twice with
  different values, or when the part breaks a check. It never guesses.

The output is a list of ordinary tool calls (``create_freecad_box``,
``create_freecad_cylinder``, ``perform_freecad_boolean``,
``perform_freecad_edge_operation``, ``create_freecad_feature_on_face``), so
a sketch-built part is recorded, rebuilt, exported and edited
(``update_cad_parameters``) exactly like one built call by call.

Placement follows FreeCAD: a box by its minimum corner, a cylinder by its
base centre, Z up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from dana.plugins.vision.sketch_constraints import (
    BASE_FIELDS,
    FEATURE_FIELDS,
    FEATURE_OPTIONAL_FIELDS,
    Callout,
    Feature,
    SketchGraph,
    parse_callout,
)

# ISO 273 clearance holes (mm) for metric bolts: close, normal (medium), loose.
ISO_273_CLEARANCE: dict[float, tuple[float, float, float]] = {
    1.6: (1.7, 1.8, 2.0),
    2.0: (2.2, 2.4, 2.6),
    2.5: (2.7, 2.9, 3.1),
    3.0: (3.2, 3.4, 3.6),
    4.0: (4.3, 4.5, 4.8),
    5.0: (5.3, 5.5, 5.8),
    6.0: (6.4, 6.6, 7.0),
    8.0: (8.4, 9.0, 10.0),
    10.0: (10.5, 11.0, 12.0),
    12.0: (13.0, 13.5, 14.5),
    14.0: (15.0, 15.5, 16.5),
    16.0: (17.0, 17.5, 18.5),
    20.0: (21.0, 22.0, 24.0),
}
_FIT_INDEX = {"close": 0, "normal": 1, "loose": 2}

# The thinnest material left between a feature and an edge, the bore or
# another feature. A hole also keeps half its own diameter.
MIN_WALL_MM = 1.0
# A fillet or chamfer may round at most this share of the thinnest wall.
EDGE_BREAK_SHARE = 0.45
# Cutting tools start and end this far outside the material.
OVERSHOOT_MM = 1.0

_UNIT_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4}
_DIAMETER_FIELDS = frozenset(
    {"diameter", "bore_diameter", "flange_diameter", "bolt_circle_diameter", "countersink_diameter", "hole_diameter"}
)
_RADIUS_FIELDS = frozenset({"radius"})
# Where a "t = 5" thickness callout may go (RC2).
_THICKNESS_FIELDS = frozenset({"thickness", "flange_thickness", "wall", "floor"})


@dataclass(frozen=True)
class Clarification:
    """One thing the resolver needs a person to settle. ``issue`` is
    ``missing``, ``conflict``, ``low_confidence``, ``violation`` or
    ``unsupported``."""

    target: str
    issue: str
    question: str
    readings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"target": self.target, "issue": self.issue, "question": self.question}
        if self.readings:
            out["readings"] = list(self.readings)
        return out


@dataclass
class Resolution:
    ok: bool
    name: str
    parameters: dict[str, float] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    positions: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    clarifications: list[Clarification] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    extents: tuple[float, float, float] | None = None
    # Exact solid volume (mm³) when the part has only prisms and cylinders;
    # None once a fillet, chamfer or countersink is involved.
    volume: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "name": self.name,
            "parameters": self.parameters,
            "sources": self.sources,
            "positions": {k: [list(p) for p in v] for k, v in self.positions.items()},
            "steps": self.steps,
            "clarifications": [c.to_dict() for c in self.clarifications],
            "notes": self.notes,
            "extents": list(self.extents) if self.extents else None,
            "volume": self.volume,
        }


def _num(value: float) -> float:
    return round(float(value), 6)


@dataclass(frozen=True)
class _Region:
    """Where a feature group sits: a rectangle (or disc) on one face.
    ``centre`` is a 3D point on the surface, ``u``/``v`` unit axes in the
    face, ``normal`` points out of the material, ``depth`` is the material's
    thickness along -normal. ``half_u``/``half_v`` bound a rectangle;
    ``outer``/``inner`` bound a disc (``inner`` is the bore or tube, 0 if
    none). ``face`` names the bounding-box face a side feature is cut on;
    ``face_centre`` is that face's centre (side features are given relative
    to it)."""

    centre: tuple[float, float, float]
    u: tuple[float, float, float]
    v: tuple[float, float, float]
    normal: tuple[float, float, float]
    depth: float
    half_u: float = 0.0
    half_v: float = 0.0
    outer: float = 0.0
    inner: float = 0.0
    face: str = "top"
    face_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def circular(self) -> bool:
        return self.outer > 0

    @property
    def vertical(self) -> bool:
        return abs(self.normal[2]) == 1.0

    def point(self, lu: float, lv: float) -> tuple[float, float, float]:
        return tuple(_num(c + lu * a + lv * b) for c, a, b in zip(self.centre, self.u, self.v))  # type: ignore[return-value]


# The face tool's own axes (dana.plugins.freecad.ir._FACE_U_AXIS/_V_AXIS),
# repeated here so this module stays free of FreeCAD imports.
_FACE_U = {"front": (1.0, 0.0, 0.0), "back": (-1.0, 0.0, 0.0), "right": (0.0, 1.0, 0.0), "left": (0.0, -1.0, 0.0)}
_FACE_V = {face: (0.0, 0.0, 1.0) for face in _FACE_U}


class _Resolver:
    def __init__(self, graph: SketchGraph) -> None:
        self.graph = graph
        self.res = Resolution(ok=False, name=graph.base.name)
        self.by_target: dict[str, list[Callout]] = {}
        for callout in graph.callouts:
            self.by_target.setdefault(callout.target, []).append(callout)
        self.counter = 0
        self.body = ""
        self.edge_relief = 0.0
        self.exact = True
        self.volume = 0.0
        self.thin = 0.0  # the thinnest wall, for clamping an edge break
        self.bore: tuple[float | None, float] = (None, 0.0)  # diameter, length
        self.cavity: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self.pending: list[tuple[Feature, _Region, list[tuple[float, float, float]], tuple[float, float]]] = []

    # --- reading callouts ---------------------------------------------------------

    def ask(self, target: str, issue: str, question: str, readings: tuple[str, ...] = ()) -> None:
        self.res.clarifications.append(Clarification(target, issue, question, readings))

    def value(self, target: str, *, required: bool = True, fit: str = "normal", thread_ok: bool = False) -> float | None:
        """The millimetre value of ``target``'s callouts, or None (with a
        clarification when ``required`` or when the readings disagree)."""
        callouts = self.by_target.get(target, [])
        if not callouts:
            if required:
                self.ask(target, "missing", f"The sketch gives no value for {target}. What is it?")
            return None
        trusted = [c for c in callouts if c.confidence != "low"]
        if not trusted:
            self.ask(target, "low_confidence", f"{target} was read as {_quote(callouts)} with low confidence. "
                     "Please confirm it.", tuple(c.text for c in callouts))
            return None
        field_name = target.split(".", 1)[1]
        readings: dict[float, list[str]] = {}
        for callout in trusted:
            mm = self.to_mm(target, field_name, callout, fit=fit, thread_ok=thread_ok)
            if mm is None:
                return None
            readings.setdefault(_num(mm), []).append(callout.text)
        if len(readings) > 1:
            self.ask(target, "conflict", f"{target} is given as {_quote(trusted)}. Which is right?",
                     tuple(c.text for c in trusted))
            return None
        mm = next(iter(readings))
        if mm <= 0:
            self.ask(target, "violation", f"{target} must be greater than zero (read {_quote(trusted)}).")
            return None
        ignored = [c.text for c in callouts if c.confidence == "low"]
        if ignored:
            self.res.notes.append(f"{target}: ignored a low-confidence reading ({', '.join(ignored)}).")
        if any(c.confidence == "medium" for c in trusted):
            self.res.notes.append(f"{target} = {mm:g} mm was read with medium confidence.")
        self.res.parameters[target] = mm
        self.res.sources[target] = trusted[0].text
        return mm

    def to_mm(self, target: str, field_name: str, callout: Callout, *, fit: str, thread_ok: bool) -> float | None:
        parsed = parse_callout(callout.text)
        assert parsed is not None  # the schema refused anything else
        scale = _UNIT_MM[str(parsed["unit"] or callout.unit)]
        number = float(parsed["number"]) * scale  # type: ignore[arg-type]
        symbol = parsed["symbol"]
        if symbol == "M":
            if not thread_ok:
                self.ask(target, "violation", f"{target} reads {callout.text!r}, a thread size; only a hole's "
                         "diameter can be a thread. What size is meant?", (callout.text,))
                return None
            nominal = float(parsed["number"])  # type: ignore[arg-type]
            if nominal not in ISO_273_CLEARANCE:
                self.ask(target, "unsupported", f"{target}: no ISO 273 clearance for {callout.text!r}. "
                         "Give the hole diameter.", (callout.text,))
                return None
            clearance = ISO_273_CLEARANCE[nominal][_FIT_INDEX[fit]]
            self.res.notes.append(f"{target}: {callout.text} -> {clearance:g} mm clearance hole (ISO 273, {fit} fit).")
            return clearance
        if symbol == "T":
            if field_name in _THICKNESS_FIELDS:
                return number
            self.ask(target, "violation", f"{target} reads {callout.text!r}, a thickness, but {field_name} is not "
                     "a thickness. What is it?", (callout.text,))
            return None
        if field_name in _DIAMETER_FIELDS:
            return number * 2 if symbol == "R" else number
        if field_name in _RADIUS_FIELDS:
            return number / 2 if symbol == "Ø" else number
        if symbol is not None:
            self.ask(target, "violation", f"{target} reads {callout.text!r}, but it is a length, not a "
                     "diameter or radius. What is it?", (callout.text,))
            return None
        return number

    def count_of(self, feature: Feature) -> int | None:
        """The feature's count: its own ``count``, a callout's "4x" prefix,
        or the pattern's fixed count; refuses a disagreement."""
        stated = {feature.count} if feature.count else set()
        for callout in self.graph.callouts:
            if callout.target.startswith(f"{feature.id}.") and callout.confidence != "low":
                prefix = parse_callout(callout.text)["count"]  # type: ignore[index]
                if prefix:
                    stated.add(int(prefix))  # type: ignore[arg-type]
        fixed = {"symmetric_4_corner": 4, "single": 1}.get(feature.pattern)
        if fixed is not None:
            stated.add(fixed)
        if len(stated) > 1:
            self.ask(f"{feature.id}.count", "conflict",
                     f"{feature.id}: the sketch implies {sorted(stated)} {feature.kind}s. How many are there?")
            return None
        if not stated:
            self.ask(f"{feature.id}.count", "missing", f"{feature.id}: how many {feature.kind}s are on the "
                     f"{feature.pattern.replace('_', ' ')}?")
            return None
        return stated.pop()

    # --- emitting tool calls -------------------------------------------------------

    def emit(self, tool_id: str, **arguments: Any) -> str:
        """Appends a tool call; returns the name later calls use for its
        result. An edge operation takes no name, so later calls refer to it
        as ``"$<step index>"`` and the executor substitutes the name the
        engine gave it."""
        self.res.steps.append({"tool_id": tool_id, "arguments": arguments})
        return str(arguments["name"]) if "name" in arguments else f"${len(self.res.steps) - 1}"

    def fresh(self, stem: str) -> str:
        self.counter += 1
        return f"{stem}{self.counter}"

    def cut(self, tool: str) -> None:
        self.body = self.emit("perform_freecad_boolean", operation="cut", base_object=self.body, tool_object=tool,
                              name=self.fresh("Body"))

    def fuse(self, names: list[str], name: str) -> str:
        if len(names) == 1:
            return names[0]
        if len(names) == 2:
            return self.emit("perform_freecad_boolean", operation="union", base_object=names[0],
                             tool_object=names[1], name=name)
        return self.emit("perform_freecad_boolean", operation="union", objects=names, name=name)

    def cylinder(self, name: str, radius: float, height: float, at: tuple[float, float, float]) -> str:
        return self.emit("create_freecad_cylinder", name=name, radius=_num(radius), height=_num(height),
                         placement_x=_num(at[0]), placement_y=_num(at[1]), placement_z=_num(at[2]))

    def box(self, name: str, size: tuple[float, float, float], at: tuple[float, float, float]) -> str:
        return self.emit("create_freecad_box", name=name, length=_num(size[0]), width=_num(size[1]),
                         height=_num(size[2]), placement_x=_num(at[0]), placement_y=_num(at[1]),
                         placement_z=_num(at[2]))


def _quote(callouts: list[Callout]) -> str:
    return " and ".join(repr(c.text) for c in callouts)


# --- base bodies ----------------------------------------------------------------------


def _base(r: _Resolver) -> dict[str, _Region] | None:
    """Builds the stock (before any edge break) and returns the regions its
    features may sit on, by face name."""
    kind = r.graph.base.kind
    required, optional = BASE_FIELDS[kind]
    dims = {f: r.value(f"base.{f}") for f in required}
    dims.update({f: r.value(f"base.{f}", required=False) for f in optional})
    if any(dims[f] is None for f in required):
        return None
    return _BUILDERS[kind](r, dims)


def _plate(r: _Resolver, d: dict[str, float | None]) -> dict[str, _Region]:
    length, width, t = d["length"], d["width"], d["thickness"]
    r.body = r.box("Stock", (length, width, t), (0, 0, 0))
    r.res.extents = (length, width, t)
    r.volume = length * width * t
    r.thin = t
    top = _Region((length / 2, width / 2, t), (1, 0, 0), (0, 1, 0), (0, 0, 1), t, half_u=length / 2, half_v=width / 2)
    bottom = _Region((length / 2, width / 2, 0), (1, 0, 0), (0, -1, 0), (0, 0, -1), t,
                     half_u=length / 2, half_v=width / 2, face="bottom")
    return {"top": top, "bottom": bottom}


def _l_bracket(r: _Resolver, d: dict[str, float | None]) -> dict[str, _Region] | None:
    length, width, height, t = d["length"], d["width"], d["height"], d["thickness"]
    if length <= t or height <= t:
        r.ask("base.thickness", "violation", f"An L-bracket {t:g} mm thick needs legs longer than that "
              f"(length {length:g}, height {height:g}). Which value is wrong?")
        return None
    leg = r.box("BaseLeg", (length, width, t), (0, 0, 0))
    upright = r.box("Upright", (t, width, height), (0, 0, 0))
    r.body = r.fuse([leg, upright], "Stock")
    r.res.extents = (length, width, height)
    r.volume = length * width * t + t * width * (height - t)
    r.thin = t
    # Holes in the base leg stay clear of the upright; holes in the upright
    # stay above the base leg.
    top = _Region(((t + length) / 2, width / 2, t), (1, 0, 0), (0, 1, 0), (0, 0, 1), t,
                  half_u=(length - t) / 2, half_v=width / 2)
    upright_face = _Region((0, width / 2, (t + height) / 2), _FACE_U["left"], _FACE_V["left"], (-1, 0, 0), t,
                           half_u=width / 2, half_v=(height - t) / 2, face="left",
                           face_centre=(0, width / 2, height / 2))
    return {"top": top, "upright": upright_face}


def _flange(r: _Resolver, d: dict[str, float | None]) -> dict[str, _Region] | None:
    diameter, t, bore = d["diameter"], d["thickness"], d["bore_diameter"]
    if bore is not None and bore >= diameter - 2 * MIN_WALL_MM:
        r.ask("base.bore_diameter", "violation", f"A {bore:g} mm bore leaves no rim in a {diameter:g} mm flange. "
              "Which value is wrong?")
        return None
    r.body = r.cylinder("Stock", diameter / 2, t, (0, 0, 0))
    r.res.extents = (diameter, diameter, t)
    r.volume = math.pi * (diameter / 2) ** 2 * t
    r.thin = t
    r.bore = (bore, t)
    top = _Region((0, 0, t), (1, 0, 0), (0, 1, 0), (0, 0, 1), t, outer=diameter / 2, inner=(bore or 0) / 2)
    return {"top": top}


def _spacer(r: _Resolver, d: dict[str, float | None]) -> dict[str, _Region] | None:
    diameter, length = d["diameter"], d["length"]
    bore, flange_d, flange_t = d["bore_diameter"], d["flange_diameter"], d["flange_thickness"]
    if (flange_d is None) != (flange_t is None):
        missing = "base.flange_thickness" if flange_t is None else "base.flange_diameter"
        r.ask(missing, "missing", f"The spacer's flange needs both a diameter and a thickness; {missing} is missing.")
        return None
    if bore is not None and bore >= diameter - 2 * MIN_WALL_MM:
        r.ask("base.bore_diameter", "violation", f"A {bore:g} mm bore leaves no wall in a {diameter:g} mm tube.")
        return None
    if flange_d is not None and (flange_d <= diameter or flange_t >= length):
        r.ask("base.flange_diameter", "violation", f"A flange {flange_d:g} mm across and {flange_t:g} mm thick "
              f"must be wider than the {diameter:g} mm tube and thinner than its {length:g} mm length.")
        return None
    tube = r.cylinder("Tube", diameter / 2, length, (0, 0, 0))
    r.volume = math.pi * (diameter / 2) ** 2 * length
    r.thin = (diameter - (bore or 0)) / 2
    regions: dict[str, _Region] = {}
    if flange_d is not None:
        flange = r.cylinder("FlangeRing", flange_d / 2, flange_t, (0, 0, 0))
        r.body = r.fuse([flange, tube], "Stock")
        r.volume += math.pi * ((flange_d / 2) ** 2 - (diameter / 2) ** 2) * flange_t
        r.thin = min(r.thin, flange_t)
        regions["top"] = _Region((0, 0, flange_t), (1, 0, 0), (0, 1, 0), (0, 0, 1), flange_t,
                                 outer=flange_d / 2, inner=diameter / 2)
    else:
        r.body = tube
    width = flange_d or diameter
    r.res.extents = (width, width, length)
    r.bore = (bore, length)
    return regions


def _enclosure(r: _Resolver, d: dict[str, float | None]) -> dict[str, _Region] | None:
    length, width, height, wall = d["length"], d["width"], d["height"], d["wall"]
    floor = d["floor"] if d["floor"] is not None else wall
    if 2 * wall >= min(length, width) - 2 * MIN_WALL_MM or floor >= height - MIN_WALL_MM:
        r.ask("base.wall", "violation", f"{wall:g} mm walls and a {floor:g} mm floor leave no cavity in "
              f"{length:g} × {width:g} × {height:g} mm. Which value is wrong?")
        return None
    r.res.parameters.setdefault("base.floor", floor)
    r.body = r.box("Stock", (length, width, height), (0, 0, 0))
    r.cavity = ((length - 2 * wall, width - 2 * wall, height - floor), (wall, wall, floor))
    r.res.extents = (length, width, height)
    r.volume = length * width * height - (length - 2 * wall) * (width - 2 * wall) * (height - floor)
    r.thin = min(wall, floor)
    inner_u, inner_w, side_v = (length - 2 * wall) / 2, (width - 2 * wall) / 2, (height - floor) / 2
    mid_z = (floor + height) / 2
    return {
        # Standoffs stand on the floor inside; floor holes go through it.
        "top": _Region((length / 2, width / 2, floor), (1, 0, 0), (0, 1, 0), (0, 0, 1), floor,
                       half_u=inner_u, half_v=inner_w),
        "bottom": _Region((length / 2, width / 2, 0), (1, 0, 0), (0, -1, 0), (0, 0, -1), floor,
                          half_u=inner_u, half_v=inner_w, face="bottom"),
        "front": _Region((length / 2, 0, mid_z), _FACE_U["front"], _FACE_V["front"], (0, -1, 0), wall,
                         half_u=inner_u, half_v=side_v, face="front", face_centre=(length / 2, 0, height / 2)),
        "back": _Region((length / 2, width, mid_z), _FACE_U["back"], _FACE_V["back"], (0, 1, 0), wall,
                        half_u=inner_u, half_v=side_v, face="back", face_centre=(length / 2, width, height / 2)),
        "left": _Region((0, width / 2, mid_z), _FACE_U["left"], _FACE_V["left"], (-1, 0, 0), wall,
                        half_u=inner_w, half_v=side_v, face="left", face_centre=(0, width / 2, height / 2)),
        "right": _Region((length, width / 2, mid_z), _FACE_U["right"], _FACE_V["right"], (1, 0, 0), wall,
                         half_u=inner_w, half_v=side_v, face="right", face_centre=(length, width / 2, height / 2)),
    }


_BUILDERS = {"plate": _plate, "l_bracket": _l_bracket, "flange": _flange, "spacer": _spacer, "enclosure": _enclosure}


# --- feature layout -------------------------------------------------------------------


def _layout(r: _Resolver, feature: Feature, region: _Region, count: int, half: tuple[float, float]) -> list[tuple[float, float]] | None:
    """Local (u, v) centres of ``feature``'s instances in ``region``.
    ``half`` is one instance's half-size along u and v (its radius twice
    for a hole)."""
    fid = feature.id
    if feature.pattern == "single":
        if not feature.centered:
            r.ask(f"{fid}.position", "unsupported", f"{fid} is off-centre; the sketch resolver places single "
                  "features at the face centre only. Where should it go?")
            return None
        return [(0.0, 0.0)]
    if feature.pattern == "linear":
        spacing = r.value(f"{fid}.spacing") if count > 1 else 0.0
        if spacing is None:
            return None
        return [((i - (count - 1) / 2) * spacing, 0.0) for i in range(count)]
    if feature.pattern == "bolt_circle":
        pcd = r.value(f"{fid}.bolt_circle_diameter")
        if pcd is None:
            return None
        start = math.radians(feature.start_angle_deg)
        return [
            (_num(pcd / 2 * math.cos(start + 2 * math.pi * i / count)), _num(pcd / 2 * math.sin(start + 2 * math.pi * i / count)))
            for i in range(count)
        ]
    # symmetric_4_corner: a margin from each edge to the centres, or the
    # spacing between centres; both must agree.
    if region.circular:
        r.ask(f"{fid}.pattern", "unsupported", f"{fid}: four corner holes need a rectangular face; on a round "
              "part, is it a bolt circle?")
        return None
    has_margin = f"{fid}.edge_margin" in r.by_target
    has_spacing = f"{fid}.spacing_x" in r.by_target or f"{fid}.spacing_y" in r.by_target
    if not has_margin and not has_spacing:
        r.ask(f"{fid}.edge_margin", "missing", f"{fid}: the sketch gives neither the edge margin nor the hole "
              "spacing of the four corner holes. How far is each hole centre from the edges?")
        return None
    su = sv = None
    if has_margin:
        margin = r.value(f"{fid}.edge_margin")
        if margin is None:
            return None
        su, sv = 2 * (region.half_u - margin), 2 * (region.half_v - margin)
    if has_spacing:
        given_u = r.value(f"{fid}.spacing_x", required=su is None)
        given_v = r.value(f"{fid}.spacing_y", required=sv is None)
        for axis, given, derived in (("spacing_x", given_u, su), ("spacing_y", given_v, sv)):
            if given is not None and derived is not None and abs(given - derived) > 1e-6:
                r.ask(f"{fid}.{axis}", "conflict", f"{fid}: a {r.res.parameters[f'{fid}.edge_margin']:g} mm edge "
                      f"margin puts the centres {derived:g} mm apart, but the sketch says {given:g} mm. Which is right?")
                return None
        su = given_u if given_u is not None else su
        sv = given_v if given_v is not None else sv
    if su is None or sv is None or su <= 0 or sv <= 0:
        r.ask(f"{fid}.edge_margin", "violation", f"{fid}: the corner pattern does not fit the face.")
        return None
    return [(-su / 2, -sv / 2), (su / 2, -sv / 2), (su / 2, sv / 2), (-su / 2, sv / 2)]


def _check_fit(r: _Resolver, fid: str, region: _Region, centres: list[tuple[float, float]],
               half: tuple[float, float], hole: bool) -> bool:
    """Every instance inside its face with a ligament to each edge, to the
    bore and to each other."""
    ligament = max(MIN_WALL_MM, half[0]) if hole else MIN_WALL_MM
    edge_room = ligament + r.edge_relief
    for lu, lv in centres:
        if region.circular:
            reach = math.hypot(lu, lv) + half[0]
            if reach > region.outer - edge_room + 1e-9:
                r.ask(f"{fid}.position", "violation",
                      f"{fid} reaches {reach:g} mm from the centre; the rim is at {region.outer:g} mm and "
                      f"needs a {edge_room:g} mm ligament. Is the bolt circle or the size wrong?")
                return False
            if region.inner and math.hypot(lu, lv) - half[0] < region.inner + ligament - 1e-9:
                r.ask(f"{fid}.position", "violation",
                      f"{fid} comes within {ligament:g} mm of the {2 * region.inner:g} mm bore/tube. Is the bolt "
                      "circle or the size wrong?")
                return False
        else:
            room_u = region.half_u - abs(lu) - half[0]
            room_v = region.half_v - abs(lv) - half[1]
            if min(room_u, room_v) < edge_room - 1e-9:
                r.ask(f"{fid}.edge_margin", "violation",
                      f"{fid} leaves {min(room_u, room_v):g} mm to the edge of the face; it needs at least "
                      f"{edge_room:g} mm. Is the margin or the size wrong?")
                return False
    for i, a in enumerate(centres):
        for b in centres[i + 1:]:
            if hole:
                gap = math.dist(a, b) - 2 * half[0]
            else:
                gap = max(abs(a[0] - b[0]) - 2 * half[0], abs(a[1] - b[1]) - 2 * half[1])
            if gap < ligament - 1e-9:
                r.ask(f"{fid}.spacing", "violation", f"{fid}: neighbouring instances are {gap:g} mm apart; they "
                      f"need at least {ligament:g} mm between them.")
                return False
    return True


def _feature(r: _Resolver, feature: Feature, regions: dict[str, _Region]) -> None:
    fid, kind = feature.id, feature.kind
    region = regions.get(feature.face)
    if region is None:
        r.ask(f"{fid}.face", "unsupported", f"{fid}: a {r.graph.base.kind.replace('_', '-')} has no "
              f"'{feature.face}' face for features (it has: {', '.join(sorted(regions)) or 'none'}).")
        return
    if kind == "standoff" and (r.graph.base.kind != "enclosure" or feature.face != "top"):
        r.ask(f"{fid}.face", "unsupported", f"{fid}: standoffs go on an enclosure's floor (face 'top').")
        return
    count = r.count_of(feature)
    if count is None:
        return
    for name in FEATURE_FIELDS[kind]:
        if f"{fid}.{name}" not in r.res.parameters:
            r.value(f"{fid}.{name}", fit=feature.fit, thread_ok=(kind == "hole" and name == "diameter"))
    for name in FEATURE_OPTIONAL_FIELDS.get(kind, ()):
        r.value(f"{fid}.{name}", required=False)
    if any(f"{fid}.{n}" not in r.res.parameters for n in FEATURE_FIELDS[kind]):
        return
    p = r.res.parameters
    if kind in ("hole", "standoff"):
        half = (p[f"{fid}.diameter"] / 2, p[f"{fid}.diameter"] / 2)
    else:  # slot / cutout: length along u, width along v
        half = (p[f"{fid}.length"] / 2, p[f"{fid}.width"] / 2)
    centres = _layout(r, feature, region, count, half)
    if centres is None or not _check_fit(r, fid, region, centres, half, hole=kind in ("hole", "standoff")):
        return
    points = [region.point(lu, lv) for lu, lv in centres]
    if kind == "slot":
        r.res.notes.append(f"{fid}: cut as a straight {p[f'{fid}.length']:g} × {p[f'{fid}.width']:g} mm slot "
                           "with square ends (no rounded-end profile).")
    r.res.positions[fid] = points
    r.pending.append((feature, region, points, half))


def _emit_feature(r: _Resolver, feature: Feature, region: _Region, points: list[tuple[float, float, float]],
                  half: tuple[float, float]) -> None:
    fid, kind, p = feature.id, feature.kind, r.res.parameters
    depth = p.get(f"{fid}.depth")
    if depth is not None and depth > region.depth + 1e-9:
        r.ask(f"{fid}.depth", "violation", f"{fid} is {depth:g} mm deep in {region.depth:g} mm of material.")
        return
    through = depth is None or abs(depth - region.depth) < 1e-9
    cut_depth = region.depth if through else depth
    stem = fid[:1].upper() + fid[1:]
    if kind == "standoff":
        height = p[f"{fid}.height"]
        posts = [r.cylinder(f"{stem}{i}", half[0], height, pt) for i, pt in enumerate(points, 1)]
        r.body = r.emit("perform_freecad_boolean", operation="union", objects=[r.body, *posts], name=r.fresh("Body")) \
            if len(posts) > 1 else r.emit("perform_freecad_boolean", operation="union", base_object=r.body,
                                          tool_object=posts[0], name=r.fresh("Body"))
        r.volume += len(points) * math.pi * half[0] ** 2 * height
        pilot = p.get(f"{fid}.hole_diameter")
        if pilot is not None:
            if pilot >= 2 * half[0] - 2 * MIN_WALL_MM or height <= 2 * OVERSHOOT_MM:
                r.ask(f"{fid}.hole_diameter", "violation", f"{fid}: a {pilot:g} mm hole leaves no wall in a "
                      f"{2 * half[0]:g} mm standoff.")
                return
            # A blind pilot hole from the top, stopping 1 mm above the floor.
            blind = height - OVERSHOOT_MM
            holes = [r.cylinder(f"{stem}Pilot{i}", pilot / 2, blind + OVERSHOOT_MM,
                                (pt[0], pt[1], pt[2] + OVERSHOOT_MM)) for i, pt in enumerate(points, 1)]
            r.cut(r.fuse(holes, f"{stem}Pilots"))
            r.volume -= len(points) * math.pi * (pilot / 2) ** 2 * blind
        return
    countersink = p.get(f"{fid}.countersink_diameter")
    if region.vertical and countersink is None:
        # A Z-axis cut: tool solids placed absolutely, fused, cut once.
        top = region.centre[2] if region.normal[2] > 0 else region.centre[2] + region.depth
        bottom = top - cut_depth if region.normal[2] > 0 else region.centre[2]
        z0 = bottom - (OVERSHOOT_MM if through or region.normal[2] < 0 else 0)
        z1 = top + (OVERSHOOT_MM if region.normal[2] > 0 or through else 0)
        if region.normal[2] < 0 and not through:
            z0, z1 = region.centre[2] - OVERSHOOT_MM, region.centre[2] + cut_depth
        tools = []
        for i, pt in enumerate(points, 1):
            if kind == "hole":
                tools.append(r.cylinder(f"{stem}{i}", half[0], z1 - z0, (pt[0], pt[1], z0)))
            else:
                tools.append(r.box(f"{stem}{i}", (2 * half[0], 2 * half[1], z1 - z0),
                                   (pt[0] - half[0], pt[1] - half[1], z0)))
        r.cut(r.fuse(tools, f"{stem}Tools"))
        area = math.pi * half[0] ** 2 if kind == "hole" else 4 * half[0] * half[1]
        r.volume -= len(points) * area * cut_depth
        return
    # A side face, or a countersunk hole: the face tool, one call per
    # instance. On a Z face that is only right where the face is the part's
    # own bounding-box face (a plate's top or bottom, a flange's top).
    face = region.face
    if region.vertical and (r.graph.base.kind, face) not in (("plate", "top"), ("plate", "bottom"), ("flange", "top")):
        r.ask(f"{fid}.countersink_diameter", "unsupported", f"{fid}: a countersink here is not on the part's "
              "outer face; countersinks go on a plate's top or bottom or a flange's top.")
        return
    if countersink is not None and countersink <= 2 * half[0]:
        r.ask(f"{fid}.countersink_diameter", "violation", f"{fid}: a {countersink:g} mm countersink must be wider "
              f"than the {2 * half[0]:g} mm hole.")
        return
    face_centre = region.face_centre if not region.vertical else _vertical_face_centre(r, region)
    for i, pt in enumerate(points, 1):
        u, v = _uv_on(region, face_centre, pt)
        args: dict[str, Any] = {"object_name": r.body, "face": face, "u": u, "v": v,
                                "extent": _num(cut_depth + (OVERSHOOT_MM if through and not region.vertical else 0)),
                                "operation": "cut", "name": r.fresh("Body")}
        if kind == "hole":
            args.update(shape="circle", radius=_num(half[0]))
            if countersink is not None:
                args["countersink_diameter"] = _num(countersink)
                r.exact = False
        else:
            args.update(shape="rectangle", width=_num(2 * half[0]), length=_num(2 * half[1]))
        r.body = r.emit("create_freecad_feature_on_face", **args)
    if countersink is None:
        area = math.pi * half[0] ** 2 if kind == "hole" else 4 * half[0] * half[1]
        r.volume -= len(points) * area * cut_depth


def _vertical_face_centre(r: _Resolver, region: _Region) -> tuple[float, float, float]:
    ex = r.res.extents or (0, 0, 0)
    if r.graph.base.kind in ("flange", "spacer"):
        return (0.0, 0.0, region.centre[2])
    return (ex[0] / 2, ex[1] / 2, region.centre[2])


def _uv_on(region: _Region, face_centre: tuple[float, float, float], p: tuple[float, float, float]) -> tuple[float, float]:
    d = [a - b for a, b in zip(p, face_centre)]
    if region.vertical:
        u_axis = (1.0, 0.0, 0.0)
        v_axis = (0.0, 1.0, 0.0) if region.face == "top" else (0.0, -1.0, 0.0)
    else:
        u_axis, v_axis = _FACE_U[region.face], _FACE_V[region.face]
    return (_num(sum(x * y for x, y in zip(d, u_axis))), _num(sum(x * y for x, y in zip(d, v_axis))))


# --- edge breaks ----------------------------------------------------------------------


def _edge_breaks(r: _Resolver) -> None:
    """Fillets and chamfers round the stock's edges before any feature is
    cut (so holes keep sharp edges), clamped below the thinnest wall."""
    for feature in r.graph.features:
        if feature.kind not in ("fillet", "chamfer"):
            continue
        name = "radius" if feature.kind == "fillet" else "size"
        size = r.value(f"{feature.id}.{name}")
        if size is None:
            continue
        limit = _num(math.floor(EDGE_BREAK_SHARE * r.thin * 10) / 10)
        if size > limit:
            r.res.notes.append(f"{feature.id}.{name}: {size:g} mm clamped to {limit:g} mm "
                               f"({EDGE_BREAK_SHARE:.0%} of the thinnest wall, {r.thin:g} mm).")
            size = limit
            r.res.parameters[f"{feature.id}.{name}"] = size
        if size <= 0:
            r.ask(f"{feature.id}.{name}", "violation", f"{feature.id}: walls {r.thin:g} mm thin leave no room for "
                  f"a {feature.kind}.")
            continue
        r.body = r.emit("perform_freecad_edge_operation", operation=feature.kind, target_object=r.body,
                        value=_num(size))
        r.edge_relief = max(r.edge_relief, size)
        r.exact = False


# --- entry point ----------------------------------------------------------------------


def _audit(r: _Resolver, feature: Feature) -> None:
    """The questions ``feature`` raises on its own (its count, sizes and
    pattern dimensions), for a sketch whose base could not be resolved."""
    fid, kind = feature.id, feature.kind
    if kind in ("fillet", "chamfer"):
        r.value(f"{fid}.{'radius' if kind == 'fillet' else 'size'}")
        return
    count = r.count_of(feature)
    for name in FEATURE_FIELDS[kind]:
        r.value(f"{fid}.{name}", fit=feature.fit, thread_ok=(kind == "hole" and name == "diameter"))
    if feature.pattern == "bolt_circle":
        r.value(f"{fid}.bolt_circle_diameter")
    elif feature.pattern == "linear" and (count or 0) > 1:
        r.value(f"{fid}.spacing")
    elif feature.pattern == "symmetric_4_corner" and not any(
        f"{fid}.{name}" in r.by_target for name in ("edge_margin", "spacing_x", "spacing_y")
    ):
        r.ask(f"{fid}.edge_margin", "missing", f"{fid}: the sketch gives neither the edge margin nor the hole "
              "spacing of the four corner holes. How far is each hole centre from the edges?")



def resolve_sketch(graph: SketchGraph | dict[str, Any]) -> Resolution:
    """Every number of the part ``graph`` describes, as tool calls, or the
    clarifications that stop it. Pure: runs nothing."""
    if not isinstance(graph, SketchGraph):
        graph = SketchGraph.model_validate(graph)
    r = _Resolver(graph)
    regions = _base(r)
    if regions is None:
        # Still ask about every feature, so one round of questions covers
        # the whole sketch.
        for feature in graph.features:
            _audit(r, feature)
        r.res.steps = []
        return r.res
    _edge_breaks(r)
    # The cavity and the bore come after the edge break: it rounds the outside.
    if r.cavity is not None:
        size, at = r.cavity
        r.cut(r.box("Cavity", (size[0], size[1], size[2] + OVERSHOOT_MM), at))
    bore, length = r.bore
    if bore is not None:
        r.cut(r.cylinder("Bore", bore / 2, length + 2 * OVERSHOOT_MM, (0, 0, -OVERSHOOT_MM)))
        r.volume -= math.pi * (bore / 2) ** 2 * length
    for feature in graph.features:
        if feature.kind not in ("fillet", "chamfer"):
            _feature(r, feature, regions)
    if not r.res.clarifications:
        for item in r.pending:
            _emit_feature(r, *item)
    if r.res.clarifications:
        r.res.steps = []
        return r.res
    # The last call names the part, unless it is an edge operation (which
    # takes no name): then the engine's name stands, filled in on execution.
    last = r.res.steps[-1]["arguments"]
    if "name" in last:
        last["name"] = graph.base.name
    else:
        r.res.name = ""
    r.res.ok = True
    r.res.volume = _num(r.volume) if r.exact else None
    return r.res


__all__ = ("ISO_273_CLEARANCE", "MIN_WALL_MM", "Clarification", "Resolution", "resolve_sketch")
