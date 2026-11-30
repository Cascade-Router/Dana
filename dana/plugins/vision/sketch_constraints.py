"""The Sketch Constraint Graph: everything a vision model may report about a
sketch, and nothing it may not.

A sketch-to-CAD run used to hand the VLM's JSON blueprint (primitive sizes
and relationship offsets) to the chat model, which retyped those numbers
into tool calls. Perception and arithmetic were one step, so a misread or a
mis-added offset reached the CAD kernel unchecked.

This schema splits them. The vision step reports only:

- the part's topology: one base body kind and a list of features;
- qualitative relations (``centered``, ``symmetric_4_corner``,
  ``bolt_circle``, ``through_all``, which face);
- callouts: the text of each printed dimension, exactly as read
  (``"60"``, ``"Ø8"``, ``"M4"``, ``"R3"``, ``"2.5 in"``), the dimension it
  labels, and how sure the reader is.

It never reports a coordinate, a derived size or a script: every model here
forbids unknown fields, and a callout's text must parse as a dimension.
``sketch_resolver.resolve_sketch`` turns the graph into exact numbers.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Confidence = Literal["high", "medium", "low"]
Unit = Literal["mm", "cm", "in"]

BaseKind = Literal["plate", "l_bracket", "flange", "enclosure", "spacer"]
FeatureKind = Literal["hole", "slot", "cutout", "fillet", "chamfer", "standoff"]
Pattern = Literal["single", "symmetric_4_corner", "bolt_circle", "linear"]
Face = Literal["top", "bottom", "front", "back", "left", "right", "upright"]
Fit = Literal["close", "normal", "loose"]

# The dimensions each base kind needs, and the optional ones it accepts.
BASE_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "plate": (("length", "width", "thickness"), ()),
    # A base leg along X (length × width × thickness) and an upright leg at
    # x = 0 rising to ``height`` (outside dimensions).
    "l_bracket": (("length", "width", "height", "thickness"), ()),
    "flange": (("diameter", "thickness"), ("bore_diameter",)),
    # ``floor`` defaults to ``wall``.
    "enclosure": (("length", "width", "height", "wall"), ("floor",)),
    # A tube ``length`` long; an optional flange at its base.
    "spacer": (("diameter", "length"), ("bore_diameter", "flange_diameter", "flange_thickness")),
}

# The dimensions each feature kind needs, by pattern where it matters.
FEATURE_FIELDS: dict[str, tuple[str, ...]] = {
    "hole": ("diameter",),
    "slot": ("length", "width"),
    "cutout": ("length", "width"),
    "fillet": ("radius",),
    "chamfer": ("size",),
    "standoff": ("diameter", "height"),
}
FEATURE_OPTIONAL_FIELDS: dict[str, tuple[str, ...]] = {
    "hole": ("depth", "countersink_diameter"),
    "slot": ("depth",),
    "cutout": ("depth",),
    "standoff": ("hole_diameter",),
}
PATTERN_FIELDS: dict[str, tuple[str, ...]] = {
    "single": (),
    # Either the margin from each edge to a hole centre, or the centre-to-
    # centre spacing in both directions.
    "symmetric_4_corner": ("edge_margin", "spacing_x", "spacing_y"),
    "bolt_circle": ("bolt_circle_diameter",),
    "linear": ("spacing",),
}

# The fields a diameter (Ø) or radius (R) callout may measure. A Ø on a
# length (RC3's flange read: "Ø80" on base.length of a "plate") is refused
# in the graph, so the one repair pass can fix it; the resolver also asks.
DIAMETER_FIELDS = frozenset(
    {"diameter", "bore_diameter", "flange_diameter", "bolt_circle_diameter", "countersink_diameter", "hole_diameter"}
)
RADIUS_FIELDS = frozenset({"radius"})

# What each pattern looks like on a drawing (RC3): the field guide used to
# name only each pattern's fields, and a 7B VLM read four corner holes as a
# linear row, which then had no spacing to build from.
PATTERN_MEANINGS: dict[str, str] = {
    "single": "one feature",
    "symmetric_4_corner": "four, one near each corner, placed by edge_margin (edge to centre) or "
    "spacing_x/spacing_y (centre to centre)",
    "bolt_circle": "evenly spaced on a circle, placed by bolt_circle_diameter (PCD)",
    "linear": "a straight row, placed by spacing (centre to centre)",
}

# A callout's text: an optional "4x" count, an optional symbol (Ø, R, M,
# or a thickness: "t = 5", "T=2.5mm", "THK 3"), a number (decimal or a
# simple fraction), an optional unit, an optional THRU. Anything else is
# not a dimension and is refused.
_CALLOUT = re.compile(
    r"""^\s*
    (?:(?P<count>\d+)\s*[x×X]\s*)?
    (?:(?:P\.?C\.?D\.?|B\.?C\.?D\.?|B\.?C\.?)\s*)?
    (?P<symbol>Ø|⌀|DIA\.?|THK\.?|T\s*=|R|M)?\s*
    (?P<number>\d+(?:\.\d+)?(?:\s*/\s*\d+)?|\.\d+)
    \s*(?P<unit>mm|cm|in|"|″)?
    (?:\s*(?:x\s*[\d.]+)?\s*(?:THRU|THROUGH)(?:\s*ALL)?)?
    \s*$""",
    re.VERBOSE | re.IGNORECASE,
)


def parse_callout(text: str) -> dict[str, object] | None:
    """``"4x Ø8 THRU"`` -> ``{"count": 4, "symbol": "Ø", "number": 8.0,
    "unit": None}``; ``"t = 5 mm"`` -> symbol ``"T"`` (a thickness, RC2);
    ``None`` if the text is not a dimension."""
    match = _CALLOUT.match(text or "")
    if not match:
        return None
    raw = match.group("number").replace(" ", "")
    if "/" in raw:
        num, den = raw.split("/")
        if float(den) == 0:
            return None
        number = float(num) / float(den)
    else:
        number = float(raw)
    symbol = (match.group("symbol") or "").upper().rstrip(".")
    symbol = "T" if symbol.startswith("T") else {"⌀": "Ø", "DIA": "Ø"}.get(symbol, symbol)
    unit = match.group("unit")
    unit = "in" if unit in ('"', "″") else (unit.lower() if unit else None)
    return {
        "count": int(match.group("count")) if match.group("count") else None,
        "symbol": symbol or None,
        "number": number,
        "unit": unit,
    }


# Joins several wrong-target problems in one validation error (RC3).
PROBLEM_SEPARATOR = " | "


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Callout(_Strict):
    """One printed dimension, as read. ``target`` names what it measures:
    ``base.<field>`` or ``<feature id>.<field>``."""

    target: str = Field(pattern=r"^[A-Za-z][\w]*\.[a-z_]+$")
    text: str = Field(max_length=32)
    unit: Unit = "mm"
    confidence: Confidence = "high"

    @field_validator("text")
    @classmethod
    def _is_a_dimension(cls, text: str) -> str:
        if parse_callout(text) is None:
            raise ValueError(f"not a dimension callout: {text!r}")
        return text


class BaseBody(_Strict):
    kind: BaseKind
    name: str = Field(default="Part", pattern=r"^[A-Za-z][A-Za-z0-9_]{0,31}$")


class Feature(_Strict):
    """A feature and where it sits, in words. Sizes and spacings come from
    callouts targeting ``<id>.<field>``."""

    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
    kind: FeatureKind
    pattern: Pattern = "single"
    count: int | None = Field(default=None, ge=1, le=64)
    face: Face = "top"
    # ``centered`` (the default for a single feature) or an explicit
    # off-centre request that the drawing must dimension.
    centered: bool = True
    through_all: bool = True
    fit: Fit = "normal"
    # bolt_circle only: where the first hole sits, as drawn.
    start_angle_deg: Literal[0, 15, 22.5, 30, 45, 60, 90] = 0


class SketchGraph(_Strict):
    """What the vision step hands the resolver."""

    base: BaseBody
    features: list[Feature] = Field(default_factory=list, max_length=24)
    callouts: list[Callout] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _targets_exist(self) -> SketchGraph:
        ids = [f.id for f in self.features]
        if len(set(ids)) != len(ids):
            raise ValueError(f"feature ids must be unique: {ids}")
        if "base" in ids:
            raise ValueError("'base' is reserved for the base body")
        features = {f.id: f for f in self.features}
        required, optional = BASE_FIELDS[self.base.kind]
        problems: list[str] = []
        for callout in self.callouts:
            owner, field_name = callout.target.split(".", 1)
            if owner == "base":
                allowed = (*required, *optional)
            elif owner in features:
                feature = features[owner]
                allowed = (*FEATURE_FIELDS[feature.kind], *FEATURE_OPTIONAL_FIELDS.get(feature.kind, ()),
                           *PATTERN_FIELDS[feature.pattern])
            else:
                problems.append(f"callout {callout.text!r} targets unknown feature {owner!r}")
                continue
            if field_name not in allowed:
                problems.append(f"callout {callout.text!r} targets {callout.target!r}; {owner} takes {', '.join(allowed)}")
                continue
            symbol = (parse_callout(callout.text) or {}).get("symbol")
            if symbol in ("Ø", "R") and field_name not in DIAMETER_FIELDS | RADIUS_FIELDS:
                what = "a diameter" if symbol == "Ø" else "a radius"
                problems.append(f"callout {callout.text!r} targets {callout.target!r}; it is {what}, "
                                f"and {field_name} is a length")
        if problems:
            # All of them, so the one repair pass can fix every target (RC3).
            raise ValueError(PROBLEM_SEPARATOR.join(problems))
        return self


def json_schema() -> dict[str, object]:
    """The graph's JSON Schema, for a vision prompt or a tool description."""
    return SketchGraph.model_json_schema()


__all__ = (
    "BASE_FIELDS",
    "FEATURE_FIELDS",
    "FEATURE_OPTIONAL_FIELDS",
    "PATTERN_FIELDS",
    "PATTERN_MEANINGS",
    "PROBLEM_SEPARATOR",
    "DIAMETER_FIELDS",
    "RADIUS_FIELDS",
    "BaseBody",
    "Callout",
    "Feature",
    "SketchGraph",
    "json_schema",
    "parse_callout",
)
