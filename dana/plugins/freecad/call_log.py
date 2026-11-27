"""Standardized log of FreeCAD tool calls executed during a ReAct session.

One ``CadCallRecord`` per dispatched tool call, in execution order — the
single source of truth ``dana.plugins.freecad.py_export`` renders into a
standalone, human-editable FreeCAD macro (Frontier 4, "Show Your Work").

Deliberately separate from the OpenAI wire-format ``messages`` history the
ReAct loop already keeps (``dana.core.react_dispatch``): that history mixes
prose/JSON for LLM consumption and round-trips through assistant/tool role
framing, while this is a clean, ordered, non-LLM data structure meant purely
for code generation.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CadCallRecord:
    """One executed tool call, in the order it happened.

    ``arguments`` is what the call was asked to do (post-finalization, e.g.
    including any injected ``face_centroid``); ``result`` is the engine's
    own success payload (resolved default names, coerced dimensions,
    absolute placements) — keeping both means the exporter never has to
    re-derive geometry math the engine already computed once.
    """

    tool_id: str
    arguments: dict[str, Any]
    ok: bool
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    timestamp: float = field(default_factory=time.time)
    # field -> the value the agent originally chose, recorded the first time
    # a zero-token rebuild changes that field (the Parameters tab's reset).
    baseline: dict[str, float] = field(default_factory=dict)


class CadCallLog:
    """Append-only, ordered sequence of ``CadCallRecord`` for one session."""

    def __init__(self) -> None:
        self._records: list[CadCallRecord] = []

    def record(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        *,
        ok: bool,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> CadCallRecord:
        entry = CadCallRecord(
            tool_id=tool_id,
            arguments=dict(arguments),
            ok=ok,
            result=dict(result or {}),
            error=error,
        )
        self._records.append(entry)
        return entry

    @property
    def records(self) -> list[CadCallRecord]:
        return list(self._records)

    def clear(self) -> None:
        self._records.clear()

    def replace(self, records: list[CadCallRecord]) -> None:
        self._records = list(records)

    def to_payload(self) -> list[dict[str, Any]]:
        """Plain dicts, for dana.api.session_state's on-disk snapshot."""
        return [asdict(rec) for rec in self._records]

    @classmethod
    def from_payload(cls, payload: Any) -> CadCallLog:
        """Inverse of ``to_payload``; malformed entries are skipped, never
        raised on, since this runs while hydrating a session on connect."""
        log = cls()
        for raw in payload if isinstance(payload, list) else []:
            if not isinstance(raw, dict) or not isinstance(raw.get("tool_id"), str):
                continue
            log._records.append(
                CadCallRecord(
                    tool_id=raw["tool_id"],
                    arguments=dict(raw.get("arguments") or {}),
                    ok=bool(raw.get("ok")),
                    result=dict(raw.get("result") or {}),
                    error=raw.get("error") if isinstance(raw.get("error"), str) else None,
                    timestamp=float(raw.get("timestamp") or 0.0),
                    baseline={
                        str(k): float(v)
                        for k, v in (raw.get("baseline") or {}).items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    }
                    if isinstance(raw.get("baseline"), dict)
                    else {},
                )
            )
        return log

    def __len__(self) -> int:
        return len(self._records)

    def __bool__(self) -> bool:
        return bool(self._records)


# --- which solids a session ends with ------------------------------------------------

# Calls that turn their input object(s) into a new one: FreeCAD hides a
# boolean's operands and a fillet's base, so the inputs are no longer parts.
CONSUMING_ARGS: dict[str, tuple[str, ...]] = {
    "perform_freecad_boolean": ("base_object", "tool_object", "objects"),
    "perform_freecad_edge_operation": ("target_object",),
    "create_freecad_feature_on_face": ("object_name",),
    "create_freecad_pad": ("sketch_name",),
    "create_freecad_pocket": ("sketch_name",),
    # The pattern's compound holds a copy at the source's own position.
    "batch_pattern_array": ("source_object",),
}
# PartDesign features: each new one is the Body's tip and replaces the last.
BODY_TOOLS = frozenset({
    "create_freecad_pad", "create_freecad_pocket", "create_freecad_polar_pattern",
    "create_freecad_linear_pattern", "create_freecad_sweep", "create_freecad_loft",
})
# Calls whose result names something that is not a solid part.
NON_SOLID_TOOLS = frozenset({
    "create_freecad_sketch", "apply_sketch_constraint", "create_freecad_assembly",
    "add_parts_to_assembly", "position_assembly_part", "export_freecad_model",
    "export_assembly_to_urdf", "generate_2d_blueprint", "query_topology",
    "get_freecad_bounding_box", "check_printability", "generate_assembly_bom",
})


def _names_in(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str)]
    return []


def final_solids(records: list[CadCallRecord]) -> dict[str, frozenset[int]]:
    """``name -> lineage`` for every solid still standing after ``records``
    (in order). The lineage is the set of record indices the solid was built
    from, so a check can ask whether a fillet went into *this* part. Works
    on any engine: it reads only the call log."""
    live: dict[str, frozenset[int]] = {}
    body_tip: str | None = None
    for index, rec in enumerate(records):
        result = rec.result if isinstance(rec.result, dict) else {}
        if rec.ok and rec.tool_id == "delete_freecad_object":
            for gone in result.get("deleted") or (rec.arguments or {}).get("object_names") or []:
                live.pop(str(gone), None)
            continue
        name = result.get("name")
        if not rec.ok or not isinstance(name, str) or rec.tool_id in NON_SOLID_TOOLS:
            continue
        inputs = [
            n for key in CONSUMING_ARGS.get(rec.tool_id, ())
            for n in _names_in((rec.arguments or {}).get(key)) if n in live
        ]
        if rec.tool_id in BODY_TOOLS and body_tip in live:
            inputs.append(body_tip)
        lineage = {index, *live.get(name, ())}
        for consumed in inputs:
            lineage |= live.pop(consumed, frozenset())
        live[name] = frozenset(lineage)
        if rec.tool_id in BODY_TOOLS:
            body_tip = name
    return live


def loose_solids(records: list[CadCallRecord]) -> list[dict[str, Any]]:
    """Every standing solid with the type and bounding box its latest call
    reported, oldest first. More than one means the session holds separate
    bodies: helper geometry never cut or fused, unless separate parts were
    meant (an assembly)."""
    solids = final_solids(records)
    out = []
    for name, lineage in sorted(solids.items(), key=lambda item: max(item[1])):
        rec = records[max(lineage)]
        out.append({
            "name": name,
            "type": str(rec.result.get("type") or rec.tool_id),
            "bounding_box": rec.result.get("bounding_box"),
            "solids": solid_count(rec),
        })
    return out


def solid_count(rec: CadCallRecord) -> int:
    """How many disconnected solids the object a call made holds, as its
    engine reported (Phase 17). 1 when unreported, and for a pattern, whose
    copies are separate by design."""
    if rec.tool_id == "batch_pattern_array":
        return 1
    geometry = rec.result.get("geometry") if isinstance(rec.result, dict) else None
    count = geometry.get("solids") if isinstance(geometry, dict) else None
    return int(count) if isinstance(count, int) and count > 0 else 1


# Calls that only make sense between separate bodies: an assembly, a mate or
# a joint means several solids are intended.
ASSEMBLY_TOOLS = frozenset({
    "create_freecad_assembly", "add_parts_to_assembly", "create_assembly_mate", "apply_assembly_constraint",
    "anchor_assembly_root", "define_kinematic_joint", "generate_urdf_assembly",
})


def has_assembly(records: list[CadCallRecord]) -> bool:
    """True once the session assembled, mated or jointed parts."""
    return any(rec.ok and rec.tool_id in ASSEMBLY_TOOLS for rec in records)


__all__ = ("CadCallLog", "CadCallRecord", "final_solids", "has_assembly", "loose_solids", "solid_count")
