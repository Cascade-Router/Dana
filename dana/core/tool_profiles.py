"""Tool profiles: which tools a CAD turn offers, and in what form (RC3).

``full`` is the default: the Plan-and-Execute FSM with its per-phase,
budget-capped tool sets (``react_dispatch.next_react_turn``).

``minimal`` is for small local models building one part. RC2's truly local
runs (qwen2.5-coder 7b/14b, every call on localhost, prompts under 5.2k
tokens) still passed 0/3, and the traces put the blame on tool choice, not
context: 54 of 157 responses went to plan management, discovery or assembly
tools on single-part jobs, and every hole the 7b placed with a cylinder sat
half-way up the plate. This profile offers one fixed set of eight tools in a
compact form (~950 tokens instead of ~1,850), no planning step, and holes,
slots and countersinks through ``create_freecad_feature_on_face``, which
cuts from a face so no z placement is needed.

Only what the model SEES changes. Every call is still validated against the
tool's full ToolSpec at dispatch, and every geometry, naming and export
guard runs as before; a parameter the compact schema leaves out is still
accepted if the model sends it.

Selection, first match wins: ``DANA_TOOL_PROFILE`` (``full`` | ``minimal``),
then ``defaults.tool_profile`` in routing_config.yaml, then ``minimal``
exactly when routing forbids cloud (``defaults.allow_cloud: false``, the
air-gapped local lane), else ``full``. The cloud lane and the offline evals
keep ``full``.
"""

from __future__ import annotations

import copy
import os
from typing import Any

from dana.core.routing_config import cloud_allowed, load_routing_config

PROFILES = ("full", "minimal")

# The minimal profile, in the order the model sees it. Holes, slots,
# countersinks and bosses go through create_freecad_feature_on_face, and a
# hole pattern is one such call with positions=[[u, v], ...]; a cylinder is
# for round parts and pins. batch_pattern_array is left out: on one part it
# copies a solid that then needs a boolean per copy (and its 150 tokens did
# not fit under MINIMAL_TOOL_TOKEN_BUDGET).
MINIMAL_TOOL_IDS: tuple[str, ...] = (
    "create_freecad_box",
    "create_freecad_cylinder",
    "create_freecad_feature_on_face",
    "perform_freecad_boolean",
    "perform_freecad_edge_operation",
    "update_cad_parameters",
    "delete_freecad_object",
    "export_freecad_model",
)

# The ceiling the minimal schemas are held to (tests/core/test_rc3_tool_profile.py).
MINIMAL_TOOL_TOKEN_BUDGET = 1000

# One line per tool: what it makes and the one convention a model can't
# infer from the parameter names.
_DESCRIPTIONS: dict[str, str] = {
    "create_freecad_box": "Box from its corner at placement: +length X, +width Y, +height Z.",
    "create_freecad_cylinder": "Cylinder along Z: placement_x/y is the axis, placement_z the base.",
    "create_freecad_feature_on_face": (
        "Hole, slot, countersink or boss on a solid's face; u, v in mm from the face centre, "
        "or from its corner with origin='corner'."
    ),
    "perform_freecad_boolean": "Cut, union or intersect two solids.",
    "perform_freecad_edge_operation": "Fillet or chamfer all edges; do it last.",
    "update_cad_parameters": "Changes the built model's dimensions in place.",
    "delete_freecad_object": "Deletes a stray solid.",
    "export_freecad_model": "Exports solids to STL or STEP.",
}

# The parameters each tool shows, with a description only where the name
# and type don't say enough. None: no description.
_PARAMETERS: dict[str, dict[str, str | None]] = {
    "create_freecad_box": {
        "name": None, "length": None, "width": None, "height": None,
        "placement_x": None, "placement_y": None, "placement_z": None,
    },
    "create_freecad_cylinder": {
        "radius": None, "height": None,
        "placement_x": None, "placement_y": None, "placement_z": None,
    },
    "create_freecad_feature_on_face": {
        "object_name": None,
        "face": None,
        "shape": None,
        "operation": None,
        "u": None,
        "v": None,
        "positions": "[[u, v], ...]",
        "origin": None,
        "extent": "depth; thickness = through",
        "radius": None,
        "width": "along u",
        "length": "along v",
        "countersink_diameter": None,
    },
    "perform_freecad_boolean": {"operation": None, "base_object": None, "tool_object": None},
    "perform_freecad_edge_operation": {"operation": None, "target_object": None, "value": None},
    "update_cad_parameters": {"overrides": '{"<id>": value}'},
    "delete_freecad_object": {"object_name": None},
    "export_freecad_model": {"format": None, "target_objects": None, "filename": None},
}

# Structural keys copied from the real schema's parameter node.
_TYPE_KEYS = ("type", "enum", "items")


def resolve_tool_profile() -> str:
    """``full`` or ``minimal``; see the module docstring for the order."""
    raw = (os.environ.get("DANA_TOOL_PROFILE") or "").strip().lower()
    if raw in PROFILES:
        return raw
    config = load_routing_config()
    value = str(((config or {}).get("defaults") or {}).get("tool_profile") or "").strip().lower()
    if value in PROFILES:
        return value
    return "minimal" if not cloud_allowed() else "full"


def minimal_profile_active() -> bool:
    return resolve_tool_profile() == "minimal"


def shown_parameters(tool_id: str) -> tuple[str, ...] | None:
    """The parameters the minimal profile shows for ``tool_id``, or None
    when it is not one of the profile's tools."""
    params = _PARAMETERS.get(tool_id)
    return tuple(params) if params is not None else None


def _compact_parameter(node: Any, description: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(node, dict):
        for key in _TYPE_KEYS:
            if key in node:
                out[key] = copy.deepcopy(node[key])
    if isinstance(out.get("items"), dict):
        out["items"] = {k: v for k, v in out["items"].items() if k in _TYPE_KEYS}
    if description:
        out["description"] = description
    return out


def minimal_tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The minimal profile's form of one OpenAI-wire tool ``schema``: the
    profile's description and parameter subset, with each parameter's type,
    enum and items taken from ``schema`` itself, so the two never drift.
    A tool outside the profile comes back unchanged."""
    fn = schema.get("function") or {}
    name = str(fn.get("name") or "")
    wanted = _PARAMETERS.get(name)
    if wanted is None:
        return schema
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    out_props = {p: _compact_parameter(props[p], desc) for p, desc in wanted.items() if p in props}
    required = [p for p in params.get("required") or [] if p in out_props]
    parameters: dict[str, Any] = {"type": "object", "properties": out_props}
    if required:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {"name": name, "description": _DESCRIPTIONS[name], "parameters": parameters},
    }


def minimal_tool_schemas(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``schemas`` restricted to the minimal profile, in its order, compacted."""
    by_name = {str((s.get("function") or {}).get("name") or ""): s for s in schemas}
    return [minimal_tool_schema(by_name[t]) for t in MINIMAL_TOOL_IDS if t in by_name]


# The system prompt's CAD section under the minimal profile, in place of the
# planner/executor prompts: one part, built directly.
MINIMAL_CAD_PROMPT = """\
You are Dana, a CAD assistant. Build the ONE part the user asks for in FreeCAD by calling tools \
directly, one call at a time. There is no plan step: your first reply is a tool call.
- Start with the base solid (usually create_freecad_box; its corner is at placement 0, 0, 0).
- Holes, slots and countersinks: create_freecad_feature_on_face on the base solid's face, \
operation "cut", extent = the full thickness for a through cut. u, v are mm from the face \
centre; on the top face u runs along X (length) and v along Y (width). Equal holes go in one \
call with positions=[[u, v], ...].
- Every cut or boolean returns a NEW solid name: use the latest name in the next call.
- Fillets and chamfers come last, on the finished solid.
- To change a dimension of a model that already exists, call update_cad_parameters with the \
parameter ids listed in the CAD state; do not rebuild.
- When the part is complete, reply with one short sentence and no tool call."""


__all__ = (
    "MINIMAL_CAD_PROMPT",
    "MINIMAL_TOOL_IDS",
    "MINIMAL_TOOL_TOKEN_BUDGET",
    "PROFILES",
    "minimal_profile_active",
    "minimal_tool_schema",
    "minimal_tool_schemas",
    "resolve_tool_profile",
    "shown_parameters",
)
