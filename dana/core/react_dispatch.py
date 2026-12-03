"""Shared ReAct tool-dispatch core — UI-agnostic.

Originally extracted from the now-deleted Gradio ``dana.ui.unified_app``
(replaced by the headless ``dana.api.server`` FastAPI/WebSocket server + the
Tauri/React frontend) so the dispatch pipeline (intent parsing, tool
registry, driver/plugin introspection) lives in exactly one place, reusable
by any future frontend. Every tool dispatch still goes through
``dana.platform.get_control_plane()`` / ``get_cad_engine()`` — never Win32 or
FreeCADCmd directly.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextvars
import copy
import inspect
import json
import math
import os
import re
import sys
import time
import traceback
import uuid
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any, Literal

from dana.config import LLM_MAX_OUTPUT_TOKENS
from dana.core import telemetry
from dana.core.context_manager import (
    compact_history_to_ledger,
    prune_message_history,
)
from dana.core.model_provider import ModelProvider, tool_calling_provider
from dana.core.openai_tool_bridge import DeltaCallback, StreamAborted, interrupt_response, reset_stream
from dana.core.routing_config import cloud_allowed
from dana.core.skill_loader import delete_skill, load_user_skills, read_skill_source, save_skill
from dana.core.tool_profiles import (
    MINIMAL_CAD_PROMPT,
    MINIMAL_TOOL_IDS,
    MINIMAL_TOOL_TOKEN_BUDGET,
    minimal_profile_active,
    minimal_tool_schemas,
    shown_parameters,
)
from dana.core.tool_retrieval import narrow_tool_ids_by_query
from dana.session_context import get_session_id
from dana.tools.registry import get_tool_registry, is_bindable_tool
from dana.paths import CAPTURES_DIR
from dana.platform import factory as platform_factory
from dana.platform import get_cad_engine, get_control_plane
from dana.plugins.freecad.call_log import CadCallLog
from dana.plugins.freecad.error_digest import digest_error
from dana.plugins.freecad.engine import pattern_feature_names
from dana.plugins.freecad import skill_compiler
from dana.plugins.memory.core_memory import format_core_memory_for_prompt, write_core_memory
from dana.plugins.os.background_services import list_background_services as _fs_list_background_services
from dana.plugins.os.background_services import start_background_service as _fs_start_background_service
from dana.plugins.os.background_services import stop_background_service as _fs_stop_background_service
from dana.plugins.os.desktop_vision import analyze_desktop_screen as _os_analyze_desktop_screen
from dana.plugins.os.file_system import edit_file as _fs_edit_file
from dana.plugins.os.file_system import list_directory as _fs_list_directory
from dana.plugins.os.file_system import read_file as _fs_read_file
from dana.plugins.os.file_system import search_files as _fs_search_files
from dana.plugins.os.file_system import write_file as _fs_write_file
from dana.plugins.os.process_manager import execute_terminal_command as _fs_execute_terminal_command
from dana.plugins.os.process_manager import run_python_script as _fs_run_python_script
from dana.plugins.planning.task_board import cancel_active_task as _tb_cancel_active_task
from dana.plugins.planning.task_board import cancel_pending_task as _tb_cancel_pending_task
from dana.plugins.planning.task_board import create_plan as _tb_create_plan
from dana.plugins.planning.task_board import get_active_plan as _tb_get_active_plan
from dana.plugins.planning.task_board import insert_task as _tb_insert_task
from dana.plugins.planning.task_board import mark_task_completed as _tb_mark_task_completed
from dana.plugins.plugin_manager import discover_plugin_dirs, load_all_plugins
from dana.plugins.vision.image_analysis import analyze_reference_design as _vision_analyze_reference_design
from dana.plugins.vision.image_analysis import resolution_summary as _vision_resolution_summary
from dana.plugins.vision.image_analysis import resolve_sketch_graph as _vision_resolve_sketch_graph
from dana.plugins.vision.image_analysis import analyze_workspace_image as _vision_analyze_workspace_image
from dana.plugins.web.research import read_webpage as _web_read_webpage
from dana.plugins.web.research import search_web as _web_search_web
from dana.plugins.hardware.printer_tools import dispatch_to_printer as _hw_dispatch_to_printer
from dana.plugins.hardware.printer_tools import emergency_stop as _hw_emergency_stop
from dana.plugins.hardware.printer_tools import pause_print as _hw_pause_print
from dana.plugins.hardware.slicer import slice_stl_to_gcode as _hw_slice_stl_to_gcode
from dana.security.dry_run import is_dry_run_enabled
from dana.tools.cad_vision import analyze_cad_blueprint, capture_cad_viewport
from dana.tools.schema import (
    call_signature,
    ToolCall,
    ToolParameterSpec,
    ToolSpec,
    coerce_stringified_arrays,
    fold_array_aliases,
    load_tool_registry,
    openai_tools_schema,
    to_openai_function_schema,
    unexpected_argument_names,
    validate_tool_arguments,
)
from dana.tools.schema_minify import (
    COMPACTION_LEVELS,
    compact_tool_schema,
    minify_tool_schemas,
    should_strip_tool_schemas,
    strip_tool_schema,
    strip_tool_schemas,
)


class ToolResult:
    """Dispatch outcome for one ``ToolCall`` — mirrors the broker's shape
    without importing ``dana.tools.broker`` (heavier than callers need)."""

    __slots__ = ("tool_id", "ok", "payload", "message", "duration_ms")

    def __init__(self, tool_id: str, ok: bool, payload: dict[str, Any], message: str, duration_ms: int):
        self.tool_id = tool_id
        self.ok = ok
        self.payload = payload
        self.message = message
        self.duration_ms = duration_ms


# ---------------------------------------------------------------------------
# Tool registry — every handler receives (arguments, cad_engine, control_plane)
# and returns a plain result dict. This is where "dispatch through the
# abstract drivers, not Win32/FreeCADCmd directly" is actually enforced.
# ---------------------------------------------------------------------------


def _extract_placement(args: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(args.get("placement_x", 0.0) or 0.0),
        float(args.get("placement_y", 0.0) or 0.0),
        float(args.get("placement_z", 0.0) or 0.0),
    )


def _tool_create_box(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    return engine.create_box(
        float(args.get("length", 40)),
        float(args.get("width", 25)),
        float(args.get("height", 15)),
        name=str(args.get("name") or "Box"),
        placement=_extract_placement(args),
    )


def _tool_create_cylinder(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    return engine.create_cylinder(
        float(args.get("radius", 10)),
        float(args.get("height", 30)),
        name=str(args.get("name") or "Cylinder"),
        placement=_extract_placement(args),
    )


def _tool_read_system_architecture(_args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.architecture import read_system_architecture

    return read_system_architecture()


def _tool_query_geometry_properties(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.tools.geometry_analyzer import query_geometry_properties

    return query_geometry_properties(str(args.get("mesh_path") or ""))


def _tool_generate_urdf_assembly(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.tools.urdf_builder import generate_urdf_assembly

    return json.loads(
        generate_urdf_assembly(
            str(args.get("robot_name") or "Robot"),
            list(args.get("links") or []),
            list(args.get("joints") or []),
        )
    )


def _tool_generate_3d_from_image(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.tools.image_to_3d import generate_3d_from_image

    image_path = str(args.get("image_path") or "").strip()
    if not image_path:
        return {"ok": False, "error": "generate_3d_from_image requires image_path"}
    return json.loads(generate_3d_from_image(image_path))


def _tool_import_and_solidify_mesh(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Bypasses the engine/control_plane driver abstraction entirely — same
    reasoning as ``_tool_insert_standard_part`` above (see
    ``dana.plugins.freecad.mesh_ops``'s own module docstring)."""
    from dana.plugins.freecad.mesh_ops import import_and_solidify_mesh

    mesh_path = str(args.get("mesh_path") or "").strip()
    if not mesh_path:
        return {"ok": False, "error": "import_and_solidify_mesh requires mesh_path"}
    object_name = str(args.get("object_name") or "").strip()
    if not object_name:
        return {"ok": False, "error": "import_and_solidify_mesh requires object_name"}
    return json.loads(import_and_solidify_mesh(mesh_path, object_name))


def _tool_resync_workspace(_args: dict[str, Any], _engine: Any, cp: Any) -> dict[str, Any]:
    return cp.resync_workspace()


def _tool_get_active_display(_args: dict[str, Any], _engine: Any, cp: Any) -> dict[str, Any]:
    return cp.get_active_display()


def _tool_prevent_focus_steal(_args: dict[str, Any], _engine: Any, cp: Any) -> dict[str, Any]:
    return cp.prevent_focus_steal()


def _tool_system_state(_args: dict[str, Any], engine: Any, cp: Any) -> dict[str, Any]:
    return {"ok": True, **driver_state(engine, cp)}


def _tool_check_plugin_registry(_args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    return {"ok": True, **plugin_registry_view()}


def _tool_load_capability(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Autonomous semantic routing: unlocks a capability domain's tools —
    for as long as it (or one of its own tools) keeps getting used; see P1's
    per-session decay below. This handler is stateless — it only reports
    which tools a domain unlocks; dana.api.server is what actually stamps
    the domain into session["capability_unlocked_at_turn"] once
    dispatch_tool_call reports success (see server.py's
    _execute_and_continue/_touch_capability_domains), since this module has
    no session object of its own to mutate. Every later turn's tool schema
    is built from active_plugins UNION whatever hasn't yet decayed out of
    that dict (dana.api.server._effective_capabilities), so the very next
    turn already sees whatever this call unlocked.

    Dynamic Domain Locking: also accepts ``tool_id`` INSTEAD OF ``domain`` —
    the inverse of ``unload_capability``'s own ``tool_id`` branch, un-hiding
    one specific tool_id this session previously hid (see that function's
    docstring for why domain granularity alone can't express "hide just
    this one tool"). Still stateless: server.py's ``_execute_and_continue``
    is what actually removes the id from ``session["hidden_tool_ids"]``
    once this reports success.
    """
    tool_id = str(args.get("tool_id") or "").strip()
    if tool_id:
        if tool_id not in TOOL_HANDLERS:
            return {"ok": False, "error": f"Unknown tool_id {tool_id!r} — nothing to unhide."}
        return {
            "ok": True,
            "unhidden_tool_id": tool_id,
            "message": f"Unhid '{tool_id}' — it's available now. Call it in your next tool call to continue.",
        }
    domain = str(args.get("domain") or "").strip()
    # "freecad" defaults to the trimmed essential set (see
    # _FREECAD_ESSENTIAL_TOOL_IDS) rather than all 24 FreeCAD tools — the
    # full set is heavy enough (~30KB of schemas) to blow a free-tier cloud
    # model's tokens-per-minute budget on the very next turn. This covers the
    # agent's own autonomous load_capability calls; the frontend's CAD-tab
    # activation is routed to "freecad_essential" too now (see
    # dana.api.server._PLUGIN_ID_TO_CAPABILITY), so both paths share the same
    # trimmed default. "freecad_full" is the explicit escalation domain —
    # callable again any time a task genuinely needs the heavier tools
    # (patterns, assembly mates, blueprints, standard parts,
    # engineering-standard lookups, camera control).
    resolved_domain = "freecad_essential" if domain == "freecad" else domain
    # freecad_full Gate (local-model reliability, not a token-budget concern):
    # confirmed live, TWICE, with dana_runtime.log's own [dana.orchestration]
    # ERROR stage='empty_final_turn' evidence — loading the full ~31-tool
    # domain reliably breaks a local Ollama model's VERY NEXT generation
    # (0-token/malformed completion) with only ~7-8% of num_ctx actually
    # used, regardless of what's already unlocked in freecad_essential (a
    # helix tool being present there didn't stop the model from escalating
    # here anyway, then failing identically). Never observed for a cloud
    # provider, and never observed when a local session stayed on Lazy
    # Loading (search_tool_catalog/load_specific_tool) instead of this
    # blanket escalation — so this is gated on PROVIDER, not on domain size
    # alone (should_strip_tool_schemas already handles the token-budget side
    # of "ollama is different" elsewhere; this is a second, distinct
    # ollama-specific policy for a distinct failure mode).
    if resolved_domain == "freecad_full" and tool_calling_provider() == "ollama":
        return {
            "ok": False,
            "error": (
                "domain='freecad_full' is not available for local Ollama sessions — its "
                "~31-tool schema has reliably broken this model's next generation (0-token/"
                "malformed completions, confirmed live, independent of context-window budget). "
                "Call search_tool_catalog to find the SPECIFIC tool you actually need (e.g. "
                "'helical coil', 'pattern array', 'assembly mate', 'blueprint'), then "
                "load_specific_tool to unlock just that one — freecad_essential plus one or "
                "two targeted tools covers almost every real request without the full-domain "
                "schema."
            ),
        }
    unlocked = _CAPABILITY_TOOL_IDS.get(resolved_domain)
    if unlocked is None:
        return {
            "ok": False,
            "error": f"Unknown capability domain {domain!r}. Available: {sorted(_CAPABILITY_TOOL_IDS)}",
        }
    tools = sorted(unlocked)
    # Message deliberately stays short — it's re-sent verbatim as this tool
    # call's own history on every later turn (dana.core.context_manager only
    # exempts the single MOST recent tool result from truncation), so
    # spelling out every tool name here was pure repeated token cost on top
    # of the already-compact `unlocked_tools` list below, which is what
    # dana.api.server/tests actually read programmatically. A large domain's
    # FULL tool set is still reported (nothing is hidden from the model or
    # from a caller inspecting `unlocked_tools`); only the wordy prose
    # enumeration is gone.
    message = f"Loaded '{resolved_domain}' — {len(tools)} tool(s) now available."
    if resolved_domain == "freecad_essential":
        message += (
            " Essential FreeCAD set."
            + (
                " Call search_tool_catalog to find a specific heavier tool by name, then "
                "load_specific_tool to unlock just that one (domain='freecad_full' is not "
                "available for local Ollama sessions — see that error's own message if you "
                "try it anyway)."
                if tool_calling_provider() == "ollama"
                else " Call load_capability again with domain='freecad_full' if a heavier "
                "tool is needed."
            )
        )
    return {
        "ok": True,
        "domain": resolved_domain,
        "unlocked_tools": tools,
        "message": message,
    }


def _tool_unload_capability(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Explicit release valve for autonomous semantic routing: lets the
    agent drop a capability domain it just finished using THIS session,
    instead of always waiting up to _CAPABILITY_DECAY_TURNS turns of disuse
    for it to decay out on its own (dana.api.server._effective_capabilities).
    Only ever affects a domain the agent unlocked via load_capability —
    never the frontend's own active_plugins (an open CAD/Coder tab stays
    under the human's explicit control and is untouched by this tool), the
    same boundary _effective_capabilities/_touch_capability_domains already
    draw between the two capability sources.

    Stateless, like _tool_load_capability: dana.api.server is what actually
    pops the domain from session["capability_unlocked_at_turn"] once
    dispatch_tool_call reports success (see server.py's
    _execute_and_continue) — this handler has no session object to mutate.

    Dynamic Domain Locking: also accepts ``tool_id`` INSTEAD OF ``domain`` —
    hides one specific tool_id from THIS session's tool schema even while
    its domain stays active (e.g. hide ``create_freecad_cylinder`` to force
    ``batch_pattern_array`` for a repeated-feature request) — something a
    domain boundary can't express on its own, since a domain's tools are
    always all-or-nothing (``create_freecad_cylinder`` and
    ``batch_pattern_array`` are both members of the same "freecad" domain).
    Stateless like the domain branch above: server.py's
    ``_execute_and_continue`` is what actually adds the id to
    ``session["hidden_tool_ids"]`` once this reports success.
    """
    tool_id = str(args.get("tool_id") or "").strip()
    if tool_id:
        if tool_id not in TOOL_HANDLERS:
            return {"ok": False, "error": f"Unknown tool_id {tool_id!r} — nothing to hide."}
        return {
            "ok": True,
            "hidden_tool_id": tool_id,
            "message": (
                f"Hid '{tool_id}' — it won't be offered starting next turn even though its domain "
                "stays active. Use the higher-leverage alternative instead. Call load_capability "
                f"with tool_id='{tool_id}' to unhide it if it's genuinely needed again."
            ),
        }
    domain = str(args.get("domain") or "").strip()
    if domain not in _CAPABILITY_TOOL_IDS:
        return {
            "ok": False,
            "error": f"Unknown capability domain {domain!r}. Available: {sorted(_CAPABILITY_TOOL_IDS)}",
        }
    return {
        "ok": True,
        "domain": domain,
        "message": (
            f"Unloaded '{domain}' — if it was only active via load_capability, its tools "
            "won't be sent starting next turn (call load_capability again if it's needed later). "
            "If it's also active as a frontend tab, it stays available until that tab closes."
        ),
    }


def _first_sentence(text: str, limit: int = 200) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return first[:limit].rstrip()


# Dropped from a search_tool_catalog query before lexical matching — common
# connectors that pad a natural-language query ("import a mesh FILE and
# convert it TO a solid") without ever appearing in a tool's own terse
# description. Deliberately small/conservative (not a full stop-word list)
# so a real content word never gets accidentally dropped.
_SEARCH_STOP_WORDS = frozenset({"and", "to", "a", "the", "file", "for", "with", "of", "in"})

# Fraction of a query's (stop-word-stripped) terms that must appear in a
# tool's name+description for _tool_search_tool_catalog's lexical stage to
# consider it a match — see that function's own docstring for why even
# stop-word filtering alone doesn't fully close its motivating recall gap
# (a genuine vocabulary mismatch, not just query padding, can still leave
# one term out of five unmatched).
_LEXICAL_MATCH_THRESHOLD = 0.75


def _tool_search_tool_catalog(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Lazy Loading, discovery half: searches the ENTIRE global tool
    registry (``dana.tools.registry.get_tool_registry`` — every tool from
    ``tools.json`` plus every plugin manifest, regardless of which
    capability domains are currently active) for ``query`` using a
    two-stage hybrid search, returning only a lightweight tool_id +
    one-sentence description per match — never a full schema, so a broad
    discovery search never itself costs the token budget the way actually
    loading a tool would. Pair with ``load_specific_tool`` to make a
    returned match callable.

    The old embedding-only search had a real recall gap: a live E2E run's
    query "import OBJ mesh file and convert to solid" failed to surface
    ``import_and_solidify_mesh`` at all, despite that tool's own
    description literally starting with "Imports a triangle mesh
    (.obj/.glb/.stl...)" — the agent then guessed a nonexistent tool_id and
    gave up (see ``_FREECAD_ESSENTIAL_TOOL_IDS``'s comment on the same
    incident, which is also why that tool moved into the essential tier).
    Two stages now run on every call, merged and deduplicated:

    1. **Lexical** — every registered tool whose name + description
       contains at least ``_LEXICAL_MATCH_THRESHOLD`` (75%) of ``query``'s
       significant terms (case-insensitive substring match, ``_STOP_WORDS``
       dropped first). Cheap (a linear scan over plain strings already held
       in memory, no embedding/network call) and catches exact-keyword
       queries the hash-embedding step alone can miss. Neither stop-word
       filtering nor a 100%-required threshold alone would have fully fixed
       the incident above: even with "and"/"to"/"file" dropped, the query's
       remaining "convert" never appears in ``import_and_solidify_mesh``'s
       own description (it says "combine"/"edge-operate", not "convert") —
       a plain ALL-terms match still misses it. A 75% threshold (4 of the 5
       remaining terms: import/obj/mesh/solid all hit, "convert" doesn't)
       is what actually closes the gap; ranked by match count so a tool
       matching more terms outranks one that barely clears the bar.
    2. **Semantic** — the existing vector-similarity search
       (``registry.retrieve``), for queries that don't share exact wording
       with a tool's own description.

    Lexical hits are listed first, best-match-count first (a literal
    keyword match is the stronger signal), then semantic hits fill any
    remaining slots up to 10 total.
    """
    query = str(args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "query is required"}
    registry = get_tool_registry()

    raw_terms = [t for t in query.lower().split() if t]
    terms = [t for t in raw_terms if t not in _SEARCH_STOP_WORDS] or raw_terms
    lexical_hits = []
    if terms:
        required = max(1, math.ceil(len(terms) * _LEXICAL_MATCH_THRESHOLD))
        scored: list[tuple[int, Any]] = []
        for entry in registry.tools.values():
            if not is_bindable_tool(entry) or entry.name not in TOOL_HANDLERS:
                continue
            haystack = f"{entry.name} {entry.description}".lower()
            matched = sum(1 for term in terms if term in haystack)
            if matched >= required:
                scored.append((matched, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        lexical_hits = [entry for _, entry in scored]

    # Only dispatchable tools: the registry also indexes non-dispatchable
    # entries (e.g. dana/tools/general/*.py hot-loads), and offering one here
    # sends the agent to load a tool dispatch_tool_call will then reject.
    semantic_hits = [entry for entry in registry.retrieve(query, k=10) if entry.name in TOOL_HANDLERS]

    seen: set[str] = set()
    merged = []
    for entry in (*lexical_hits, *semantic_hits):
        if entry.name in seen:
            continue
        seen.add(entry.name)
        merged.append(entry)
        if len(merged) >= 10:
            break

    matches = [
        {"tool_id": entry.name, "description": _first_sentence(entry.description) or entry.name}
        for entry in merged
    ]
    return {
        "ok": True,
        "query": query,
        "matches": matches,
        "message": (
            f"Found {len(matches)} tool(s) matching {query!r}. Call load_specific_tool with a "
            "tool_id above to make it callable immediately in your next tool call."
            if matches
            else f"No tools matched {query!r}."
        ),
    }


def _tool_load_specific_tool(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Lazy Loading, fetch half: explicitly injects one specific tool_id's
    full schema into the active session for the NEXT turn, bypassing both
    the capability-domain gate (``_tool_ids_for_plugins``) and Pillar 1's
    semantic narrowing — see ``_sticky_tool_ids_from_messages`` (recognizes
    this tool's own ``unlocked_tools`` payload, same shape as
    ``load_capability``'s) and ``_call_llm_once``'s ``force_include`` wiring.
    Stateless, like ``_tool_load_capability``: this handler only validates
    the id exists somewhere in the global registry and reports it back; the
    actual schema-injection happens when ``_call_llm_once`` reads this call's
    own tool-result message back out of the running chain next turn.
    """
    tool_id = str(args.get("tool_id") or "").strip()
    if not tool_id:
        return {"ok": False, "error": "tool_id is required"}
    if get_tool_registry().get(tool_id) is None or tool_id not in TOOL_HANDLERS:
        # Loop-Breaker: the prior wording here ("call search_tool_catalog
        # first to find a valid one") was itself an invitation to retry —
        # a live run on a complex multi-boolean CAD request hit exactly
        # that failure mode, burning its entire _MAX_REACT_ITERATIONS
        # budget cycling load_capability/search_tool_catalog/
        # load_specific_tool for a name that never existed (once even a
        # just-attempted save_new_skill's own tool_id), never once falling
        # back to the granular primitives it already had. This is now a
        # hard, unambiguous dead end instead of a soft nudge back into the
        # same search loop.
        return {
            "ok": False,
            "error": (
                "FATAL: Tool does not exist. DO NOT search for it again. You must use the "
                "granular tools currently available in your schema to complete the task manually."
            ),
        }
    refusal = _unofferable_load_refusal(tool_id)
    if refusal is not None:
        return {"ok": False, "error": refusal}
    # v1.1 issue #3: the schema itself, not only the unlock. RC4's cloud
    # bracket loaded the face tool, the provider errored before the next
    # turn's injection, and the model was left guessing arguments. The
    # signature leads the message so a ledger line keeps it too.
    schema = loaded_tool_schema(tool_id)
    signature = loaded_tool_signature(schema) if schema else tool_id
    return {
        "ok": True,
        "tool_id": tool_id,
        "message": f"Loaded; call {signature}" if schema else
        f"Loaded '{tool_id}' — it's available now. Call it in your next tool call to continue.",
        "unlocked_tools": [tool_id],
        **({"schema": schema} if schema else {}),
    }


def _unofferable_load_refusal(tool_id: str) -> str | None:
    """Why ``tool_id`` would NOT be offered next turn, or None if it will.

    Invariant: load_specific_tool never answers "Loaded" for a tool the
    phase's allow-list then withholds. The v1.1 hard-object stress test hit
    exactly that: a fillet completed the plan's last task, the plan closed
    ("done", whose capped schema had no room for the unlock) and the
    chamfer's load said "Loaded" turn after turn while the tool never
    appeared. Only CAD tools are phase-gated; next_react_turn makes the
    unlock must-keep in every other plan phase."""
    if tool_id in _CORE_TOOL_IDS or tool_id not in _CAPABILITY_TOOL_IDS.get("freecad", frozenset()):
        return None
    sid = get_session_id()
    if minimal_profile_active():
        if tool_id in minimal_profile_tool_ids(sid):
            return None
        return (
            f"Not loaded: {tool_id} is not in the minimal tool profile, so it will not be offered. "
            "Finish the part with the tools already in your list."
        )
    if tool_id in _parameter_edit_tool_ids(sid):
        return None
    if _get_has_plan(sid):
        if _get_fsm_state(sid) != "done" or tool_id in _POST_PLAN_TOOL_IDS:
            return None
        why = "the plan is closed (every task is done), so no active plan task is open"
    else:
        why = "no plan exists yet, so no active plan task is open"
    return (
        f"Not loaded: {why} and {tool_id} would not be offered. Call create_plan first with a task "
        f"whose expected_tools lists {tool_id} (one task per edge operation, e.g. one for the fillet "
        "and one for the chamfer); the task offers it directly, no load needed."
    )


# A loaded tool's schema in the tool result stays well inside both
# ceilings: the cloud turn's 2,000 and the minimal profile's 1,000.
LOADED_SCHEMA_TOKEN_CAP = 400


def _wire_schema_for(tool_id: str) -> dict[str, Any] | None:
    """The schema the model would be offered for ``tool_id`` (the minimal
    profile's subset when that profile is active), or None."""
    schemas = list(_llm_tools_schema_cached(frozenset({tool_id})))
    if not schemas:
        return None
    if minimal_profile_active() and tool_id in MINIMAL_TOOL_IDS:
        schemas = minimal_tool_schemas(schemas)
    else:
        schemas = minify_tool_schemas(schemas)
    return schemas[0] if schemas else None


def loaded_tool_schema(tool_id: str) -> dict[str, Any] | None:
    """``load_specific_tool``'s compact, authoritative schema for
    ``tool_id``: ``{"name", "description", "required", "parameters":
    {name: {"type", "enum"?, "items"?}}}``, taken from the wire schema so
    it never drifts from what dispatch validates. Optional parameters are
    dropped from the end until it fits ``LOADED_SCHEMA_TOKEN_CAP``;
    required ones never are."""
    wire = _wire_schema_for(tool_id)
    fn = (wire or {}).get("function") or {}
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = [p for p in params.get("required") or [] if p in props]

    def node(raw: Any) -> dict[str, Any]:
        out = {k: raw[k] for k in ("type", "enum") if isinstance(raw, dict) and k in raw}
        items = raw.get("items") if isinstance(raw, dict) else None
        if isinstance(items, dict):
            out["items"] = {k: items[k] for k in ("type", "enum") if k in items}
        return out

    order = required + [p for p in props if p not in required]
    schema = {
        "name": tool_id,
        "description": _first_sentence(str(fn.get("description") or "")) or tool_id,
        "required": required,
        "parameters": {p: node(props[p]) for p in order},
    }
    omitted: list[str] = []
    while _count_tokens(json.dumps(schema)) > LOADED_SCHEMA_TOKEN_CAP and len(schema["parameters"]) > len(required):
        omitted.insert(0, list(schema["parameters"])[-1])
        schema["parameters"].pop(omitted[0])
    if omitted:
        schema["omitted_optional"] = omitted
    return schema if wire else None


def loaded_tool_signature(schema: dict[str, Any]) -> str:
    """One line a ledger keeps: ``tool(a: number, b: x|y; optional: c, d)``."""

    def kind(spec: dict[str, Any]) -> str:
        if spec.get("enum"):
            return "|".join(str(e) for e in spec["enum"])
        return str(spec.get("type") or "any")

    required = schema.get("required") or []
    params = schema.get("parameters") or {}
    parts = ", ".join(f"{p}: {kind(params.get(p) or {})}" for p in required)
    optional = [p for p in params if p not in required]
    if optional:
        parts += ("; " if parts else "") + "optional: " + ", ".join(optional)
    return f"{schema['name']}({parts})"


def _tool_update_core_memory(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Writes ``section``/``content`` into the on-disk Core Memory file (see
    dana.plugins.memory.core_memory) — the agent's own persistent notes on
    user preferences, an active project's constraints, or a learned
    workflow, surviving a server restart. Always available (in
    _CORE_TOOL_IDS below), never HITL-gated: unlike write_file, this can't
    reach an arbitrary path or overwrite anything outside its own one
    fixed, low-risk JSON file.
    """
    return write_core_memory(str(args.get("section") or ""), str(args.get("content") or ""))


# Geometry-Grouping Enforcement keyword set — see _tool_create_plan's own
# comment for why this is a HARD rejection (reinstated after a softer,
# warning-only version proved to have no actual teeth). "each of"/"every"
# catch phrasing like "...between the main body and each of the 4 wheels"
# that a bare number-word list misses; digit counts (e.g. "4 wheels") are
# deliberately NOT matched here (unlike "four") because task descriptions
# routinely contain digits for dimensions ("radius 5mm, height 4mm") that
# have nothing to do with grouping multiple objects into one task, and
# matching bare digits would reject those outright as false positives.
_GEOMETRY_GROUPING_KEYWORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|multiple|several|each of|every|coils|cylinders|parts)\b",
    re.IGNORECASE,
)

# Tools where the SAME grouping bug applies even though the tool_id itself
# doesn't start with "create_freecad_": each is a per-object mutator (one
# call positions/joins exactly ONE part), not a batch call like
# add_parts_to_assembly (which already takes a list in one call, so
# grouping several parts into one task is correct there, not a bug). A
# task like "define joints between the main body and each of the 4
# wheels" declaring expected_tools=['define_kinematic_joint'] hits the
# exact same "_advance_fsm_on_dispatch auto-advances after the FIRST
# successful call" failure _GEOMETRY_GROUPING_KEYWORDS was built to catch
# for create_freecad_* — confirmed live: a real run silently defined only
# 1 of 4 needed joints, exported before the caller noticed.
_PER_OBJECT_GROUPING_SENSITIVE_TOOLS = frozenset({"define_kinematic_joint", "apply_assembly_constraint"})

# create_freecad_* tools that act on SEVERAL objects in ONE call, so a task
# naming several of them ("pattern the arm, motor pad and shaft hole, four
# times") is one correct call, not a grouping bug — the same reason
# add_parts_to_assembly is exempt. The patterns take a feature_name list.
# Without this, create_plan rejected exactly that task (confirmed live) and
# the agent fell back to one pattern per feature.
_BATCH_GEOMETRY_TOOLS = frozenset({"create_freecad_polar_pattern", "create_freecad_linear_pattern"})

# Planner Tool Name Sanitization: a local model's create_plan call is made
# BEFORE any geometry tool schema is ever offered to it (PLANNING's own
# hard_restrict_to is create_plan/mark_task_completed only — see
# next_react_turn's is_planning_phase handling), so its expected_tools
# guesses are made blind, from the tool's own general coding knowledge
# rather than this catalog's real vocabulary. Confirmed live
# (dana_runtime.log, sessions a67d12b7/5c4d82bc): a 14B/7B local model
# guessed wrong 100% of the time (16/16 across both runs) — "pad" instead
# of "create_freecad_pad", "polar_pattern" instead of
# "create_freecad_polar_pattern", etc. — every one dropped by the existing
# Tolerant Plan Validation below, leaving affected tasks with an EMPTY
# expected_tool_ids and no signal for _advance_fsm_on_dispatch's auto-
# advance to key off.
#
# Deliberately a small, hand-curated table, not fuzzy/substring matching:
# only synonyms with exactly ONE unambiguous real-tool candidate are
# listed. A wrong auto-correction (mapping a guess to the WRONG real tool)
# is worse than today's drop-and-warn behavior — it would silently point
# expected_tool_ids at a tool the task never actually needed, so auto-
# advance could fire on totally unrelated work. Guesses with no confident
# 1:1 mapping (e.g. "create_body" — bodies are implicitly created by
# create_freecad_sketch/pad's own _PARTDESIGN_BODY_SNIPPET, not a
# standalone tool; "draw_circle" — a geometry array ENTRY inside
# create_freecad_sketch, not a tool of its own) are deliberately left
# unmapped and still fall through to the existing drop-and-warn path.
_TOOL_NAME_ALIASES: dict[str, str] = {
    "pad": "create_freecad_pad",
    "pocket": "create_freecad_pocket",
    "sketch": "create_freecad_sketch",
    "create_sketch": "create_freecad_sketch",
    "sweep": "create_freecad_sweep",
    "create_sweep": "create_freecad_sweep",
    "loft": "create_freecad_loft",
    "create_loft": "create_freecad_loft",
    "polar_pattern": "create_freecad_polar_pattern",
    "linear_pattern": "create_freecad_linear_pattern",
    "box": "create_freecad_box",
    "create_box": "create_freecad_box",
    "cylinder": "create_freecad_cylinder",
    "create_cylinder": "create_freecad_cylinder",
    "assembly": "create_freecad_assembly",
    "create_assembly": "create_freecad_assembly",
    "boolean": "perform_freecad_boolean",
    "perform_boolean": "perform_freecad_boolean",
    "union": "perform_freecad_boolean",
    "cut": "perform_freecad_boolean",
    "fillet": "perform_freecad_edge_operation",
    "chamfer": "perform_freecad_edge_operation",
    "edge_operation": "perform_freecad_edge_operation",
    "export": "export_freecad_model",
    "export_model": "export_freecad_model",
    "bounding_box": "get_freecad_bounding_box",
    "get_bounding_box": "get_freecad_bounding_box",
    "modify_parameter": "modify_freecad_parameter",
    # Assembly/placement synonyms — added after a live run (dana_runtime.log,
    # session 627a2874) showed a task worded "group X and Y into an assembly,
    # positioning Y on X" declare only a container-creation guess
    # (create_assembly, already aliased above) and never one for the
    # add/position half, leaving add_parts_to_assembly/position_assembly_part
    # entirely undeclared for that task. "translate"/"rotate"/"align" are
    # mapped to position_assembly_part specifically (not the more generic
    # modify_freecad_parameter, which can also edit a Placement) because
    # this table only maps to ONE real tool per guess, and the assembly
    # context these synonyms appear in is exactly position_assembly_part's
    # own purpose (moving/orienting a part already inside a
    # create_freecad_assembly container) — see that tool's own tools.json
    # description.
    "add_part": "add_parts_to_assembly",
    "add_to_assembly": "add_parts_to_assembly",
    "group": "create_freecad_assembly",  # confirmed live guess: "group_features"
    "position_part": "position_assembly_part",
    "place_part": "position_assembly_part",
    "position": "position_assembly_part",  # confirmed live guess: "position_features"
    "translate": "position_assembly_part",
    "rotate": "position_assembly_part",
    "align": "position_assembly_part",
    # Robotics-bridge synonyms — added after a live run (dana_runtime.log,
    # session 110e6db1) showed a task worded "export this assembly to a
    # URDF file" declare expected_tools=['export_to_urdf'], which the
    # TOKEN pass below then WRONGLY resolved: {"export", "to", "urdf"} only
    # had "export" as a known alias (-> export_freecad_model, the generic
    # STEP/STL exporter), so the task's fixed tool signature silently
    # pointed at the wrong tool and auto-completed the instant
    # export_freecad_model ran — well before any .urdf file existed. Adding
    # "urdf" here as its own alias makes that same guess's token set
    # {"export", "urdf"} resolve to TWO distinct targets (export_freecad_
    # model AND export_assembly_to_urdf) instead of one, so the now-
    # genuinely-ambiguous guess is correctly left dropped (same "no fixed
    # tool signature, verify manually" fallback every other ambiguous/
    # hallucinated guess already gets) rather than confidently wrong.
    # "wrapper" fixes the same run's other CORRECTLY-mappable dropped guess
    # ('generate_isaac_sim_wrapper' for the final task) — its token set has
    # exactly one real match once this exists, so that task gets a real
    # fixed signature (auto-advancing the instant generate_simulation_
    # wrapper succeeds) instead of a slower manual mark_task_completed
    # round-trip, which is exactly the extra turn this session couldn't
    # afford one task short of its 30-step budget. generate_simulation_
    # wrapper needs no OTHER tool to run first within that same task (the
    # .urdf it loads already exists from the export task before it), so
    # this fixed signature can never hard-block a needed prerequisite.
    #
    # Deliberately did NOT add a "joint" -> define_kinematic_joint alias
    # for the same run's 'create_continuous_joint'/'create_revolute_joint'
    # guesses, despite the same-shaped opportunity: define_kinematic_joint
    # genuinely NEEDS add_parts_to_assembly to have already run in that
    # same task first (this exact run needed it), but add_parts_to_assembly
    # is NOT in _FREECAD_ESSENTIAL_TOOL_IDS — so giving that task a FIXED
    # define_kinematic_joint-only signature used to hard-block
    # add_parts_to_assembly via the (pre-Phase-14) out-of-order check with NO recovery:
    # even the Wrong-Tool Escape Hatch (_register_task_escape_hatch_failure)
    # only unlocks _FREECAD_ESSENTIAL_TOOL_IDS, which add_parts_to_assembly
    # isn't in either. Confirmed live (headless replay): this alone turns
    # "no fixed signature, needs one extra manual mark_task_completed" (the
    # current, working behavior) into a genuine unrecoverable deadlock. Add
    # add_parts_to_assembly/position_assembly_part/apply_assembly_constraint
    # to _FREECAD_ESSENTIAL_TOOL_IDS FIRST if this alias is ever added.
    "urdf": "export_assembly_to_urdf",
    "wrapper": "generate_simulation_wrapper",
    # Full-string literal, NOT a new token — confirmed live twice now
    # (dana_runtime.log, two independent rover-assembly runs) that the
    # model's guess for "export this assembly to a URDF file" is this
    # EXACT string. This is resolved by the first (exact-match) pass in
    # _sanitize_expected_tool_id, before the token pass ever runs, so it
    # does NOT reopen the "urdf" token's own deliberate ambiguity above —
    # a guess that DOESN'T match this exact key still falls through to the
    # token pass and stays correctly ambiguous/dropped exactly as before.
    "export_to_urdf": "export_assembly_to_urdf",
}


_TOOL_ALIAS_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _sanitize_expected_tool_id(tool_id: str) -> str:
    """Map a Planner's own hallucinated shorthand for a real FreeCAD tool
    id onto that real id. Two passes, both requiring an UNAMBIGUOUS result:

    1. Exact match against ``_TOOL_NAME_ALIASES`` (as before).
    2. Fuzzy fallback: split the guess on non-alphanumeric runs (``"_"``,
       camelCase boundaries are NOT split — a guess is expected snake_case,
       same convention every real tool_id already uses) and check whether
       EXACTLY ONE distinct real tool is named by those tokens — e.g.
       ``"pad_feature"`` -> tokens ``{"pad", "feature"}`` -> only ``"pad"``
       is a known alias -> ``create_freecad_pad``. Confirmed live
       (dana_runtime.log, session 41d1967d): a 14B model decorates its
       guesses this way often enough ("pad_feature", "draw_circle_sketch",
       "sweep_feature", "group_features", "position_features") that the
       exact-match table alone was missing them.

    Deliberately TOKEN-boundary matching, not raw substring: a bare
    ``tool_id in alias_key`` or ``alias_key in tool_id`` check would also
    match "cut" inside "execute", "box" inside "toolbox", "export" inside
    "reexport", etc. — silently mapping a guess to a tool it never meant,
    which is worse than leaving it dropped (see this table's own docstring
    on why a wrong auto-correction is worse than today's drop-and-warn
    behavior). Token matching only fires on a whole ``"_"``-delimited
    segment, closing the real gap above without opening that one.

    A guess whose tokens name MORE than one distinct real tool (e.g. a
    hypothetical "sketch_and_pad") is genuinely ambiguous and is left
    unchanged, same as before — this only ever resolves a guess to a
    single, confident answer.
    """
    if tool_id in TOOL_HANDLERS:
        return tool_id
    alias = _TOOL_NAME_ALIASES.get(tool_id)
    if alias is not None and alias in TOOL_HANDLERS:
        return alias
    tokens = _TOOL_ALIAS_TOKEN_RE.split(tool_id.lower())
    matched_targets = {_TOOL_NAME_ALIASES[t] for t in tokens if t in _TOOL_NAME_ALIASES}
    if len(matched_targets) == 1:
        candidate = next(iter(matched_targets))
        if candidate in TOOL_HANDLERS:
            return candidate
    return tool_id


# Task Planner / Executive Function — create_plan/mark_task_completed
# (dana.plugins.planning.task_board). Always core (see _CORE_TOOL_IDS
# below): a long-horizon goal can span any plugin/capability combination,
# so the agent must always be able to lay out and update its own plan
# regardless of what else is currently active. NEVER mutating (its tools.json
# entry declares "read_only": true) — this only ever updates this module's own
# in-memory scratchpad, never a file, a process, or anything the user
# would need to review/approve before it happens.
def _tool_create_plan(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    # Plan Immutability (Zero-Trust DAG enforcement): task_board.create_plan's
    # own docstring documents an unconditional overwrite — exactly what a
    # live run exploited, calling this a SECOND time mid-turn purely to
    # rewrite expected_tools and legitimize execute_freecad_script through
    # dispatch_tool_call's Universal FSM Enforcement check (see that
    # function's own Zero-Trust Monolith Ban docstring for the other half
    # of closing this route — a rewritten plan can no longer authorize that
    # tool at all regardless). A plan may only be (re)created while empty
    # or fully completed; an in-progress plan must be finished via
    # mark_task_completed (or its tasks otherwise driven to "completed")
    # before a new one can replace it.
    active_plan_snapshot = _tb_get_active_plan()
    current_tasks = active_plan_snapshot.get("tasks") or []
    # Auto-Seed Handoff: a plan dana.api.server's _looks_multi_step
    # heuristic planted before this turn ever reached the model (see
    # _process_user_text) is a placeholder anchor, not a plan the model
    # itself committed to -- its own auto_seeded=True flag (see
    # task_board._ACTIVE_PLAN's own comment) makes that promise checkable
    # instead of assumed. The model's FIRST real create_plan call is
    # exactly the handoff that flag exists to allow, not the "overwrite
    # my own in-progress plan mid-turn" exploit this guard exists to
    # block (see the Zero-Trust Monolith Ban comment elsewhere in this
    # function) -- so an auto-seeded plan, however far mark_task_completed
    # has walked it, never blocks the model's own real plan from taking
    # over. A plan the MODEL created (auto_seeded=False, the only other
    # value this flag ever takes) is unaffected -- still hard-protected
    # exactly as before.
    # RC2: only pending/active tasks keep a plan open. A cancelled task is
    # finished too (task_board.cancel_active_task tells the model to
    # create_plan once nothing is pending); counting it as unfinished
    # deadlocked RC1's local runs: create_plan refused "an active plan"
    # while cancel_active_task answered "no task is currently active".
    if (
        current_tasks
        and not active_plan_snapshot.get("auto_seeded")
        and any(t.get("status") in ("pending", "active") for t in current_tasks)
    ):
        active = next((t for t in current_tasks if t.get("status") == "active"), None)
        # RC2: lead with the task to continue. The old text led small local
        # models to cancel_active_task, which they repeated task after task.
        lead = (
            f" Continue task {active.get('id')} ({str(active.get('description') or '')[:120]!r}) with its "
            "tools; it advances by itself when its geometry succeeds."
            if active
            else " Continue its next pending task."
        )
        raise RuntimeError(
            "Execution blocked: Cannot overwrite an active plan; do not re-plan." + lead
            + " Only if that task itself is wrong, cancel_active_task drops it; insert_task"
            "(insert_before_task_id=...) adds a missing prerequisite."
        )

    raw_tasks = args.get("tasks")
    # Deterministic LLM-Driven Mapping (Plan-and-Execute FSM, Phase 1
    # revision): each entry is normally a {"description": str,
    # "expected_tools": [str]} object (tools.json's create_plan schema) —
    # the PLANNER declares the exact tool(s) it intends for each task, since
    # it holds the real semantic context a k=3 embedding guess over a short
    # task description never reliably could. A bare string is still
    # accepted (a legacy caller, or a completion that ignores the object
    # shape) and treated as a task with no declared expected_tools — the
    # SAME "no fixed tool signature" case a genuinely tool-less task (a
    # pure visual inspection) already produces, handled identically below.
    descriptions: list[str] = []
    expected_tools_by_task: list[frozenset[str]] = []
    # Fix #1 — Tolerant Plan Validation (Recoverable Tool Hallucinations,
    # revised): collected across EVERY task before anything is created, same
    # as before — but a bad name no longer aborts the ENTIRE multi-step plan.
    # It used to (a hard, plan-wide `raise RuntimeError`) specifically to
    # stop a hallucinated tool_id (e.g. "perform_freecad_pattern_array" for
    # the real "batch_pattern_array") from silently surviving into
    # `expected_tool_ids` and defeating `_tool_mark_task_completed`'s
    # False-Success-Blocker. That hard rejection turned out to be its own
    # failure mode in practice ("Plan Recovery Collapse"): rejecting the
    # WHOLE plan over one bad name in one task put the model back in
    # PLANNING with no plan and only the rejection text to go on — a local
    # 14B model observed live didn't reliably retry `create_plan` with a
    # corrected name; it blind-guessed geometry tool names directly instead
    # (which PLANNING's own `hard_restrict_to` doesn't even offer), burning
    # its one Honest-Error-Handler retry and ending the turn with NOTHING
    # created.
    #
    # Existence is still checked HERE, against TOOL_HANDLERS — the actual
    # live dispatch registry, not just this turn's capability-narrowed
    # schema — but a bad id is now DROPPED from that one task's own
    # `expected_tool_ids` instead of aborting the call. It is NOT left in
    # place for the Wrong-Tool Escape Hatch (`_advance_fsm_on_dispatch`) to
    # recover later: that hatch only counts FAILED dispatches of a REAL
    # declared tool, and a genuinely nonexistent id can never be dispatched
    # at all (`next_react_turn`'s `TOOL_HANDLERS` check rejects it before
    # `dispatch_tool_call` is ever reached) — leaving it in `expected_tool_
    # ids` would instead be a WORSE, permanent dead end than today's
    # rejection: `hard_restrict_to` can only build a schema for ids the
    # registry actually has, so the task would offer zero geometry tools,
    # while the False-Success-Blocker still demanded a dispatch of the one
    # id that can never happen. Dropping it instead leaves that task with
    # whatever OTHER validly-declared tools it had, or — if none were valid
    # — the SAME "no fixed tool signature" path a genuinely tool-less task
    # already uses (soft-narrowed full domain during EXECUTING, closed out
    # via an explicit `mark_task_completed`), a real, already-working
    # recovery route instead of an imagined one.
    hallucinated: list[tuple[int, str]] = []
    sanitized: list[tuple[int, str, str]] = []
    # Geometry-Grouping Enforcement (hard rejection, reinstated): a
    # heuristic, NOT a deterministic validity check like the tool-existence
    # one above — a description containing one of these words is a weak
    # signal the task bundles several distinct objects (e.g. "wind three
    # coils around the hub"), which matters because a task's own
    # expected_tool_ids auto-advances the FSM the FIRST time its declared
    # tool succeeds (_advance_fsm_on_dispatch) — a grouped task silently
    # leaves every object after the first uncreated.
    #
    # This was a non-blocking warning first (folded into result["message"]
    # below, same pattern as the hallucinated-tool-id case), specifically
    # to avoid reintroducing "Plan Recovery Collapse" (see the comment
    # above on Fix #1's own prior hard rejection) over a noisier, more
    # false-positive-prone signal than a tool_id's existence. Live behavior
    # showed the warning had no actual teeth, unlike the hallucinated-tool
    # case: dropping a bad tool_id there is enforced structurally regardless
    # of whether the model reads the warning text, but nothing backed this
    # one — the FSM advanced to "executing" with the grouped task intact
    # either way, and the model marched forward on a broken plan straight
    # into a loop collapse. Promoted back to a hard `raise` for that reason:
    # unlike the ORIGINAL collapse (a rejected create_plan sent the model
    # reaching for a geometry tool PLANNING never offers at all, burning its
    # one Honest-Error-Handler retry), `create_plan` itself stays in
    # `_CORE_TOOL_IDS` — always in this turn's schema — so a rejection here
    # asks the model to retry the SAME tool it already has, not one it can't
    # see; that doesn't guarantee a clean retry, but it removes the specific
    # mechanism the original collapse needed.
    grouped_geometry_tasks: list[tuple[int, str]] = []
    for i, entry in enumerate(raw_tasks if isinstance(raw_tasks, list) else [], start=1):
        if isinstance(entry, dict):
            description = str(entry.get("description") or "")
            descriptions.append(description)
            raw_expected = entry.get("expected_tools")
            declared_raw = frozenset(str(x) for x in raw_expected) if isinstance(raw_expected, list) else frozenset()
            sanitized_pairs = [(guess, _sanitize_expected_tool_id(guess)) for guess in declared_raw]
            sanitized.extend((i, guess, real) for guess, real in sanitized_pairs if guess != real)
            declared = frozenset(real for _guess, real in sanitized_pairs)
            bad_ids = frozenset(tool_id for tool_id in declared if tool_id not in TOOL_HANDLERS)
            hallucinated.extend((i, tool_id) for tool_id in sorted(bad_ids))
            valid_tools = declared - bad_ids
            expected_tools_by_task.append(valid_tools)
            is_geometry_task = any(
                (tool_id.startswith("create_freecad_") and tool_id not in _BATCH_GEOMETRY_TOOLS)
                or tool_id in _PER_OBJECT_GROUPING_SENSITIVE_TOOLS
                for tool_id in valid_tools
            )
            if is_geometry_task and _GEOMETRY_GROUPING_KEYWORDS.search(description):
                grouped_geometry_tasks.append((i, description))
        else:
            descriptions.append(str(entry))
            expected_tools_by_task.append(frozenset())

    if grouped_geometry_tasks:
        task_num, description = grouped_geometry_tasks[0]
        telemetry.log_error(
            stage="create_plan_grouped_geometry_rejected", task_num=task_num, description=description
        )
        raise RuntimeError(
            f"create_plan rejected: Task '{description}' appears to group multiple objects/operations "
            "into one task. You MUST break this down. Create a completely separate task for EACH "
            "individual object or operation (e.g. one task per wheel for a repeated "
            "apply_assembly_constraint/define_kinematic_joint call, not one task covering all of "
            "them) — a single task's expected tool only ever needs to succeed ONCE to advance. "
            "Please call create_plan again with an atomized task list."
        )

    result = _tb_create_plan(str(args.get("objective") or ""), descriptions)
    if sanitized and result.get("ok"):
        telemetry.log_error(
            stage="create_plan_tool_id_sanitized",
            detail="; ".join(f"task {task_num}: '{guess}' -> '{real}'" for task_num, guess, real in sanitized),
        )
    if hallucinated and result.get("ok"):
        bad_ids = sorted({tool_id for _task_num, tool_id in hallucinated})
        detail = "; ".join(f"task {task_num}: '{tool_id}'" for task_num, tool_id in hallucinated)
        telemetry.log_error(stage="create_plan_tool_dropped", hallucinated_tool_ids=bad_ids, detail=detail)
        result["message"] = (
            f"Plan successfully created and Task 1 is active. WARNING: Some expected_tools (e.g., "
            f"'{bad_ids[0]}') do not exist in the catalog and were dropped ({detail}). You will need "
            "to find the correct tools (search_tool_catalog/check_plugin_registry) when you reach "
            "those tasks, then call mark_task_completed once each is genuinely done."
        )
    if result.get("ok"):
        # Plan-and-Execute Gatekeeper (Phase 6): a successful create_plan
        # unlocks this SESSION's geometry-mutating tools (see
        # _RESTRICTED_GEOMETRY_TOOLS/dispatch_tool_call) and anchors
        # `plan_text` into every later turn's system prompt (see
        # _get_active_plan/build_system_prompt) — formatted from the same
        # objective/tasks just sent to task_board, not re-derived from its
        # snapshot, so this stays independent of that module's own shape.
        objective = str(args.get("objective") or "").strip()
        plan_lines = [f"Objective: {objective}", *(f"{i}. {t}" for i, t in enumerate(descriptions, start=1))]
        _set_has_plan(True, "\n".join(plan_lines))
        # Session-scoped structured mirror of the same objective/tasks, kept
        # ONLY so `_get_active_plan` can render the Focused Plan Anchor (see
        # its own docstring) — `plan_text` above stays the flat verbatim
        # fallback for callers (tests included) that only ever called
        # `_set_has_plan` directly with a plain string and never populate
        # `tasks` at all.
        #
        # Plan-and-Execute FSM (Phase 1, revised): `expected_tool_ids` comes
        # straight from the Planner's OWN per-task `expected_tools`
        # declaration (parsed into `expected_tools_by_task` above), never a
        # semantic guess computed after the fact. The former approach —
        # `narrow_tool_ids_by_query(_RESTRICTED_GEOMETRY_TOOLS, t, k=3)`
        # scoring each task's short description against every geometry
        # tool's embedding — could and did silently misfire: a description
        # like "Export the final model as STEP" scoring create_freecad_box/
        # perform_freecad_boolean into ITS top-3 (short descriptions carry
        # too little signal for embeddings to reliably tell sequential CAD
        # steps apart). The Planner holds the real semantic context for its
        # own plan; declaring intent explicitly is strictly more reliable
        # than inferring it from a few words after the fact — and, since
        # Fix #1 above, every declared tool_id surviving into
        # `expected_tools_by_task` is ALREADY known to exist in
        # TOOL_HANDLERS by the time execution reaches here — a hallucinated
        # one was dropped from its own task's set (not aborted whole-plan;
        # see Fix #1's own comment on why leaving it in would be worse).
        #
        # Universal FSM Enforcement (Geometry Filter REMOVED): a prior
        # revision intersected `declared` with `_RESTRICTED_GEOMETRY_TOOLS`
        # here — "the only tool_ids the FSM machinery consults" at the
        # time — so a Planner declaring a genuinely real, non-geometry tool
        # (e.g. `execute_freecad_script`, `batch_pattern_array` was still
        # geometry-scoped then too) came back with an EMPTY
        # `expected_tool_ids`, indistinguishable from "no fixed tool
        # signature at all". That was a second hallucination-shaped hole,
        # not just the first one Fix #1 closed: the model could declare
        # `execute_freecad_script`, have that silently dropped, build
        # something by an entirely different, UNDECLARED means, and still
        # pass `_tool_mark_task_completed`'s gate — which only ever fires
        # when `expected_tool_ids` is non-empty. `expected_tool_ids` now
        # perfectly mirrors what the Planner declared (already existence-
        # validated above) with NO further narrowing — `dispatch_tool_call`'s
        # out-of-order check and task-advancement tracking are correspondingly
        # broadened (plan order is advisory since Phase 14; see the note
        # above `_position_before_measurement_check`) to enforce and track EVERY declared tool_id, not only
        # ones in `_RESTRICTED_GEOMETRY_TOOLS`.
        task_objs = [
            {
                "id": i,
                "description": t,
                "status": "active" if i == 1 else "pending",
                "expected_tool_ids": expected_tools_by_task[i - 1],
                # Fix #2 — The False Success Blocker: every tool_id
                # successfully dispatched while THIS task was active (see
                # _advance_fsm_on_dispatch), regardless of whether it
                # matched expected_tool_ids — checked against
                # expected_tool_ids by _tool_mark_task_completed before it
                # will let a manual completion through.
                "executed_tools": set(),
            }
            for i, t in enumerate(descriptions, start=1)
        ]
        _set_session_plan_tasks(objective, task_objs)
        entry = _PLAN_STATE_REGISTRY.setdefault(get_session_id(), {})
        entry["fsm_state"] = _fsm_transition(entry.get("fsm_state", "planning"), "create_plan_succeeded")
        # Mutation Budget: reset for THIS plan — a brand-new objective gets
        # its own fresh allowance of insert_task/cancel_pending_task/
        # cancel_active_task calls, same as any other per-plan (not
        # per-session-lifetime) counter here.
        entry["plan_mutation_count"] = 0
        entry.pop("cancel_reasons", None)
        telemetry.log_plan_created(objective=objective, task_count=len(task_objs))
    return result


def _tool_mark_task_completed(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Manual half of task advancement — see the automatic half,
    ``_advance_fsm_on_dispatch``, and the Plan-and-Execute FSM's own
    module-level docstring for why BOTH exist (a task with no fixed
    ``expected_tool_ids`` can only ever be closed out manually).

    Evidence-Based Task Completion (Topological Grounding) is the actual
    hard gate now: the required ``created_feature_names`` argument is
    checked against ``_object_registry()`` (real dispatch results, not
    declared intent) before anything else runs — see that check's own
    inline comment. The ``expected_tool_ids``/``executed_tools`` check
    below this is intentionally just an advisory warning now, not a block.

    Fix #2 — The False Success Blocker, now advisory: when the Planner
    declared ``expected_tools`` for this task and none of them was recorded
    as successfully dispatched while the task was active (tracked in its
    ``executed_tools`` set by ``_advance_fsm_on_dispatch``), or the task has
    no fixed signature and nothing was dispatched at all, this call still
    ALWAYS succeeds — a manual ``mark_task_completed`` is an ultimate
    override — but the result carries a WARNING the model (and telemetry)
    can see. See this function's own inline comment for the live deadlock
    (a hard block used to be able to cause) that this downgrade fixes. Note
    this check is normally moot for the auto-advance path: a successfully
    dispatched expected tool already closes the task out via
    ``_advance_fsm_on_dispatch`` itself, so reaching THIS function with the
    task still "active" and a non-empty ``expected_tool_ids`` means, by
    construction, that none of them has succeeded yet — that's the case
    the warning exists to surface, not to prevent.

    Redundant-Confirmation Short-Circuit: a task the auto-advance path
    already closed out is "completed" before the model ever gets another
    turn to call this itself — the "you do NOT need to (and normally
    should not)" hint in the executor prompt is advisory only, and a model
    that calls it anyway used to pay for that with a full extra
    ``task_board.mark_task_completed`` round-trip (which unconditionally
    demotes whatever task is currently "active" back to "pending" before
    re-promoting the lowest-id pending task — a no-op ONLY because that
    happens to be the same task, today; a real hazard the moment a
    lower-id task is legitimately pending at the same time). Confirmed live
    (rover chassis stress test #1, session 4f3cb8f1): the model called this
    once per auto-advanced task for all 13 of the plan's tool-mapped tasks,
    each one burning a full reasoning step it didn't need — doubling the
    turns actually used and tripping ``_MAX_REACT_ITERATIONS`` three tasks
    short of the plan's end, with every individual tool call in the
    transcript otherwise succeeding on its first attempt (no face/topology
    lookup failure, no FSM out-of-order block, no bad alias).

    This used to return ``ok: False`` here (an actual rejection, escalated
    from an earlier friendly ``ok: True`` no-op after stress test #2,
    session 23c34005, showed that no-op wasn't a strong enough deterrent —
    the model still burned this same redundant call on 11 of 15
    tool-mapped tasks before dying at the same ``_MAX_REACT_ITERATIONS``
    ceiling). That escalation traded one bug for a worse one: confirmed
    live, ``dana.api.server``'s own end-of-turn ``unacknowledged_failure``
    gate treats ANY ``ok: False`` dispatch result as a failure the model
    must acknowledge/retry/explain before it's allowed to finish its turn
    (see that gate's own module comment) — for THIS specific rejection,
    every one of those three options loops right back to calling this same
    already-completed ``task_id`` again (the only tool call that looked
    relevant), which fails identically, which trips the same gate again:
    an unrecoverable ``unacknowledged_failure_rejected`` lockup, not merely
    a wasted turn. A wasted turn is an acceptable cost for a deterrent; a
    hard lockup is not — so this is ``ok: True`` again, but unlike the
    original friendly no-op, the message is not merely a confirmation: it
    names the task that already owns "active" now and its exact next tool
    (or says the plan may be fully done), so the very next turn still has
    a concrete, correct action to take instead of guessing again.
    """
    try:
        task_id = int(args.get("task_id"))
    except (TypeError, ValueError):
        return {"ok": False, "error": f"task_id must be an integer, got: {args.get('task_id')!r}"}

    raw_next_task_id = args.get("next_task_id")
    next_task_id: int | None = None
    if raw_next_task_id is not None:
        try:
            next_task_id = int(raw_next_task_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": f"next_task_id must be an integer, got: {raw_next_task_id!r}"}

    entry = _PLAN_STATE_REGISTRY.get(get_session_id())
    tasks = entry.get("tasks") if entry else None
    task = next((t for t in tasks if t.get("id") == task_id), None) if tasks else None
    if task is not None and task.get("status") == "completed":
        current = next((t for t in tasks if t.get("status") == "active"), None)
        if current is not None:
            current_tools = sorted(current.get("expected_tool_ids") or ())
            next_action = (
                f"call {current_tools[0]}" if len(current_tools) == 1
                else f"call one of {current_tools}" if current_tools
                else "call this task's own tool, or mark_task_completed if it has none"
            )
            current_note = f"Task {current['id']} ({current['description']!r}) is active now -- {next_action}."
        else:
            current_note = "No task is currently active -- the plan may already be fully done."
        # ok: True, never False -- see this function's own docstring
        # (Redundant-Confirmation Short-Circuit) for why an ok: False
        # rejection here is a worse bug than the wasted turn it deters:
        # dana.api.server's unacknowledged_failure gate forces the model to
        # acknowledge/retry/explain any failed dispatch before it can end
        # its turn, and the only "retry" available for an already-completed
        # task_id is this exact same call, which fails identically forever.
        return {
            "ok": True,
            "message": (
                f"No-op: task {task_id} was already completed automatically the instant its own "
                f"tool call succeeded. Proceed to the next task. {current_note}"
            ),
        }

    # Evidence-Based Task Completion (Topological Grounding — replaces the
    # tool-COUNTING guards above as the actual hard gate; those stay below
    # as an advisory warning only). Rather than trusting that the model
    # dispatched what it SAID it would (expected_tool_ids — exactly the
    # bookkeeping that kept breaking: hallucinated tool names, work
    # recorded against the wrong task's window, ...), this checks the one
    # thing that can't be talked around: does the feature it's now
    # claiming credit for actually exist in this session's FreeCAD
    # document. `_object_registry()` is populated by dispatch_tool_call
    # itself, from every successful geometry result's own resolved "name"
    # (FreeCAD's real, possibly auto-deduped name — "Pocket001", not
    # necessarily the "Pocket" that was requested) — real dispatch
    # evidence, not a declared intention.
    raw_features = args.get("created_feature_names")
    if not isinstance(raw_features, list) or not raw_features:
        return {"ok": False, "error": "mark_task_completed requires a non-empty created_feature_names list"}
    claimed = [str(n) for n in raw_features]
    if [n.strip().lower() for n in claimed] != ["none"]:
        registry = _object_registry()
        # Extension-tolerant lookup: a tool whose OWN "path" ends in a
        # filename that differs from its registered "name" (export_
        # assembly_to_urdf/generate_urdf_assembly both return name="robot"
        # but path=".../robot.urdf") is a live-confirmed attractive
        # nuisance (dana_runtime.log, session 110e6db1) — the model
        # reasonably claimed created_feature_names=["robotic_arm.urdf"]
        # (the FILENAME it just saw in that same tool's own result),
        # which the registry itself never holds as a key (only the bare
        # "robotic_arm"). Stripping one trailing ".<ext>" before the
        # membership check accepts either spelling without weakening the
        # check itself — a name genuinely absent from the registry still
        # fails whether or not it happens to end in a dot-extension.
        missing = [n for n in claimed if n not in registry and n.rsplit(".", 1)[0] not in registry]
        if missing:
            telemetry.log_error(
                stage="mark_task_completed_grounding_failed", task_id=task_id, missing_features=missing
            )
            # Explicitly names what DOES exist, not just what doesn't —
            # confirmed live (same session) that without this the model
            # burned a second full turn guessing a different (unrelated
            # but coincidentally also-registered) name before it got
            # lucky, rather than being told outright which of its own
            # already-created objects it could have named instead.
            known = sorted(registry)
            known_hint = (
                f" Objects that DO exist in this session: {known}."
                if known
                else " No objects exist in this session yet."
            )
            return {
                "ok": False,
                "error": (
                    f"Execution blocked: You attempted to complete the task by claiming you created "
                    f"{missing}, but they do not exist in the FreeCAD document. Use one of the exact "
                    f"names below, or actually execute the tools to create them before completing this "
                    f"task.{known_hint}"
                ),
            }

    # entry/tasks/task already resolved above (Redundant-Confirmation
    # Short-Circuit) -- reused here rather than re-fetched, since nothing
    # between there and here mutates _PLAN_STATE_REGISTRY.
    # False-Success-Blocker, downgraded from a hard block to an advisory
    # warning: a manual mark_task_completed is now an ULTIMATE OVERRIDE —
    # it always succeeds, the model just gets told when it looks like it's
    # closing out a task with no recorded work behind it. Confirmed live
    # (dana_runtime.log, session 41d1967d) that the HARD version of this
    # check could deadlock a real run: the model grouped a later task's
    # work (the housing sketch + sweep) into an EARLIER task's own
    # execution window (its own plan's task boundaries didn't match how it
    # actually chose to work), so by the time the LATER task needed credit
    # for that same real work, its own per-task `executed_tools` bucket
    # was empty — genuinely correct work had already happened, just
    # recorded against the wrong task id, with no way to retroactively
    # reassign it. The task rejected mark_task_completed 4 times in a row
    # with nothing the model could do to satisfy it short of re-dispatching
    # already-done geometry under a new name. A hard block can't tell that
    # apart from a genuine zero-effort hallucinated completion; a warning
    # can't either, but at least never traps the model with no way out —
    # the operator/model's own explicit "I'm calling this done" now wins.
    warning: str | None = None
    if task is not None:
        expected = task.get("expected_tool_ids") or frozenset()
        executed = task.get("executed_tools") or set()
        if expected and not (expected & executed):
            missing = sorted(expected)
            telemetry.log_error(
                stage="mark_task_completed_warned", task_id=task_id, missing_expected_tools=missing
            )
            warning = (
                f"WARNING: Task {task_id} declared expected_tools {missing}, but none of them was "
                "recorded as executed while this task was active (the work may have happened under "
                "an earlier/later task's window instead). Completing anyway since you called "
                "mark_task_completed explicitly."
            )
        elif not expected and not executed:
            telemetry.log_error(stage="mark_task_completed_warned_no_dispatch", task_id=task_id)
            warning = (
                f"WARNING: Task {task_id} has no fixed expected_tools and no tool was recorded as "
                "dispatched while it was active. Completing anyway since you called "
                "mark_task_completed explicitly — double check this task's work actually happened."
            )

    result = _tb_mark_task_completed(task_id, next_task_id)
    if result.get("ok"):
        # Keep the session-scoped Focused Plan Anchor (_get_active_plan) in
        # sync with task_board's own global state — see _set_session_plan_tasks.
        # Resolved id, NOT the raw (possibly None) argument: Robust Task
        # Auto-Advancement means task_board may have promoted a task the
        # caller never named at all (an omitted next_task_id auto-resolves
        # to the lowest-id pending task) — this mirror must apply THAT
        # decision, or the FSM registry (which hard_restrict_to reads)
        # would disagree with task_board/the system-prompt anchor about
        # which task is actually active.
        resolved_next_task_id = result.get("plan", {}).get("current_task_id")
        _mark_session_task_completed(task_id, resolved_next_task_id)
        telemetry.log_task_state_change(task_id=task_id, status="completed", next_task_id=resolved_next_task_id)
        # Retroactive Credit cascade (see _cascade_retroactive_completions'
        # own docstring): the task THIS call just promoted to active may
        # already have had its own declared tool dispatched earlier, under
        # THIS now-completed task's window (the common case being a
        # no-fixed-signature task like this one, which tolerates any tool
        # without crediting it to whoever actually declared it).
        cascade_note = _cascade_retroactive_completions(get_session_id())
        if cascade_note:
            existing = result.get("message")
            result["message"] = f"{existing} {cascade_note}".strip() if existing else cascade_note
        if warning:
            existing = result.get("message")
            result["message"] = f"{existing} {warning}".strip() if existing else warning
    return result


_PLAN_MUTATION_BUDGET = 3


def _mutation_budget_error(session_id: str | None = None) -> str | None:
    """Read-only check for ``insert_task``/``cancel_pending_task``/
    ``cancel_active_task`` — Dynamic FSM Replanning's own runaway-loop
    guard, same family as the Introspection Streak/Plan Gate/Escape Hatch
    counters elsewhere in this module. ONE shared budget across all three
    tools (not one each): an insertion and a cancellation (of either kind)
    are all "the plan changed shape," and a model oscillating between them
    to avoid ever finishing is exactly the failure mode this exists to cap.
    Deliberately does NOT bump the counter itself — call this BEFORE
    attempting the mutation, and only call ``_bump_mutation_budget`` below
    once task_board has confirmed the mutation actually succeeded, or a
    call rejected for an unrelated reason (bad task id, wrong status, ...)
    would burn budget for nothing ever actually changing.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.setdefault(sid, {})
    count = entry.get("plan_mutation_count", 0)
    if count >= _PLAN_MUTATION_BUDGET:
        telemetry.log_error(stage="plan_mutation_budget_exceeded", session_id=sid, count=count)
        return (
            f"Execution blocked: this plan has already used its mutation budget "
            f"({_PLAN_MUTATION_BUDGET} of {_PLAN_MUTATION_BUDGET} insert_task/cancel_pending_task/"
            "cancel_active_task calls). No further plan mutations are allowed — complete the plan as "
            "currently structured, or call mark_task_completed to close out what's left."
        )
    return None


def _bump_mutation_budget(session_id: str | None = None) -> None:
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.setdefault(sid, {})
    entry["plan_mutation_count"] = entry.get("plan_mutation_count", 0) + 1


# Dynamic FSM Replanning — insert_task. Always core (see _CORE_TOOL_IDS
# below) and deliberately reachable mid-EXECUTING despite hard_restrict_to
# normally hard-locking that phase's tool schema to the active task's own
# declared set: this IS the legal escape valve for "the plan itself was
# wrong," so it must be visible from inside the exact phase that discovers
# the gap, not just from PLANNING. See dana_runtime.log session 41d1967d
# for the live incident (a forgotten pocketing step smuggled into the
# WRONG task's window) this exists to replace with a real fix.
#
# FSM Recovery / Prerequisite Insertion (insert_before_task_id): the
# ORIGINAL insert_after_task_id-only shape could never insert a task
# BEFORE one that had already gone "active" — confirmed live (a rover
# assembly build, task_board dana_conversation.log ~16:08-16:09): the
# agent needed to position wheel_2 before defining its kinematic joint,
# but by the time it noticed, the joint task was already "active";
# insert_task(insert_after_task_id=<the completed task before it>) was
# refused ("already completed"), and cancel_pending_task on the active
# joint task was ALSO refused ("it is 'active'") — a genuine deadlock with
# no legal way out short of abandoning the plan. insert_before_task_id
# closes that hole: aimed at the currently active task, it demotes that
# task back to "pending" and promotes the new one in its place, same call.
def _tool_insert_task(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    description = str(args.get("description") or "").strip()
    if not description:
        return {"ok": False, "error": "insert_task requires a non-empty description"}

    raw_after = args.get("insert_after_task_id")
    raw_before = args.get("insert_before_task_id")
    if (raw_after is None) == (raw_before is None):
        return {
            "ok": False,
            "error": "insert_task requires EXACTLY ONE of insert_after_task_id or insert_before_task_id",
        }
    try:
        insert_after_task_id = int(raw_after) if raw_after is not None else None
        insert_before_task_id = int(raw_before) if raw_before is not None else None
    except (TypeError, ValueError):
        bad_raw = raw_after if raw_after is not None else raw_before
        return {
            "ok": False,
            "error": f"insert_after_task_id/insert_before_task_id must be an integer, got: {bad_raw!r}",
        }

    budget_error = _mutation_budget_error()
    if budget_error is not None:
        return {"ok": False, "error": budget_error}

    # Same Tolerant Plan Validation / Planner Tool Name Sanitization
    # _tool_create_plan applies to its own expected_tools — an inserted
    # task is subject to the exact same hallucination risk a brand-new
    # plan's tasks are.
    raw_expected = args.get("expected_tools")
    declared_raw = frozenset(str(x) for x in raw_expected) if isinstance(raw_expected, list) else frozenset()
    sanitized_pairs = [(guess, _sanitize_expected_tool_id(guess)) for guess in declared_raw]
    declared = frozenset(real for _guess, real in sanitized_pairs)
    bad_ids = frozenset(tool_id for tool_id in declared if tool_id not in TOOL_HANDLERS)
    expected_tool_ids = declared - bad_ids

    result = _tb_insert_task(
        description,
        insert_after_task_id,
        insert_before_task_id=insert_before_task_id,
    )
    if not result.get("ok"):
        return result
    _bump_mutation_budget()  # only AFTER task_board confirms the mutation actually happened

    new_task_id = result["inserted_task_id"]
    _insert_session_plan_task(
        new_task_id,
        description,
        expected_tool_ids,
        insert_after_task_id=insert_after_task_id,
        insert_before_task_id=insert_before_task_id,
    )
    telemetry.log_error(  # log_error is this codebase's generic structured-event sink, not an error signal
        stage="insert_task", task_id=new_task_id, insert_after_task_id=insert_after_task_id,
        insert_before_task_id=insert_before_task_id, demoted_task_id=result.get("demoted_task_id"),
        expected_tool_ids=sorted(expected_tool_ids),
    )
    messages = []
    demoted_task_id = result.get("demoted_task_id")
    if demoted_task_id is not None:
        messages.append(
            f"Task {new_task_id} inserted and promoted straight to active (FSM Recovery); task "
            f"{demoted_task_id} was demoted back to pending, right after it."
        )
    if bad_ids:
        messages.append(
            f"Task {new_task_id} inserted. WARNING: expected_tools {sorted(bad_ids)} do not exist in "
            "the catalog and were dropped."
        )
    if messages:
        result["message"] = " ".join(messages)
    return result


# Dynamic FSM Replanning — cancel_pending_task. Always core, same
# reasoning/reachability as insert_task above. Deliberately CANNOT touch a
# task's own description/expected_tools — see this tool's task_board.py
# handler docstring for why that narrowness is the actual point, not a
# missing feature: an editable existing task is a retroactive-rewrite
# vector, a cancel-only primitive is not.
def _tool_cancel_pending_task(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    try:
        task_id_to_cancel = int(args.get("task_id_to_cancel"))
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error": f"task_id_to_cancel must be an integer, got: {args.get('task_id_to_cancel')!r}",
        }
    reason = str(args.get("reason") or "").strip()
    if not reason:
        return {"ok": False, "error": "cancel_pending_task requires a non-empty reason"}

    budget_error = _mutation_budget_error()
    if budget_error is not None:
        return {"ok": False, "error": budget_error}

    result = _tb_cancel_pending_task(task_id_to_cancel, reason)
    if not result.get("ok"):
        return result
    _bump_mutation_budget()  # only AFTER task_board confirms the mutation actually happened

    _cancel_session_plan_task(task_id_to_cancel)
    telemetry.log_task_state_change(task_id=task_id_to_cancel, status="cancelled", next_task_id=None)
    return result


# FSM Recovery — cancel_active_task. Always core, same reasoning/
# reachability as insert_task/cancel_pending_task above. A DELIBERATELY
# separate tool rather than loosening cancel_pending_task's own "active"
# rejection: cancel_pending_task's narrower "only pending" contract stays
# intact for its existing callers, and a distinct tool name keeps "drop the
# task I'm on" (this) visibly different from "drop a task I haven't
# started" (cancel_pending_task) rather than one tool silently meaning
# either depending on the target's current status. Use insert_task's
# insert_before_task_id instead when the active task is still correct and
# only a prerequisite is missing before it — this one is for when the
# active task itself should never have been scheduled.
def _tool_cancel_active_task(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    reason = str(args.get("reason") or "").strip()
    if not reason:
        return {"ok": False, "error": "cancel_active_task requires a non-empty reason"}

    budget_error = _mutation_budget_error()
    if budget_error is not None:
        return {"ok": False, "error": budget_error}

    # RC2: RC1's local models sent the same reason ("the current plan needs to
    # be canceled to create a new one") three times running, cancelling the
    # whole plan one task at a time. A cancel cancels ONE task; the same
    # reason again is refused with the task to continue instead.
    plan_state = _PLAN_STATE_REGISTRY.setdefault(get_session_id(), {})
    seen = plan_state.setdefault("cancel_reasons", {})
    key = " ".join(reason.lower().split())
    if key in seen:
        active = next((t for t in (_tb_get_active_plan().get("tasks") or []) if t.get("status") == "active"), None)
        follow = (f" Continue the now-active task {active.get('id')} ({str(active.get('description') or '')[:120]!r}) "
                  "with its tools." if active else " Use insert_task or create_plan to continue.")
        return {"ok": False, "error": (
            f"cancel_active_task cancels one task, not the plan: task {seen[key]} was already cancelled for this "
            "same reason, and the plan is not replaced by cancelling its tasks." + follow)}

    result = _tb_cancel_active_task(reason)
    if not result.get("ok"):
        return result
    _bump_mutation_budget()  # only AFTER task_board confirms the mutation actually happened
    seen[key] = result.get("cancelled_task_id")

    cancelled_task_id = result["cancelled_task_id"]
    promoted_task_id = result.get("plan", {}).get("current_task_id")
    _cancel_active_session_plan_task(cancelled_task_id, promoted_task_id)
    telemetry.log_task_state_change(
        task_id=cancelled_task_id, status="cancelled", next_task_id=promoted_task_id
    )
    return result


# Composite Skill Compiler — turns a completed Plan-and-Execute run
# (create_plan -> N successful geometry calls) into a single, permanently
# reusable, parameterized tool. See dana.plugins.freecad.skill_compiler's
# own module docstring for the compiler itself; this handler is only the
# orchestration glue: slice this session's CadCallLog since its last
# create_plan, compile it, then hand the result to the SAME save_skill/
# refresh_user_skills pipeline save_new_skill already uses — a compiled
# skill IS a user skill, just machine-authored, so it gets hot-reload,
# HITL gating (see its "read_only" ABSENCE in tools.json), and now (see
# refresh_user_skills's own docstring) embedding-index registration for
# free, with zero new dispatch-side machinery.
#
# Always core (see _CORE_TOOL_IDS above): compiling what a plan just built
# must never be gated behind a specific plugin tab, same reasoning as
# create_plan/save_new_skill, which this composes.
def _tool_compile_plan_as_skill(
    args: dict[str, Any], _engine: Any, _cp: Any, *, call_log: CadCallLog | None = None
) -> dict[str, Any]:
    skill_name = str(args.get("skill_name") or "").strip()
    description = str(args.get("description") or "").strip()
    if not skill_name:
        return {"ok": False, "error": "compile_plan_as_skill requires skill_name"}
    if not description:
        return {"ok": False, "error": "compile_plan_as_skill requires description"}
    if skill_name in TOOL_HANDLERS and skill_name not in _USER_SKILL_TOOL_IDS:
        return {
            "ok": False,
            "error": f"'{skill_name}' collides with an existing built-in tool id — choose a different skill_name",
        }

    raw_tokens = args.get("expose_parameters")
    expose_tokens = [str(t) for t in raw_tokens] if isinstance(raw_tokens, list) else None

    records = skill_compiler.slice_records_since_plan(list(call_log.records) if call_log else [])
    compiled = skill_compiler.compile_call_log_to_skill(
        records, skill_name=skill_name, description=description, expose_tokens=expose_tokens
    )
    if not compiled.get("ok"):
        if compiled.get("invalid_expose_tokens"):
            # Fix #5 — Skill Compilation Integrity: surface the rejection as
            # a first-class ERROR event, not just a return value the caller
            # might not log at all.
            telemetry.log_error(
                stage="compile_plan_as_skill_rejected",
                skill_name=skill_name,
                invalid_expose_tokens=compiled["invalid_expose_tokens"],
            )
        return compiled

    save_result = save_skill(skill_name, compiled["python_code"], compiled["schema"])
    if not save_result.get("ok"):
        return save_result

    refresh_result = refresh_user_skills()
    if skill_name not in _USER_SKILL_TOOL_IDS:
        skipped = refresh_result.get("skipped", [])
        reason = next(
            (s["reason"] for s in skipped if s["file"] == f"{skill_name}.py"), "unknown validation failure"
        )
        return {"ok": False, "error": f"skill file written to disk but failed to load: {reason}"}

    return {
        "ok": True,
        "skill_name": skill_name,
        "parameter_count": compiled["parameter_count"],
        "step_count": compiled["step_count"],
        "skipped": compiled.get("skipped") or [],
        "message": (
            f"Compiled '{skill_name}' from {compiled['step_count']} step(s) with "
            f"{compiled['parameter_count']} exposed parameter(s) — available as a tool starting next turn."
        ),
    }


# Autonomous Skill Acquisition — save_new_skill (dana.core.skill_loader).
# Always core (see _CORE_TOOL_IDS below): the agent must always be able to
# teach itself a new tool, regardless of which plugin/capability is active.
# ALWAYS mutating (no "read_only": true in its tools.json entry) — writes new Python source to
# disk AND immediately expands what the agent can subsequently execute
# with no further approval, so the user must see and approve the exact
# source before it's ever saved.
def _tool_save_new_skill(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Writes ``skill_name``/``python_code``/``schema`` to
    ``skills/<skill_name>.py`` (dana.core.skill_loader.save_skill) and
    immediately hot-reloads the "user_skills" capability domain
    (``refresh_user_skills``) so the new tool is dispatchable in the very
    next ReAct turn — no server restart needed.
    """
    skill_name = str(args.get("skill_name") or "").strip()
    python_code = str(args.get("python_code") or "")
    schema = args.get("schema")
    if not isinstance(schema, dict):
        return {"ok": False, "error": "save_new_skill requires 'schema' to be an object"}
    if skill_name in TOOL_HANDLERS and skill_name not in _USER_SKILL_TOOL_IDS:
        return {
            "ok": False,
            "error": f"'{skill_name}' collides with an existing built-in tool id — choose a different skill_name",
        }

    result = save_skill(skill_name, python_code, schema)
    if not result.get("ok"):
        return result

    refresh_result = refresh_user_skills()
    if skill_name not in _USER_SKILL_TOOL_IDS:
        skipped = refresh_result.get("skipped", [])
        reason = next(
            (s["reason"] for s in skipped if s["file"] == f"{skill_name}.py"), "unknown validation failure"
        )
        return {"ok": False, "error": f"skill file written to disk but failed to load: {reason}"}

    return {
        "ok": True,
        "skill_name": skill_name,
        "message": f"Skill '{skill_name}' saved to skills/{skill_name}.py and is now available as a tool.",
    }


# Always core (see _CORE_TOOL_IDS below), NEVER mutating ("read_only": true
# in its tools.json entry) — dispatches immediately with no HITL approval. This is
# the agent's own debugging tool: see _SKILL_DEBUGGING_SECTION in the
# system prompt, and dispatch_tool_call's traceback attachment above —
# together they let the agent locate and fix its own buggy skill code
# without any human walking it through the source line by line.
def _tool_read_skill_source(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    skill_name = str(args.get("skill_name") or "").strip()
    source = read_skill_source(skill_name)
    if source is None:
        return {"ok": False, "error": f"no skill named '{skill_name}' found (or its file could not be read)"}
    return {"ok": True, "skill_name": skill_name, "code": source}


# Always core (see _CORE_TOOL_IDS below) and always mutating (no
# "read_only": true in its tools.json entry): the agent must always be able to remove a skill
# it (or a previous session) taught itself, but only with the same explicit
# human approval saving one in the first place required.
def _tool_delete_skill(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Deletes ``skills/<skill_name>.py`` (dana.core.skill_loader.delete_skill)
    and immediately hot-reloads the "user_skills" capability domain
    (``refresh_user_skills``) so the removed tool disappears from the very
    next ReAct turn's schema — no server restart needed.
    """
    skill_name = str(args.get("skill_name") or "").strip()
    result = delete_skill(skill_name)
    if not result.get("ok"):
        return result

    refresh_user_skills()
    if not result.get("deleted"):
        return {
            "ok": True,
            "skill_name": skill_name,
            "message": f"No skill named '{skill_name}' was found — nothing to delete.",
        }
    return {"ok": True, "skill_name": skill_name, "message": f"Skill '{skill_name}' deleted and unloaded."}


# os_tools domain — sandboxed real filesystem access (dana.plugins.os.
# file_system) plus time-boxed script execution (dana.plugins.os.
# process_manager), gated exactly like any other capability domain:
# reachable only once "os_tools" is in the session's effective capabilities
# (the LLM is simply never offered these schemas until then). write_file
# and run_python_script also declare no "read_only": true, so they
# additionally suspend for HITL approval — list_directory/read_file are
# read-only and dispatch immediately.
#
# run_python_script (not "execute_python_script") deliberately avoids
# colliding with dana/tools/actuators.py's own, DIFFERENT
# "execute_python_script" tool (execution_jail-scoped, background-job
# capable, used by dana.core.agent_loop's separate broker) — reusing that
# id would have silently overwritten its tools.json schema entry.


def _tool_list_directory(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    return _fs_list_directory(str(args.get("path") or "."), allowed_mounts)


def _tool_read_file(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    return _fs_read_file(str(args.get("path") or ""), allowed_mounts)


_CLOUD_SECURITY_RESTRICTION = {
    "ok": False,
    "error": "Security restriction: OS-level commands are disabled in the cloud demo environment.",
}


def _tool_write_file(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    if platform_factory.IS_HF_SPACE:
        return _CLOUD_SECURITY_RESTRICTION
    return _fs_write_file(str(args.get("path") or ""), str(args.get("content") or ""), allowed_mounts)


def _tool_edit_file(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    return _fs_edit_file(
        str(args.get("path") or ""),
        str(args.get("search_block") or ""),
        str(args.get("replace_block") or ""),
        allowed_mounts,
    )


def _tool_search_files(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    return _fs_search_files(str(args.get("directory_path") or "."), str(args.get("query") or ""), allowed_mounts)


def _tool_run_python_script(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    if platform_factory.IS_HF_SPACE:
        return _CLOUD_SECURITY_RESTRICTION
    raw_args = args.get("args")
    script_args = [str(a) for a in raw_args] if isinstance(raw_args, list) else None
    return _fs_run_python_script(str(args.get("script_path") or ""), script_args)


def _tool_execute_terminal_command(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    if platform_factory.IS_HF_SPACE:
        return _CLOUD_SECURITY_RESTRICTION
    return _fs_execute_terminal_command(
        str(args.get("command") or ""), str(args.get("working_dir") or "."), allowed_mounts
    )


def _tool_start_background_service(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    return _fs_start_background_service(
        str(args.get("command") or ""),
        str(args.get("alias") or ""),
        str(args.get("working_dir") or "."),
        allowed_mounts,
    )


def _tool_stop_background_service(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    return _fs_stop_background_service(str(args.get("alias") or ""))


def _tool_list_background_services(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    return _fs_list_background_services()


# web_tools domain — keyless DuckDuckGo search + httpx/BeautifulSoup page
# extraction (dana.plugins.web.research), gated exactly like os_tools:
# reachable only once "web_tools" is in the session's effective
# capabilities. Both tools are read-only reconnaissance ("read_only": true
# in their tools.json entries), dispatching immediately with no HITL approval.


def _tool_search_web(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    raw_max_results = args.get("max_results")
    try:
        max_results = int(raw_max_results) if raw_max_results is not None else 5
    except (TypeError, ValueError):
        max_results = 5
    return _web_search_web(str(args.get("query") or ""), max_results)


def _tool_read_webpage(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    return _web_read_webpage(str(args.get("url") or ""))


# hardware domain — dana.plugins.hardware.slicer: runs the PrusaSlicer CLI
# and writes G-code into the workspace. Gated like any other mutating tool.
def _tool_slice_stl_to_gcode(
    args: dict[str, Any], _engine: Any, _cp: Any, *, allowed_mounts: list[str] | None = None
) -> dict[str, Any]:
    return _hw_slice_stl_to_gcode(
        str(args.get("stl_filepath") or ""),
        str(args.get("printer_profile") or "") or "mk4_default",
        allowed_mounts=allowed_mounts,
    )


# hardware domain — dana.plugins.hardware.printer_tools. Physical action:
# mutating (gated) in tools.json AND in ALWAYS_PROMPT_TOOL_IDS, so every call
# asks the human, whatever auto-approve or earlier approvals say.
def _tool_dispatch_to_printer(
    args: dict[str, Any],
    _engine: Any,
    _cp: Any,
    *,
    api_keys: dict[str, str] | None = None,
    allowed_mounts: list[str] | None = None,
) -> dict[str, Any]:
    if platform_factory.IS_HF_SPACE:
        # On the public Space a "private" address is the host's own network.
        return {"ok": False, "error": "Security restriction: printer dispatch is disabled in the cloud demo environment."}
    return _hw_dispatch_to_printer(
        str(args.get("printer_ip") or ""),
        str(args.get("gcode_filepath") or ""),
        allowed_mounts=allowed_mounts,
        api_keys=api_keys,
    )


# hardware domain — the fail-safe pair: they only ever stop a printer, so
# they're in FAIL_SAFE_TOOL_IDS and run with no approval prompt.
def _tool_pause_print(
    args: dict[str, Any], _engine: Any, _cp: Any, *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    if platform_factory.IS_HF_SPACE:
        return {"ok": False, "error": "Security restriction: printer control is disabled in the cloud demo environment."}
    return _hw_pause_print(str(args.get("printer_ip") or ""), api_keys=api_keys)


def _tool_emergency_stop(
    args: dict[str, Any], _engine: Any, _cp: Any, *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    if platform_factory.IS_HF_SPACE:
        return {"ok": False, "error": "Security restriction: printer control is disabled in the cloud demo environment."}
    return _hw_emergency_stop(str(args.get("printer_ip") or ""), api_keys=api_keys)


# vision_tools domain — VLM analysis of a sandboxed image file
# (dana.plugins.vision.image_analysis), gated exactly like os_tools/
# web_tools. Read-only inspection ("read_only": true in tools.json). The one
# handler in this codebase that needs the session's BYOK api_keys on the
# ordinary (non-suspended) dispatch path — see _TOOLS_NEEDING_API_KEYS
# near dispatch_tool_call below.
def _tool_analyze_workspace_image(
    args: dict[str, Any], _engine: Any, _cp: Any, *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    return _vision_analyze_workspace_image(
        str(args.get("file_path") or ""), str(args.get("query") or ""), api_keys=api_keys
    )


# Sketch to CAD, split in two: analyze_reference_design reads a sketch into
# a Sketch Constraint Graph (perception only) and the resolver computes every
# number; build_part_from_sketch then runs the resolved calls. The graph is
# kept per session so the build never depends on the model retyping it.
_SKETCH_GRAPH_REGISTRY: dict[str, dict[str, Any]] = {}

SKETCH_BUILD_TOOL_ID = "build_part_from_sketch"


def _tool_analyze_reference_design(
    args: dict[str, Any], _engine: Any, _cp: Any, *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    raw_paths = args.get("file_paths")
    file_paths = [str(p) for p in raw_paths] if isinstance(raw_paths, list) else []
    result = _vision_analyze_reference_design(file_paths, api_keys=api_keys)
    # Only a VLM-unreachable failure (every candidate provider raised or
    # returned junk — e.g. no local Ollama, or qwen2.5vl:7b never pulled)
    # carries "attempts"; a bad path or a rejected sketch graph does not, and
    # must keep failing loudly even with the fallback on.
    if not result.get("ok") and "attempts" in result and _vision_mock_fallback_enabled():
        result = _mocked_reference_design(file_paths, result)
    if result.get("ok") and isinstance(result.get("sketch"), dict):
        _SKETCH_GRAPH_REGISTRY[get_session_id()] = result["sketch"]
    return result


# Off by default: a mocked sketch is fabricated geometry, so the normal path
# reports the VLM failure honestly. DANA_VISION_MOCK_FALLBACK=1 is for
# demos/CI on machines with no GPU or vision model — the sketch-to-CAD
# pipeline then still runs end to end on a clearly-flagged placeholder.
_MOCK_SKETCH: dict[str, Any] = {
    "base": {"kind": "plate", "name": "Plate"},
    "features": [],
    "callouts": [
        {"target": "base.length", "text": "60"},
        {"target": "base.width", "text": "40"},
        {"target": "base.thickness", "text": "5"},
    ],
}


def _vision_mock_fallback_enabled() -> bool:
    return (os.environ.get("DANA_VISION_MOCK_FALLBACK") or "").strip().lower() in {"1", "true", "yes", "on"}


def _mocked_reference_design(file_paths: list[str], failure: dict[str, Any]) -> dict[str, Any]:
    sketch = json.loads(json.dumps(_MOCK_SKETCH))
    resolution, _error = _vision_resolve_sketch_graph(sketch)
    return {
        "ok": True,
        "mocked": True,
        "paths": file_paths,
        "sketch": sketch,
        "resolution": _vision_resolution_summary(resolution) if resolution else None,
        "warning": (
            "No vision model was reachable, so this is a PLACEHOLDER sketch (a 60x40x5 mm plate), "
            "not geometry read from the image. Tell the user before building from it."
        ),
        "vision_error": failure.get("error"),
        "attempts": failure.get("attempts"),
    }


# Set while build_part_from_sketch runs its resolved calls: each one is
# dispatched and recorded like any other call (so rebuilds, the state block
# and macro export see ordinary geometry), but the plan advances once, for
# the build itself, not once per box or cylinder.
_PLAN_FSM_SUSPENDED: contextvars.ContextVar[bool] = contextvars.ContextVar("dana_plan_fsm_suspended", default=False)


def _asks_for_sketch_answers(messages: list[dict[str, Any]], reply: str) -> bool:
    """The last tool result was a sketch build waiting on the user's answers
    and ``reply`` asks for them: a real question, not a premature exit."""
    last_tool = next((m for m in reversed(messages) if m.get("role") == "tool"), None)
    content = str((last_tool or {}).get("content") or "")
    return "?" in (reply or "") and SKETCH_BUILD_TOOL_ID in content and "answer(s)" in content


def _substitute_step_names(value: Any, names: dict[str, str]) -> Any:
    """Replaces ``"$<step index>"`` (a result the resolver could not name in
    advance: an edge operation's) with the name the engine gave it."""
    if isinstance(value, str) and value in names:
        return names[value]
    if isinstance(value, list):
        return [_substitute_step_names(v, names) for v in value]
    return value


def _tool_build_part_from_sketch(
    args: dict[str, Any], engine: Any, control_plane: Any, *, call_log: CadCallLog | None = None
) -> dict[str, Any]:
    """Builds the part the session's last analyze_reference_design read:
    resolves the stored Sketch Constraint Graph (plus the user's
    ``answers`` to its clarification questions) and dispatches every
    resolved call. No number comes from the model."""
    sid = get_session_id()
    sketch = _SKETCH_GRAPH_REGISTRY.get(sid)
    if sketch is None:
        return {"ok": False, "error": "No sketch has been read in this session: call analyze_reference_design first."}
    answers = args.get("answers")
    if isinstance(answers, str):
        try:
            answers = json.loads(answers)
        except json.JSONDecodeError:
            return {"ok": False, "error": 'answers must be {"<target>": "<dimension text>"}, e.g. {"holes.edge_margin": "8"}'}
    resolution, error = _vision_resolve_sketch_graph(sketch, answers or None)
    if resolution is None:
        return {"ok": False, "error": error}
    if not resolution.ok:
        questions = [c.question for c in resolution.clarifications]
        return {
            "ok": False,
            "error": f"The sketch needs {len(questions)} answer(s) before it can be built: " + " ".join(questions),
            "clarifications": [c.to_dict() for c in resolution.clarifications],
        }
    if answers:
        # The answers become part of the sketch: a later build or rebuild
        # starts from them.
        _SKETCH_GRAPH_REGISTRY[sid] = {
            **sketch,
            "callouts": [c for c in sketch.get("callouts") or [] if c.get("target") not in answers]
            + [{"target": str(t), "text": str(v), "confidence": "high"} for t, v in answers.items()],
        }
    names: dict[str, str] = {}
    last: dict[str, Any] = {}
    token = _PLAN_FSM_SUSPENDED.set(True)
    try:
        for index, step in enumerate(resolution.steps):
            arguments = {k: _substitute_step_names(v, names) for k, v in step["arguments"].items()}
            result = dispatch_tool_call(ToolCall(step["tool_id"], arguments), engine, control_plane, call_log=call_log)
            if not result.ok:
                return {
                    "ok": False,
                    "error": (
                        f"Step {index + 1} of {len(resolution.steps)} ({step['tool_id']}) failed: {result.message}. "
                        "The sketch's numbers were computed by code; this is an engine-side failure."
                    ),
                    "built_so_far": sorted({n for n in names.values() if n}),
                }
            last = result.payload if isinstance(result.payload, dict) else {}
            names[f"${index}"] = str(last.get("name") or "")
    finally:
        _PLAN_FSM_SUSPENDED.reset(token)
    summary = _vision_resolution_summary(resolution)
    return {
        "ok": True,
        "name": last.get("name"),
        "type": last.get("type"),
        "path": last.get("path"),
        "bounding_box": last.get("bounding_box"),
        "calls": len(resolution.steps),
        "parameters": summary["parameters"],
        "positions": summary["positions"],
        "notes": summary["notes"],
        "message": (
            f"Built {last.get('name')} from the sketch in {len(resolution.steps)} calls. Its dimensions are "
            "editable with update_cad_parameters, like any other part."
        ),
    }


# Desktop Omni-Vision (dana.plugins.os.desktop_vision) — also needs the
# session's BYOK api_keys (see _TOOLS_NEEDING_API_KEYS near
# dispatch_tool_call below), same reason analyze_workspace_image does.
# UNLIKE analyze_workspace_image, this one declares no "read_only": true: capturing
# the user's actual desktop (not a sandboxed artifact this agent already
# wrote) is a high-privacy action regardless of what ends up on screen, so
# it must always pause for explicit human approval first — see
# dana.plugins.os.desktop_vision's module docstring.
def _tool_analyze_desktop_screen(
    args: dict[str, Any], _engine: Any, _cp: Any, *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    return _os_analyze_desktop_screen(str(args.get("query") or ""), api_keys=api_keys)


def _tool_query_engineering_standard(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.plugins.freecad.engineering_standards import query_engineering_standard

    return query_engineering_standard(str(args.get("query") or ""))


# take_canvas_screenshot needs an external actor (the R3F canvas, live in
# the Tauri frontend) to actually produce anything — dana.api.server
# intercepts this tool_id BEFORE dispatch_tool_call ever runs (see
# is_visual_inspection_tool below), suspending the ReAct loop exactly like a
# mutating tool suspends for HITL approval, then resolves it once the
# frontend's screenshot arrives over the websocket. This handler only
# exists so TOOL_HANDLERS/tools.json schema resolution recognizes the
# tool_id at all; reaching it via a direct dispatch_tool_call (bypassing
# that websocket round-trip) is always a caller error, so it fails loudly
# and specifically rather than silently no-op'ing.
VISUAL_INSPECTION_TOOLS: frozenset[str] = frozenset({"take_canvas_screenshot"})

# Tools that capture a live screen/canvas — under DANA_HEADLESS=true there is
# no display or frontend to capture, so _llm_tools_schema prunes them from
# every turn's tools= and take_canvas_screenshot (core, so most likely to be
# called from a stale history anyway) short-circuits to a "skipped" result
# instead of suspending the loop on a frontend that will never answer.
HEADLESS_PRUNED_TOOL_IDS: frozenset[str] = frozenset(
    {"take_canvas_screenshot", "execute_vision_analysis", "analyze_desktop_screen"}
)
_HEADLESS_SCREENSHOT_RESULT = {
    "ok": True,
    "status": "skipped",
    "message": "Headless mode active; screenshot bypassed.",
}


def is_headless() -> bool:
    return os.getenv("DANA_HEADLESS", "false").lower() == "true"


def is_unattended() -> bool:
    """``DANA_UNATTENDED=true``: nobody is there to answer an approval
    prompt (the live benchmark, CI). The tools that ask before EVERY call
    (``ALWAYS_PROMPT_TOOL_IDS``: model-written FreeCAD scripts, printer
    jobs) are then left out of tools= and refused at dispatch, instead of
    being advertised and denied at the prompt, which ended the turn (Phase
    14: a live run opened with execute_freecad_script and stopped)."""
    return os.getenv("DANA_UNATTENDED", "false").strip().lower() in {"1", "true", "yes", "on"}


def _unavailable_tool_ids() -> frozenset[str]:
    """Tool ids left out of every tools= payload in this process."""
    hidden: frozenset[str] = frozenset()
    if is_headless():
        hidden |= HEADLESS_PRUNED_TOOL_IDS
    if is_unattended():
        hidden |= ALWAYS_PROMPT_TOOL_IDS
    if _manual_completion_redundant():
        hidden |= {"mark_task_completed"}
    return hidden


def _manual_completion_redundant(session_id: str | None = None) -> bool:
    """True while ``mark_task_completed`` could only be a no-op, so it is not
    offered: the active task declares tools (its own tool's success advances
    the plan) and nothing else has run against it yet, or the plan is
    finished. Phase 15's 12-case live run spent 45 of 252 LLM calls on it,
    13 of them inside t2_enclosure's 30-step cap. It comes back the moment
    a manual close is the way forward: a task with no fixed tool, a task
    some other tool did the work for (``_plan_gate_count``), a parked
    VALIDATING task, or tasks pending with none active."""
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid) or {}
    if not entry.get("has_plan"):
        return False
    tasks = entry.get("tasks") or []
    if not tasks:
        return False  # a free-text plan: nothing auto-advances
    active = next((t for t in tasks if t.get("status") == "active"), None)
    if active is None:
        return not any(t.get("status") == "pending" for t in tasks)
    return (
        entry.get("fsm_state") == "executing"
        and bool(active.get("expected_tool_ids"))
        and not active.get("tool_escape_hatch")  # its own tool keeps failing
        # Only a tool the task did not declare means the work may be done
        # some other way. Phase 16's run still showed it on 8.4 % of calls:
        # a task declaring cylinder + boolean got it back after the
        # cylinder, though the boolean would advance the task by itself.
        and _OFF_PLAN_RUNS.get(sid) != active.get("id")
    )


def is_visual_inspection_tool(tool_id: str) -> bool:
    return tool_id in VISUAL_INSPECTION_TOOLS and not is_headless()


def _tool_take_canvas_screenshot(_args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    if is_headless():
        return dict(_HEADLESS_SCREENSHOT_RESULT)
    return {
        "ok": False,
        "error": (
            "take_canvas_screenshot requires the interactive WebSocket round-trip — "
            "dana.api.server intercepts and resolves it asynchronously against the "
            "live R3F canvas; it cannot be dispatched synchronously."
        ),
    }


def _tool_execute_vision_analysis(_args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    capture = capture_cad_viewport(save_copy=True)
    if not capture.get("ok"):
        return {"ok": False, "error": capture.get("error") or "capture failed"}
    if not capture.get("window_found"):
        return {"ok": False, "error": "no AutoCAD/FreeCAD window found on screen"}

    try:
        analysis = json.loads(analyze_cad_blueprint(capture["path"]))
    except (json.JSONDecodeError, ValueError):
        return {"ok": False, "error": "vision analysis returned non-JSON"}
    if not analysis.get("ok"):
        return {"ok": False, "error": analysis.get("error") or "vision analysis failed"}

    return {**analysis, "image_url": "/api/vision/last_cad_viewport.png"}


_LAST_CANVAS_SCREENSHOT_PATH = CAPTURES_DIR / "last_canvas_screenshot.png"


def build_visual_inspection_result(
    image_b64: str | None, *, error: str | None = None, api_key: str | None = None
) -> dict[str, Any]:
    """The pure core of the take_canvas_screenshot round-trip: given the
    base64 PNG the R3F frontend sent back (or an ``error`` it reported
    instead of a screenshot), decode+save it under ``CAPTURES_DIR`` and run
    it through the same VLM analysis ``execute_vision_analysis`` already
    uses, producing one consistent ``{"ok": bool, ...}`` payload either way.

    Split out from the websocket glue in ``dana.api.server`` specifically
    so this logic is unit-testable without a live socket — the frontend
    round-trip itself is just "send a request, receive base64 back", never
    worth testing beyond that plumbing.

    A captured screenshot with a failed/unavailable VLM analysis is still
    ``"ok": True`` — the tool's job is letting the LLM SEE the canvas; a
    missing text summary is a lesser, separately-noted limitation, not a
    tool failure (same "convenience miss, not a failure" philosophy
    ``dana.plugins.freecad.engine._auto_show`` already uses for GUI-open).

    ``api_key`` is the calling session's BYOK OpenAI key (``dana.api.server``'s
    ``session["api_keys"]["openai"]``), passed straight through to
    ``analyze_cad_blueprint``. ``execute_vision_analysis`` (the synchronous
    tool-dispatch VLM path, not this suspend/resume one) is intentionally
    NOT wired to a session key here — it goes through the uniform
    ``TOOL_HANDLERS`` dispatch signature shared by every tool, which this
    change doesn't touch, so it still falls back to ``OPENAI_API_KEY`` only.
    """
    if not image_b64:
        return {"ok": False, "error": error or "frontend returned no screenshot data"}
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        return {"ok": False, "error": f"take_canvas_screenshot: invalid base64 image data ({exc})"}
    if not raw:
        return {"ok": False, "error": "take_canvas_screenshot: decoded image data is empty"}

    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    _LAST_CANVAS_SCREENSHOT_PATH.write_bytes(raw)
    image_url = "/api/vision/last_canvas_screenshot.png"

    try:
        analysis = json.loads(analyze_cad_blueprint(image_b64, api_key=api_key))
    except (json.JSONDecodeError, ValueError):
        analysis = {"ok": False, "error": "vision analysis returned non-JSON"}
    if not analysis.get("ok"):
        return {
            "ok": True,
            "image_url": image_url,
            "summary": None,
            "note": f"screenshot captured but vision analysis unavailable: {analysis.get('error')}",
        }
    return {**analysis, "ok": True, "image_url": image_url}


def _tool_manipulate_camera(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    position = args.get("position")
    target = args.get("target")
    if not (isinstance(position, (list, tuple)) and len(position) == 3):
        return {"ok": False, "error": "manipulate_camera requires a 3-element 'position'"}
    if not (isinstance(target, (list, tuple)) and len(target) == 3):
        return {"ok": False, "error": "manipulate_camera requires a 3-element 'target'"}
    return {"ok": True, "position": [float(v) for v in position], "target": [float(v) for v in target]}


# Half-width (mm) of the square footprint synthesized when "extrude this/
# here" gives us only a clicked point+normal, not real profile geometry —
# a raycast hit alone can never recover a face's true boundary.
_EXTRUSION_DEFAULT_HALF_WIDTH = 10.0


def _tool_create_freecad_extrusion(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    height = float(args.get("height", args.get("distance", 25)))
    profile_points = args.get("profile_points")

    if not profile_points:
        target_position = args.get("target_position")
        target_normal = args.get("target_normal")
        if not target_position or not target_normal:
            return {
                "ok": False,
                "error": (
                    "create_freecad_extrusion needs either explicit 2D profile points or a "
                    "selected face — click a face in the viewer and say 'extrude this' so its "
                    "position can anchor the profile"
                ),
            }
        # The underlying engine only extrudes straight up along Z (see
        # dana.plugins.freecad.engine.create_extruded_polyline) — it has no
        # arbitrary extrusion-axis support, so a face whose normal isn't
        # close to Z can't be extruded meaningfully here yet.
        if abs(float(target_normal[2])) < 0.5:
            return {
                "ok": False,
                "error": (
                    "the selected face's normal isn't close enough to the Z axis for a "
                    "straight-up extrusion — FreeCAD extrusion here only extrudes along Z, "
                    "so a steep side face can't be extruded correctly yet"
                ),
            }
        x, y = float(target_position[0]), float(target_position[1])
        half = _EXTRUSION_DEFAULT_HALF_WIDTH
        profile_points = [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]]

    return engine.create_extrusion(profile_points, height, name=str(args.get("name") or "Extrusion"))


def _tool_create_freecad_pyramid(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    return engine.create_pyramid(
        float(args.get("length", 40)),
        float(args.get("width", 40)),
        float(args.get("height", 60)),
        name=str(args.get("name") or "Pyramid"),
        placement=_extract_placement(args),
    )


def _tool_create_freecad_star_prism(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    points = int(args.get("points", 5))
    if points < 3:
        return {"ok": False, "error": "create_freecad_star_prism requires at least 3 points"}
    return engine.create_star_prism(
        points,
        float(args.get("outer_radius", 50)),
        float(args.get("inner_radius", 20)),
        float(args.get("height", 10)),
        name=str(args.get("name") or "StarPrism"),
        placement=_extract_placement(args),
    )


def _tool_create_freecad_polygon(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    sides = int(args.get("sides", 6))
    if sides < 3:
        return {"ok": False, "error": "create_freecad_polygon requires at least 3 sides"}
    return engine.create_polygon(
        sides,
        float(args.get("radius", 50)),
        float(args.get("height", 10)),
        name=str(args.get("name") or "Polygon"),
        placement=_extract_placement(args),
    )


# Maps a FreeCAD object's LLM-visible label (e.g. "Box") to the on-disk
# .FCStd/.stl path it was last saved to — every create_*/perform_freecad_boolean
# call spawns a brand-new document/subprocess (see dana.plugins.freecad.engine's
# module docstring), so there's no persistent ActiveDocument to fetch objects
# from by name across calls; this is that continuity, entirely dispatch-side so
# neither CAD engine driver needs to know about LLM-facing object names.
#
# Nested per session_id (outer key), not a flat dict — two different chat
# sessions each naming an object "Box" used to silently clobber each
# other's entry in one shared global dict (confirmed live: whichever
# session created its "Box" LAST won, and the other session's later
# perform_freecad_boolean/modify_freecad_parameter calls on "its own" Box
# would resolve to the wrong session's file). Always go through
# _object_registry() below, never this dict directly, so every read/write
# is scoped to the CURRENT turn's session_id (dana.session_context).
_OBJECT_PATH_REGISTRY: dict[str, dict[str, str]] = {}


def _object_registry() -> dict[str, str]:
    """THIS session's own slice of ``_OBJECT_PATH_REGISTRY`` — created
    empty on first use, same lazy semantics a flat dict's ``.get()``/``in``
    already had for a session's first-ever object."""
    return _OBJECT_PATH_REGISTRY.setdefault(get_session_id(), {})


# The agent's way to change an existing model's dimensions in place:
# dana.api.server runs it through the same zero-token rebuild as the
# Parameters tab (it needs the session's call log, which handlers don't get).
PARAMETER_EDIT_TOOL_ID = "update_cad_parameters"


def _parameter_edit_tool_ids(session_id: str | None) -> frozenset[str]:
    """``{PARAMETER_EDIT_TOOL_ID}`` once this session has geometry to edit,
    else nothing -- so a fresh session's schemas don't carry it."""
    sid = session_id if session_id is not None else get_session_id()
    return frozenset({PARAMETER_EDIT_TOOL_ID}) if _OBJECT_PATH_REGISTRY.get(sid) else frozenset()


def minimal_profile_tool_ids(session_id: str | None) -> frozenset[str]:
    """The minimal profile's tools for this call: all of
    ``MINIMAL_TOOL_IDS``, except the parameter edit before there is any
    geometry to edit (as ``_parameter_edit_tool_ids`` does for ``full``)."""
    tools = frozenset(MINIMAL_TOOL_IDS)
    return tools if _parameter_edit_tool_ids(session_id) else tools - {PARAMETER_EDIT_TOOL_ID}


def _tool_update_cad_parameters(_args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    return {
        "ok": False,
        "error": (
            f"{PARAMETER_EDIT_TOOL_ID} needs the chat session's call log: dana.api.server runs it "
            "through the parametric rebuild; it cannot be dispatched on its own."
        ),
    }


def _format_object_registry_overlay(session_id: str | None = None) -> str:
    """Renders THIS session's real, dispatch-confirmed feature names (every
    key ``_object_registry()`` holds — populated by ``dispatch_tool_call``
    from a successful geometry result's own resolved "name", never a
    declared intention) as one compact line: the Markov-state substitute
    for the verbatim tool-result history ``dana.core.context_manager.
    compact_trajectory_to_recent_pairs`` now drops on the local-model path.

    Without this, once turns 1-8's own tool results are gone from what the
    local model actually sees, it has no way to know e.g. "PocketSketch"
    or "Pad" already exist except by hallucinating one or misremembering
    from whatever's left in the (now much shorter) trajectory window.
    ``session_id`` explicit, not the ambient ``dana.session_context``
    contextvar — same reasoning ``_active_task``'s own ``session_id``
    param already documents, and this is looked up from the exact same
    caller (``next_react_turn``, before every LLM call in the chain).

    Returns ``""`` (skip the line entirely) once there's nothing to show
    yet — same empty-state convention ``format_core_memory_for_prompt``
    already uses.
    """
    sid = session_id if session_id is not None else get_session_id()
    names = sorted(_OBJECT_PATH_REGISTRY.get(sid, {}))
    live = str((_PLAN_STATE_REGISTRY.get(sid) or {}).get("live_cad_state") or "").strip()
    parts = ([f"Current Document Features: {names}"] if names else []) + ([live] if live else [])
    return "\n".join(parts)


def set_live_cad_state(session_id: str, text: str) -> None:
    """The server's CAD state block (solids, bounding boxes, editable
    parameters with current values), refreshed before every LLM call of a
    turn (RC2). It rides in the state overlay, so compacting earlier tool
    results into the ledger never hides what the model has built."""
    _PLAN_STATE_REGISTRY.setdefault(session_id, {})["live_cad_state"] = text or ""


# Assembly state, per session: which parts each assembly holds and which of
# them are anchored, mated (apply_assembly_constraint) or still floating, plus
# declared kinematic joints. Recorded from SUCCESSFUL assembly tool calls in
# dispatch_tool_call, the same way _OBJECT_PATH_REGISTRY is, so it mirrors the
# DanaAnchored/DanaConstrained/DanaKinematicJoints state those calls wrote
# into the session document without core importing the FreeCAD plugin.
# {session_id: {assembly: {"members": [...], "anchored": set, "mated": {part: to},
#                          "joints": {child: (parent, type)}}}}
_ASSEMBLY_STATE_REGISTRY: dict[str, dict[str, dict[str, Any]]] = {}

_ASSEMBLY_STATE_TOOL_IDS = frozenset(
    {
        "create_freecad_assembly",
        "add_parts_to_assembly",
        "anchor_assembly_root",
        "apply_assembly_constraint",
        "define_kinematic_joint",
    }
)


def _assembly(name: str) -> dict[str, Any]:
    assemblies = _ASSEMBLY_STATE_REGISTRY.setdefault(get_session_id(), {})
    return assemblies.setdefault(name, {"members": [], "anchored": set(), "mated": {}, "joints": {}})


def _record_assembly_call(tool_id: str, args: dict[str, Any], payload: dict[str, Any]) -> None:
    """Update this session's assembly state after a successful assembly call.
    ``args`` are the resolved (post-redirect) arguments that actually ran."""
    if tool_id == "create_freecad_assembly":
        name = str(payload.get("name") or args.get("name") or "").strip()
        if name:
            _assembly(name)
        return
    assembly_name = str(args.get("assembly_name") or "").strip()
    if not assembly_name:
        return
    asm = _assembly(assembly_name)

    def member(part: Any) -> str:
        part = str(part or "").strip()
        if part and part not in asm["members"]:
            asm["members"].append(part)
        return part

    if tool_id == "add_parts_to_assembly":
        for part in args.get("part_names") or []:
            member(part)
    elif tool_id == "anchor_assembly_root":
        part = member(args.get("part_name"))
        asm["anchored"].add(part)
        asm["mated"].pop(part, None)
    elif tool_id == "apply_assembly_constraint":
        member(args.get("part1_name"))
        asm["mated"][member(args.get("part2_name"))] = str(args.get("part1_name") or "")
    elif tool_id == "define_kinematic_joint":
        child = member(args.get("child_link"))
        asm["joints"][child] = (str(args.get("parent_link") or "base_link"), str(args.get("joint_type") or "fixed"))


def _format_assembly_state(session_id: str | None = None) -> str:
    """One line per assembly listing every member as anchored, mated to
    another part, or floating (neither), plus its joint if one is declared.
    ``""`` when the session has no assembly."""
    sid = session_id if session_id is not None else get_session_id()
    assemblies = _ASSEMBLY_STATE_REGISTRY.get(sid) or {}
    if not assemblies:
        return ""
    lines = []
    for name, asm in assemblies.items():
        parts = []
        for part in asm["members"]:
            if part in asm["anchored"]:
                status = "anchored"
            elif part in asm["mated"]:
                status = f"mated to {asm['mated'][part]}"
            else:
                status = "FLOATING"
            if part in asm["joints"]:
                parent, joint_type = asm["joints"][part]
                status += f", {joint_type} joint to {parent}"
            parts.append(f"{part} ({status})")
        lines.append(f"{name}: {', '.join(parts) if parts else 'no parts yet'}")
    return (
        "\n=== ASSEMBLIES ===\n" + "\n".join(lines) + "\n==================\n"
        "FLOATING parts have no position relative to the rest yet: place them with "
        "apply_assembly_constraint (or anchor one root part) before joints or export."
    )


# Topological Lineage Graph (TLG) — Phase 5: replaces the flat
# active_solid/consumed-ancestors scheme (Phase 4) with a real DAG the
# frontend's DAG Monitor can render directly, and which derives "is this
# name still usable" from actual graph structure instead of a
# hand-maintained consumed-set. {"nodes": {name: {"id", "label", "type"}},
# "edges": [{"source", "target"}, ...]} — session-scoped exactly like
# _OBJECT_PATH_REGISTRY, for the same cross-session-collision reason.
_TOPOLOGY_DAG_REGISTRY: dict[str, dict[str, Any]] = {}


def get_topology_dag(session_id: str | None = None) -> dict[str, Any]:
    """This session's Topological Lineage Graph. An explicit ``session_id``
    lets a caller outside the dispatch_tool_call call chain (e.g. the
    WebSocket "ready" handler seeding a reconnect) ask for a specific
    session's graph instead of relying on the ambient contextvar — the same
    override ``dana.session_context.session_scoped_dir`` already supports.
    Never returns ``None`` — a session with no geometry yet gets a fresh
    empty graph rather than a ``KeyError``.
    """
    sid = session_id if session_id is not None else get_session_id()
    return _TOPOLOGY_DAG_REGISTRY.setdefault(sid, {"nodes": {}, "edges": []})


def resolve_living_leaf(object_name: str) -> str:
    """Topological Amnesia mitigation (Phase 5): follows this session's
    topology_dag edges forward from ``object_name`` until reaching a node
    with no outgoing edge — a "living" leaf that hasn't itself been
    consumed by any later boolean/edge/feature operation. A name with no
    outgoing edge (never consumed, or not a known node at all) is returned
    unchanged — an unrecognized name is left for the caller's own existing
    "unknown object" validation to report, not something this should paper
    over.

    This is what makes a stale LLM reference silently self-heal with no
    tool-id-specific bookkeeping: a throwaway cutting-tool primitive (e.g. a
    Mounting_Hole cylinder) never GETS an outgoing edge until it's actually
    fed into a boolean as an input, so ``resolve_living_leaf("Mounting_Hole")``
    correctly returns it unchanged right up until that happens — unlike a
    single "most recently created" pointer, which hijacked onto it the
    instant it was created (the exact "cut the hole from itself, emit an
    empty STEP file" incident Phase 4's refinement had to special-case
    around with a tool-id allowlist).
    """
    dag = get_topology_dag()
    current = object_name
    seen = {current}
    while True:
        next_hop = None
        for edge in dag["edges"]:
            if edge["source"] == current:
                next_hop = edge["target"]  # last match wins: the most recent consumption
        if next_hop is None or next_hop in seen:
            return current
        seen.add(next_hop)
        current = next_hop


# tool_id -> the argument key names on THAT tool's call that reference an
# EXISTING object this session already created — eligible for silent
# resolve_living_leaf redirection, and recorded as a topology_dag input edge
# once the call succeeds. NOT every tool with a same-named key belongs here:
# import_and_solidify_mesh's own "object_name" names the BRAND-NEW object
# being created, not a reference to an existing one, so redirecting it would
# silently rename the caller's intended output — it's deliberately absent.
_TOPOLOGY_INPUT_ARG_KEYS: dict[str, tuple[str, ...]] = {
    "perform_freecad_boolean": ("base_object", "tool_object"),
    "perform_freecad_edge_operation": ("target_object",),
    "create_freecad_feature_on_face": ("object_name",),
    "modify_freecad_parameter": ("target_object",),
    "apply_sketch_constraint": ("sketch_name",),
    "create_freecad_pad": ("sketch_name",),
    "create_freecad_pocket": ("sketch_name",),
    "create_freecad_polar_pattern": ("feature_name",),
    "create_freecad_linear_pattern": ("feature_name",),
    "create_freecad_sweep": ("profile_sketch", "path_sketch"),
    # create_freecad_loft's own "cross_section_sketches" is deliberately
    # ABSENT here — it's list-valued (like perform_freecad_boolean's
    # "objects"), not a single string this dict's generic per-key loop can
    # handle; see _LOFT_SKETCHES_ARG_KEY and _apply_topology_redirects' own
    # create_freecad_loft-specific branch below instead.
    "add_parts_to_assembly": ("assembly_name",),
    # add_parts_to_assembly's own "part_names" is deliberately ABSENT here —
    # same list-valued reasoning as cross_section_sketches above; see
    # _ASSEMBLY_PART_NAMES_ARG_KEY and _apply_topology_redirects' own
    # add_parts_to_assembly-specific branch below instead.
    "position_assembly_part": ("part_name",),
    # apply_assembly_constraint's own "part1_name"/"part2_name" (and
    # define_kinematic_joint's own "child_link"/"parent_link" below) are
    # deliberately ABSENT here — see _apply_topology_redirects' own
    # apply_assembly_constraint/define_kinematic_joint-specific branches
    # for exactly why (the same "grouping/relating, not consuming"
    # reasoning add_parts_to_assembly's own part_names exception above
    # already documents, and the live-verified regression this
    # re-fixes: recording either as an input_name fed a topology_dag
    # edge into the OTHER name's node, making resolve_living_leaf
    # silently redirect a later reference onto it).
    "define_kinematic_joint": ("assembly_name",),
    # define_kinematic_joint's own "assembly_name" stays here (unlike
    # child_link/parent_link) because it's always THIS call's own
    # output_name too (see engine.py's define_kinematic_joint — it
    # returns name=assembly) — _record_topology_node's self-edge guard
    # already filters that case out, so it's harmless to redirect
    # through the generic loop above.
    "export_assembly_to_urdf": ("assembly_name",),
    # validate_assembly_collisions is a read-only, whole-assembly audit —
    # same "assembly_name is also this call's own output name" reasoning as
    # define_kinematic_joint/export_assembly_to_urdf above.
    "validate_assembly_collisions": ("assembly_name",),
    # generate_assembly_bom is read-only too — same reasoning.
    "generate_assembly_bom": ("assembly_name",),
}
# export_freecad_model's target_objects is list-valued (not a single name)
# and never produces its own topology_dag node — an export is a terminal
# read, not a new object — so it's redirected separately in
# _apply_topology_redirects rather than folded into the dict above.
_EXPORT_TARGETS_ARG_KEY = "target_objects"
# perform_freecad_boolean's optional multi-object fuse/intersect list (see
# apply_boolean's own docstring) — list-valued like target_objects above,
# but DOES produce a topology_dag node (the fused/intersected result), so
# it's redirected separately in _apply_topology_redirects rather than
# folded into _TOPOLOGY_INPUT_ARG_KEYS above (which assumes one bare
# string per key), with every resolved entry still added to input_names.
_BOOLEAN_OBJECTS_ARG_KEY = "objects"
# create_freecad_loft's ordered cross-section list — list-valued like
# perform_freecad_boolean's own "objects" above (and for the exact same
# reason redirected separately in _apply_topology_redirects rather than
# folded into _TOPOLOGY_INPUT_ARG_KEYS), but UNLIKE "objects" this one's
# order is semantically load-bearing (the loft blends through entries in
# list order) — its own branch below preserves index order exactly while
# still resolving/warning/recording each entry independently.
_LOFT_SKETCHES_ARG_KEY = "cross_section_sketches"
# add_parts_to_assembly's own part list — list-valued like
# perform_freecad_boolean's own "objects"/create_freecad_loft's own
# cross_section_sketches above, redirected separately in
# _apply_topology_redirects for the same reason. Unlike cross_section_
# sketches, order isn't semantically load-bearing here (grouping membership
# doesn't care about sequence), but it's still preserved for simplicity —
# same in-place-resolve style as every other list branch here.
_ASSEMBLY_PART_NAMES_ARG_KEY = "part_names"

# Fix #3 — Kill Silent Auto-Redirection: perform_freecad_edge_operation
# (a fillet/chamfer radius) and create_freecad_feature_on_face (a feature
# anchored at named face coordinates) are TARGETED single-object
# operations — resolve_living_leaf's forward DAG walk exists to self-heal a
# STALE reference by retargeting onto whatever most recently consumed it
# (see its own docstring), but for a targeted op that "self-heal" is exactly
# the failure mode this fix removes: silently walking onto the WRONG
# consumer (e.g. an unrelated mounting hole that happens to share the same
# base object) operates on geometry the model never named, with only a
# warning buried in the result message to ever notice. perform_freecad_
# boolean/modify_freecad_parameter are deliberately NOT in this set — a
# boolean chain genuinely benefits from "the object I just referenced got
# consumed earlier this same turn" self-healing, and a wrong guess there is
# far more visible (the whole boolean fails or produces an obviously wrong
# shape) than a fillet silently landing on the wrong feature.
_STRICT_RESOLUTION_TOOLS = frozenset({"perform_freecad_edge_operation", "create_freecad_feature_on_face"})


def _resolve_strict_target(tool_id: str, key: str, requested: str) -> str:
    """Fix #3's actual resolution: the requested name must be EXACTLY a
    currently-live object in this session's topology_dag — never a fuzzy or
    probabilistic guess. Raises ``RuntimeError`` (caught by
    ``dispatch_tool_call``'s own try/except, surfaced as an ordinary
    digested tool failure) the instant either check fails, instead of
    returning some other name the caller never asked for:

    1. Unknown entirely (never created, or a typo) — nothing to resolve.
    2. Known but already CONSUMED by a later operation (has an outgoing
       topology_dag edge) — this is the exact "stale reference" case
       resolve_living_leaf used to silently walk past; now it's a hard
       failure naming the actual current object, so the model corrects its
       OWN next call instead of an invisible substitution correcting it.

    A UUID-prefixed alias (``f"{prefix}_{requested}"`` — skill_compiler's
    own ``_apply_name_prefix``/``execute_compiled_steps`` naming convention
    for a compiled skill's internal objects) is accepted when it resolves
    unambiguously (exactly one live match) — this is a deterministic,
    exact-suffix match against a known naming convention, not a fuzzy guess,
    and is the one case genuinely named in this fix's own requirements.
    """
    dag = get_topology_dag()
    nodes = dag["nodes"]
    if requested in nodes:
        live_name = requested
    else:
        alias_matches = [
            n for n in nodes if n.endswith(f"_{requested}") and len(n) > len(requested)
        ]
        if len(alias_matches) == 1:
            live_name = alias_matches[0]
        elif alias_matches:
            raise RuntimeError(
                f"{tool_id}: '{requested}' does not exist, and {len(alias_matches)} differently-"
                f"prefixed objects share that suffix ({sorted(alias_matches)}) — ambiguous, "
                "refusing to guess which one you mean. Name the exact object."
            )
        else:
            raise RuntimeError(
                f"{tool_id}: no object named '{requested}' exists in this session. Refusing to "
                "guess — verify the exact object name and retry with it exactly."
            )
    consumers = [edge["target"] for edge in dag["edges"] if edge["source"] == live_name]
    if consumers:
        # Name the current descendant (the living leaf), not just the next
        # hop, which may itself be superseded: a live model kept naming the
        # original plate after each hole renamed it.
        current = resolve_living_leaf(live_name)
        raise RuntimeError(
            f"{tool_id}: '{live_name}' was superseded by '{current}'. Retry using {key}='{current}' "
            "(never substituted automatically)."
        )
    return live_name


def _consumer_of(dag: dict[str, Any], name: str) -> str | None:
    found = [edge["target"] for edge in dag["edges"] if edge["source"] == name]
    return found[-1] if found else None


def _recorded_bounds(call_log: Any, name: str) -> list[float] | None:
    """``[xmin, ymin, zmin, xmax, ymax, zmax]`` from the latest successful
    call that produced ``name`` (records read duck-typed: core does not import
    the plugin's CadCallLog). None when unknown (no log, or a rebuild dropped
    a stale box)."""
    for rec in reversed(list(getattr(call_log, "records", None) or [])):
        result = rec.result if isinstance(getattr(rec, "result", None), dict) else {}
        if not rec.ok or result.get("name") != name:
            continue
        box = result.get("bounding_box")
        if isinstance(box, (list, tuple)) and len(box) == 6:
            return [float(v) for v in box]
        if isinstance(box, dict) and all(k in box for k in ("xmin", "ymin", "zmin", "xlen", "ylen", "zlen")):
            lo = [float(box["xmin"]), float(box["ymin"]), float(box["zmin"])]
            return [*lo, *(a + float(box[k]) for a, k in zip(lo, ("xlen", "ylen", "zlen")))]
        return None
    return None


def _edge_notch_warning(call_log: Any, base: str, tool: str) -> str | None:
    """A cut whose cutter only partly overlaps the part along an axis it does
    not span: it notched an edge rather than making a hole inside. Phase 13's
    live run B: a hole cylinder at y = 0 on a plate from y = 0 to 50 removed
    half its volume and "succeeded". A through-hole that overshoots the plate
    spans that axis and is not flagged."""
    part, cutter = _recorded_bounds(call_log, base), _recorded_bounds(call_log, tool)
    if part is None or cutter is None:
        return None
    eps = 1e-6
    for i, axis in enumerate("xyz"):
        p_lo, p_hi, c_lo, c_hi = part[i], part[i + 3], cutter[i], cutter[i + 3]
        inside = c_lo >= p_lo - eps and c_hi <= p_hi + eps
        spans = c_lo <= p_lo + eps and c_hi >= p_hi - eps
        if not inside and not spans and c_hi > p_lo and c_lo < p_hi:
            return (
                f"The cutter '{tool}' only partly overlaps '{base}' along {axis} (cutter {axis} {c_lo:g}..{c_hi:g}, "
                f"part {axis} {p_lo:g}..{p_hi:g}): it notched an edge, not a hole inside. A box is placed by its "
                "minimum corner (it spans placement_x to placement_x + length), not its centre; a cylinder by the "
                "centre of its base."
            )
    return None


def _exclusive_lineage(name: str) -> list[str]:
    """``name`` and every object it was built from that nothing else uses,
    leaf first. Deleting a boolean's result in FreeCAD un-hides its
    operands, so an abandoned attempt goes with its own history or its
    plate and cutters come back as new loose solids."""
    dag = get_topology_dag()
    doomed = [name]
    frontier = [name]
    while frontier:
        node = frontier.pop()
        for source in [edge["source"] for edge in dag["edges"] if edge["target"] == node]:
            users = {edge["target"] for edge in dag["edges"] if edge["source"] == source}
            if source not in doomed and users <= set(doomed):
                doomed.append(source)
                frontier.append(source)
    return doomed


def _reject_lossy_references(tool_id: str, arguments: dict[str, Any]) -> None:
    """Stale-target guard. A boolean's base that a later operation consumed
    is redirected to its living leaf on purpose (a live run's slot cut named
    the original plate and the redirect kept both holes). Three cases a
    redirect would get wrong are refused instead, naming the current solid:

    1. A new object reusing the name of a consumed one: references to that
       name would redirect to the old consumer, leaving the new object loose
       (a live run re-created 'hole_right' after cutting it).
    2. A boolean tool object that was already consumed: its shape is already
       in its consumer, and the redirect would cut or fuse that whole solid.
    3. Base and tool (or two ``objects`` entries) resolving to one solid.
    """
    dag = get_topology_dag()
    if tool_id == "delete_freecad_object":
        target = str(arguments.get("object_name") or "").strip()
        users = sorted({edge["target"] for edge in dag["edges"] if edge["source"] == target})
        if users:
            raise RuntimeError(
                f"delete_freecad_object: '{target}' is part of {users} (a later operation was built on it), so "
                f"deleting it would break them. Delete the standing solid instead: '{resolve_living_leaf(target)}'."
            )
        return
    name = arguments.get("name")
    if (isinstance(name, str) and name.strip() in dag["nodes"] and not _consumer_of(dag, name.strip())
            and tool_id != "update_cad_parameters"):
        # FreeCAD would call the new object "<name>001"; the mock overwrote
        # the standing one (a live run named a face feature after its own
        # helper cylinder, and every later call cascaded into errors).
        raise RuntimeError(
            f"{tool_id}: '{name.strip()}' is already a standing object in this session. Give the new object a "
            "new name (or omit name)."
        )
    if not dag["edges"]:
        return
    if isinstance(name, str) and name.strip() and _consumer_of(dag, name.strip()):
        current = resolve_living_leaf(name.strip())
        raise RuntimeError(
            f"{tool_id}: the name '{name.strip()}' belongs to an object already used up by an earlier "
            f"operation (its shape is now part of '{current}'). Give the new object a new name."
        )
    if tool_id != "perform_freecad_boolean":
        return
    tool = arguments.get("tool_object")
    if isinstance(tool, str) and tool.strip() and _consumer_of(dag, tool.strip()):
        current = resolve_living_leaf(tool.strip())
        raise RuntimeError(
            f"perform_freecad_boolean: tool_object '{tool.strip()}' resolves to '{current}', the current solid: "
            f"an earlier boolean already combined it into '{current}', so its shape is already there. Create a "
            f"new helper solid (new name) to {arguments.get('operation') or 'combine'} with '{current}'."
        )
    base = arguments.get("base_object")
    names = [n.strip() for n in ([base, tool] if isinstance(base, str) and isinstance(tool, str) else [])]
    raw_objects = arguments.get(_BOOLEAN_OBJECTS_ARG_KEY)
    if isinstance(raw_objects, list):
        names += [str(n).strip() for n in raw_objects if str(n).strip()]
    resolved = [resolve_living_leaf(n) for n in names if n]
    duplicates = sorted({r for r in resolved if resolved.count(r) > 1})
    if duplicates:
        raise RuntimeError(
            f"perform_freecad_boolean: {names} all resolve to the current solid '{duplicates[0]}' (an earlier "
            "boolean already combined them into it), so this would combine a solid with itself. Name "
            f"'{duplicates[0]}' once and a different object as the other operand."
        )


def _apply_topology_redirects(
    tool_id: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any], list[str], str | None]:
    """The Silent Override, centralized: called once per dispatch, BEFORE
    the handler runs, so every consuming/terminal tool gets the same
    redirect logic instead of each duplicating its own call to
    resolve_living_leaf. Returns the (possibly rewritten) arguments the
    handler should actually run against, the resolved input object names
    this call consumes (for _record_topology_node's edge-recording once the
    call succeeds), and a combined warning string — surfaced back into the
    LLM-visible payload — for any redirect that actually fired.

    ``tool_id in _STRICT_RESOLUTION_TOOLS`` (Fix #3) never reaches
    resolve_living_leaf at all — see ``_resolve_strict_target``, which
    raises instead of substituting.
    """
    _reject_lossy_references(tool_id, arguments)
    if tool_id == "delete_freecad_object":
        # The recorded arguments carry the whole list, so a rebuild deletes
        # exactly what this call deleted.
        target = str(arguments.get("object_name") or "").strip()
        return {**arguments, "object_names": _exclusive_lineage(target)}, [], None
    keys = _TOPOLOGY_INPUT_ARG_KEYS.get(tool_id, ())
    # export_freecad_model and create_freecad_loft both have NO entry in
    # _TOPOLOGY_INPUT_ARG_KEYS at all (their own object references are
    # list-valued — target_objects/cross_section_sketches — not a single
    # bare string per key that dict's generic loop below can handle), so
    # `keys` is always empty for both. Without this explicit exemption,
    # the early-return here would fire before either tool_id's own
    # dedicated list-handling branch further down is ever reached.
    # apply_assembly_constraint and anchor_assembly_root join them for a
    # different reason: both HAVE single-string keys (part1_name/
    # part2_name, or assembly_name/part_name), but none of them belong in
    # the generic dict above (see that dict's own comment) — their own
    # dedicated redirect-without-consuming branches below still need to
    # run.
    if not keys and tool_id not in (
        "export_freecad_model", "create_freecad_loft", "apply_assembly_constraint", "anchor_assembly_root",
    ):
        return arguments, [], None

    resolved = dict(arguments)
    input_names: list[str] = []
    warnings: list[str] = []
    strict = tool_id in _STRICT_RESOLUTION_TOOLS

    for key in keys:
        raw = resolved.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        requested = raw.strip()
        if strict:
            live_name = _resolve_strict_target(tool_id, key, requested)
            resolved[key] = live_name
            input_names.append(live_name)
            continue
        living = resolve_living_leaf(requested)
        if living != requested:
            warnings.append(
                f"Note: Auto-redirected '{key}' from '{requested}' to '{living}' to reflect "
                "recent boolean/feature operations."
            )
        resolved[key] = living
        input_names.append(living)

    if tool_id == "export_freecad_model":
        raw_list = resolved.get(_EXPORT_TARGETS_ARG_KEY)
        if isinstance(raw_list, list):
            new_list = []
            for raw_name in raw_list:
                requested = str(raw_name).strip()
                living = resolve_living_leaf(requested) if requested else requested
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected a target_objects entry from '{requested}' to "
                        f"'{living}' to reflect recent boolean/feature operations."
                    )
                new_list.append(living)
            resolved[_EXPORT_TARGETS_ARG_KEY] = new_list
            # Deliberately NOT added to input_names — export never produces
            # a topology_dag node of its own for these to be edges into.

    if tool_id == "perform_freecad_boolean":
        raw_objects = resolved.get(_BOOLEAN_OBJECTS_ARG_KEY)
        if isinstance(raw_objects, list):
            # Multi-object fuse/intersect — the SAME "self-heal a stale
            # reference" redirect base_object/tool_object already get above
            # (perform_freecad_boolean is deliberately NOT a
            # _STRICT_RESOLUTION_TOOLS member, same reasoning as those), but
            # for each entry in the list instead of one fixed key. UNLIKE
            # export_freecad_model's target_objects, these genuinely ARE
            # consumed into this call's own new topology_dag node, so every
            # resolved entry is also added to input_names — an unfused
            # object left out here would never get an edge recorded, and a
            # LATER call referencing it by its original name would never
            # self-heal onto whatever consumed it in THIS fuse.
            new_objects = []
            for raw_name in raw_objects:
                requested = str(raw_name).strip()
                living = resolve_living_leaf(requested) if requested else requested
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected an objects entry from '{requested}' to '{living}' "
                        "to reflect recent boolean/feature operations."
                    )
                new_objects.append(living)
                input_names.append(living)
            resolved[_BOOLEAN_OBJECTS_ARG_KEY] = new_objects

    if tool_id == "create_freecad_loft":
        raw_sketches = resolved.get(_LOFT_SKETCHES_ARG_KEY)
        if isinstance(raw_sketches, list):
            # Ordered cross-section list — same self-heal redirect
            # perform_freecad_boolean's own "objects" list gets above
            # (create_freecad_loft is deliberately NOT a
            # _STRICT_RESOLUTION_TOOLS member, same reasoning as
            # perform_freecad_boolean/modify_freecad_parameter), but list
            # INDEX ORDER is preserved exactly — resolving in place rather
            # than reordering — since the loft blends through these entries
            # in the exact order given, unlike a boolean fuse's own
            # order-independent "objects". Every resolved entry genuinely IS
            # consumed into this call's new topology_dag node, so each is
            # added to input_names, same reasoning as "objects" above.
            new_sketches = []
            for raw_name in raw_sketches:
                requested = str(raw_name).strip()
                living = resolve_living_leaf(requested) if requested else requested
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected a cross_section_sketches entry from '{requested}' "
                        f"to '{living}' to reflect recent boolean/feature operations."
                    )
                new_sketches.append(living)
                input_names.append(living)
            resolved[_LOFT_SKETCHES_ARG_KEY] = new_sketches

    if tool_id == "add_parts_to_assembly":
        raw_parts = resolved.get(_ASSEMBLY_PART_NAMES_ARG_KEY)
        if isinstance(raw_parts, list):
            # Same self-heal redirect perform_freecad_boolean's own
            # "objects" list gets above (add_parts_to_assembly is
            # deliberately NOT a _STRICT_RESOLUTION_TOOLS member, same
            # reasoning as perform_freecad_boolean/modify_freecad_parameter)
            # — a STALE name (the part underwent some other, genuinely
            # replacing operation before being grouped) still gets healed.
            #
            # UNLIKE perform_freecad_boolean/create_freecad_loft's own
            # "objects"/cross_section_sketches above, these names are
            # deliberately NOT added to input_names — a boolean/loft
            # genuinely CONSUMES its inputs (the old names stop being
            # separately addressable, only the fused/blended result is),
            # but grouping into an App::Part assembly does not: "Base" and
            # "Post" stay fully independent, separately-addressable
            # objects after add_parts_to_assembly, just organized under a
            # parent container. Confirmed live: recording them as
            # input_names here fed a topology_dag edge Base->Asm /
            # Post->Asm that made resolve_living_leaf silently redirect
            # BOTH names to "Asm" on every later call (apply_assembly_
            # constraint's own "part1_name and part2_name must be two
            # different parts" check caught this exact collision) —
            # position_assembly_part("Base", ...) would have silently
            # repositioned the WHOLE assembly instead, with no error at
            # all. The trade-off: the DAG Monitor no longer draws a
            # visual edge from a part to the assembly it was grouped
            # into — correctness of by-name resolution for every
            # downstream assembly tool matters more than that one edge.
            new_parts = []
            for raw_name in raw_parts:
                requested = str(raw_name).strip()
                living = resolve_living_leaf(requested) if requested else requested
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected a part_names entry from '{requested}' to '{living}' "
                        "to reflect recent boolean/feature operations."
                    )
                new_parts.append(living)
            resolved[_ASSEMBLY_PART_NAMES_ARG_KEY] = new_parts

    if tool_id == "apply_assembly_constraint":
        # None of assembly_name/part1_name/part2_name are consumed by a
        # constraint call — part1 stays fixed, part2 only gets a new
        # Placement (still the SAME object, same name) — same "relating,
        # not consuming" reasoning as add_parts_to_assembly's own
        # part_names branch above. Live-verified regression this
        # restores: because this call's own result payload reports
        # part2_name as its "name" (see engine.py's
        # apply_assembly_constraint — it returns name=part2_name),
        # recording part1_name/assembly_name as input_names fed a
        # topology_dag edge part1_name -> part2_name (and
        # assembly_name -> part2_name) once dispatch_tool_call's own
        # generic post-success registration ran, so resolve_living_leaf
        # silently redirected any LATER reference to part1_name (or the
        # assembly itself) onto part2_name instead. Redirected here for
        # stale-name healing exactly as before — just never fed into
        # input_names.
        for key in ("assembly_name", "part1_name", "part2_name"):
            raw = resolved.get(key)
            if isinstance(raw, str) and raw.strip():
                requested = raw.strip()
                living = resolve_living_leaf(requested)
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected '{key}' from '{requested}' to '{living}' to reflect "
                        "recent boolean/feature operations."
                    )
                resolved[key] = living

    if tool_id == "anchor_assembly_root":
        # Same "relating, not consuming" reasoning as apply_assembly_constraint
        # above — anchor_assembly_root's result payload reports part_name as
        # its "name" (see engine.py's anchor_assembly_root: name=part), so
        # recording assembly_name as an input_name would feed a topology_dag
        # edge assembly_name -> part_name, silently redirecting a LATER
        # reference to the assembly itself onto this one part instead.
        for key in ("assembly_name", "part_name"):
            raw = resolved.get(key)
            if isinstance(raw, str) and raw.strip():
                requested = raw.strip()
                living = resolve_living_leaf(requested)
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected '{key}' from '{requested}' to '{living}' to reflect "
                        "recent boolean/feature operations."
                    )
                resolved[key] = living

    if tool_id in ("create_freecad_polar_pattern", "create_freecad_linear_pattern"):
        # feature_name may be a LIST of features patterned together; the
        # generic single-string loop above skips a list, so redirect each
        # entry here and record every one as consumed by this pattern.
        raw_features = resolved.get("feature_name")
        if isinstance(raw_features, list):
            new_features = []
            for raw_name in raw_features:
                requested = str(raw_name).strip()
                living = resolve_living_leaf(requested) if requested else requested
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected a feature_name entry from '{requested}' to "
                        f"'{living}' to reflect recent boolean/feature operations."
                    )
                new_features.append(living)
                if living:
                    input_names.append(living)
            resolved["feature_name"] = new_features

    if tool_id == "define_kinematic_joint":
        # child_link/parent_link reference EXISTING assembly members a
        # joint definition does not consume — same reasoning as
        # apply_assembly_constraint above, and the exact live-verified
        # regression this restores: recording either as an input_name
        # fed a topology_dag edge into the assembly's own node (this
        # call's result payload reports the ASSEMBLY's name, per
        # engine.py's define_kinematic_joint), so resolve_living_leaf
        # silently redirected a LATER reference to that same link (a
        # SECOND define_kinematic_joint call using it as a different
        # child's parent) onto the assembly's name instead — which isn't
        # a member of itself, crashing that later call.
        # "assembly_name" itself stays in _TOPOLOGY_INPUT_ARG_KEYS above
        # (safe: it's always this call's own output_name too, so
        # _record_topology_node's self-edge guard already filters it).
        for key in ("child_link", "parent_link"):
            raw = resolved.get(key)
            if isinstance(raw, str) and raw.strip():
                requested = raw.strip()
                living = resolve_living_leaf(requested)
                if living != requested:
                    warnings.append(
                        f"Note: Auto-redirected '{key}' from '{requested}' to '{living}' to reflect "
                        "recent boolean/feature operations."
                    )
                resolved[key] = living

    return resolved, input_names, (" ".join(warnings) or None)


def _record_kinematic_joint_node(joint_name: str, parent_link: str, child_link: str) -> None:
    """Registers a ``define_kinematic_joint`` result as its own
    topology_dag node — ``type: "kinematic_joint"``, never the hardcoded
    ``"geometry"`` ``_record_topology_node`` below always uses, since a
    joint is metadata persisted on the assembly's own custom property
    (see ``dana.plugins.freecad.engine.define_kinematic_joint``'s own
    docstring), never a real BRep object any ``create_freecad_*``/
    ``perform_freecad_boolean`` call would produce.

    Deliberately adds NO edges to/from ``parent_link``/``child_link``: an
    edge FROM either INTO this node would make ``resolve_living_leaf``
    treat that link as "consumed" the same way a boolean's real inputs
    are — silently redirecting any LATER reference to that same link (a
    second ``define_kinematic_joint`` call using it as a different
    child's parent, a ``position_assembly_part`` call, ...) onto this
    joint's name instead, which isn't a real object anything else could
    act on. ``parent_link``/``child_link`` are still recorded as plain
    node metadata (for the frontend graph to render the relationship),
    just not as DAG edges.
    """
    dag = get_topology_dag()
    dag["nodes"][joint_name] = {
        "id": joint_name,
        "label": joint_name,
        "type": "kinematic_joint",
        "parent_link": parent_link,
        "child_link": child_link,
    }


def _record_topology_node(output_name: str, input_object_names: Iterable[str]) -> None:
    """Adds ``output_name`` as a topology_dag node and, for every input this
    call actually consumed (already resolved to ITS OWN living leaf by
    ``_apply_topology_redirects``), an edge recording that consumption. A
    self-edge (an in-place mutation like modify_freecad_parameter, whose
    output name equals its own input) is skipped — that's a same-object
    update, not a lineage step.

    Pure state mutation only — broadcasting the updated graph to the
    frontend is dana.api.server's job (mirroring how it already broadcasts
    plan_update/memory_update: a direct call site check right after
    dispatch_tool_call returns, not a callback registered here), since this
    module stays UI-agnostic and never imports the WebSocket layer.
    """
    dag = get_topology_dag()
    dag["nodes"][output_name] = {"id": output_name, "label": output_name, "type": "geometry"}
    for input_name in input_object_names:
        if input_name and input_name != output_name and input_name in dag["nodes"]:
            dag["edges"].append({"source": input_name, "target": output_name})


# Plan-and-Execute Gatekeeper — Phase 6: forces the LLM to call create_plan
# (outlining its step-by-step topological sequence, boolean strategy, and
# object naming convention) BEFORE it's allowed to dispatch any
# geometry-mutating tool, instead of improvising a boolean chain turn by
# turn and hallucinating object names along the way — the same failure mode
# the topology_dag/resolve_living_leaf machinery above heals AFTER the fact;
# this is the prevention half.
#
# Session-scoped exactly like topology_dag/_OBJECT_PATH_REGISTRY, and
# DELIBERATELY SEPARATE from dana.plugins.planning.task_board's own plan
# (the GLOBAL objective/tasks store PlanChecklist and GET /api/planner
# read): that store has no concept of "session" at all, so gating a
# session's own CAD workspace on it would let session B's geometry unlock
# the instant session A calls create_plan, and vice versa leave session B
# blocked forever behind a plan it never made. `plan_text` is stored
# verbatim (whatever _tool_create_plan formats it as) rather than derived
# from task_board's own snapshot, so this stays fully independent of that
# module's shape.
_PLAN_STATE_REGISTRY: dict[str, dict[str, Any]] = {}


def _get_has_plan(session_id: str | None = None) -> bool:
    sid = session_id if session_id is not None else get_session_id()
    return bool(_PLAN_STATE_REGISTRY.get(sid, {}).get("has_plan"))


def _set_has_plan(status: bool, plan_text: str, session_id: str | None = None) -> None:
    sid = session_id if session_id is not None else get_session_id()
    _PLAN_STATE_REGISTRY[sid] = {"has_plan": status, "plan_text": plan_text}
    _OFF_PLAN_RUNS.pop(sid, None)  # a new plan reuses task ids from 1


# Agentic Loop Breaker — Documentation Paralysis: a live cross-model run (a
# lightweight cloud model against the ~42-tool freecad_full domain) spent 12
# CONSECUTIVE turns calling introspection/discovery tools (search_tool_
# catalog, load_capability, check_plugin_registry, read_system_architecture,
# ...) without ever attempting a single geometry-producing call, eventually
# burning through its max-output-token budget before doing any real work.
# _CORE_TOOL_IDS deliberately keeps these tools ALWAYS available (see that
# set's own comments) and neither the plan gate nor the FSM out-of-order
# check above restricts them either — by design, since a model legitimately
# needs to explore its own tool surface sometimes. This tracks a SEPARATE
# axis: not "is this tool allowed right now" but "has the model been doing
# ONLY this instead of making progress" — a runaway STREAK, not a single
# call, is what gets blocked. Deliberately narrower than "every non-geometry
# tool": create_plan/mark_task_completed (task progress) and a read-only CAD
# inspection like get_freecad_bounding_box (legitimate workflow) never count
# against the streak, so this only fires on the exact
# "spinning on self-discovery instead of acting" pattern the incident showed.
_INTROSPECTION_TOOL_IDS = frozenset(
    {
        "search_tool_catalog",
        "load_capability",
        "unload_capability",
        "load_specific_tool",
        "check_plugin_registry",
        "read_system_architecture",
        "system_state",
    }
)
_INTROSPECTION_STREAK_LIMIT = 4

_INTROSPECTION_STREAK_REGISTRY: dict[str, int] = {}


def _get_introspection_streak(session_id: str | None = None) -> int:
    sid = session_id if session_id is not None else get_session_id()
    return _INTROSPECTION_STREAK_REGISTRY.get(sid, 0)


def _bump_introspection_streak(tool_id: str, session_id: str | None = None) -> None:
    """Called once per dispatch, for every call that reaches this point
    (i.e. wasn't already refused by an earlier gate) — increments the
    streak for another introspection/discovery call, or resets it to 0 the
    moment the model does ANYTHING else (a geometry call, create_plan,
    reading a file, ...). Deliberately keyed on tool_id alone, not
    success/failure: a FAILED search_tool_catalog call is still "not making
    progress," same as a successful one.
    """
    sid = session_id if session_id is not None else get_session_id()
    if tool_id in _INTROSPECTION_TOOL_IDS:
        _INTROSPECTION_STREAK_REGISTRY[sid] = _INTROSPECTION_STREAK_REGISTRY.get(sid, 0) + 1
    else:
        _INTROSPECTION_STREAK_REGISTRY[sid] = 0


# Ephemeral Introspection Compaction: once the model follows an
# introspection/discovery call (_INTROSPECTION_TOOL_IDS above) with a
# genuinely substantive action — create_plan, or an actual FreeCAD geometry
# tool — the earlier introspection result has already done its one job (it
# informed THAT decision); re-sending its full payload (a tool catalog dump,
# the whole architecture doc, ...) on every later turn of the same multi-step
# ReAct chain is pure token cost with no further decision left for it to
# inform. Only ever rewrites the `content` of an existing "tool" role
# message already in `messages` — never removes a message or touches an
# assistant message's own `tool_calls` entry — so the assistant/tool
# role-alternation the OpenAI wire format requires is never at risk of
# desyncing, unlike a scheme that deletes messages outright.
_INTROSPECTION_COMPACTION_STUB = json.dumps({"status": "ok", "summary": "Tool catalog searched / capabilities loaded."})


def compact_resolved_introspection(messages: list[dict[str, Any]], triggered_tool_id: str) -> None:
    """Mutates ``messages`` in place: when ``triggered_tool_id`` (the tool
    the model is about to be dispatched for THIS turn) is a substantive
    action — ``create_plan``, or an actual FreeCAD geometry tool
    (``_FREECAD_TOOL_IDS``, defined later in this module — looked up off the
    module's own globals at call time, not captured at function-definition
    time, since this function is defined before that set exists) — every
    earlier ``"tool"`` role message in this same ReAct chain whose matching
    assistant call was an introspection/discovery tool
    (``_INTROSPECTION_TOOL_IDS``) has its ``content`` collapsed down to
    ``_INTROSPECTION_COMPACTION_STUB``.

    A no-op for a non-substantive ``triggered_tool_id`` (another
    introspection call, a read-only inspection tool, ...) — compaction only
    fires once the model has actually moved on to real work, never
    speculatively while it might still need the full result to decide its
    NEXT call. Idempotent: an already-compacted message's content is just
    the same stub again, so calling this more than once in a turn is safe.
    """
    if triggered_tool_id != "create_plan" and triggered_tool_id not in _FREECAD_TOOL_IDS:
        return
    introspection_call_ids: set[str] = set()
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tool_call in msg.get("tool_calls") or []:
            name = (tool_call.get("function") or {}).get("name")
            if name in _INTROSPECTION_TOOL_IDS:
                introspection_call_ids.add(tool_call.get("id"))
    if not introspection_call_ids:
        return
    chars_before = 0
    compacted_count = 0
    for msg in messages:
        if msg.get("role") == "tool" and msg.get("tool_call_id") in introspection_call_ids:
            content = msg.get("content")
            if content == _INTROSPECTION_COMPACTION_STUB:
                continue  # already compacted (idempotent — see this function's own docstring)
            chars_before += len(str(content))
            compacted_count += 1
            msg["content"] = _INTROSPECTION_COMPACTION_STUB
    if compacted_count:
        # Compaction Proof (Phase 2 ground truth): DEBUG tier, not INFO —
        # same reason _collapse_resolved_retry's own proof log uses DEBUG
        # (dana.core.telemetry's module docstring reserves INFO for its
        # seven fixed event kinds only). This function never changes the
        # messages ARRAY's length (it only rewrites existing "tool"
        # messages' own content in place — see its own docstring) — the
        # meaningful before/after number here is characters freed, not
        # array length, unlike _collapse_resolved_retry's proof log.
        chars_after = compacted_count * len(_INTROSPECTION_COMPACTION_STUB)
        telemetry.debug(
            f"Context compacted (introspection): triggered_by={triggered_tool_id!r} "
            f"collapsed {compacted_count} tool result(s), {chars_before} to {chars_after} chars"
        )


def _set_session_plan_tasks(
    objective: str, tasks: list[dict[str, Any]], session_id: str | None = None
) -> None:
    """Mirrors ``_tool_create_plan``'s objective/tasks into THIS session's
    entry of ``_PLAN_STATE_REGISTRY``, alongside (never replacing) the
    ``has_plan``/``plan_text`` keys ``_set_has_plan`` already wrote — this
    must run AFTER ``_set_has_plan`` in the same call, since that function
    overwrites the whole per-session dict rather than merging into it.

    Only ``_tool_create_plan`` ever populates ``tasks`` this way; a caller
    (mostly tests) that pokes ``_set_has_plan`` directly with a bare string
    leaves ``tasks`` unset, and ``_get_active_plan`` falls back to that
    plain ``plan_text`` string for them — see its own docstring.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.setdefault(sid, {})
    entry["objective"] = objective
    entry["tasks"] = tasks


def _mark_session_task_completed(
    task_id: int, next_task_id: int | None, session_id: str | None = None
) -> None:
    """Applies the SAME status transition ``_tb_mark_task_completed`` just
    applied to task_board's global plan onto THIS session's own structured
    task list (see ``_set_session_plan_tasks``), so the next turn's Focused
    Plan Anchor (``_get_active_plan``) reflects it. A no-op if this session
    never called ``create_plan`` (no ``tasks`` key yet) — nothing to keep in
    sync.

    Also the MANUAL half of the Plan-and-Execute FSM's advancement (the
    AUTOMATIC half is ``_advance_fsm_on_dispatch``, below, called from
    ``dispatch_tool_call``'s own success path) — ``mark_task_completed``
    stays a callable tool specifically for a task with no fixed
    ``expected_tool_ids`` (a visual-only inspection, an under-specified
    task the planner's k=3 narrowing simply missed) — see this module's own
    Plan-and-Execute FSM docstring block below for the full design.

    ``next_task_id`` here MUST be the already-RESOLVED task id — i.e. the
    caller (``_tool_mark_task_completed``) reads it back from
    ``_tb_mark_task_completed``'s own returned ``plan["current_task_id"]``,
    never the raw (possibly ``None``) argument the LLM passed in. Robust
    Task Auto-Advancement lives entirely in ``task_board.mark_task_completed``
    — an omitted argument there gets auto-resolved to the lowest-id pending
    task BEFORE this function ever runs, so this mirror only ever needs to
    apply whatever task_board already decided, not re-derive it.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid)
    tasks = entry.get("tasks") if entry else None
    if not tasks:
        return
    for task in tasks:
        if task.get("id") == task_id:
            task["status"] = "completed"
        elif next_task_id is not None and task.get("id") == next_task_id:
            task["status"] = "active"
        elif task.get("status") == "active":
            # Strict FSM State Enforcement, mirroring task_board.
            # mark_task_completed's own invariant onto this session's
            # separate copy: at most one task may be "active" here at any
            # time. Demoted to "pending", not "completed" — this mirror
            # has no independent evidence the demoted task's work is done.
            task["status"] = "pending"
    if entry.get("fsm_state") in ("executing", "validating"):
        entry["fsm_state"] = "executing" if any(t.get("status") in ("pending", "active") for t in tasks) else "done"


def _insert_session_plan_task(
    new_task_id: int,
    description: str,
    expected_tool_ids: frozenset[str],
    *,
    insert_after_task_id: int | None = None,
    insert_before_task_id: int | None = None,
    session_id: str | None = None,
) -> None:
    """Mirrors ``_tool_insert_task``'s splice onto task_board's global plan
    into THIS session's own ``_PLAN_STATE_REGISTRY`` entry — same
    dual-write ``_set_session_plan_tasks``/``_mark_session_task_completed``
    already do for create/complete, so a session-scoped task (with its own
    ``expected_tool_ids``/``executed_tools`` the FSM actually enforces
    against) exists here too, not just in task_board's plainer shape.

    Exactly one of ``insert_after_task_id``/``insert_before_task_id``, same
    as ``task_board.insert_task`` itself was just called with. When
    ``insert_before_task_id`` names a task that's currently ``"active"`` in
    THIS mirror, the new task is mirrored in as ``"active"`` and the anchor
    demoted to ``"pending"`` right here too — this registry's own
    ``_active_task`` is a pure status scan with no separate id pointer to
    keep in sync, so getting the STATUS right on both tasks in this one
    write is sufficient for the very next dispatch to see the swap.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid)
    tasks = entry.get("tasks") if entry else None
    if not tasks:
        return

    if insert_after_task_id is not None:
        anchor_index = next((i for i, t in enumerate(tasks) if t.get("id") == insert_after_task_id), None)
        if anchor_index is None:
            return
        tasks.insert(
            anchor_index + 1,
            {
                "id": new_task_id,
                "description": description,
                "status": "pending",
                "expected_tool_ids": expected_tool_ids,
                "executed_tools": set(),
            },
        )
        return

    anchor_index = next((i for i, t in enumerate(tasks) if t.get("id") == insert_before_task_id), None)
    if anchor_index is None:
        return
    anchor = tasks[anchor_index]
    activates = anchor.get("status") == "active"
    if activates:
        anchor["status"] = "pending"
    tasks.insert(
        anchor_index,
        {
            "id": new_task_id,
            "description": description,
            "status": "active" if activates else "pending",
            "expected_tool_ids": expected_tool_ids,
            "executed_tools": set(),
        },
    )


def _cancel_session_plan_task(task_id_to_cancel: int, session_id: str | None = None) -> None:
    """Mirrors ``_tool_cancel_pending_task``'s status change onto THIS
    session's own ``_PLAN_STATE_REGISTRY`` entry — same reasoning as
    ``_insert_session_plan_task`` above."""
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid)
    tasks = entry.get("tasks") if entry else None
    if not tasks:
        return
    for task in tasks:
        if task.get("id") == task_id_to_cancel:
            task["status"] = "cancelled"
            break


def _cancel_active_session_plan_task(
    cancelled_task_id: int, promoted_task_id: int | None, session_id: str | None = None
) -> None:
    """Mirrors ``_tool_cancel_active_task``'s cancel-and-fallback-promote
    onto THIS session's own ``_PLAN_STATE_REGISTRY`` entry — same reasoning
    as ``_insert_session_plan_task``/``_cancel_session_plan_task`` above.

    ``promoted_task_id`` must be the already-RESOLVED id
    ``task_board.cancel_active_task`` decided to promote (or ``None`` if
    nothing was pending) — read back from its own result, never
    re-derived here, the same convention ``_mark_session_task_completed``'s
    own ``next_task_id`` argument already follows.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid)
    tasks = entry.get("tasks") if entry else None
    if not tasks:
        return
    for task in tasks:
        if task.get("id") == cancelled_task_id:
            task["status"] = "cancelled"
        elif promoted_task_id is not None and task.get("id") == promoted_task_id:
            task["status"] = "active"


# ---------------------------------------------------------------------------
# Plan-and-Execute Finite State Machine (FSM) — the code-enforced replacement
# for relying on prompt text ("execute ONE task at a time", "call
# mark_task_completed") to keep the model from treating a multi-task plan as
# one big batch to blast through in a single unsupervised run (the
# "completionist reflex"). Four states, session-scoped in the SAME
# ``_PLAN_STATE_REGISTRY`` entry the plan itself already lives in (not a
# second parallel registry) since the two are never meaningfully separate —
# there is no FSM state without an active plan to be executing:
#
#   planning   -- no plan yet (or the previous one finished); the ONLY tool
#                 schema offered is create_plan + discovery tools (see
#                 next_react_turn's `hard_restrict_to`) — a geometry tool
#                 physically cannot be named because it isn't in the
#                 payload the model ever sees, not because a rule asked it
#                 not to.
#   executing  -- a plan exists; exactly one task is "active", and ONLY that
#                 task's own `expected_tool_ids` (plus core tools) are
#                 offered at all -- a tool-mapped task promotes its
#                 `expected_tool_ids` straight into `hard_restrict_to`
#                 (next_react_turn), the same physically-can't-see-it
#                 guarantee PLANNING gets, not just narrowing/`must_keep`
#                 protection for the one id; a task with no fixed tool
#                 signature falls back to `narrowing_query`/`task_tool_ids`
#                 as a soft bias over the full domain instead.
#   validating -- entered the instant a dispatched tool matches the active
#                 task's `expected_tool_ids` (Phase 1's "expected_tool_
#                 dispatched" event) — for that common, tool-mapped case
#                 this is DELIBERATELY momentary: `ok`/`failure` is already
#                 fully known at the exact point of dispatch, so
#                 `_advance_fsm_on_dispatch` resolves straight back to
#                 "executing" (next task, or "done") in the SAME function
#                 call, before any further LLM turn happens — there is
#                 nothing a dedicated extra turn could add for THIS case.
#                 It only genuinely PERSISTS across a turn boundary for a
#                 task with an EMPTY `expected_tool_ids` (nothing to
#                 auto-match against), where it waits for an explicit
#                 `mark_task_completed` — this is the one case
#                 `_build_validator_prompt` is actually shown for.
#   done       -- every task completed; geometry tools fall back to the
#                 SAME unrestricted, ad-hoc "idle" prompt/schema a session
#                 that never called create_plan gets (see _RESTRICTED_
#                 GEOMETRY_TOOLS's own docstring on why post-plan cleanup
#                 must stay reachable, not re-gated).
# ---------------------------------------------------------------------------

_TASK_TOOL_ESCAPE_HATCH_THRESHOLD = 2  # see the Wrong-Tool Escape Hatch comment in _advance_fsm_on_dispatch

_FSM_TABLE: dict[tuple[str, str], str] = {
    ("planning", "create_plan_succeeded"): "executing",
    ("executing", "expected_tool_dispatched"): "validating",
    ("validating", "tool_ok"): "executing",
    ("validating", "tool_failed"): "executing",
    ("done", "create_plan_succeeded"): "executing",
}


def _fsm_transition(current: str, event: str) -> str:
    """Pure state-machine step — no session lookup, no side effect, so it's
    unit-testable with no FreeCAD/LLM/session machinery involved at all. An
    ``(current, event)`` pair with no table entry is a no-op (returns
    ``current`` unchanged) rather than a ``KeyError`` — an out-of-sequence
    or already-resolved event must never crash a turn, the same defensive
    posture ``task_board.mark_task_completed`` already takes for an unknown
    ``task_id``.
    """
    return _FSM_TABLE.get((current, event), current)


def _get_fsm_state(session_id: str | None = None) -> str:
    """This session's current FSM state — ``"planning"`` for any session
    with no entry yet (including one that only ever called ``_set_has_plan``
    directly with a bare string, never populating ``tasks``/``fsm_state`` at
    all — that legacy shape has no FSM concept, so it's treated exactly like
    "hasn't started planning"), never a ``KeyError``.
    """
    sid = session_id if session_id is not None else get_session_id()
    return _PLAN_STATE_REGISTRY.get(sid, {}).get("fsm_state", "planning")


def _active_task(session_id: str | None = None) -> dict[str, Any] | None:
    """The one task currently ``"active"`` in THIS session's structured plan,
    or ``None`` if there isn't one (no plan yet, or every task is done).
    """
    sid = session_id if session_id is not None else get_session_id()
    tasks = _PLAN_STATE_REGISTRY.get(sid, {}).get("tasks") or []
    return next((t for t in tasks if t.get("status") == "active"), None)


def _pending_task_count(session_id: str | None = None) -> int:
    """How many tasks remain AFTER the current active one — folded into the
    Executor prompt as "N task(s) remain after this one" instead of naming
    them, so the Executor knows there's more work without being tempted to
    look ahead at what it is (see ``_build_executor_prompt``).
    """
    sid = session_id if session_id is not None else get_session_id()
    tasks = _PLAN_STATE_REGISTRY.get(sid, {}).get("tasks") or []
    return sum(1 for t in tasks if t.get("status") == "pending")


# FSM Policy RESTORATION (Plan-and-Execute FSM, Phase 4, re-reverted): a
# geometry tool that ISN'T the active task's own `expected_tool_ids` USED to
# hard-block outright, then that hard block was REMOVED (see git history —
# the "FSM Policy Downgrade" this comment used to describe) because
# under-specifying a task's tools looked like a normal, recoverable mistake
# rather than evidence of running the plan out of order, and a wrong block
# risked refusing a tool the current task genuinely needed with nothing
# correct left to retry.
#
# That removal opened a WORSE hole in practice: with no out-of-order check
# at all, `dispatch_tool_call` never refused a dispatch on expected-tool
# grounds, so the model executed an entire multi-task CAD build while
# nominally still sitting on Task 1, then called `mark_task_completed` six
# times in a row at the very end — the FSM state never meaningfully tracked
# what the model was actually doing turn by turn, only rubber-stamped it
# retroactively. The risk the original removal was guarding against no
# longer applies: `expected_tool_ids` is now BOTH Planner-declared AND
# existence-validated at `create_plan` time (Fix #1 — Strict Plan
# Validation, above) rather than an embedding guess, so "this tool isn't in
# the active task's own declared set" is a reliable signal of running ahead
# of the plan, not of an under-specified task.
# `_fsm_out_of_order_check` was that hard block, restored; Phase 14 removed
# it again (the note below says why).
#
# Universal FSM Enforcement (closes a SECOND hole the geometry-only scope
# left open): this check, its tracking counterpart `_advance_fsm_on_dispatch`,
# and `_tool_create_plan`'s own `expected_tool_ids` computation were ALL
# originally scoped to `_RESTRICTED_GEOMETRY_TOOLS` only. A Planner that
# declared a genuinely real, non-geometry tool for a task (e.g.
# `execute_freecad_script`, `batch_pattern_array` back when it was still
# geometry-scoped, `search_web`, ...) got that name silently narrowed away
# to an EMPTY `expected_tool_ids` — indistinguishable from "no fixed tool
# signature at all" — which let the model ignore its own declared tool
# entirely, do the work some other, undeclared way, and still pass
# `_tool_mark_task_completed`'s gate (which only fires when
# `expected_tool_ids` is non-empty). Both this check and
# `_advance_fsm_on_dispatch` now apply to EVERY tool_id except the
# always-available plan-management/discovery/self-teaching primitives in
# `_CORE_TOOL_IDS` (see `dispatch_tool_call`'s own call sites) — a
# Planner-declared tool is enforced no matter which plugin/domain it
# belongs to.


# Phase 14: plan order is advisory. The hard block above (restored to stop a
# model rubber-stamping its plan at the end) also refused VALID geometry:
# after a live model's own insert_task calls, a correct hole cut was refused
# as "out of order" until the repeat guard ended the turn. A call now always
# reaches its handler as far as the plan is concerned. _advance_fsm_on_dispatch
# records it on the task that declared it (completed when the plan reaches
# it) and tells the model which task is still waiting. Real dependencies keep
# their hard gates: unknown or superseded objects, measuring before
# positioning, collision checks before export.


# Position-Before-Measurement Gate (Rule 14 Hard Enforcement) — confirmed live
# (dana_conversation.log, session f9f6fb1d-804f-4892-a2fa-9b3320ff8c5d): the
# prompt-only "SPATIAL DISTRIBUTION FOR MULTI-PART LAYOUTS" rule
# (_EXECUTOR_ENGINEERING_RULES) was silently skipped entirely — the model
# never called get_freecad_bounding_box/inspect_spatial_properties even
# once, instead assuming the main body's bounding box was centered at the
# origin when it was actually corner-at-origin (returned as
# [0,0,0,40,20,10] by create_freecad_box's own result, sitting right there
# in the same conversation). All four wheels ended up clustered at one end
# of the chassis. A prompt rule a model can silently ignore isn't a
# constraint; this makes the measurement step structurally unskippable for
# position_assembly_part specifically — the raw-XYZ-guessing tool Rules
# 13/14 exist to guard. Unlike plan order (advisory since Phase 14), this is a
# real dependency: a position needs a measured reference.
_MEASUREMENT_TOOL_IDS = frozenset({"get_freecad_bounding_box", "inspect_spatial_properties"})
_POSITION_TOOLS_REQUIRING_PRIOR_MEASUREMENT = frozenset({"position_assembly_part"})
# Session-scoped, NOT plan-scoped (deliberately not reset on create_plan/
# _bump_mutation_budget's own reset) -- a fact learned about the CURRENT
# FreeCAD document's real geometry stays true across a plan getting
# recreated mid-session; only a brand-new session (a fresh dict entry,
# falsy by default) starts unmeasured again.
_BOUNDING_BOX_MEASURED_BY_SESSION: dict[str, bool] = {}


def _mark_measurement_done(tool_id: str, session_id: str | None = None) -> None:
    """Records that THIS session has read a real object's bounding box at
    least once — called unconditionally on every successful dispatch (see
    dispatch_tool_call's own call site), a no-op for any tool_id outside
    ``_MEASUREMENT_TOOL_IDS``.

    Deliberately session-wide, not per-object: tracks "has this session
    ever measured something," not "has this session measured THIS
    specific reference object recently." Simpler and matches the
    live-confirmed failure mode (zero measurement calls all session, not a
    stale one) — see this gate's own module-level comment. Worth
    tightening (e.g. per-reference-object, or invalidated by a later
    create_plan) only if that looser version turns out to be exploited in
    practice, the same incremental-hardening path the Wrong-Tool Escape
    Hatch/mutation budget elsewhere in this module already followed.
    """
    if tool_id in _MEASUREMENT_TOOL_IDS:
        sid = session_id if session_id is not None else get_session_id()
        _BOUNDING_BOX_MEASURED_BY_SESSION[sid] = True


def _position_before_measurement_check(tool_id: str, session_id: str | None = None) -> str | None:
    """Hard-blocks ``position_assembly_part`` until THIS session has called
    ``get_freecad_bounding_box``/``inspect_spatial_properties`` at least
    once — returns a human-readable rejection reason for
    ``dispatch_tool_call`` to surface as an ordinary digested tool failure,
    or ``None`` if the dispatch may proceed. A no-op for any other
    tool_id.
    """
    if tool_id not in _POSITION_TOOLS_REQUIRING_PRIOR_MEASUREMENT:
        return None
    sid = session_id if session_id is not None else get_session_id()
    if _BOUNDING_BOX_MEASURED_BY_SESSION.get(sid):
        return None
    return (
        "Execution blocked: call `get_freecad_bounding_box` (or `inspect_spatial_properties`) on "
        "the reference object at least once THIS session before calling `position_assembly_part` "
        "— guessing raw XYZ coordinates without measuring the real geometry is how parts end up "
        "clustered or embedded in each other (Rule 14). Measure the reference object's actual "
        "bounding box, then derive this part's target coordinate from its real half-extents/center."
    )


# Collision-Check-Before-Export Gate: export_assembly_to_urdf hard-blocked
# until validate_assembly_collisions has been called at least once THIS
# session for the SAME assembly_name -- confirmed live that the ReAct loop
# builds an intentionally interpenetrating assembly, defines joints, and
# exports straight to URDF without ever calling validate_assembly_
# collisions, even though it's referenced in the system prompt: an
# advisory mention alone doesn't reliably change orchestrator behavior
# (the same lesson apply_assembly_constraint's world_fractions vs.
# uv_tensor already taught -- a runtime hint the model can silently ignore
# isn't a constraint, same reasoning as the measurement gate above).
# Deliberately NOT a per-placement check inside apply_assembly_constraint
# itself -- see validate_assembly_collisions's own docstring for why a
# full pairwise boolean-volume audit after EVERY single placement call
# would be both expensive and, unlike the Fit Guard, gives no actionable
# corrective direction. Gating the one irreversible terminal step (export)
# on having run the audit ONCE keeps the expensive check to a single call
# per assembly while still making it structurally unskippable before a
# bad assembly leaves this pipeline.
_EXPORT_TOOLS_REQUIRING_PRIOR_COLLISION_CHECK = frozenset({"export_assembly_to_urdf"})
# session_id -> set of assembly_names validated at least once this session.
_COLLISIONS_VALIDATED_BY_SESSION: dict[str, set[str]] = {}


def _mark_collision_validation_done(tool_id: str, arguments: dict[str, Any], session_id: str | None = None) -> None:
    """Records that THIS session has run ``validate_assembly_collisions``
    at least once for ``arguments["assembly_name"]`` — called
    unconditionally on every successful dispatch (see
    ``dispatch_tool_call``'s own call site), a no-op for any other
    ``tool_id`` or a missing/blank ``assembly_name``."""
    if tool_id != "validate_assembly_collisions":
        return
    assembly_name = str(arguments.get("assembly_name") or "").strip()
    if not assembly_name:
        return
    sid = session_id if session_id is not None else get_session_id()
    _COLLISIONS_VALIDATED_BY_SESSION.setdefault(sid, set()).add(assembly_name)


def _collision_check_before_export_check(
    tool_id: str, arguments: dict[str, Any], session_id: str | None = None
) -> str | None:
    """Hard-blocks ``export_assembly_to_urdf`` until THIS session has
    called ``validate_assembly_collisions`` at least once for the SAME
    ``assembly_name`` — returns a human-readable rejection reason for
    ``dispatch_tool_call`` to surface as an ordinary digested tool
    failure, or ``None`` if the dispatch may proceed (a no-op for any
    other ``tool_id``, or a missing/blank ``assembly_name`` — left to the
    tool's own validation)."""
    if tool_id not in _EXPORT_TOOLS_REQUIRING_PRIOR_COLLISION_CHECK:
        return None
    assembly_name = str(arguments.get("assembly_name") or "").strip()
    if not assembly_name:
        return None
    sid = session_id if session_id is not None else get_session_id()
    if assembly_name in _COLLISIONS_VALIDATED_BY_SESSION.get(sid, set()):
        return None
    return (
        f"Execution blocked: call `validate_assembly_collisions` on assembly_name={assembly_name!r} "
        "at least once THIS session before calling `export_assembly_to_urdf` -- a legal-looking "
        "apply_assembly_constraint call can still produce a real 3D interpenetration (e.g. a wheel "
        "mounted to the wrong face, or a uv_tensor/world_fractions value that lands its center inside "
        "the chassis instead of on its surface) that no single constraint call can detect on its own. "
        "If it reports has_collisions=true, fix the offending part's placement before retrying export."
    )


# Kinematic Axis Task-Compliance Gate — confirmed live (4-wheel rover e2e
# run, session e2e-0a431ba0): engine.py's own Kinematic Axis Guard
# (define_kinematic_joint's geometry-vs-axis check) correctly rejected
# axis=[1,0,0] against a wheel mated flush to the chassis's TOP face (real
# symmetry axis Z) — exactly as designed. But the model's own "fix" wasn't
# to re-mate the wheel; it was to retry with axis=[0,0,1], matching wherever
# the wheel already, wrongly, sat. That passes the engine's own consistency
# check (axis now agrees with geometry) while producing a URDF joint that
# spins the "wheel" like a coin on a table instead of rolling it — the
# engine has no way to know the user asked for rotation "around the X-axis"
# specifically, only that axis and geometry now agree with EACH OTHER.
# Malicious/lazy compliance: changing one text argument is a cheaper move
# for an LLM to generate than stepping back and physically re-mating a
# part, so a purely internal-consistency check can always be satisfied by
# the wrong side of the equation. This gate closes that specific loophole
# at the ONE place both facts are available at once: the task's own stated
# intent (its description, written by the SAME planner that reliably
# writes "...around the X-axis" for every wheel/joint task — see
# _build_planner_prompt's own URDF/wheel-axis guidance) and the argument
# about to be dispatched. Deliberately narrow — a single unambiguous
# "X-axis"/"Y-axis"/"Z-axis" phrase in the active task's own description,
# nothing inferred from the objective or earlier turns — so it only ever
# fires when the model's own plan already stated an axis and the call
# about to run contradicts it, never on genuine ambiguity.
_AXIS_INTENT_PATTERN = re.compile(r"\b([xyz])-axis\b", re.IGNORECASE)
_AXIS_INTENT_VECTORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}
_KINEMATIC_AXIS_TOOL_IDS = frozenset({"define_kinematic_joint"})


def _kinematic_axis_task_compliance_check(
    tool_id: str, arguments: dict[str, Any], session_id: str | None = None
) -> str | None:
    """Rejects a ``define_kinematic_joint`` call whose ``axis`` contradicts
    an unambiguous axis stated in the ACTIVE task's own description (e.g.
    "...around the X-axis") — see this gate's own module-level comment for
    the exact live incident this closes. Returns a human-readable rejection
    reason for ``dispatch_tool_call`` to surface as an ordinary digested
    tool failure, or ``None`` if the dispatch may proceed (no active task,
    no unambiguous axis phrase in its description, a "fixed" joint_type
    where ``axis`` is documented as ignored, an unparseable ``axis`` value
    — left to the tool's own validation — or an ``axis`` that DOES agree).
    """
    if tool_id not in _KINEMATIC_AXIS_TOOL_IDS:
        return None
    joint_type = str(arguments.get("joint_type") or "fixed").strip().lower()
    if joint_type == "fixed":
        return None
    active = _active_task(session_id)
    if active is None:
        return None
    description = str(active.get("description") or "")
    matches = _AXIS_INTENT_PATTERN.findall(description)
    distinct_axes = {m.lower() for m in matches}
    if len(distinct_axes) != 1:
        return None
    expected_letter = next(iter(distinct_axes))
    expected_vec = _AXIS_INTENT_VECTORS[expected_letter]
    raw_axis = arguments.get("axis", (0.0, 0.0, 1.0))
    try:
        requested = [float(v) for v in raw_axis]
    except (TypeError, ValueError):
        return None
    if len(requested) != 3:
        return None
    length = sum(v * v for v in requested) ** 0.5
    if length < 1e-9:
        return None
    normalized = [v / length for v in requested]
    dot = abs(sum(a * b for a, b in zip(normalized, expected_vec)))
    if dot >= 0.9:
        return None
    face_hint = (
        "Face1 (-X) or Face2 (+X)"
        if expected_letter == "x"
        else f"whichever chassis face's outward normal points along {expected_letter.upper()}"
    )
    return (
        f"Task compliance failure: the active task ('{description}') requires an "
        f"{expected_letter.upper()}-axis joint, but you submitted axis={requested!r}. Do NOT change "
        "the joint axis to bypass a geometry mismatch the engine already rejected — that produces a "
        "URDF joint that spins the part in place instead of rolling/rotating it the way the task "
        "actually needs, even though the numbers now technically agree with each other. You MUST use "
        f"apply_assembly_constraint to physically re-mate this part to the correct chassis face "
        f"({face_hint}) so its REAL geometry matches, then retry define_kinematic_joint with "
        f"axis={list(expected_vec)!r} (the axis this task requires) unchanged."
    )


def _register_task_escape_hatch_failure(active: dict[str, Any], offending_tool_id: str) -> str | None:
    """Shared failure counter behind the Wrong-Tool Escape Hatch — bumps
    ``active``'s ``failed_attempts`` and flips ``tool_escape_hatch`` on once
    ``_TASK_TOOL_ESCAPE_HATCH_THRESHOLD`` is reached. Called from BOTH of
    the two places a wrong-tool attempt can be rejected: ``_advance_fsm_
    on_dispatch`` below (a real, DECLARED tool that reached dispatch and
    failed there) and ``next_react_turn`` (a hallucinated name, or a real
    but undeclared tool, bounced by the ``allowed_tool_ids`` router BEFORE
    dispatch ever runs — Escape Hatch Blindspot: that case never reached
    ``_advance_fsm_on_dispatch`` at all, so a model stuck guessing names
    that never even pass the router could retry forever without ever
    crossing the threshold). Returns the unlock note only on the turn the
    threshold is actually crossed, ``None`` otherwise (a failure that
    doesn't cross it yet, or one recorded after the hatch is already open).
    """
    failed = active.get("failed_attempts", 0) + 1
    active["failed_attempts"] = failed
    if failed >= _TASK_TOOL_ESCAPE_HATCH_THRESHOLD and not active.get("tool_escape_hatch"):
        active["tool_escape_hatch"] = True
        return (
            f"[Plan] Task {active['id']}'s declared tool ({offending_tool_id}) has failed {failed} times "
            "in a row. Essential FreeCAD tools are now unlocked for this task — you may use any other "
            "FreeCAD tool that actually fits it, in case the declared one was the wrong choice."
        )
    return None


def _advance_fsm_on_dispatch(tool_id: str, ok: bool, session_id: str | None = None) -> str | None:
    """Deterministic Task Advancement (Plan-and-Execute FSM, Phase 4) — the
    code-enforced replacement for trusting the model to remember a SEPARATE
    ``mark_task_completed`` call after the work it was actually for. Called
    from ``dispatch_tool_call``'s own success/failure branch for every
    dispatch OUTSIDE ``_CORE_TOOL_IDS`` (Universal FSM Enforcement — see the
    module-level comment above ``_position_before_measurement_check``) that actually
    REACHED the handler; a no-op (returns ``None``) whenever this dispatch
    has nothing to do with FSM advancement at all — no plan, wrong phase, or
    a task with no fixed ``expected_tool_ids`` to match against. Since Phase
    14 plan order is advisory, so a tool the active task did not declare
    does reach here: it is credited to the first open task that declared it
    (completed when the plan reaches that task), and the returned note says
    which task is still waiting.

    Mirrors the update onto task_board's own GLOBAL plan too
    (``_tb_mark_task_completed``) — the SAME dual-write
    ``_tool_mark_task_completed`` already does for the manual path, so the
    frontend's PlanChecklist (reads task_board, not this session-scoped
    registry) never drifts out of sync with a session's own auto-advanced
    view.

    A task whose ``expected_tool_ids`` came back EMPTY at ``create_plan``
    time (the Planner omitted ``expected_tools`` for it — a pure visual
    inspection, say, or simply under-specified) can never satisfy the
    "tool_id in expected_tool_ids" match above, so it would otherwise never
    reach "validating" at all. For that case ONLY, any successfully
    dispatched non-core tool while it's active PARKS the FSM in
    "validating" (task status untouched — still "active") and records
    ``last_validation``, genuinely persisting across the next turn boundary
    so ``_build_validator_prompt`` has something concrete to show — the
    ONE case that prompt is actually reached for; see its own docstring.

    Returns a short human-readable note folded into the tool's own result
    payload — the model should always see WHY the plan did or didn't move,
    never a silent state change it has no way to notice.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid)
    if not entry or not entry.get("has_plan") or entry.get("fsm_state") != "executing":
        return None
    tasks = entry.get("tasks") or []
    active = next((t for t in tasks if t.get("status") == "active"), None)
    if active is None:
        return None
    if ok:
        # Fix #2 — The False Success Blocker: record every tool successfully
        # dispatched while this task was active, regardless of whether it
        # matches expected_tool_ids — _tool_mark_task_completed's own gate
        # checks this set directly rather than inferring "was something run"
        # from FSM state alone.
        active.setdefault("executed_tools", set()).add(tool_id)
        # Retroactive Credit: a tool_id let through while THIS task is
        # active can genuinely be a LATER pending task's own declared tool,
        # dispatched "early" — but ONLY when it is NOT already this task's
        # OWN claimed work. Two independent guards, both required:
        #
        # 1. tool_id must NOT be in THIS task's own expected_tool_ids. A
        #    dispatch that legitimately matches the active task's own
        #    signature is spoken for by THAT task, full stop — it must
        #    never spill over to some other task just because they happen
        #    to share a tool_id. Confirmed live (rover chassis stress test
        #    #5, session ff4c916a): tasks 2-5 ("create the first/second/
        #    third/fourth wheel") all declare the IDENTICAL
        #    expected_tool_ids ({"create_freecad_cylinder"}) — the exact
        #    shape every "N identical objects" plan produces once
        #    atomized. Without this guard, wheel_1's own ordinary dispatch
        #    for task 2 ALSO "retroactively credited" tasks 3/4/5 (whichever
        #    of them was still uniquely pending at each step) — the plan
        #    jumped from task 2 straight to "Create a rover assembly" with
        #    wheel_2/3/4 never actually created, and the model spent the
        #    rest of its 30-turn budget confused and recovering (a failed
        #    add_parts_to_assembly, hallucinated tool names,
        #    cancel_pending_task attempts, a duplicate second
        #    rover_assembly) instead of finishing. This case is meant for a
        #    task whose OWN signature does NOT already explain the
        #    dispatch — overwhelmingly a no-fixed-signature task, which
        #    tolerates any tool (see the empty-`expected` branch below).
        # 2. Even then, the tool_id must name EXACTLY ONE pending task.
        #    Several pending tasks sharing one tool_id is genuinely
        #    ambiguous — there is no way to tell which single dispatch was
        #    "for" — so crediting any of them is a guess, not evidence; the
        #    only safe move is to credit NONE.
        this_task_expected = active.get("expected_tool_ids") or frozenset()
        if tool_id not in this_task_expected:
            # Ahead of the plan (advisory since Phase 14): credit the first
            # pending task that declared this tool and still lacks it, so a
            # plan with four "cut hole N" tasks credits them in order.
            owner = next(
                (
                    other
                    for other in tasks
                    if other is not active
                    and other.get("status") == "pending"
                    and tool_id in (other.get("expected_tool_ids") or ())
                    and tool_id not in (other.get("executed_tools") or set())
                ),
                None,
            )
            if owner is not None:
                owner.setdefault("executed_tools", set()).add(tool_id)
                ahead_note = (
                    f"[Plan] '{tool_id}' done ahead of the plan: recorded for task {owner['id']}, which completes "
                    f"when the plan reaches it. Task {active['id']} is still active"
                )
            else:
                ahead_note = f"[Plan] '{tool_id}' isn't a declared tool of any open task. Task {active['id']} is still active"
    expected = active.get("expected_tool_ids") or frozenset()
    if not expected:
        if not ok:
            return None  # a failed ad-hoc attempt has nothing to park a validation on
        entry["fsm_state"] = "validating"
        entry["last_validation"] = {"task_id": active["id"], "tool_id": tool_id, "ok": True}
        return (
            f"[Plan] Task {active['id']} has no fixed tool signature -- call "
            f"mark_task_completed(task_id={active['id']}) once you've confirmed it's done."
        )
    if tool_id not in expected:
        if not ok:
            return None
        return (
            f"{ahead_note}: call {sorted(expected)}, or mark_task_completed(task_id={active['id']}) "
            "if it is already done."
        )
    # "expected_tool_dispatched" -> validating, resolved immediately below —
    # see this block's own module-level docstring on why VALIDATING is
    # deliberately momentary for a tool-mapped task: ok/failure is already
    # fully known right here, before any further LLM turn.
    entry["fsm_state"] = _fsm_transition("executing", "expected_tool_dispatched")
    if not ok:
        entry["fsm_state"] = _fsm_transition(entry["fsm_state"], "tool_failed")
        # Wrong-Tool Escape Hatch: the Planner's OWN declared expected_tools
        # can name a real-but-wrong tool for what the task actually needs
        # (e.g. `modify_existing_freecad_document` declared for a boolean-
        # union step instead of `perform_freecad_boolean`) — existence-
        # validated at create_plan time, but never semantically checked.
        # Since next_react_turn's hard_restrict_to (Plan-and-Execute FSM,
        # Phase 3) now hard-locks EXECUTING to exactly this task's declared
        # tool(s) + core tools (see that function's own comment), a wrong
        # declaration used to be a genuine dead end: the correct tool's
        # schema was never even offered, so the model just kept retrying
        # the one it was locked into. After _TASK_TOOL_ESCAPE_HATCH_
        # THRESHOLD consecutive failures of its OWN declared tool, widen
        # this task's schema back out to the full essential CAD set
        # (next_react_turn reads `tool_escape_hatch` below) — a bounded,
        # one-time correction, not a return to the pre-hard-restrict
        # brute-force-every-schema behavior the lock exists to prevent. See
        # _register_task_escape_hatch_failure's own docstring for why this
        # counter is shared with next_react_turn's router-bounce path too.
        # Nothing to advance either way -- the model retries the SAME active
        # task, now possibly with a wider tool set if this just unlocked one.
        return _register_task_escape_hatch_failure(active, tool_id)
    # Strengthened Auto-Advance Contract: a task can declare MULTIPLE
    # expected_tools (e.g. "create the assembly container, add the parts,
    # position the housing" -> {create_freecad_assembly,
    # add_parts_to_assembly, position_assembly_part}) — completing the
    # instant the FIRST one succeeds used to silently skip whatever the
    # rest of the declared set was for. Confirmed live (dana_runtime.log,
    # session 627a2874): a task worded exactly that way auto-completed on
    # create_freecad_assembly alone, leaving the housing never added to
    # the container and never positioned, while the plan itself reported
    # "done". `executed_tools` already accumulates every successful
    # dispatch regardless of match (Fix #2 above) — reusing it here means
    # this needs no new bookkeeping, only a stricter condition: ALL of
    # `expected` must appear in `executed_tools`, not just this one.
    if not expected.issubset(active.get("executed_tools") or set()):
        remaining = sorted(expected - (active.get("executed_tools") or set()))
        # Back to "executing" (not left at the "validating" the transition
        # a few lines up just set) — this task is NOT done, so
        # the plan must keep tracking its declared set for
        # whatever comes next, same as before this dispatch ever happened.
        # Leaving it at "validating" here would silently disable that
        # check for the rest of this still-incomplete multi-tool task —
        # the exact class of bug the Fail-Safe Plan Gate above exists to
        # backstop, reintroduced by this fix if left unhandled.
        entry["fsm_state"] = _fsm_transition("validating", "tool_ok")
        return (
            f"[Plan] Task {active['id']}: '{tool_id}' recorded, but this task also declared "
            f"{remaining} — still need to dispatch {'it' if len(remaining) == 1 else 'them'} before "
            "this task can advance."
        )
    active["status"] = "completed"
    next_task = next((t for t in tasks if t.get("status") == "pending"), None)
    _tb_mark_task_completed(active["id"], next_task["id"] if next_task else None)
    telemetry.log_task_state_change(
        task_id=active["id"], status="completed", auto_advanced_by=tool_id, next_task_id=next_task["id"] if next_task else None
    )
    if next_task is not None:
        # Strict FSM State Enforcement (same invariant task_board.
        # mark_task_completed/_mark_session_task_completed enforce): guard
        # against a stale fracture already left in THIS session's own list
        # by an earlier out-of-order manual mark_task_completed call
        # surviving into this auto-advance path.
        for other in tasks:
            if other is not active and other is not next_task and other.get("status") == "active":
                other["status"] = "pending"
        next_task["status"] = "active"
        entry["fsm_state"] = _fsm_transition("validating", "tool_ok")
        cascade_note = _cascade_retroactive_completions(sid)
        return (
            f"[Plan] Task {active['id']} complete -- now on task {next_task['id']}: "
            f"{next_task['description']} Do NOT call mark_task_completed for task "
            f"{active['id']} -- it already advanced automatically and any such call is a "
            "no-op. Proceed straight to task "
            f"{next_task['id']}'s own tool(s)."
            + (f" {cascade_note}" if cascade_note else "")
        )
    entry["fsm_state"] = "done"
    return (
        f"[Plan] Task {active['id']} complete -- all tasks in the plan are now done. Do NOT "
        f"call mark_task_completed for task {active['id']} -- it already advanced "
        "automatically and any such call is a no-op."
    )


def _cascade_retroactive_completions(session_id: str) -> str | None:
    """After a task is promoted to "active" (by either the auto-advance
    path above or ``_tool_mark_task_completed``'s manual path), completes
    it immediately — and any further consecutive tasks — if its own
    ``expected_tool_ids`` were ALREADY fully satisfied by a dispatch
    recorded against it earlier via ``_advance_fsm_on_dispatch``'s
    Retroactive Credit step, rather than leaving it sitting "active"
    waiting for a redundant re-dispatch or a manual ``mark_task_completed``
    nobody actually needs to make.

    Confirmed live (rover chassis stress test #4, session ac015575):
    ``generate_simulation_wrapper`` ran successfully while task 16
    ("Export this rover assembly to a URDF file", no fixed
    ``expected_tool_ids``) was still active — a no-fixed-signature task
    tolerates ANY tool without blocking OR crediting it to whichever task
    actually declared it. Task 17 (whose own declared tool IS
    ``generate_simulation_wrapper``) only became "active" once task 16 was
    manually closed out — by which point the work it needed had ALREADY
    happened, one turn earlier, under task 16's own window. With nothing
    to retroactively credit it, task 17 sat "active" waiting for a call
    nobody needed to make again, and the run hit ``_MAX_REACT_ITERATIONS``
    one turn short of a plan that was, in substance, already 100% done.

    Bounded to at most one pass per task in the plan — this can only ever
    cascade forward through ALREADY-completed-in-substance tasks, never
    loop.
    """
    entry = _PLAN_STATE_REGISTRY.get(session_id)
    if not entry:
        return None
    tasks = entry.get("tasks") or []
    notes: list[str] = []
    for _ in range(len(tasks) + 1):
        active = next((t for t in tasks if t.get("status") == "active"), None)
        if active is None:
            break
        expected = active.get("expected_tool_ids") or frozenset()
        executed = active.get("executed_tools") or set()
        # A no-fixed-signature task (empty `expected`) is deliberately NEVER
        # cascaded — it has no hard evidence to cascade ON, by design (see
        # this module's own Plan-and-Execute FSM docstring on why that case
        # always waits for an explicit human/model judgment call instead).
        if not expected or not expected.issubset(executed):
            break
        next_task = next((t for t in tasks if t.get("status") == "pending"), None)
        next_id = next_task["id"] if next_task else None
        _tb_mark_task_completed(active["id"], next_id)
        _mark_session_task_completed(active["id"], next_id, session_id=session_id)
        telemetry.log_task_state_change(
            task_id=active["id"], status="completed", auto_advanced_by="retroactive_credit", next_task_id=next_id
        )
        if next_task is None:
            notes.append(
                f"Task {active['id']} was ALSO already done (its own declared tool already ran "
                "earlier, under a prior task's window) -- the whole plan is now complete."
            )
            break
        notes.append(
            f"Task {active['id']} was ALSO already done (its own declared tool already ran "
            f"earlier, under a prior task's window) -- now on task {next_task['id']}: "
            f"{next_task['description']}"
        )
    return " ".join(notes) if notes else None


# Fail-Safe Plan Gate: deliberately INDEPENDENT of _advance_fsm_on_dispatch
# above, not a counter added inside it — that function's own top guard
# (``fsm_state != "executing"``) goes inert the instant a signature-less
# task's first successful dispatch parks fsm_state in "validating", and
# nothing resets it back to "executing" until an explicit
# mark_task_completed (_mark_session_task_completed) fires. That means a
# SECOND, THIRD, ... dispatch against the same still-"active" task is
# invisible to it entirely — confirmed live (dana_runtime.log, session
# a67d12b7): a 14B local model chained 5 successful geometry calls
# against Task 1 (every declared expected_tools guess had already been
# dropped as hallucinated, leaving it "no fixed tool signature") with
# zero intervention, then flatlined on an empty completion rather than
# ever calling mark_task_completed on its own. Keyed by (session, active
# task id) rather than session alone — the count resets for free the
# moment the active task actually changes (manual completion, or a
# tool-mapped task auto-advancing on its own declared tool succeeding),
# no separate reset call needed anywhere.
#
# Raised from the original 4 to 8: a single "build the assembly" task
# legitimately chains far more than 4 successful calls before there's
# anything to mark complete — create_freecad_assembly, one
# create_freecad_* per part, add_parts_to_assembly,
# position_assembly_part per part, one define_kinematic_joint per joint —
# and the old threshold deadlocked exactly that flow: blocked from
# dispatching the NEXT define_kinematic_joint call by this gate, but also
# unable to satisfy mark_task_completed's Evidence-Based Gate yet (the
# assembly wasn't fully wired up), with no legal move in either
# direction. Still bounded (not removed) — it exists to catch a model
# that never intends to call mark_task_completed at all, which 8 chained
# calls doesn't distinguish from a genuinely runaway loop any worse than 4
# did.
_PLAN_GATE_REGISTRY: dict[str, tuple[int, int]] = {}
_PLAN_GATE_THRESHOLD = 8
# session -> id of the active task a tool it did not declare succeeded
# against (Phase 17): then a manual mark_task_completed may be the way
# forward, so _manual_completion_redundant offers it again.
_OFF_PLAN_RUNS: dict[str, int] = {}


def _plan_gate_count(session_id: str | None = None) -> int:
    sid = session_id if session_id is not None else get_session_id()
    active = _active_task(sid)
    if active is None:
        return 0
    last_task_id, count = _PLAN_GATE_REGISTRY.get(sid, (None, 0))
    return count if last_task_id == active["id"] else 0


def _bump_plan_gate_counter(tool_id: str, session_id: str | None = None) -> None:
    """Called once per SUCCESSFUL non-core dispatch, regardless of FSM
    state or whether ``tool_id`` matched the active task's own declared
    ``expected_tool_ids`` — a tool-mapped task advances (or the Wrong-Tool
    Escape Hatch engages) through its own existing machinery regardless,
    so in practice this only ever accumulates past 1 for the "no fixed
    tool signature" case ``_plan_gate_check`` below exists to backstop.
    """
    sid = session_id if session_id is not None else get_session_id()
    active = _active_task(sid)
    if active is None:
        return
    last_task_id, count = _PLAN_GATE_REGISTRY.get(sid, (None, 0))
    _PLAN_GATE_REGISTRY[sid] = (active["id"], count + 1 if last_task_id == active["id"] else 1)
    if tool_id not in (active.get("expected_tool_ids") or ()):
        _OFF_PLAN_RUNS[sid] = active["id"]


def _plan_gate_check(tool_id: str, session_id: str | None = None) -> str | None:
    """Refuses dispatch once the currently active task has already racked
    up ``_PLAN_GATE_THRESHOLD`` consecutive successful tool dispatches
    without advancing — see the module-level comment above
    ``_PLAN_GATE_REGISTRY`` for the live incident this backstops. Core
    tools are exempt: ``mark_task_completed`` itself (the way OUT of this
    gate) and the discovery tools a model would reasonably reach for to
    figure out what's missing must always stay dispatchable, or this
    would trade one deadlock for another.
    """
    if tool_id in _CORE_TOOL_IDS:
        return None
    sid = session_id if session_id is not None else get_session_id()
    count = _plan_gate_count(sid)
    if count < _PLAN_GATE_THRESHOLD:
        return None
    active = _active_task(sid)
    telemetry.log_error(
        stage="plan_gate_blocked",
        task_id=active.get("id") if active else None,
        tool_id=tool_id,
        consecutive_dispatch_count=count,
    )
    return (
        "Execution blocked: You have executed multiple operations for the current task. You must "
        "now evaluate if the task is complete by calling mark_task_completed, or clearly state what "
        "is missing before continuing."
    )


def _format_focused_plan_anchor(objective: str, tasks: list[dict[str, Any]]) -> str:
    """Renders THIS session's structured plan as the Focused Plan Anchor —
    unlike task_board's own "## Current Active Plan" block (a flat dump of
    every task, done and pending alike — see ``_format_active_plan_for_prompt``),
    this deliberately DROPS completed tasks entirely and separates the
    single current task from the rest, so a model returning from several
    unrelated tool calls sees "what do I do RIGHT NOW", not the whole
    project's history, and isn't tempted to re-execute the entire plan in
    one turn.
    """
    pending = [t for t in tasks if t.get("status") == "pending"]
    active = next((t for t in tasks if t.get("status") == "active"), None)

    lines = [f"Objective: {objective}", ""]
    if pending:
        lines.append("Pending Tasks:")
        lines.extend(f"[ ] Task {t.get('id')}: {t.get('description')}" for t in pending)
        lines.append("")
    if active is not None:
        lines.append(f"--> CURRENT ACTIVE TASK: {active.get('id')}: {active.get('description')}")
        if active.get("expected_tool_ids"):
            # Its own tool's success advances the plan; telling the model to
            # mark it too cost a no-op call per task in Phase 15.
            lines.append(
                "ACTION REQUIRED: Execute ONLY the geometry tools for this specific task; the plan "
                "advances by itself when they succeed."
            )
        else:
            lines.append(
                "ACTION REQUIRED: Execute ONLY the geometry tools for this specific task, then "
                "call `mark_task_completed` to advance."
            )
    else:
        lines.append(
            "--> No task is currently marked active. If tasks remain pending, call "
            "mark_task_completed with a next_task_id to resume; otherwise the plan is done."
        )
    return "\n".join(lines)


def _get_active_plan(session_id: str | None = None) -> str:
    """This session's Focused Plan Anchor — ``build_system_prompt`` appends
    this (wrapped in ``=== ACTIVE PLAN ===`` markers) to every turn's system
    prompt while non-empty, so a model that just spent several turns on
    unrelated tool calls still opens its NEXT turn already reminded which
    ONE task is active right now, not just gated from deviating from a plan
    it can no longer see.

    Prefers the structured objective/tasks ``_set_session_plan_tasks``
    populated (rendered via ``_format_focused_plan_anchor``, which hides
    completed tasks and highlights only the current one) whenever this
    session's ``create_plan`` call went through the real tool handler.
    Falls back to the flat verbatim ``plan_text`` ``_set_has_plan`` stored
    for any caller (tests, mostly) that set that directly with a bare
    string and never populated structured tasks at all.
    """
    sid = session_id if session_id is not None else get_session_id()
    entry = _PLAN_STATE_REGISTRY.get(sid)
    if not entry or not entry.get("has_plan"):
        return ""
    tasks = entry.get("tasks")
    if tasks:
        return _format_focused_plan_anchor(entry.get("objective") or "", tasks)
    return entry.get("plan_text") or ""


# tool_ids that create new geometry or otherwise mutate the CAD workspace's
# topology — gated behind _get_has_plan() in dispatch_tool_call below.
# Deliberately excludes tools that only ADJUST already-existing geometry
# without creating new topology (modify_freecad_parameter,
# align_freecad_objects, create_assembly_mate) — those can't themselves
# cause a boolean-chain naming hallucination, so gating them too would only
# block legitimate post-plan cleanup with no corresponding benefit.
_RESTRICTED_GEOMETRY_TOOLS = frozenset(
    {
        "create_freecad_box",
        "create_freecad_cylinder",
        "create_freecad_extrusion",
        "create_freecad_pyramid",
        "create_freecad_star_prism",
        "create_freecad_polygon",
        "create_freecad_pipe",
        "create_freecad_helix",
        "create_freecad_sketch_extrude",
        "create_freecad_sketch",
        "create_freecad_pad",
        "create_freecad_pocket",
        "create_freecad_polar_pattern",
        "create_freecad_linear_pattern",
        "create_freecad_sweep",
        "create_freecad_loft",
        "create_freecad_assembly",
        # add_parts_to_assembly/position_assembly_part are deliberately
        # ABSENT here — same reasoning as modify_freecad_parameter/
        # align_freecad_objects/create_assembly_mate above: both only
        # ADJUST already-existing objects (grouping membership / Placement)
        # rather than creating new topology, so gating them behind a
        # required create_plan call would only block legitimate post-plan
        # assembly cleanup with no corresponding benefit.
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "create_freecad_feature_on_face",
        "batch_pattern_array",
        "insert_standard_part",
        "import_and_solidify_mesh",
        SKETCH_BUILD_TOOL_ID,
    }
)


_BOOLEAN_OPERATIONS = frozenset({"cut", "union", "intersect"})


def _tool_perform_freecad_boolean(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    operation = str(args.get("operation") or "").strip().lower()
    if operation not in _BOOLEAN_OPERATIONS:
        return {
            "ok": False,
            "error": "perform_freecad_boolean requires operation to be one of cut, union, intersect",
        }
    # base_object/tool_object/objects have already been redirected to their
    # resolve_living_leaf by dispatch_tool_call's _apply_topology_redirects,
    # before this handler ever runs — see that function's docstring.
    #
    # Silent Data Loss fix: base_object/tool_object and objects USED to be
    # treated as mutually exclusive — the instant `objects` was non-empty,
    # base_object/tool_object were silently ignored outright, even when the
    # model populated BOTH in the same call (e.g. base_object="hub" AND
    # objects=["helix1", "helix2", "helix3"]) — confirmed live: the hub
    # never reached apply_boolean at all in that shape, producing a fuse of
    # only the three helices (a disjoint, non-intersecting compound) with no
    # error anywhere to say the hub was dropped. Every name across all three
    # fields is now merged into ONE order-preserving, deduplicated list
    # before anything else runs, so nothing the model actually named is ever
    # silently discarded regardless of which argument(s) it used to name it.
    raw_objects = args.get("objects")
    listed = [str(o).strip() for o in raw_objects if str(o).strip()] if isinstance(raw_objects, list) else []
    base_name = str(args.get("base_object") or "").strip()
    tool_name = str(args.get("tool_object") or "").strip()
    merged: list[str] = []
    for candidate in (base_name, tool_name, *listed):
        if candidate and candidate not in merged:
            merged.append(candidate)
    if len(merged) < 2:
        if len(merged) == 1 and len([n for n in (base_name, tool_name, *listed) if n]) >= 2:
            # Two or more names were given but the topology redirect sent
            # them to the same living leaf: an earlier boolean already
            # consumed them into one object.
            return {
                "ok": False,
                "error": (
                    f"perform_freecad_boolean: every object named resolves to '{merged[0]}' — an earlier "
                    "boolean already combined them into it. Name two different existing objects, or "
                    "create new ones first."
                ),
            }
        return {
            "ok": False,
            "error": "perform_freecad_boolean requires either base_object+tool_object, or objects (2+ names)",
        }
    if operation == "cut" and len(merged) != 2:
        return {
            "ok": False,
            "error": (
                f"perform_freecad_boolean: 'cut' takes exactly 2 objects, got {len(merged)} {merged} — "
                "cut has no multi-object form; use base_object/tool_object only"
            ),
        }
    # Existence is still checked against _object_registry (populated by
    # dispatch_tool_call as a side effect of every successful create/modify
    # call), but the resolved PATH itself is no longer what's passed down —
    # every session-scoped creation tool now shares the SAME underlying
    # document, so a path alone can't tell two objects apart. apply_boolean
    # resolves every name by NAME against that shared session.
    unknown = [n for n in merged if n not in _object_registry()]
    if unknown:
        return {
            "ok": False,
            "error": f"unknown object(s) {unknown} — create them first with a create_freecad_* tool",
        }
    resolved_name = str(args.get("name") or "").strip() or None
    if operation == "cut":
        return engine.apply_boolean(operation, merged[0], merged[1], name=resolved_name)
    return engine.apply_boolean(operation, name=resolved_name, objects=merged)


_EDGE_OPERATIONS = frozenset({"fillet", "chamfer"})


def _tool_perform_freecad_edge_operation(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    operation = str(args.get("operation") or "").strip().lower()
    if operation not in _EDGE_OPERATIONS:
        return {
            "ok": False,
            "error": "perform_freecad_edge_operation requires operation to be one of fillet, chamfer",
        }
    target_name = str(args.get("target_object") or "").strip()
    if not target_name:
        return {"ok": False, "error": "perform_freecad_edge_operation requires target_object"}
    # target_object has already been redirected to its resolve_living_leaf
    # by dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — this is the exact "fillet the base object after a boolean
    # chain already consumed it" case that mechanism exists for.
    #
    # Existence check only — see perform_freecad_boolean's matching comment
    # on why the resolved PATH itself is no longer what gets passed down:
    # apply_edge_operation now resolves target_object by NAME against the
    # shared session, same as apply_boolean/modify_parameter.
    if target_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown target_object '{target_name}' — create it first with a create_freecad_* tool",
        }
    try:
        value = float(args.get("value"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "perform_freecad_edge_operation requires a numeric value"}

    # face_centroid is never LLM-supplied (not in this tool's tools.json
    # schema) — it's injected by _finalize_call_arguments from the active
    # canvas selection before dispatch ever sees this call.
    face_centroid = args.get("face_centroid")
    if isinstance(face_centroid, (list, tuple)) and len(face_centroid) == 3:
        face_centroid = tuple(float(v) for v in face_centroid)
    else:
        face_centroid = None

    return engine.apply_edge_operation(
        operation,
        target_name,
        value,
        face_centroid=face_centroid,
        name=str(args.get("name") or "").strip() or None,
    )


# "Placement"/"Placement.Base" are the one dimensional-ish property that
# isn't a bare number — a 3D translation — so modify_freecad_parameter
# accepts a [x, y, z] vector for either spelling instead of requiring a
# single float. Rotation is NEVER packed into this vector (Neuro-Symbolic
# RPY refactor — see _snap_cardinal_rpy below): it's the tool's own
# separate yaw/pitch/roll parameters, so no raw quaternion/matrix/6-number
# array can reach this function.
_VECTOR_PARAMETER_NAMES = frozenset({"placement", "placement.base"})


def _parse_vector_new_value(raw_value: Any) -> tuple[float, ...] | None:
    """Parse a 3-number ``[x, y, z]`` vector from a list-like value or a
    JSON-array string such as ``"[30, 20, 10]"``. Returns ``None`` on
    anything that isn't exactly 3 numbers — never raises."""
    components = raw_value
    if isinstance(components, str):
        try:
            components = json.loads(components)
        except (TypeError, ValueError):
            return None
    if not isinstance(components, (list, tuple)) or len(components) != 3:
        return None
    try:
        return tuple(float(c) for c in components)
    except (TypeError, ValueError):
        return None


# Neuro-Symbolic RPY rigidity: every roll/pitch/yaw a placement-mutating
# tool (modify_freecad_parameter, position_assembly_part) receives from the
# LLM must land on a 0/90/180/270-degree cardinal increment — a rigid,
# deterministic orthogonal alignment, never an arbitrary hallucinated tilt
# like 45.3 degrees. Values within _CARDINAL_SNAP_TOLERANCE_DEG of a
# cardinal are SNAPPED to it (ordinary float noise from a prior computed
# rotation, e.g. 89.97, is not a real off-axis intent and shouldn't be
# rejected); anything further off is REJECTED outright — never silently
# rounded away, since that would quietly discard the caller's actual
# stated angle — unless override_cardinal=True is passed, which skips
# validation entirely and passes the raw value through untouched for a
# genuinely non-orthogonal orientation.
_CARDINAL_STEP_DEG = 90.0
_CARDINAL_SNAP_TOLERANCE_DEG = 1.0


def _snap_cardinal_angle(value: float, axis_label: str, override_cardinal: bool) -> float:
    v = float(value)
    if override_cardinal:
        return v
    nearest = round(v / _CARDINAL_STEP_DEG) * _CARDINAL_STEP_DEG
    if abs(v - nearest) > _CARDINAL_SNAP_TOLERANCE_DEG:
        raise ValueError(
            f"{axis_label}={v!r} is not a cardinal angle — rigid assembly placements must use "
            f"0/90/180/270-degree increments (nearest is {nearest % 360.0:g}, off by "
            f"{abs(v - nearest):.2f} degrees). Pass override_cardinal=true if a genuinely "
            "non-orthogonal orientation is intended."
        )
    return nearest % 360.0


def _snap_cardinal_rpy(
    yaw: float, pitch: float, roll: float, override_cardinal: bool
) -> tuple[float, float, float]:
    return (
        _snap_cardinal_angle(yaw, "yaw", override_cardinal),
        _snap_cardinal_angle(pitch, "pitch", override_cardinal),
        _snap_cardinal_angle(roll, "roll", override_cardinal),
    )


def _tool_modify_freecad_parameter(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    target_name = str(args.get("target_object") or "").strip()
    if not target_name:
        return {"ok": False, "error": "modify_freecad_parameter requires target_object"}
    # Existence check only — see perform_freecad_boolean's matching comment
    # on why the resolved PATH itself is no longer what gets passed down.
    if target_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown target_object '{target_name}' — create it first with a create_freecad_* tool",
        }
    parameter_name = str(args.get("parameter_name") or "").strip()
    if not parameter_name:
        return {"ok": False, "error": "modify_freecad_parameter requires parameter_name"}

    if parameter_name.lower() in _VECTOR_PARAMETER_NAMES:
        raw_value = args.get("new_value")
        vector = _parse_vector_new_value(raw_value)
        if vector is None:
            return {
                "ok": False,
                "error": (
                    "modify_freecad_parameter: Placement new_value must be a 3-number "
                    "[x, y, z] vector (e.g. '[30, 20, 10]') — got "
                    f"{raw_value!r}. Rotation is set via the separate yaw/pitch/roll "
                    "parameters, never packed into this vector."
                ),
            }
        yaw_raw, pitch_raw, roll_raw = args.get("yaw"), args.get("pitch"), args.get("roll")
        if yaw_raw is None and pitch_raw is None and roll_raw is None:
            return engine.modify_parameter(target_name, parameter_name, vector)
        try:
            yaw_f = float(yaw_raw) if yaw_raw is not None else 0.0
            pitch_f = float(pitch_raw) if pitch_raw is not None else 0.0
            roll_f = float(roll_raw) if roll_raw is not None else 0.0
        except (TypeError, ValueError):
            return {"ok": False, "error": "modify_freecad_parameter: yaw/pitch/roll must all be numbers"}
        override_cardinal = bool(args.get("override_cardinal", False))
        try:
            yaw_f, pitch_f, roll_f = _snap_cardinal_rpy(yaw_f, pitch_f, roll_f, override_cardinal)
        except ValueError as exc:
            return {"ok": False, "error": f"modify_freecad_parameter: {exc}"}
        return engine.modify_parameter(
            target_name, parameter_name, vector, yaw=yaw_f, pitch=pitch_f, roll=roll_f
        )

    try:
        new_value = float(args.get("new_value"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "modify_freecad_parameter requires a numeric new_value"}
    return engine.modify_parameter(target_name, parameter_name, new_value)


def _tool_get_freecad_bounding_box(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    target_name = str(args.get("target_object") or "").strip()
    if not target_name:
        return {"ok": False, "error": "get_freecad_bounding_box requires target_object"}
    target_path = _object_registry().get(target_name)
    if not target_path:
        return {
            "ok": False,
            "error": f"unknown target_object '{target_name}' — create it first with a create_freecad_* tool",
        }
    return engine.get_bounding_box(target_path, target_object=target_name)


def _tool_inspect_spatial_properties(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    target_name = str(args.get("target_object") or "").strip()
    if not target_name:
        return {"ok": False, "error": "inspect_spatial_properties requires target_object"}
    target_path = _object_registry().get(target_name)
    if not target_path:
        return {
            "ok": False,
            "error": f"unknown target_object '{target_name}' — create it first with a create_freecad_* tool",
        }
    return engine.inspect_spatial_properties(target_path, target_object=target_name)


def _tool_check_printability(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    # object_name is deliberately NOT checked against _object_registry():
    # the usual target is a PartDesign Body ("Body"), which no create_* tool
    # registers by name; the engine resolves it (or the default) itself.
    object_name = str(args.get("object_name") or "").strip() or None
    build_volume = args.get("build_volume_mm")
    if build_volume is not None:
        if (
            not isinstance(build_volume, list)
            or len(build_volume) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in build_volume)
        ):
            return {"ok": False, "error": "check_printability: build_volume_mm must be [x, y, z] in mm, all positive"}
    max_overhang = args.get("max_overhang_deg", 45.0)
    if not isinstance(max_overhang, (int, float)) or isinstance(max_overhang, bool) or not 0 < max_overhang < 90:
        return {"ok": False, "error": "check_printability: max_overhang_deg must be a number between 0 and 90"}
    return engine.check_printability(
        object_name, build_volume_mm=build_volume, max_overhang_deg=float(max_overhang)
    )


def _tool_query_topology(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    part_name = str(args.get("part_name") or "").strip()
    if not part_name:
        return {"ok": False, "error": "query_topology requires part_name"}
    # Same non-redirected existence check as get_freecad_bounding_box/
    # inspect_spatial_properties above (query_topology is not in
    # _TOPOLOGY_INPUT_ARG_KEYS) -- a read-only "look before you leap" query
    # should error on a stale/wrong name rather than silently self-heal onto
    # whatever a boolean/feature op most recently produced.
    if part_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown part_name '{part_name}' — create it first with a create_freecad_* tool",
        }
    return engine.query_topology(part_name)


def _bbox_overlap(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """AABB overlap test + overlap-region volume — pure arithmetic on two
    ``get_bounding_box``-shaped dicts, no FreeCAD needed (same style as
    ``dana.plugins.freecad.engine._alignment_delta``). Deliberately lives
    here rather than as a new engine call: two existing ``get_bounding_box``
    reads are all the raw data this needs."""
    ox_min, ox_max = max(a["x_min"], b["x_min"]), min(a["x_max"], b["x_max"])
    oy_min, oy_max = max(a["y_min"], b["y_min"]), min(a["y_max"], b["y_max"])
    oz_min, oz_max = max(a["z_min"], b["z_min"]), min(a["z_max"], b["z_max"])
    if not (ox_min < ox_max and oy_min < oy_max and oz_min < oz_max):
        return {"collision": False, "overlap_bbox": None, "overlap_volume": 0.0}
    return {
        "collision": True,
        "overlap_bbox": {
            "x_min": ox_min, "y_min": oy_min, "z_min": oz_min,
            "x_max": ox_max, "y_max": oy_max, "z_max": oz_max,
        },
        "overlap_volume": (ox_max - ox_min) * (oy_max - oy_min) * (oz_max - oz_min),
    }


def _tool_analyze_bounding_box_collisions(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    name_a = str(args.get("object_a") or "").strip()
    name_b = str(args.get("object_b") or "").strip()
    if not name_a or not name_b:
        return {"ok": False, "error": "analyze_bounding_box_collisions requires object_a and object_b"}
    path_a = _object_registry().get(name_a)
    if not path_a:
        return {"ok": False, "error": f"unknown object_a '{name_a}' — create it first with a create_freecad_* tool"}
    path_b = _object_registry().get(name_b)
    if not path_b:
        return {"ok": False, "error": f"unknown object_b '{name_b}' — create it first with a create_freecad_* tool"}

    bbox_a = engine.get_bounding_box(path_a, target_object=name_a)
    if not bbox_a.get("ok"):
        return {"ok": False, "error": f"failed to read {name_a}'s bounding box: {bbox_a.get('error')}"}
    bbox_b = engine.get_bounding_box(path_b, target_object=name_b)
    if not bbox_b.get("ok"):
        return {"ok": False, "error": f"failed to read {name_b}'s bounding box: {bbox_b.get('error')}"}
    return {"ok": True, "object_a": name_a, "object_b": name_b, **_bbox_overlap(bbox_a, bbox_b)}


_PIPE_PATH_TYPES = frozenset({"straight", "arc"})


def _tool_create_freecad_pipe(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    path_type = str(args.get("path_type") or "").strip().lower()
    if path_type not in _PIPE_PATH_TYPES:
        return {"ok": False, "error": "create_freecad_pipe requires path_type to be one of straight, arc"}
    try:
        pipe_radius = float(args.get("pipe_radius"))
        length_or_angle = float(args.get("length_or_angle"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_pipe requires numeric pipe_radius and length_or_angle"}
    return engine.create_pipe(
        pipe_radius,
        path_type,
        length_or_angle,
        name=str(args.get("name") or "Pipe"),
        placement=_extract_placement(args),
    )


def _tool_create_freecad_helix(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    try:
        coil_radius = float(args.get("coil_radius"))
        pitch = float(args.get("pitch"))
        height = float(args.get("height"))
        pipe_radius = float(args.get("pipe_radius"))
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error": "create_freecad_helix requires numeric coil_radius, pitch, height, and pipe_radius",
        }
    return engine.create_helix(
        coil_radius,
        pitch,
        height,
        pipe_radius,
        name=str(args.get("name") or "Helix"),
        placement=_extract_placement(args),
        angle_offset=float(args.get("angle_offset", 0.0) or 0.0),
    )


_ALIGNMENT_TYPES = frozenset({"top_center", "bottom_center", "flush_left", "flush_right"})


def _tool_align_freecad_objects(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    source_name = str(args.get("source_object") or "").strip()
    if not source_name:
        return {"ok": False, "error": "align_freecad_objects requires source_object"}
    target_name = str(args.get("target_object") or "").strip()
    if not target_name:
        return {"ok": False, "error": "align_freecad_objects requires target_object"}
    alignment_type = str(args.get("alignment_type") or "").strip().lower()
    if alignment_type not in _ALIGNMENT_TYPES:
        return {
            "ok": False,
            "error": "align_freecad_objects requires alignment_type to be one of "
            "top_center, bottom_center, flush_left, flush_right",
        }

    source_path = _object_registry().get(source_name)
    if not source_path:
        return {
            "ok": False,
            "error": f"unknown source_object '{source_name}' — create it first with a create_freecad_* tool",
        }
    target_path = _object_registry().get(target_name)
    if not target_path:
        return {
            "ok": False,
            "error": f"unknown target_object '{target_name}' — create it first with a create_freecad_* tool",
        }
    return engine.align_objects(
        source_path, target_path, alignment_type, source_object=source_name, target_object=target_name
    )


_MATE_TYPES = frozenset({"concentric", "coincident_planar", "offset_axial"})


def _tool_create_assembly_mate(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    fixed_name = str(args.get("fixed_obj") or "").strip()
    if not fixed_name:
        return {"ok": False, "error": "create_assembly_mate requires fixed_obj"}
    moving_name = str(args.get("moving_obj") or "").strip()
    if not moving_name:
        return {"ok": False, "error": "create_assembly_mate requires moving_obj"}
    mate_type = str(args.get("mate_type") or "").strip().lower()
    if mate_type not in _MATE_TYPES:
        return {
            "ok": False,
            "error": "create_assembly_mate requires mate_type to be one of "
            "concentric, coincident_planar, offset_axial",
        }

    fixed_path = _object_registry().get(fixed_name)
    if not fixed_path:
        return {"ok": False, "error": f"unknown fixed_obj '{fixed_name}' — create it first with a create_freecad_* tool"}
    moving_path = _object_registry().get(moving_name)
    if not moving_path:
        return {
            "ok": False,
            "error": f"unknown moving_obj '{moving_name}' — create it first with a create_freecad_* tool",
        }

    mate_params = args.get("mate_params")
    if not isinstance(mate_params, dict):
        mate_params = {}
    return engine.create_assembly_mate(
        fixed_path, moving_path, mate_type, mate_params, fixed_object=fixed_name, moving_object=moving_name
    )


_EXPORT_FORMATS = frozenset({"stl", "step"})


def _tool_export_freecad_model(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    export_format = str(args.get("format") or "").strip().lower()
    if export_format not in _EXPORT_FORMATS:
        return {"ok": False, "error": "export_freecad_model requires format to be one of stl, step"}
    target_names = args.get("target_objects")
    if not isinstance(target_names, list) or not target_names:
        return {"ok": False, "error": "export_freecad_model requires a non-empty target_objects list"}
    filename = str(args.get("filename") or "").strip()
    if not filename:
        return {"ok": False, "error": "export_freecad_model requires filename"}

    # target_objects entries have already been redirected to their
    # resolve_living_leaf by dispatch_tool_call's _apply_topology_redirects,
    # before this handler ever runs — exporting "MotorBracket" after it's
    # been cut into "Cut_Mounting_Holes" is exactly the case that heals.
    target_paths = []
    resolved_names = []
    for raw_name in target_names:
        name = str(raw_name).strip()
        path = _object_registry().get(name)
        if not path:
            return {
                "ok": False,
                "error": f"unknown target object '{name}' — create it first with a create_freecad_* tool",
            }
        target_paths.append(path)
        resolved_names.append(name)

    return engine.export_model(target_paths, export_format, filename, target_objects=resolved_names)


# Mirrors techdraw_export._DEFAULT_VIEWS — kept as a plain literal here
# (display text only, for describe_tool_call's HITL-preview fallback) rather
# than importing techdraw_export at module scope for one constant.
_DEFAULT_BLUEPRINT_VIEWS: tuple[str, ...] = ("Front", "Top", "Right", "Isometric")


def _tool_generate_2d_blueprint(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Bypasses the engine/control_plane driver abstraction entirely — same
    precedent as insert_standard_part/query_engineering_standard:
    dana.plugins.freecad.techdraw_export calls dana.plugins.freecad.engine's
    stateless script-runner directly (see its module docstring for why)."""
    from dana.plugins.freecad.techdraw_export import generate_2d_blueprint

    object_name = str(args.get("object_name") or "").strip()
    if not object_name:
        return {"ok": False, "error": "generate_2d_blueprint requires object_name"}
    source_path = _object_registry().get(object_name)
    if not source_path:
        return {
            "ok": False,
            "error": f"unknown object_name '{object_name}' — create it first with a create_freecad_* tool",
        }
    views = args.get("views")
    return json.loads(
        generate_2d_blueprint(
            source_path,
            views=views if isinstance(views, list) and views else None,
            page_size=str(args.get("page_size") or "A4"),
            filename=str(args.get("filename") or "").strip() or None,
            object_name=object_name,
            include_dimensions=args.get("include_dimensions") is not False,
            scale=args.get("scale") if args.get("scale") not in (None, "") else 1.0,
            include_part_sheets=args.get("include_part_sheets") is True,
            title_block=args.get("title_block"),
        )
    )


def _tool_create_freecad_sketch_extrude(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    segments = args.get("segments")
    if not isinstance(segments, list) or not segments:
        return {"ok": False, "error": "create_freecad_sketch_extrude requires a non-empty segments list"}
    try:
        height = float(args.get("height"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_sketch_extrude requires a numeric height"}
    start = args.get("start") or [0.0, 0.0]
    if not (isinstance(start, (list, tuple)) and len(start) == 2):
        return {"ok": False, "error": "create_freecad_sketch_extrude requires a 2-element 'start' if given"}
    return engine.create_sketch_extrude(
        segments,
        height,
        start=(float(start[0]), float(start[1])),
        plane=str(args.get("plane") or "XY"),
        name=str(args.get("name") or "Sketch"),
        placement=_extract_placement(args),
    )


_SKETCH_PLANES = frozenset({"XY", "XZ", "YZ"})


class SchemaValidationError(ValueError):
    """A tool payload that doesn't match its declared schema — recoverable:
    the handler turns it into an ordinary ``ok: False`` result the model can
    correct on its next turn, before any engine call happens."""


SKETCH_GEOMETRY_PRIMITIVES: tuple[str, ...] = ("line", "circle", "arc")
_SKETCH_PRIMITIVE_KEYS: dict[str, frozenset[str]] = {
    "line": frozenset({"type", "start", "end"}),
    "circle": frozenset({"type", "center", "radius"}),
    "arc": frozenset({"type", "center", "radius", "start_angle", "end_angle"}),
}
# The full shapes, not just the type names: the minified schema keeps only
# the first 140 characters of the geometry description, so this message is
# where a model learns the format. "with format [x, y, ...]" read as a flat
# list and cost a live run five rejected attempts.
_SKETCH_GEOMETRY_ERROR = (
    "Invalid geometry. Each element must be an object: "
    '{"type": "line", "start": [x, y], "end": [x, y]}, '
    '{"type": "circle", "center": [x, y], "radius": r} or '
    '{"type": "arc", "center": [x, y], "radius": r, "start_angle": deg, "end_angle": deg} '
    "(no rectangle type: use 4 lines)."
)


def validate_sketch_geometry(geometry: Any) -> None:
    """Strict pre-validation for create_freecad_sketch, run before the engine
    sees the payload: whitelisted types only, exactly that type's keys (no
    x1/y1, cx/cy, width/height, ...), and every point a 2-number [x, y].
    Raises SchemaValidationError naming the offending element."""
    if not isinstance(geometry, list) or not geometry:
        raise SchemaValidationError(f"{_SKETCH_GEOMETRY_ERROR} geometry must be a non-empty list.")
    for i, item in enumerate(geometry):
        if not isinstance(item, dict):
            raise SchemaValidationError(f"{_SKETCH_GEOMETRY_ERROR} geometry[{i}] must be an object.")
        kind = item.get("type")
        allowed = _SKETCH_PRIMITIVE_KEYS.get(kind) if isinstance(kind, str) else None
        if allowed is None:
            raise SchemaValidationError(f"{_SKETCH_GEOMETRY_ERROR} geometry[{i}] has type {kind!r}.")
        unknown = sorted(set(item) - allowed)
        missing = sorted(allowed - set(item))
        if unknown or missing:
            detail = "; ".join(
                part
                for part in (
                    f"unsupported keys {unknown}" if unknown else "",
                    f"missing keys {missing}" if missing else "",
                )
                if part
            )
            raise SchemaValidationError(f"{_SKETCH_GEOMETRY_ERROR} geometry[{i}] ({kind}): {detail}.")
        for key in ("start", "end", "center"):
            if key in item:
                point = item[key]
                if not (
                    isinstance(point, list)
                    and len(point) == 2
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point)
                ):
                    raise SchemaValidationError(
                        f"{_SKETCH_GEOMETRY_ERROR} geometry[{i}] ({kind}): {key!r} must be [x, y]."
                    )


def _tool_create_freecad_sketch(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    name = str(args.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "create_freecad_sketch requires a non-empty name"}
    plane = str(args.get("plane") or "").strip().upper()
    if plane not in _SKETCH_PLANES:
        return {"ok": False, "error": "create_freecad_sketch requires plane to be one of XY, XZ, YZ"}
    geometry = args.get("geometry")
    try:
        validate_sketch_geometry(geometry)
    except SchemaValidationError as exc:
        return {"ok": False, "error": str(exc)}
    return engine.create_sketch(name, plane, geometry)


_SKETCH_CONSTRAINT_TYPES = frozenset({"Coincident", "Horizontal", "Vertical", "Distance", "Radius"})


def _tool_apply_sketch_constraint(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    sketch_name = str(args.get("sketch_name") or "").strip()
    if not sketch_name:
        return {"ok": False, "error": "apply_sketch_constraint requires sketch_name"}
    # sketch_name has already been redirected to its resolve_living_leaf by
    # dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — see that function's docstring.
    if sketch_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown sketch_name '{sketch_name}' — create it first with create_freecad_sketch",
        }
    constraint_type = str(args.get("constraint_type") or "").strip()
    if constraint_type not in _SKETCH_CONSTRAINT_TYPES:
        return {
            "ok": False,
            "error": (
                "apply_sketch_constraint requires constraint_type to be one of "
                "Coincident, Horizontal, Vertical, Distance, Radius"
            ),
        }
    raw_indices = args.get("geometry_indices")
    if not isinstance(raw_indices, list) or not raw_indices:
        return {"ok": False, "error": "apply_sketch_constraint requires a non-empty geometry_indices list"}
    try:
        indices = [int(i) for i in raw_indices]
    except (TypeError, ValueError):
        return {"ok": False, "error": "apply_sketch_constraint: geometry_indices must be a list of integers"}
    value = args.get("value")
    if value is not None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return {"ok": False, "error": "apply_sketch_constraint: value must be numeric if given"}
    return engine.apply_sketch_constraint(sketch_name, constraint_type, indices, value=value)


def _tool_create_freecad_pad(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    sketch_name = str(args.get("sketch_name") or "").strip()
    if not sketch_name:
        return {"ok": False, "error": "create_freecad_pad requires sketch_name"}
    # sketch_name has already been redirected to its resolve_living_leaf by
    # dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — see that function's docstring.
    if sketch_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown sketch_name '{sketch_name}' — create it first with create_freecad_sketch",
        }
    try:
        length = float(args.get("length"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_pad requires a numeric length"}
    return engine.create_pad(
        sketch_name,
        length,
        symmetric_to_plane=bool(args.get("symmetric_to_plane", False)),
        reversed_direction=bool(args.get("reversed_direction", False)),
    )


# PartDesign features that start (or are) a Body's solid: a pocket needs one.
_BODY_STARTING_TOOL_IDS = frozenset({"create_freecad_pad", "create_freecad_sweep", "create_freecad_loft"})
_SKETCH_TOOL_IDS = frozenset({"create_freecad_sketch", "apply_sketch_constraint"})


def _pocket_without_body_error(call_log: Any) -> str | None:
    """Part vs PartDesign fail-fast. A pocket cuts into a PartDesign Body's
    solid; on a session whose solids are plain Part primitives there is
    none, and a live model, told to pad one first, padded a second plate
    instead of cutting a hole. Name the one-call tool instead. ``call_log``
    records are read duck-typed (``tool_id``, ``ok``, ``result``): core
    does not import the plugin's CadCallLog."""
    records = list(getattr(call_log, "records", None) or [])
    if any(rec.ok and rec.tool_id in _BODY_STARTING_TOOL_IDS for rec in records):
        return None
    dag = get_topology_dag()
    consumed = {edge["source"] for edge in dag["edges"]}
    sketches = {str((rec.result or {}).get("name")) for rec in records if rec.tool_id in _SKETCH_TOOL_IDS}
    solids = [
        str(rec.result.get("name")) for rec in records
        if rec.ok and isinstance(rec.result, dict) and rec.result.get("name") and rec.tool_id not in _SKETCH_TOOL_IDS
    ]
    standing = [n for n in solids if n not in consumed and n not in sketches]
    if not standing:
        return (
            "create_freecad_pocket cuts into a PartDesign Body's solid, and this session has none yet: "
            "make the base solid with create_freecad_pad first."
        )
    target = standing[-1]
    return (
        f"create_freecad_pocket only cuts into a PartDesign Body (started by create_freecad_pad), and '{target}' "
        "is a plain Part solid. To cut a hole, slot or pocket into it use ONE call, no sketch and no new pad: "
        f"create_freecad_feature_on_face(object_name='{target}', face='top', shape='circle' with radius (or "
        "'rectangle' with width and length), u and v = mm from the face centre, extent = depth, operation='cut')."
    )


def _tool_create_freecad_pocket(
    args: dict[str, Any], engine: Any, _cp: Any, call_log: Any = None
) -> dict[str, Any]:
    sketch_name = str(args.get("sketch_name") or "").strip()
    if not sketch_name:
        return {"ok": False, "error": "create_freecad_pocket requires sketch_name"}
    if call_log is not None:
        refused = _pocket_without_body_error(call_log)
        if refused:
            return {"ok": False, "error": refused}
    # sketch_name has already been redirected to its resolve_living_leaf by
    # dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — see that function's docstring.
    if sketch_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown sketch_name '{sketch_name}' — create it first with create_freecad_sketch",
        }
    try:
        depth = float(args.get("depth"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_pocket requires a numeric depth"}
    return engine.create_pocket(
        sketch_name,
        depth,
        through_all=bool(args.get("through_all", False)),
        symmetric_to_plane=bool(args.get("symmetric_to_plane", False)),
        reversed_direction=bool(args.get("reversed_direction", False)),
    )


_PATTERN_AXES = frozenset({"X", "Y", "Z"})


def _tool_create_freecad_polar_pattern(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    # One feature name or a list of them (all patterned together). Each has
    # already been redirected to its resolve_living_leaf by dispatch_tool_call's
    # _apply_topology_redirects, before this handler ever runs.
    features = pattern_feature_names(args.get("feature_name"))
    if isinstance(features, str):
        return {"ok": False, "error": f"create_freecad_polar_pattern: {features}"}
    unknown = [name for name in features if name not in _object_registry()]
    if unknown:
        return {
            "ok": False,
            "error": (
                f"unknown feature_name {', '.join(repr(n) for n in unknown)} — create it first with "
                "create_freecad_pad or create_freecad_pocket"
            ),
        }
    try:
        occurrences = int(args.get("occurrences"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_polar_pattern requires an integer occurrences"}
    if occurrences < 2:
        return {"ok": False, "error": "create_freecad_polar_pattern requires occurrences to be at least 2"}
    axis = str(args.get("axis") or "Z").strip().upper()
    if axis not in _PATTERN_AXES:
        return {"ok": False, "error": "create_freecad_polar_pattern requires axis to be one of X, Y, Z"}
    raw_angle = args.get("angle", 360.0)
    try:
        angle = float(raw_angle) if raw_angle is not None else 360.0
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_polar_pattern: angle must be numeric if given"}
    return engine.create_polar_pattern(
        features,
        occurrences,
        angle=angle,
        axis=axis,
        reversed_direction=bool(args.get("reversed_direction", False)),
    )


def _tool_create_freecad_linear_pattern(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    # One feature name or a list of them (all patterned together). Each has
    # already been redirected to its resolve_living_leaf by dispatch_tool_call's
    # _apply_topology_redirects, before this handler ever runs.
    features = pattern_feature_names(args.get("feature_name"))
    if isinstance(features, str):
        return {"ok": False, "error": f"create_freecad_linear_pattern: {features}"}
    unknown = [name for name in features if name not in _object_registry()]
    if unknown:
        return {
            "ok": False,
            "error": (
                f"unknown feature_name {', '.join(repr(n) for n in unknown)} — create it first with "
                "create_freecad_pad or create_freecad_pocket"
            ),
        }
    try:
        occurrences = int(args.get("occurrences"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_linear_pattern requires an integer occurrences"}
    if occurrences < 2:
        return {"ok": False, "error": "create_freecad_linear_pattern requires occurrences to be at least 2"}
    try:
        length = float(args.get("length"))
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_linear_pattern requires a numeric length"}
    direction = str(args.get("direction") or "X").strip().upper()
    if direction not in _PATTERN_AXES:
        return {"ok": False, "error": "create_freecad_linear_pattern requires direction to be one of X, Y, Z"}
    return engine.create_linear_pattern(
        features,
        occurrences,
        length,
        direction=direction,
        reversed_direction=bool(args.get("reversed_direction", False)),
    )


def _tool_create_freecad_sweep(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    profile_sketch = str(args.get("profile_sketch") or "").strip()
    if not profile_sketch:
        return {"ok": False, "error": "create_freecad_sweep requires profile_sketch"}
    path_sketch = str(args.get("path_sketch") or "").strip()
    if not path_sketch:
        return {"ok": False, "error": "create_freecad_sweep requires path_sketch"}
    # profile_sketch/path_sketch have already been redirected to their
    # resolve_living_leaf by dispatch_tool_call's _apply_topology_redirects,
    # before this handler ever runs — see that function's docstring.
    unknown = [n for n in (profile_sketch, path_sketch) if n not in _object_registry()]
    if unknown:
        return {
            "ok": False,
            "error": f"unknown sketch(es) {unknown} — create them first with create_freecad_sketch",
        }
    return engine.create_sweep(profile_sketch, path_sketch, frenet=bool(args.get("frenet", True)))


def _tool_create_freecad_loft(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    raw_sketches = args.get("cross_section_sketches")
    if not isinstance(raw_sketches, list):
        return {"ok": False, "error": "create_freecad_loft requires cross_section_sketches to be a list"}
    names = [str(s).strip() for s in raw_sketches if str(s).strip()]
    if len(names) < 2:
        return {"ok": False, "error": "create_freecad_loft requires at least 2 cross_section_sketches"}
    # Every entry has already been redirected to its own resolve_living_leaf
    # by dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — see that function's own create_freecad_loft-specific
    # list-handling branch (cross_section_sketches is list-valued, unlike
    # the single-string keys _TOPOLOGY_INPUT_ARG_KEYS normally handles; the
    # same special-casing perform_freecad_boolean's own "objects" list uses).
    unknown = [n for n in names if n not in _object_registry()]
    if unknown:
        return {
            "ok": False,
            "error": f"unknown sketch(es) {unknown} — create them first with create_freecad_sketch",
        }
    return engine.create_loft(
        names,
        ruled=bool(args.get("ruled", False)),
        closed=bool(args.get("closed", False)),
    )


def _tool_create_freecad_assembly(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    name = str(args.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "create_freecad_assembly requires a non-empty name"}
    return engine.create_assembly(name)


def _tool_add_parts_to_assembly(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    assembly_name = str(args.get("assembly_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "add_parts_to_assembly requires assembly_name"}
    raw_parts = args.get("part_names")
    if not isinstance(raw_parts, list):
        return {"ok": False, "error": "add_parts_to_assembly requires part_names to be a list"}
    names = [str(p).strip() for p in raw_parts if str(p).strip()]
    if not names:
        return {"ok": False, "error": "add_parts_to_assembly requires a non-empty part_names list"}
    # assembly_name has already been redirected to its own resolve_living_leaf
    # via the generic _TOPOLOGY_INPUT_ARG_KEYS single-key loop; every entry
    # in part_names has ALSO already been redirected to ITS OWN
    # resolve_living_leaf by dispatch_tool_call's _apply_topology_redirects,
    # before this handler ever runs — see that function's own
    # add_parts_to_assembly-specific list-handling branch (part_names is
    # list-valued, unlike the single-string keys _TOPOLOGY_INPUT_ARG_KEYS
    # normally handles; the same special-casing perform_freecad_boolean's
    # own "objects" list and create_freecad_loft's own
    # cross_section_sketches list already use).
    if assembly_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown assembly_name '{assembly_name}' — create it first with create_freecad_assembly",
        }
    unknown = [n for n in names if n not in _object_registry()]
    if unknown:
        return {
            "ok": False,
            "error": f"unknown part(s) {unknown} — create them first with a create_freecad_* tool",
        }
    return engine.add_parts_to_assembly(assembly_name, names)


def _tool_position_assembly_part(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    part_name = str(args.get("part_name") or "").strip()
    if not part_name:
        return {"ok": False, "error": "position_assembly_part requires part_name"}
    # part_name has already been redirected to its resolve_living_leaf by
    # dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — see that function's docstring.
    if part_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown part_name '{part_name}' — create it first with a create_freecad_* tool",
        }
    try:
        placement_x = float(args.get("placement_x", 0.0) or 0.0)
        placement_y = float(args.get("placement_y", 0.0) or 0.0)
        placement_z = float(args.get("placement_z", 0.0) or 0.0)
        yaw = float(args.get("yaw", 0.0) or 0.0)
        pitch = float(args.get("pitch", 0.0) or 0.0)
        roll = float(args.get("roll", 0.0) or 0.0)
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error": "position_assembly_part: placement_x/y/z and yaw/pitch/roll must all be numeric if given",
        }
    override_cardinal = bool(args.get("override_cardinal", False))
    try:
        yaw, pitch, roll = _snap_cardinal_rpy(yaw, pitch, roll, override_cardinal)
    except ValueError as exc:
        return {"ok": False, "error": f"position_assembly_part: {exc}"}
    return engine.position_assembly_part(
        part_name,
        placement_x=placement_x,
        placement_y=placement_y,
        placement_z=placement_z,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
    )


def _tool_apply_assembly_constraint(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    assembly_name = str(args.get("assembly_name") or "").strip()
    part1_name = str(args.get("part1_name") or "").strip()
    part2_name = str(args.get("part2_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "apply_assembly_constraint requires assembly_name"}
    if not part1_name or not part2_name:
        return {"ok": False, "error": "apply_assembly_constraint requires part1_name and part2_name"}
    if args.get("uv_tensor") is not None:
        # Hard gate: uv_tensor is a face-local (u, v) guess with no
        # guaranteed relationship to any world axis (verified: the same
        # world-space direction can map to u on one face and v on another),
        # and repeated real runs showed the orchestrator does not reliably
        # self-correct from a runtime hint alone even when told the exact
        # correct mapping — see engine.apply_assembly_constraint's own
        # world_fractions docstring. world_fractions covers the same 2
        # degrees of freedom (up to two world axes at once, e.g. a corner
        # as {"X": 0.0, "Y": 0.0}), so this doesn't remove any placement
        # capability, only the raw-(u, v) path to it from this ReAct
        # surface. engine.apply_assembly_constraint's own uv_tensor
        # parameter is untouched for non-LLM callers (tests, scripts) that
        # call it directly.
        return {
            "ok": False,
            "error": (
                'ConstraintError: uv_tensor is strictly forbidden. Use world_fractions '
                '(e.g. {"X": 0.9, "Y": 0.1}) to distribute geometry along global axes.'
            ),
        }
    # part1_name/part2_name have already been redirected to their
    # resolve_living_leaf by dispatch_tool_call's _apply_topology_redirects
    # (see _TOPOLOGY_INPUT_ARG_KEYS), before this handler ever runs — same
    # as position_assembly_part's own part_name above.
    for p_name in (part1_name, part2_name):
        if p_name not in _object_registry():
            return {
                "ok": False,
                "error": f"unknown part '{p_name}' — create it first with a create_freecad_* tool",
            }
    return engine.apply_assembly_constraint(
        assembly_name,
        part1_name,
        str(args.get("part1_element") or "").strip(),
        part2_name,
        str(args.get("part2_element") or "").strip(),
        str(args.get("constraint_type") or "").strip(),
        offset=args.get("offset", 0.0),
        world_fractions=args.get("world_fractions"),
    )


def _tool_anchor_assembly_root(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    assembly_name = str(args.get("assembly_name") or "").strip()
    part_name = str(args.get("part_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "anchor_assembly_root requires assembly_name"}
    if not part_name:
        return {"ok": False, "error": "anchor_assembly_root requires part_name"}
    # assembly_name/part_name have already been redirected to their
    # resolve_living_leaf by dispatch_tool_call's _apply_topology_redirects
    # (see its own anchor_assembly_root branch) — same as
    # apply_assembly_constraint's part1_name/part2_name above.
    if part_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown part_name '{part_name}' — create it first with a create_freecad_* tool",
        }
    return engine.anchor_assembly_root(assembly_name, part_name)


def _tool_define_kinematic_joint(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.tools.urdf_builder import ROOT_LINK_NAME

    assembly_name = str(args.get("assembly_name") or "").strip()
    child_link = str(args.get("child_link") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "define_kinematic_joint requires assembly_name"}
    if not child_link:
        return {"ok": False, "error": "define_kinematic_joint requires child_link"}
    parent_link = str(args.get("parent_link") or ROOT_LINK_NAME).strip() or ROOT_LINK_NAME
    # assembly_name/child_link/parent_link have already been redirected to
    # their resolve_living_leaf by dispatch_tool_call's
    # _apply_topology_redirects — same as every other assembly tool's own
    # name arguments above. parent_link is deliberately NOT validated
    # against _object_registry() when it's still the synthetic root
    # (ROOT_LINK_NAME) — that name was never created by any create_freecad_*
    # tool, it's the export's own synthetic world frame.
    if assembly_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown assembly_name '{assembly_name}' — create it first with create_freecad_assembly",
        }
    if child_link not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown child_link '{child_link}' — create it first with a create_freecad_* tool",
        }
    if parent_link != ROOT_LINK_NAME and parent_link not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown parent_link '{parent_link}' — create it first with a create_freecad_* tool",
        }
    limits = args.get("limits") or {}
    if not isinstance(limits, dict):
        return {"ok": False, "error": "define_kinematic_joint: limits must be an object if given"}
    result = engine.define_kinematic_joint(
        assembly_name,
        child_link,
        parent_link=parent_link,
        joint_type=str(args.get("joint_type") or "fixed").strip(),
        axis=args.get("axis") or (0.0, 0.0, 1.0),
        joint_name=args.get("joint_name"),
        limit_lower=limits.get("lower"),
        limit_upper=limits.get("upper"),
        limit_effort=limits.get("effort"),
        limit_velocity=limits.get("velocity"),
    )
    if isinstance(result, dict) and result.get("ok"):
        resolved_joint_name = str((result.get("dimensions") or {}).get("joint_name") or "").strip()
        if resolved_joint_name:
            # Evidence-Based Gate fix: a joint is never a top-level BRep
            # object create_freecad_*/perform_freecad_boolean would leave
            # in _object_registry() on its own — it's metadata on the
            # assembly's own custom property (see engine.py's own
            # docstring) — so without this, mark_task_completed's
            # grounding check rejects a model's entirely accurate
            # created_feature_names claim for the joint it just defined,
            # deadlocking against the Fail-Safe Plan Gate below with no
            # legal way to advance. Path points at the SAME session
            # document the joint's own JSON blob actually lives in — a
            # joint has no separate file of its own to point at.
            _object_registry()[resolved_joint_name] = str(result.get("path") or "")
            _record_kinematic_joint_node(resolved_joint_name, parent_link, child_link)
    return result


# FDM printing / assembly tolerance: a non-mated gap smaller than this is
# likely to fuse, bind, or not fit once printed.
_DEFAULT_MIN_SAFE_CLEARANCE_MM = 0.2


def _clearance_report(assembly_name: str, clearances: list[dict[str, Any]], min_safe_mm: float) -> dict[str, Any]:
    """Minimum-clearance summary over the assembly's NON-mated part pairs:
    pairs joined directly by apply_assembly_constraint or
    define_kinematic_joint (this session's record) are meant to touch, so
    they're left out. ``clearances`` are the engine's per-pair
    ``{"part_a", "part_b", "distance_mm"}`` (0.0 when touching/overlapping)."""
    asm = _assembly(assembly_name)
    joined = {frozenset((moved, ref)) for moved, ref in asm["mated"].items() if ref}
    joined |= {frozenset((child, parent)) for child, (parent, _type) in asm["joints"].items()}
    pairs = [
        {"part_a": c["part_a"], "part_b": c["part_b"], "clearance_mm": round(float(c["distance_mm"]), 4)}
        for c in clearances
        if frozenset((c["part_a"], c["part_b"])) not in joined
    ]
    closest = min(pairs, key=lambda p: p["clearance_mm"]) if pairs else None
    return {
        "min_clearance_mm": closest["clearance_mm"] if closest else None,
        "closest_non_mated_pair": closest,
        "clearance_warnings": [p for p in pairs if 0.0 < p["clearance_mm"] < min_safe_mm],
        "min_safe_clearance_mm": min_safe_mm,
    }


def _tool_validate_assembly_collisions(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    assembly_name = str(args.get("assembly_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "validate_assembly_collisions requires assembly_name"}
    raw_min_safe = args.get("min_safe_clearance_mm")
    try:
        min_safe_mm = _DEFAULT_MIN_SAFE_CLEARANCE_MM if raw_min_safe is None else float(raw_min_safe)
    except (TypeError, ValueError):
        min_safe_mm = -1.0
    if not 0.0 <= min_safe_mm < 1000.0:
        return {"ok": False, "error": "validate_assembly_collisions: min_safe_clearance_mm must be a number >= 0"}
    # assembly_name has already been redirected to its resolve_living_leaf
    # by dispatch_tool_call's _apply_topology_redirects — same as every
    # other assembly tool's own name argument above.
    if assembly_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown assembly_name '{assembly_name}' — create it first with create_freecad_assembly",
        }
    result = engine.validate_assembly_collisions(assembly_name)
    if result.get("ok"):
        result["collision_free"] = not result.get("has_collisions")
        result.update(_clearance_report(assembly_name, result.get("clearances") or [], min_safe_mm))
    return result


def _tool_export_assembly_to_urdf(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    assembly_name = str(args.get("assembly_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "export_assembly_to_urdf requires assembly_name"}
    # assembly_name has already been redirected to its resolve_living_leaf
    # by dispatch_tool_call's _apply_topology_redirects — same as every
    # other assembly tool's own name argument above.
    if assembly_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown assembly_name '{assembly_name}' — create it first with create_freecad_assembly",
        }
    export_directory = args.get("export_directory")
    density_kg_m3 = args.get("density_kg_m3")
    return engine.export_assembly_to_urdf(
        assembly_name,
        str(export_directory).strip() if export_directory else None,
        float(density_kg_m3) if density_kg_m3 is not None else None,
    )


def _tool_generate_assembly_bom(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    assembly_name = str(args.get("assembly_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "generate_assembly_bom requires assembly_name"}
    # Already redirected to its resolve_living_leaf, same as every other
    # assembly tool's assembly_name above. The material is validated by the
    # BOM exporter itself (behind the engine), which owns the material library.
    if assembly_name not in _object_registry():
        return {
            "ok": False,
            "error": f"unknown assembly_name '{assembly_name}' — create it first with create_freecad_assembly",
        }
    part_materials = args.get("part_materials") or {}
    if not isinstance(part_materials, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in part_materials.items()
    ):
        return {
            "ok": False,
            "error": "generate_assembly_bom: part_materials must map part names to material names, "
            'e.g. {"BasePlate": "Aluminum 6061"}',
        }
    return engine.generate_assembly_bom(
        assembly_name,
        str(args.get("material") or "PLA").strip(),
        {k.strip(): v.strip() for k, v in part_materials.items()} or None,
    )


_SIM_TARGET_PLATFORMS = frozenset({"isaac_sim", "gazebo", "ros2", "webots"})


def _tool_generate_simulation_wrapper(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    from dana.tools.sim_wrapper_generator import generate_simulation_wrapper

    assembly_name = str(args.get("assembly_name") or "").strip()
    if not assembly_name:
        return {"ok": False, "error": "generate_simulation_wrapper requires assembly_name"}
    target_platform = str(args.get("target_platform") or "").strip().lower()
    if target_platform not in _SIM_TARGET_PLATFORMS:
        return {
            "ok": False,
            "error": f"generate_simulation_wrapper: target_platform must be one of {sorted(_SIM_TARGET_PLATFORMS)}",
        }
    urdf_path = str(args.get("urdf_path") or "").strip()
    if not urdf_path:
        return {"ok": False, "error": "generate_simulation_wrapper requires urdf_path"}
    # assembly_name is a cosmetic label here (the output filename / robot
    # class name fallback), not a reference to a still-live session object —
    # urdf_path (validated inside generate_simulation_wrapper itself, same
    # hallucinated-path guard as generate_urdf_assembly's own mesh_path) is
    # the actual source of truth this tool loads from, so unlike every
    # other assembly_name argument above, this one deliberately does NOT go
    # through _object_registry()/resolve_living_leaf.
    output_path = args.get("output_path")
    return json.loads(
        generate_simulation_wrapper(
            assembly_name,
            target_platform,
            urdf_path,
            str(output_path).strip() if output_path else None,
        )
    )


def _tool_delete_freecad_object(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    """Phase 14: the loose-solid guard's cleanup path. Dispatch has already
    refused a solid something was built on and expanded ``object_names`` to
    its exclusive build history (``_exclusive_lineage``); a rebuild replays
    that recorded list as is."""
    target = str(args.get("object_name") or "").strip()
    names = [str(n) for n in args.get("object_names") or [target] if str(n).strip()]
    if not names:
        return {"ok": False, "error": "delete_freecad_object requires object_name"}
    result = engine.delete_objects(names)
    if not result.get("ok"):
        return result
    dag = get_topology_dag()
    gone = set(result.get("deleted") or names)
    for name in gone:
        _object_registry().pop(name, None)
        dag["nodes"].pop(name, None)
    dag["edges"][:] = [e for e in dag["edges"] if e["source"] not in gone and e["target"] not in gone]
    history = [n for n in names if n != target]
    return {
        "ok": True,
        "deleted": sorted(gone),
        "message": f"Deleted '{target}'" + (f" and its build history ({', '.join(history)})." if history else "."),
    }


def _tool_create_freecad_feature_on_face(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    object_name = str(args.get("object_name") or "").strip()
    if not object_name:
        return {"ok": False, "error": "create_freecad_feature_on_face requires object_name"}
    # object_name has already been redirected to its resolve_living_leaf by
    # dispatch_tool_call's _apply_topology_redirects, before this handler
    # ever runs — see that function's docstring.
    # RC3: with positions=[[u, v], ...] the single u, v are ignored, so they
    # are not required then (a live 14b run sent positions alone, correctly,
    # and was refused three cases running). They default to the first centre.
    positions = args.get("positions")
    first = positions[0] if isinstance(positions, list) and positions and isinstance(positions[0], list) else None
    u_arg = args.get("u") if args.get("u") is not None or first is None else first[0]
    v_arg = args.get("v") if args.get("v") is not None or first is None or len(first) < 2 else first[1]
    try:
        u = float(u_arg)
        v = float(v_arg)
        extent = float(args.get("extent"))
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error": "create_freecad_feature_on_face requires numeric extent, and u, v (or positions=[[u, v], ...])",
        }
    radius = args.get("radius")
    width = args.get("width")
    length = args.get("length")
    try:
        radius = float(radius) if radius is not None else None
        width = float(width) if width is not None else None
        length = float(length) if length is not None else None
    except (TypeError, ValueError):
        return {"ok": False, "error": "create_freecad_feature_on_face: radius/width/length must be numeric if given"}
    countersink = args.get("countersink_diameter")
    extra: dict[str, Any] = {}
    if countersink not in (None, "", 0):
        # A 90° countersink at the hole's mouth, so a model never has to
        # float a cone/cylinder on the face by hand (a live run left two
        # such cylinders sitting on a plate, uncut).
        try:
            countersink = float(countersink)
        except (TypeError, ValueError):
            return {"ok": False, "error": "create_freecad_feature_on_face: countersink_diameter must be a number"}
        if str(args.get("shape") or "").strip().lower() != "circle" or str(args.get("operation") or "").strip().lower() != "cut":
            return {"ok": False, "error": "create_freecad_feature_on_face: countersink_diameter applies only to shape='circle', operation='cut'"}
        # v1.1: RC4's local 7b sent a countersink without radius 29 times;
        # the old text called that a hole diameter of 0, so it kept changing
        # countersink_diameter instead of adding the missing field.
        if radius is None or radius <= 0:
            example = countersink if countersink > 4.4 else 8.4  # an M4 clearance hole's countersink
            return {
                "ok": False,
                "error": "create_freecad_feature_on_face: a countersunk hole needs a positive radius: radius is the "
                "through-hole's radius (mm) and is required; countersink_diameter is the cone's diameter at the face "
                f"and must be > 2 x radius. e.g. radius=2.2, countersink_diameter={example:g}",
            }
        if countersink <= 2 * radius:
            return {
                "ok": False,
                "error": f"create_freecad_feature_on_face: countersink_diameter ({countersink:g}) must be > 2 x radius "
                f"= {2 * radius:g} (the through-hole's diameter); radius is the through-hole's radius, "
                "countersink_diameter the cone's diameter at the face",
            }
        extra["countersink_diameter"] = countersink
    if args.get("positions") not in (None, "", []):
        extra["positions"] = args.get("positions")
    # RC4: origin='corner' measures u, v from the face's minimum corner; the
    # engine converts against the real face, so the model does no arithmetic.
    origin = str(args.get("origin") or "center").strip().lower()
    if origin not in ("center", "centre", "corner"):
        return {
            "ok": False,
            "error": f"create_freecad_feature_on_face: origin must be 'center' (u, v from the face centre, the "
            f"default) or 'corner' (u, v from the face's minimum corner), not {args.get('origin')!r}",
        }
    if origin == "corner":
        extra["origin"] = "corner"
    return engine.create_feature_on_face(
        object_name,
        str(args.get("face") or ""),
        str(args.get("shape") or ""),
        u,
        v,
        extent,
        str(args.get("operation") or ""),
        radius=radius,
        width=width,
        length=length,
        name=str(args.get("name")) if args.get("name") else None,
        **extra,
    )


_PATTERN_TYPES = frozenset({"linear", "grid", "circular"})


def _tool_batch_pattern_array(args: dict[str, Any], engine: Any, _cp: Any) -> dict[str, Any]:
    source_name = str(args.get("source_object") or "").strip()
    if not source_name:
        return {"ok": False, "error": "batch_pattern_array requires source_object"}
    source_path = _object_registry().get(source_name)
    if not source_path:
        return {
            "ok": False,
            "error": f"unknown source_object '{source_name}' — create it first with a create_freecad_* tool",
        }
    pattern_type = str(args.get("pattern_type") or "").strip().lower()
    if pattern_type not in _PATTERN_TYPES:
        return {"ok": False, "error": "batch_pattern_array requires pattern_type to be one of linear, grid, circular"}
    return engine.batch_pattern_array(
        source_path,
        pattern_type,
        source_object=source_name,
        count_x=int(args.get("count_x", 1)),
        count_y=int(args.get("count_y", 1)),
        spacing_x=args.get("spacing_x"),
        spacing_y=args.get("spacing_y"),
        count=int(args.get("count", 1)),
        radius=float(args.get("radius", 0.0)),
        name=str(args.get("name") or f"{source_name}Pattern"),
        center=args.get("center"),
    )


def _tool_insert_standard_part(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
    """Bypasses the engine/control_plane driver abstraction entirely —
    dana.plugins.freecad.standard_parts calls dana.plugins.freecad.engine's
    stateless script-runner directly (see standard_parts.py's module
    docstring for why), so this handler's job is just argument plumbing,
    same as _tool_query_engineering_standard's engine-free lookup below.
    """
    from dana.plugins.freecad.standard_parts import insert_standard_part

    part_type = str(args.get("part_type") or "").strip()
    if not part_type:
        return {"ok": False, "error": "insert_standard_part requires part_type"}
    length = args.get("length")
    return json.loads(
        insert_standard_part(
            part_type,
            specification=str(args.get("specification") or ""),
            name=str(args.get("name") or "").strip() or None,
            placement=_extract_placement(args),
            fastener_type=str(args.get("fastener_type") or ""),
            size=str(args.get("size") or ""),
            length=float(length) if length is not None else None,
        )
    )


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any], Any, Any], dict[str, Any]]] = {
    "create_freecad_box": _tool_create_box,
    "generate_urdf_assembly": _tool_generate_urdf_assembly,
    "generate_3d_from_image": _tool_generate_3d_from_image,
    "import_and_solidify_mesh": _tool_import_and_solidify_mesh,
    "query_geometry_properties": _tool_query_geometry_properties,
    "read_system_architecture": _tool_read_system_architecture,
    "create_freecad_cylinder": _tool_create_cylinder,
    "create_freecad_pyramid": _tool_create_freecad_pyramid,
    "create_freecad_star_prism": _tool_create_freecad_star_prism,
    "create_freecad_polygon": _tool_create_freecad_polygon,
    "create_freecad_extrusion": _tool_create_freecad_extrusion,
    "perform_freecad_boolean": _tool_perform_freecad_boolean,
    "perform_freecad_edge_operation": _tool_perform_freecad_edge_operation,
    "modify_freecad_parameter": _tool_modify_freecad_parameter,
    "get_freecad_bounding_box": _tool_get_freecad_bounding_box,
    "inspect_spatial_properties": _tool_inspect_spatial_properties,
    "query_topology": _tool_query_topology,
    "check_printability": _tool_check_printability,
    "analyze_bounding_box_collisions": _tool_analyze_bounding_box_collisions,
    "create_freecad_pipe": _tool_create_freecad_pipe,
    "create_freecad_helix": _tool_create_freecad_helix,
    "align_freecad_objects": _tool_align_freecad_objects,
    "create_assembly_mate": _tool_create_assembly_mate,
    "export_freecad_model": _tool_export_freecad_model,
    "generate_2d_blueprint": _tool_generate_2d_blueprint,
    "create_freecad_sketch_extrude": _tool_create_freecad_sketch_extrude,
    "create_freecad_sketch": _tool_create_freecad_sketch,
    "apply_sketch_constraint": _tool_apply_sketch_constraint,
    "create_freecad_pad": _tool_create_freecad_pad,
    "create_freecad_pocket": _tool_create_freecad_pocket,
    "create_freecad_polar_pattern": _tool_create_freecad_polar_pattern,
    "create_freecad_linear_pattern": _tool_create_freecad_linear_pattern,
    "create_freecad_sweep": _tool_create_freecad_sweep,
    "create_freecad_loft": _tool_create_freecad_loft,
    "create_freecad_assembly": _tool_create_freecad_assembly,
    "add_parts_to_assembly": _tool_add_parts_to_assembly,
    "position_assembly_part": _tool_position_assembly_part,
    "apply_assembly_constraint": _tool_apply_assembly_constraint,
    "anchor_assembly_root": _tool_anchor_assembly_root,
    "define_kinematic_joint": _tool_define_kinematic_joint,
    "validate_assembly_collisions": _tool_validate_assembly_collisions,
    "export_assembly_to_urdf": _tool_export_assembly_to_urdf,
    "generate_assembly_bom": _tool_generate_assembly_bom,
    "generate_simulation_wrapper": _tool_generate_simulation_wrapper,
    "create_freecad_feature_on_face": _tool_create_freecad_feature_on_face,
    "delete_freecad_object": _tool_delete_freecad_object,
    "batch_pattern_array": _tool_batch_pattern_array,
    "insert_standard_part": _tool_insert_standard_part,
    "resync_workspace": _tool_resync_workspace,
    "get_active_display": _tool_get_active_display,
    "prevent_focus_steal": _tool_prevent_focus_steal,
    "system_state": _tool_system_state,
    "check_plugin_registry": _tool_check_plugin_registry,
    "load_capability": _tool_load_capability,
    "unload_capability": _tool_unload_capability,
    "search_tool_catalog": _tool_search_tool_catalog,
    "load_specific_tool": _tool_load_specific_tool,
    "update_core_memory": _tool_update_core_memory,
    "create_plan": _tool_create_plan,
    "mark_task_completed": _tool_mark_task_completed,
    "insert_task": _tool_insert_task,
    "cancel_pending_task": _tool_cancel_pending_task,
    "cancel_active_task": _tool_cancel_active_task,
    "compile_plan_as_skill": _tool_compile_plan_as_skill,
    "save_new_skill": _tool_save_new_skill,
    "read_skill_source": _tool_read_skill_source,
    "delete_skill": _tool_delete_skill,
    "list_directory": _tool_list_directory,
    "read_file": _tool_read_file,
    "write_file": _tool_write_file,
    "edit_file": _tool_edit_file,
    "search_files": _tool_search_files,
    "run_python_script": _tool_run_python_script,
    "execute_terminal_command": _tool_execute_terminal_command,
    "start_background_service": _tool_start_background_service,
    "stop_background_service": _tool_stop_background_service,
    "list_background_services": _tool_list_background_services,
    "search_web": _tool_search_web,
    "dispatch_to_printer": _tool_dispatch_to_printer,
    "pause_print": _tool_pause_print,
    "emergency_stop": _tool_emergency_stop,
    "slice_stl_to_gcode": _tool_slice_stl_to_gcode,
    "read_webpage": _tool_read_webpage,
    "analyze_workspace_image": _tool_analyze_workspace_image,
    "analyze_reference_design": _tool_analyze_reference_design,
    SKETCH_BUILD_TOOL_ID: _tool_build_part_from_sketch,
    "analyze_desktop_screen": _tool_analyze_desktop_screen,
    "query_engineering_standard": _tool_query_engineering_standard,
    "take_canvas_screenshot": _tool_take_canvas_screenshot,
    PARAMETER_EDIT_TOOL_ID: _tool_update_cad_parameters,
    "execute_vision_analysis": _tool_execute_vision_analysis,
    "manipulate_camera": _tool_manipulate_camera,
}

# Snapshot of every hard-wired, native tool id — taken BEFORE any
# refresh_user_skills()/refresh_plugin_tools() call ever runs (both happen
# at the bottom of this module, at import time). This is the authoritative
# "never let a dynamically-loaded tool overwrite this" set:
# dana/plugins/freecad/manifest.json is a real, pre-existing example — a
# LEGACY manifest from before this dispatch table existed, declaring its
# own create_box/create_cylinder/... under the SAME tool ids as the
# hardcoded handlers above but with a different calling convention. It was
# harmless before refresh_plugin_tools() existed (dana.plugins.plugin_manager's
# discovery was introspection-only — see plugin_registry_view), but without
# this guard, refresh_plugin_tools() would silently clobber the correct,
# tested handlers with that legacy manifest's incompatible ones the moment
# generic plugin dispatch was wired up.
_NATIVE_TOOL_IDS: frozenset[str] = frozenset(TOOL_HANDLERS)

# Tool ids currently backed by a loaded user skill (dana.core.skill_loader)
# — mutated in place by refresh_user_skills() below as skills are
# added/removed. Checked unconditionally FIRST in is_mutating_tool, ahead
# of any tools.json/manifest read_only lookup, since a skill is real,
# unsandboxed Python running in-process regardless of what it declares.
_USER_SKILL_TOOL_IDS: set[str] = set()

# Generic manifest.json plugin dispatch (dana.plugins.plugin_manager) — the
# counterpart to _USER_SKILL_TOOL_IDS/_USER_SKILL_SCHEMAS above, but for
# file-based (not agent-authored) plugins. Populated by refresh_plugin_tools()
# below, called once at import time (bottom of this module): a new plugin
# folder needs ZERO edits here to become dispatchable, capability-routed,
# and schema-visible — see refresh_plugin_tools's own docstring.
_PLUGIN_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {}
_PLUGIN_MUTATING_TOOL_IDS: set[str] = set()


def _native_tool_spec(tool_id: str) -> ToolSpec | None:
    """``tool_id``'s own registered ``ToolSpec`` (tools.json-backed) — the
    fail-closed source of truth ``is_mutating_tool`` defers to for every
    tool that isn't a user skill or a manifest.json plugin tool. Lazily
    loads/reuses the SAME registry cache ``_llm_tools_schema_cached``
    already maintains, so this never re-parses tools.json on every dispatch.
    """
    global _llm_tool_registry_cache
    if _llm_tool_registry_cache is None:
        _llm_tool_registry_cache = load_tool_registry()
    return _llm_tool_registry_cache.get(tool_id)


def is_mutating_tool(tool_id: str) -> bool:
    """Fail-closed HITL gate — replaces a former hardcoded ``MUTATING_TOOLS``
    allow-list (a native tool a developer forgot to add there dispatched
    with NO human approval, silently). There is no allow-list anymore: HITL
    requirement is derived directly from each tool's own registered schema,
    and anything that doesn't explicitly clear itself is gated by default.

    - Every loaded user skill is unconditionally mutation-gated (see
      dana.core.skill_loader's module docstring — real, unsandboxed Python
      running in-process; HITL approval is the actual safety boundary, not
      sandboxing the interpreter) regardless of anything it declares.
    - A manifest.json plugin tool is gated unless its own manifest
      explicitly opted out (``"read_only": true`` — see
      ``refresh_plugin_tools``/``_PLUGIN_MUTATING_TOOL_IDS``, already
      fail-closed the same direction as this function).
    - Every other REGISTERED tool (tools.json, native or not) is gated
      unless ITS OWN ``ToolSpec.read_only`` is explicitly ``True`` — a new
      native handler nobody annotated defaults to requiring approval, not
      to silently dispatching.
    - A tool_id that isn't registered ANYWHERE (not in ``TOOL_HANDLERS`` at
      all — e.g. a deleted skill, or a hallucinated/typo'd id) is NOT
      gated: ``dispatch_tool_call`` rejects it outright as an unknown
      tool_id before anything can run, so there is nothing here that
      needs — or benefits from — a human approval prompt.
    """
    if tool_id in _USER_SKILL_TOOL_IDS:
        return True
    if tool_id in _PLUGIN_TOOL_SCHEMAS:
        return tool_id in _PLUGIN_MUTATING_TOOL_IDS
    if tool_id not in TOOL_HANDLERS:
        return False
    spec = _native_tool_spec(tool_id)
    if spec is None:
        return True  # dispatchable, but with NO registered schema at all -- fail closed
    return not spec.read_only


def describe_tool_call(call: ToolCall) -> str:
    if call.tool_id == "generate_3d_from_image":
        image_path = call.arguments.get("image_path", "an image")
        return (
            f"Send {image_path} to a free third-party Hugging Face Space (TripoSR, "
            "with CRM/zero123plus as fallbacks) to reconstruct it into a 3D mesh."
        )
    if call.tool_id == "import_and_solidify_mesh":
        mesh_path = call.arguments.get("mesh_path", "?")
        object_name = call.arguments.get("object_name", "?")
        return f"Import mesh '{mesh_path}' and solidify it as `{object_name}` in FreeCAD."
    if call.tool_id == "create_freecad_box":
        length = call.arguments.get("length", 40)
        width = call.arguments.get("width", 25)
        height = call.arguments.get("height", 15)
        return f"Create a {length}x{width}x{height}mm box in FreeCAD."
    if call.tool_id == "create_freecad_cylinder":
        radius = call.arguments.get("radius", 10)
        height = call.arguments.get("height", 30)
        return f"Create a cylinder (radius {radius}mm, height {height}mm) in FreeCAD."
    if call.tool_id == "create_freecad_extrusion":
        height = call.arguments.get("height", 25)
        if call.arguments.get("profile_points"):
            return f"Extrude the given 2D profile by {height}mm in FreeCAD."
        return (
            f"Extrude a default {2 * _EXTRUSION_DEFAULT_HALF_WIDTH:g}x"
            f"{2 * _EXTRUSION_DEFAULT_HALF_WIDTH:g}mm footprint at the selected point by {height}mm "
            "(approximate — exact face bounds aren't available from a single click)."
        )
    if call.tool_id == "create_freecad_pyramid":
        length = call.arguments.get("length", 40)
        width = call.arguments.get("width", 40)
        height = call.arguments.get("height", 60)
        return f"Create a sharp-edged {length}x{width}mm base pyramid, height {height}mm, in FreeCAD."
    if call.tool_id == "create_freecad_star_prism":
        points = call.arguments.get("points", 5)
        outer = call.arguments.get("outer_radius", 50)
        inner = call.arguments.get("inner_radius", 20)
        height = call.arguments.get("height", 10)
        return (
            f"Create a sharp-edged {points}-point star prism (outer radius {outer}mm, "
            f"inner radius {inner}mm, thickness {height}mm) in FreeCAD."
        )
    if call.tool_id == "create_freecad_polygon":
        sides = call.arguments.get("sides", 6)
        radius = call.arguments.get("radius", 50)
        height = call.arguments.get("height", 10)
        return f"Create a regular {sides}-sided polygon (radius {radius}mm, thickness {height}mm) in FreeCAD."
    if call.tool_id == "perform_freecad_boolean":
        operation = str(call.arguments.get("operation") or "?")
        base = call.arguments.get("base_object", "?")
        tool = call.arguments.get("tool_object", "?")
        verbs = {"cut": f"Cut `{tool}` out of `{base}`", "union": f"Fuse `{base}` and `{tool}` together",
                 "intersect": f"Keep only the overlap of `{base}` and `{tool}`"}
        return f"{verbs.get(operation, f'Combine {base} and {tool}')} in FreeCAD."
    if call.tool_id == "perform_freecad_edge_operation":
        operation = str(call.arguments.get("operation") or "?")
        target = call.arguments.get("target_object", "?")
        value = call.arguments.get("value", "?")
        verb = "Fillet" if operation == "fillet" else "Chamfer"
        scope = "the selected face's edges of" if call.arguments.get("face_centroid") else "every edge of"
        return f"{verb} {scope} `{target}` by {value}mm in FreeCAD."
    if call.tool_id == "modify_freecad_parameter":
        target = call.arguments.get("target_object", "?")
        param = call.arguments.get("parameter_name", "?")
        value = call.arguments.get("new_value", "?")
        if str(param).lower() in _VECTOR_PARAMETER_NAMES:
            return f"Move `{target}` to {value} in FreeCAD."
        return f"Set `{target}`.{param} = {value}mm in FreeCAD."
    if call.tool_id == "get_freecad_bounding_box":
        target = call.arguments.get("target_object", "?")
        return f"Read the bounding box of `{target}` in FreeCAD."
    if call.tool_id == "inspect_spatial_properties":
        target = call.arguments.get("target_object", "?")
        return f"Inspect volume/area/validity/topology of `{target}` in FreeCAD."
    if call.tool_id == "query_topology":
        target = call.arguments.get("part_name", "?")
        return f"Query per-face topology (area/normal/centroid) of `{target}` in FreeCAD."
    if call.tool_id == "analyze_bounding_box_collisions":
        a = call.arguments.get("object_a", "?")
        b = call.arguments.get("object_b", "?")
        return f"Check whether `{a}` and `{b}`'s bounding boxes overlap."
    if call.tool_id == "create_freecad_pipe":
        radius = call.arguments.get("pipe_radius", "?")
        path_type = call.arguments.get("path_type", "?")
        value = call.arguments.get("length_or_angle", "?")
        if path_type == "arc":
            return f"Create a curved pipe (radius {radius}mm) bending {value} degrees in FreeCAD."
        return f"Create a straight pipe (radius {radius}mm, length {value}mm) in FreeCAD."
    if call.tool_id == "create_freecad_helix":
        coil_radius = call.arguments.get("coil_radius", "?")
        pitch = call.arguments.get("pitch", "?")
        height = call.arguments.get("height", "?")
        pipe_radius = call.arguments.get("pipe_radius", "?")
        return (
            f"Create a helical coil (coil radius {coil_radius}mm, pitch {pitch}mm, height {height}mm, "
            f"tube radius {pipe_radius}mm) in FreeCAD."
        )
    if call.tool_id == "align_freecad_objects":
        source = call.arguments.get("source_object", "?")
        target = call.arguments.get("target_object", "?")
        alignment = call.arguments.get("alignment_type", "?")
        return f"Snap `{source}` to `{target}` ({alignment}) in FreeCAD."
    if call.tool_id == "create_assembly_mate":
        fixed = call.arguments.get("fixed_obj", "?")
        moving = call.arguments.get("moving_obj", "?")
        mate = call.arguments.get("mate_type", "?")
        return f"Mate `{moving}` to `{fixed}` ({mate}) in FreeCAD."
    if call.tool_id == "export_freecad_model":
        targets = call.arguments.get("target_objects", [])
        fmt = str(call.arguments.get("format") or "?").upper()
        filename = call.arguments.get("filename", "?")
        joined = ", ".join(str(t) for t in targets) if isinstance(targets, list) else str(targets)
        return f"Export {joined} as {fmt} named `{filename}`."
    if call.tool_id == "generate_2d_blueprint":
        target = call.arguments.get("object_name", "?")
        views = call.arguments.get("views") or list(_DEFAULT_BLUEPRINT_VIEWS)
        joined = ", ".join(str(v) for v in views)
        return f"Generate a 2D blueprint PDF of `{target}` ({joined})."
    if call.tool_id == "create_freecad_sketch_extrude":
        height = call.arguments.get("height", "?")
        plane = str(call.arguments.get("plane") or "XY").upper()
        segment_count = len(call.arguments.get("segments") or [])
        return f"Sketch a {segment_count}-segment profile on the {plane} plane and extrude it {height}mm in FreeCAD."
    if call.tool_id == "create_freecad_feature_on_face":
        target = call.arguments.get("object_name", "?")
        face = str(call.arguments.get("face") or "?")
        shape = str(call.arguments.get("shape") or "?")
        op = "Cut" if call.arguments.get("operation") == "cut" else "Add"
        return f"{op} a {shape} on the {face} face of `{target}` in FreeCAD."
    if call.tool_id == "batch_pattern_array":
        source = call.arguments.get("source_object", "?")
        pattern = str(call.arguments.get("pattern_type") or "?")
        if pattern == "grid":
            count = int(call.arguments.get("count_x", 1)) * int(call.arguments.get("count_y", 1))
        elif pattern == "circular":
            count = call.arguments.get("count", "?")
        else:
            count = call.arguments.get("count_x", "?")
        return f"Create a {pattern} pattern of `{source}` ({count} total copies) in FreeCAD."
    if call.tool_id == "insert_standard_part":
        part_type = call.arguments.get("part_type", "?")
        if part_type == "fastener":
            spec = f"{call.arguments.get('fastener_type', '?')} {call.arguments.get('size', '?')}x{call.arguments.get('length', '?')}"
        else:
            spec = call.arguments.get("specification")
        suffix = f" ({spec})" if spec else ""
        return f"Insert a standard `{part_type}`{suffix} in FreeCAD."
    if call.tool_id == "resync_workspace":
        return "Reposition managed FreeCAD windows onto their target monitor."
    if call.tool_id == "prevent_focus_steal":
        return "Read the foreground window without changing OS focus."
    if call.tool_id == "query_engineering_standard":
        return f"Look up the engineering standard dimensions for '{call.arguments.get('query', '?')}'."
    if call.tool_id == "take_canvas_screenshot":
        return "Capture and visually inspect the current 3D viewport."
    if call.tool_id == "analyze_desktop_screen":
        query = call.arguments.get("query", "?")
        return f"Capture your ACTUAL DESKTOP screen (primary monitor) and ask a vision model: \"{query}\"."
    if call.tool_id == "save_new_skill":
        name = call.arguments.get("skill_name", "?")
        return f"Save and permanently load a new skill named `{name}` (writes skills/{name}.py)."
    if call.tool_id == "delete_skill":
        name = call.arguments.get("skill_name", "?")
        return f"Delete the skill `{name}` (removes skills/{name}.py and unloads it)."
    if call.tool_id == "edit_file":
        path = call.arguments.get("path", "?")
        return f"Apply a surgical search-and-replace edit to `{path}`."
    if call.tool_id == "execute_terminal_command":
        command = call.arguments.get("command", "?")
        working_dir = call.arguments.get("working_dir") or "."
        return f"Run shell command `{command}` in `{working_dir}`."
    if call.tool_id == "start_background_service":
        command = call.arguments.get("command", "?")
        alias = call.arguments.get("alias", "?")
        working_dir = call.arguments.get("working_dir") or "."
        return f"Start background service `{alias}` (`{command}` in `{working_dir}`) — runs until stopped."
    if call.tool_id == "stop_background_service":
        alias = call.arguments.get("alias", "?")
        return f"Stop the background service `{alias}` (kills its entire process tree)."
    if call.tool_id == "slice_stl_to_gcode":
        stl = call.arguments.get("stl_filepath", "?")
        profile = call.arguments.get("printer_profile") or "mk4_default"
        return f"Slice `{stl}` into G-code with the PrusaSlicer profile `{profile}` (writes a .gcode file next to it)."
    if call.tool_id == "dispatch_to_printer":
        gcode = call.arguments.get("gcode_filepath", "?")
        printer = call.arguments.get("printer_ip", "?")
        return (
            f"START A PHYSICAL PRINT: upload `{gcode}` to the printer at `{printer}` and begin printing. "
            "Only approve if the build plate is clear and someone can attend the printer."
        )
    if call.tool_id == "pause_print":
        return f"Pause the print on the printer at `{call.arguments.get('printer_ip', '?')}`."
    if call.tool_id == "emergency_stop":
        return f"EMERGENCY STOP the printer at `{call.arguments.get('printer_ip', '?')}` (job lost, needs FIRMWARE_RESTART)."
    return f"Run `{call.tool_id}`."


# Preset camera poses for "look at it from the top/front/side" phrasing —
# distances are tuned for the ~40-100mm primitives create_freecad_* produces.
# The LLM proposes a preset NAME (see manipulate_camera's tools.json schema);
# this is where that name still gets turned into an actual position/target,
# exactly as the old regex parser did.
_CAMERA_PRESETS: dict[str, tuple[float, float, float]] = {
    "top": (0, 200, 0.001),
    "front": (0, 0, 200),
    "side": (200, 0, 0),
    "iso": (120, 120, 120),
}

# Cheap deterministic backstop, not a parser: local 7B tool-calling models
# don't reliably copy multi-decimal floats verbatim into JSON arguments, so
# if the LLM omits target_position/target_normal but the user clearly meant
# the active selection ("this"/"here"/...), inject it ourselves rather than
# silently losing the anchor point.
_SELECTION_REFERENCE_PATTERN = re.compile(r"\b(this|here|that spot|selected)\b", re.I)

# Tools exposed to the LLM for function-calling — a subset of tools.json's
# full registry (which also serves dana.tools.broker's regex/alias router
# for the legacy desktop agent; that router is untouched by this module).
#
# Split into a always-on "core" set (general-assistant capabilities — status
# introspection, visual inspection — that make sense with no plugin active
# at all) and a per-plugin set unlocked only while that plugin is active in
# the frontend (dana.api.server's session["active_plugins"], populated from
# the "update_context" websocket message). This is capability routing: a
# plain-chat session's LLM turn never even sees FreeCAD's 24 tools, so it
# can't hallucinate calling one, and doesn't burn tokens on their schemas.
_CORE_TOOL_IDS = frozenset(
    {
        "take_canvas_screenshot",  # "core capabilities like visual inspection stay global" — even
        "system_state",  # though the canvas it screenshots is the CAD plugin's own viewport,
        "check_plugin_registry",  # keeping this global matches the task's explicit instruction.
        "read_system_architecture",  # self-description (docs/architecture.md + tool schema
        # summary) — same "core capability with no plugin active at all" reasoning as
        # check_plugin_registry directly above; complements it rather than duplicating it.
        "load_capability",  # autonomous semantic routing — see below; always available so the
        # agent can retrieve a domain it wasn't handed, without needing a frontend plugin for it.
        "unload_capability",  # its explicit release valve — always available for the same reason,
        # so the agent can drop a domain it's done with without waiting out the decay clock.
        "search_tool_catalog",  # Lazy Loading, Layer 3 — discovery half; always available so the
        # agent can find a tool outside load_capability's fixed domain list without ever stalling.
        "load_specific_tool",  # Lazy Loading, Layer 3 — fetch half; always available for the same
        # reason, and it's the only way a tool found via search_tool_catalog becomes callable.
        "update_core_memory",  # persistent Core Memory — see dana.plugins.memory.core_memory;
        # always available so the agent can save a durable note in ANY session, plugin or not.
        "save_new_skill",  # Autonomous Skill Acquisition — see dana.core.skill_loader;
        # always available so the agent can permanently teach itself a new tool in ANY session.
        "delete_skill",  # same reasoning — always available so a previously-taught skill can
        # be removed in ANY session, not just one with "user_skills" active.
        "read_skill_source",  # read-only debugging companion to save_new_skill/delete_skill —
        # see _SKILL_DEBUGGING_SECTION in the system prompt above.
        "create_plan",  # Task Planner / Executive Function — see dana.plugins.planning.task_board;
        # always available so a long-horizon goal can be broken down in ANY session, plugin or not.
        "mark_task_completed",  # same reasoning — updating progress on the current plan must
        # never be gated behind a specific plugin being active.
        "insert_task",  # Dynamic FSM Replanning — the legal way to fix a plan that turns out
        # to be missing a step, deliberately reachable from inside EXECUTING (not just PLANNING)
        # so hard_restrict_to's own hard tool-schema lock doesn't force the model to smuggle the
        # missing work into an unrelated task's window instead. See its own handler docstring.
        "cancel_pending_task",  # same reasoning/reachability as insert_task — the legal way to
        # drop a task that turns out to be unnecessary, without touching any OTHER task's record.
        "cancel_active_task",  # FSM Recovery — same reasoning/reachability, but for the task
        # CURRENTLY active rather than a not-yet-started one; cancel_pending_task structurally
        # cannot reach it (see that tool's own hard rejection of "active"), so without this a
        # wrongly-scheduled active task had no legal way off the plan at all.
        "compile_plan_as_skill",  # Composite Skill Compiler — see
        # dana.plugins.freecad.skill_compiler; always available for the same "not gated behind
        # a specific plugin" reasoning as create_plan/save_new_skill, which this composes.
    }
)

# Core tools that only act on an EXISTING, unfinished plan. Before a plan
# exists (PLANNING) and once it is done they can only fail, so neither
# allow-list offers them; together they were ~880 tokens of every planning
# turn's schema. compile_plan_as_skill needs a finished plan, so it is
# left out of PLANNING only.
_ACTIVE_PLAN_TOOL_IDS = frozenset({"insert_task", "mark_task_completed", "cancel_pending_task", "cancel_active_task"})
_PLANNING_EXCLUDED_TOOL_IDS = _ACTIVE_PLAN_TOOL_IDS | {"compile_plan_as_skill"}

# Read-only checks and deliverables still worth offering after a plan is
# done (the wrap-up turn), budget permitting. Anything else is one
# load_specific_tool away.
_POST_PLAN_TOOL_IDS = frozenset(
    {
        "query_topology",
        "validate_assembly_collisions",
        "generate_assembly_bom",
        "generate_2d_blueprint",
        "check_printability",
    }
)

# What every capped CAD phase below keeps whatever the budget says:
# discovery (so any tool is one load_specific_tool away) and managing the
# plan. ~760 tokens; everything else competes by relevance for the rest of
# _TOOL_TOKEN_BUDGET.
_PLAN_CORE_TOOL_IDS = frozenset(
    {
        "search_tool_catalog",
        "load_specific_tool",
        "check_plugin_registry",
        "mark_task_completed",
        "insert_task",
        "cancel_pending_task",
        "cancel_active_task",
    }
)

# EXECUTING a tool-mapped task never loses these to the budget: finishing
# the task, and tool discovery.
_EXECUTING_MUST_KEEP_TOOL_IDS = frozenset({"search_tool_catalog", "load_specific_tool", "mark_task_completed"})

# VALIDATING (a task parked for a manual mark_task_completed): checks,
# screenshots and exports, budget permitting.
_VALIDATION_TOOL_IDS = _POST_PLAN_TOOL_IDS | {
    "take_canvas_screenshot",
    "export_freecad_model",
    "export_assembly_to_urdf",
}

_FREECAD_TOOL_IDS = frozenset(
    {
        "delete_freecad_object",
        "update_cad_parameters",
        "create_freecad_box",
        "create_freecad_cylinder",
        "create_freecad_extrusion",
        "create_freecad_pyramid",
        "create_freecad_star_prism",
        "create_freecad_polygon",
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "modify_freecad_parameter",
        "get_freecad_bounding_box",
        "inspect_spatial_properties",
        "query_topology",
        "check_printability",
        "analyze_bounding_box_collisions",
        "create_freecad_pipe",
        "create_freecad_helix",
        "align_freecad_objects",
        "create_assembly_mate",
        "export_freecad_model",
        "generate_2d_blueprint",
        "create_freecad_sketch_extrude",
        "create_freecad_sketch",
        "apply_sketch_constraint",
        "create_freecad_pad",
        "create_freecad_pocket",
        "create_freecad_polar_pattern",
        "create_freecad_linear_pattern",
        "create_freecad_sweep",
        "create_freecad_loft",
        "create_freecad_assembly",
        "add_parts_to_assembly",
        "position_assembly_part",
        "apply_assembly_constraint",
        "anchor_assembly_root",
        "define_kinematic_joint",
        "validate_assembly_collisions",
        "export_assembly_to_urdf",
        "generate_assembly_bom",
        "generate_simulation_wrapper",
        "create_freecad_feature_on_face",
        "batch_pattern_array",
        "insert_standard_part",
        "manipulate_camera",
        "resync_workspace",
        "get_active_display",
        "prevent_focus_steal",
        "query_engineering_standard",
        "generate_urdf_assembly",  # Phase 2 Robotics: assembles create_freecad_*-generated
        # .stl parts into a kinematic URDF — same "freecad"/"freecad_full" domain as the
        # CAD primitives it consumes, not a separate "robotics" domain (which would need
        # its own load_capability/frontend wiring nothing currently activates).
        "query_geometry_properties",  # Spatial Awareness — the precise-joint-origin
        # companion to generate_urdf_assembly above; same domain for the same reason.
        "generate_3d_from_image",  # Image-to-3D via free Hugging Face Spaces
        # (dana.tools.image_to_3d) — its output feeds the same CAD pipeline
        # (inspect/export/assemble) create_freecad_*'s own output does, so
        # same domain rather than a separate one nothing currently activates.
        "import_and_solidify_mesh",  # Mesh-to-solid bridge (dana.plugins.freecad
        # .mesh_ops) — the mandatory next step for a generate_3d_from_image
        # result before any perform_freecad_*/create_assembly_mate call can
        # touch it; same domain as both.
    }
)

# Trimmed default shared by BOTH the agent's own autonomous
# `load_capability` call (via _tool_load_capability's "freecad" ->
# "freecad_essential" redirect above) and the frontend's CAD-tab activation
# (dana.api.server._PLUGIN_ID_TO_CAPABILITY maps "cad" -> "freecad_essential"
# directly). The raw "freecad" domain name still exists and still resolves
# to the full _FREECAD_TOOL_IDS set below — for whichever caller passes it
# explicitly, or for "freecad_full"'s own definition — it's just no longer
# what either normal activation path reaches by default. Root cause of the
# parse-0/parse-1 failure this addresses: sending all 24 FreeCAD tool
# schemas (~30KB / ~6.8-6.9k tokens serialized, confirmed by direct probe
# against Groq) as `tools=` on the VERY NEXT turn after load_capability
# reliably blows a free/on-demand-tier Groq model's tokens-per-minute
# ceiling (observed live: HTTP 429 "Rate limit reached ... tokens per
# minute (TPM): Limit 8000, Used 6895, Requested 6842" on
# openai/gpt-oss-120b) — a 400 "too many tools" was the original
# hypothesis, but the actual failure is TPM exhaustion; cutting the
# schema payload is still the correct fix either way. These 9 cover the
# overwhelming majority of "make me a basic part" requests (box/cylinder,
# one boolean op, one edge op, a parameter tweak, a bounding-box check,
# export, standard hardware, an AI-generated-mesh-to-solid bridge) without
# the model ever seeing the heavier/rarer schemas (patterns, assembly
# mates, blueprints, camera control). The agent can still reach the full
# set any time a task genuinely needs it by calling load_capability again
# with domain="freecad_full".
_FREECAD_ESSENTIAL_TOOL_IDS = frozenset(
    {
        "delete_freecad_object",
        "update_cad_parameters",
        "create_freecad_box",
        "create_freecad_cylinder",
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "modify_freecad_parameter",
        "get_freecad_bounding_box",
        "export_freecad_model",
        "create_freecad_helix",  # a live E2E run building an explicitly helical-coil
        # request escalated to load_capability(domain="freecad_full") to reach this
        # tool at all -- unlocking the full ~31-tool/~13.4KB schema in one jump (vs.
        # ~0.6KB to add just this one tool here) preceded that same turn's local
        # model producing an empty/invalid completion. Not proven causal, but cheap
        # enough (+69 est. tokens) to just remove the incentive to escalate for
        # this specific, common "wound coil/spring" shape.
        "insert_standard_part",  # frequently needed for basic hardware (bolts/nuts/
        # bearings/fasteners) and previously essential-only via a load_capability
        # ("freecad_full") hunt — the agent would spend several turns trying to reach it
        # (or give up) before ever calling it. Its own tools.json description already
        # says "Always prefer this over hand-modeling a named standard part," so it
        # needs to be reachable from turn one, same as the other essential primitives.
        "import_and_solidify_mesh",  # Mesh-to-solid bridge (dana.plugins.freecad
        # .mesh_ops) — the mandatory next step for a generate_3d_from_image result
        # before any perform_freecad_*/create_assembly_mate call can touch it.
        # Previously freecad_full-only: a live E2E run asked to solidify+union an
        # AI-generated mesh never found it (load_capability("freecad") redirects to
        # this essential set, and search_tool_catalog's old embedding-only search
        # failed to surface it), so the agent fabricated a "fused result" bounding
        # box without ever calling this tool or perform_freecad_boolean. Same
        # "reachable from turn one" reasoning as insert_standard_part above.
        "create_freecad_sketch",  # Sketcher/PartDesign primitives — a live LiDAR-
        "create_freecad_pad",  # mounting-assembly run named "sketch"/"pad"/"pocket"/
        "create_freecad_pocket",  # "sweep"/"assembly" in its own first message
        "create_freecad_polar_pattern",  # (_looks_cad_related's own keyword set,
        "create_freecad_sweep",  # dana.api.server), correctly pre-seeding
        "create_freecad_assembly",  # "freecad_essential" turn one — but this whole
        # PartDesign/Sketcher family was previously freecad_full-only, so the agent
        # still burned two search_tool_catalog calls + a load_specific_tool call
        # before its first real geometry call every time (confirmed live,
        # dana_runtime.log session ddb8d29a-...). Grouped as one family, same
        # "reachable from turn one" reasoning as insert_standard_part/
        # import_and_solidify_mesh above — these six are exactly the tools that
        # keyword set actually implies, not the solid-primitive tools already here.
        #
        # Assembly/kinematics/robotics-export family — the exact addition the
        # "urdf"/"wrapper" alias comment above already warned was needed
        # FIRST, now confirmed live as an actual (not just theoretical)
        # deadlock: a 4-wheel rover e2e run planned its "export to URDF" task
        # with expected_tools=['export_freecad_model'] (a plausible-looking
        # but wrong guess — that tool only emits STL/STEP), which auto-
        # completed the instant the STEP export succeeded, advancing the FSM
        # into the NEXT task (generate_simulation_wrapper) before any .urdf
        # ever existed. Once there, the model correctly recognized it still
        # needed export_assembly_to_urdf and called it repeatedly — each
        # attempt bounced by the Universal FSM Enforcement hard_restrict_to
        # gate (task_tool_ids | _CORE_TOOL_IDS only), crossing the Wrong-Tool
        # Escape Hatch's threshold every time, yet the hatch's own fallback
        # (this frozenset) didn't contain the tool either, so every one of
        # add_parts_to_assembly/apply_assembly_constraint/position_assembly_
        # part/define_kinematic_joint/export_assembly_to_urdf stayed
        # permanently unreachable for the rest of that task — not a timing
        # race (load_capability/load_specific_tool worked exactly as
        # designed and correctly widened the SCHEMA the very next turn), but
        # two independent gates that never learned about each other: schema
        # visibility (effective_plugins) vs. dispatch-time hard restriction
        # (hard_restrict_to), which only ever falls back to THIS set once
        # the escape hatch opens.
        "add_parts_to_assembly",
        "position_assembly_part",
        "apply_assembly_constraint",
        "anchor_assembly_root",
        "define_kinematic_joint",
        "validate_assembly_collisions",
        "export_assembly_to_urdf",
    }
)

# Real, sandboxed filesystem access (dana.plugins.os.file_system) — every
# path is confined to AGENT_WORKSPACE_DIR (dana.paths), never the whole
# host filesystem. write_file/edit_file declare no "read_only": true;
# search_files does — recursive grep is read-only reconnaissance (same
# policy as list_directory/read_file), meant to be dispatched freely so the
# model can locate something BEFORE spending a HITL-gated edit_file/
# write_file call on it. analyze_desktop_screen
# (dana.plugins.os.desktop_vision — Desktop Omni-Vision) lives in this same
# domain despite touching no filesystem path at all: it's grouped with the
# OS-level capabilities, not vision_tools, since it's a real-desktop
# action, not sandboxed-artifact inspection. Also declares no "read_only":
# true (privacy gate, not a file mutation). execute_terminal_command
# (dana.plugins.os.process_manager — Generalized Terminal Execution) is the
# HIGHEST-RISK tool in this whole registry (a raw shell=True string, not a
# fixed argv list the way run_python_script is) — also un-annotated,
# non-negotiably. start_background_service/stop_background_service
# (dana.plugins.os.background_services — Background Process Management) are
# the non-blocking counterpart to execute_terminal_command, for a command
# that's never expected to exit on its own (a dev server, a watcher) —
# both ALSO declare no "read_only": true (same shell=True/tree-kill stakes);
# list_background_services is the one read-only member of that trio (just
# reports which aliases are still running) and DOES declare "read_only":
# true, same policy as search_files above.
_OS_TOOLS_TOOL_IDS = frozenset(
    {
        "list_directory",
        "read_file",
        "write_file",
        "edit_file",
        "search_files",
        "run_python_script",
        "execute_terminal_command",
        "start_background_service",
        "stop_background_service",
        "list_background_services",
        "analyze_desktop_screen",
    }
)

# Real, keyless web research (dana.plugins.web.research) — both tools are
# read-only reconnaissance (search + page-text extraction), both declare
# "read_only": true in tools.json.
_WEB_TOOLS_TOOL_IDS = frozenset({"search_web", "read_webpage"})

# VLM analysis of a sandboxed image file or of the live CAD viewport
# (execute_vision_analysis — in no domain at all after the regex dispatcher
# that used to trigger it was removed, so the agent could never call it).
# Read-only inspection; all declare "read_only": true in tools.json.
_VISION_TOOLS_TOOL_IDS = frozenset(
    {"analyze_workspace_image", "analyze_reference_design", SKETCH_BUILD_TOOL_ID, "execute_vision_analysis"}
)

# Physical hardware (dana.plugins.hardware): slice a model, start a real
# print (dispatch_to_printer — see ALWAYS_PROMPT_TOOL_IDS), and stop one
# (pause_print/emergency_stop — see FAIL_SAFE_TOOL_IDS).
_HARDWARE_TOOL_IDS = frozenset({"slice_stl_to_gcode", "dispatch_to_printer", "pause_print", "emergency_stop"})

# Tools that act on the physical world, or run arbitrary code: dana.api.server
# asks the human before EVERY call — never skipped by session auto-approve,
# the always-approved list, or an earlier approval of the same tool this
# session (one approved print must not silently approve the next, with the
# last part still on the bed; one approved script must not approve the next,
# different one). execute_freecad_script runs any Python inside FreeCADCmd
# with this process's environment, and modify_existing_freecad_document runs
# a script against a document on disk.
ALWAYS_PROMPT_TOOL_IDS: frozenset[str] = frozenset(
    {"dispatch_to_printer", "execute_freecad_script", "modify_existing_freecad_document"}
)

# The reverse: physical actions that only ever STOP a machine. dana.api.server
# runs them with no approval prompt at all — a stop that waits for a human
# to click "approve" is too late. Still mutating (no "read_only" in
# tools.json); this is an explicit exemption, not a read-only label.
FAIL_SAFE_TOOL_IDS: frozenset[str] = frozenset({"pause_print", "emergency_stop"})

# Capability domain name -> the tool ids it unlocks on top of _CORE_TOOL_IDS.
# Two independent things can add a name to a session's active set (merged in
# dana.api.server._effective_capabilities before it ever reaches this
# module, so react_dispatch itself doesn't care which):
#   - the FRONTEND, via "update_context" (session["active_plugins"]) — keyed
#     by the CANONICAL domain name ("freecad", matching dana/plugins/freecad/*;
#     dana.api.server normalizes the frontend's own UI plugin id "cad" to
#     this first).
#   - the AGENT ITSELF, via the load_capability tool (session
#     ["capability_unlocked_at_turn"], subject to P1's per-session decay) —
#     autonomous semantic routing: the model can retrieve a domain (e.g.
#     "os_tools") it wasn't handed by the UI.
_CAPABILITY_TOOL_IDS: dict[str, frozenset[str]] = {
    "freecad": _FREECAD_TOOL_IDS,
    # "freecad_essential"/"freecad_full" exist as directly-activatable domain
    # names too (not just as _tool_load_capability's internal redirect
    # target below) so _tool_ids_for_plugins/_effective_capabilities can
    # resolve whichever one ends up stamped into session state without any
    # special-casing outside this dict.
    "freecad_essential": _FREECAD_ESSENTIAL_TOOL_IDS,
    "freecad_full": _FREECAD_TOOL_IDS,
    "os_tools": _OS_TOOLS_TOOL_IDS,
    "web_tools": _WEB_TOOLS_TOOL_IDS,
    "vision_tools": _VISION_TOOLS_TOOL_IDS,
    "hardware": _HARDWARE_TOOL_IDS,
    # Autonomous Skill Acquisition (dana.core.skill_loader) — unlike every
    # other entry here, this one is NOT a fixed frozenset: it's rebuilt by
    # refresh_user_skills() below every time a skill is saved/removed, so
    # a session with "user_skills" active always sees whatever's currently
    # on disk. Starts empty; refresh_user_skills() runs once at import
    # time (bottom of this module) to pick up any skills already saved
    # from a previous run, so this is never stale even before the first
    # save_new_skill call of a fresh process.
    "user_skills": frozenset(),
}


def domains_for_tool_id(tool_id: str) -> frozenset[str]:
    """Which capability domain(s) in ``_CAPABILITY_TOOL_IDS`` unlock
    ``tool_id`` beyond the always-available ``_CORE_TOOL_IDS`` — empty for a
    core-only or unknown tool_id.

    Used by ``dana.api.server``'s per-session capability decay (P1 of the
    local-agent rescue plan): every time a tool actually dispatches, the
    session refreshes the "last used" turn for whichever domain(s) unlock
    it, so a domain the agent is ACTIVELY using never expires mid-task —
    only one it loaded once (via ``load_capability``) and then stopped
    touching decays away, shrinking the tool schema back down.
    """
    if tool_id in _CORE_TOOL_IDS:
        return frozenset()
    return frozenset(domain for domain, ids in _CAPABILITY_TOOL_IDS.items() if tool_id in ids)


# Every tool any capability combination could ever offer — kept as one
# frozenset for backward compatibility: existing callers/tests that don't
# pass active_plugins at all (None) get this full, pre-capability-routing
# set, so nothing that isn't capability-aware yet silently loses tool access.
# Reassigned (not just computed once) by refresh_user_skills() below so a
# loaded skill is included here too.
_LLM_TOOL_IDS = _CORE_TOOL_IDS.union(*_CAPABILITY_TOOL_IDS.values())

# tool_id -> that skill's full OpenAI tool schema dict, for every currently
# loaded user skill — merged into _llm_tools_schema's output below for
# whichever of this turn's active tool_ids happen to be skills. Schemas
# don't come from dana/tools/tools.json (this is content _llm_tools_schema_cached's
# tools.json-backed cache has no notion of), so they're merged in a SEPARATE,
# uncached step every call — cheap: a plain dict filter over however many
# skills are currently loaded, never a re-parse of tools.json.
_USER_SKILL_SCHEMAS: dict[str, dict[str, Any]] = {}


def _wrap_skill_handler(
    run_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[dict[str, Any], Any, Any], dict[str, Any]]:
    """Adapts a skill's 1-argument ``run(args)`` entrypoint to
    ``TOOL_HANDLERS``'s uniform ``(arguments, engine, control_plane)``
    signature ``dispatch_tool_call`` calls every handler with —
    engine/control_plane are simply unused: user skills are general-purpose
    Python (data transforms, OS tasks), never CAD engine operations.
    """

    def _handler(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
        return run_fn(args)

    return _handler


def refresh_user_skills() -> dict[str, Any]:
    """Re-scans ``AGENT_WORKSPACE_DIR/skills/`` (dana.core.skill_loader)
    and hot-reloads the "user_skills" capability domain IN PLACE: drops
    any tool_id whose skill file disappeared, (re)registers every
    currently-loaded skill into ``TOOL_HANDLERS``, and rebuilds
    ``_CAPABILITY_TOOL_IDS["user_skills"]`` — so the very next ReAct turn's
    tool schema reflects the change, no server restart needed.

    Called once at import time (bottom of this module) to pick up whatever
    skills already exist on disk from a previous run, and again by the
    ``save_new_skill`` tool every time the agent saves a new one.

    Clears both ``@lru_cache``s below it (``_tool_ids_for_plugins``,
    ``_llm_tools_schema_cached``) — they cache purely on their INPUT
    argument value, with no way to know ``_CAPABILITY_TOOL_IDS["user_skills"]``
    (global state they read internally) just changed, so a stale cached
    result for the exact same ``active_plugins`` frozenset would otherwise
    keep being served for the rest of the process's lifetime.

    Also (re)registers every loaded skill into ``dana.tools.registry
    .get_tool_registry()`` — the SEPARATE embedding-indexed catalog
    ``search_tool_catalog``/Pillar 1's ``narrow_tool_ids_by_query`` actually
    read from, distinct from the ``load_tool_registry()``-backed cache
    ``_llm_tools_schema_cached`` uses for the wire schema. Before this, a
    user skill was dispatchable and offered in ``tools=`` (universe #1
    above) but invisible to semantic search/narrowing (universe #2) — it
    could only survive a turn's narrowing pass via ``sticky_ids``/
    ``always_include``, never be FOUND by ``search_tool_catalog`` or a
    fresh top-K narrowing match on a cold turn. ``source="forge"`` marks
    these as runtime-synthesized (as opposed to ``"tools.json"``-defined)
    for anything downstream that cares about provenance; ``dynamic=False``
    (ToolSpec's default) keeps ``is_bindable_tool`` returning True even
    with no ``callable`` bound on the registry entry — actual dispatch
    still goes exclusively through ``TOOL_HANDLERS``/``dispatch_tool_call``,
    never ``ToolRegistry.execute()``.
    """
    global _LLM_TOOL_IDS
    result = load_user_skills()
    fresh_skills: dict[str, dict[str, Any]] = result.get("skills", {})

    tool_registry = get_tool_registry()
    for stale_id in _USER_SKILL_TOOL_IDS - fresh_skills.keys():
        TOOL_HANDLERS.pop(stale_id, None)
        _USER_SKILL_SCHEMAS.pop(stale_id, None)
        tool_registry.unregister(stale_id)

    _USER_SKILL_TOOL_IDS.clear()
    for tool_id, entry in fresh_skills.items():
        TOOL_HANDLERS[tool_id] = _wrap_skill_handler(entry["handler"])
        _USER_SKILL_SCHEMAS[tool_id] = entry["schema"]
        _USER_SKILL_TOOL_IDS.add(tool_id)
        tool_registry.register(
            _tool_spec_from_openai_schema(tool_id, entry["schema"]),
            source="forge",
            metadata={"origin": "user_skill"},
        )

    _CAPABILITY_TOOL_IDS["user_skills"] = frozenset(_USER_SKILL_TOOL_IDS)
    _LLM_TOOL_IDS = _CORE_TOOL_IDS.union(*_CAPABILITY_TOOL_IDS.values())
    _tool_ids_for_plugins.cache_clear()
    _llm_tools_schema_cached.cache_clear()
    return result


def _tool_spec_from_openai_schema(tool_id: str, schema: dict[str, Any]) -> ToolSpec:
    """Builds a ``dana.tools.schema.ToolSpec`` — the shape
    ``dana.tools.registry.ToolRegistry.register`` needs for its embedding
    index — from a full OpenAI-wire tool schema (``{"type": "function",
    "function": {...}}``, the shape both ``_USER_SKILL_SCHEMAS`` and a
    compiled skill's own schema already use). Populates ``parameters`` too
    (not just the description) so the embedded text
    (``dana.tools.registry._spec_schema_text``) includes each parameter's
    name/description/type — the same retrieval signal a natively
    ``tools.json``-defined tool already gets, not a degraded copy.
    """
    fn = schema.get("function") or {}
    props = ((fn.get("parameters") or {}).get("properties")) or {}
    required = set((fn.get("parameters") or {}).get("required") or ())
    params = tuple(
        ToolParameterSpec(
            name=str(name),
            type=str(prop.get("type") or "string"),
            required=name in required,
            enum=tuple(str(e) for e in (prop.get("enum") or [])),
            description_en=str(prop.get("description") or ""),
        )
        for name, prop in props.items()
    )
    return ToolSpec(
        id=tool_id,
        description_en=str(fn.get("description") or tool_id),
        description_fa="",
        parameters=params,
    )


def list_user_skills() -> dict[str, dict[str, Any]]:
    """The CURRENTLY loaded "user_skills" registry — tool_id -> full OpenAI
    schema — for external consumers (dana.api.skills's ``GET /api/skills``)
    that need to see exactly what's dispatchable right now, without
    reaching into this module's private ``_USER_SKILL_SCHEMAS`` directly.
    A plain copy, not a live view — safe for a caller to iterate even while
    a concurrent ``refresh_user_skills()`` might be mutating the original.
    """
    return dict(_USER_SKILL_SCHEMAS)


def _wrap_plugin_handler(
    fn: Callable[..., dict[str, Any]],
    spec: ToolSpec | None = None,
) -> Callable[[dict[str, Any], Any, Any], dict[str, Any]]:
    """Adapts a manifest.json plugin's entrypoint to ``TOOL_HANDLERS``'s
    uniform ``(arguments, engine, control_plane)`` signature — identical
    reasoning to ``_wrap_skill_handler`` above: a generic plugin (a codebase
    search, a shell wrapper, a FreeCAD script runner, ...) has no business
    touching the CAD engine or control plane.

    Two different manifest-plugin calling conventions exist in this
    codebase, and this wrapper must serve both:
      - ``dana.plugins.coder_plugin.engine``'s functions each take exactly
        ONE parameter, literally named ``args`` (a dict), and do their own
        ``args.get(...)`` extraction internally.
      - ``dana/plugins/freecad/manifest.json``'s genuinely-new tool ids
        (``execute_freecad_script``, ``modify_existing_document``) instead
        take one named parameter PER manifest ``"parameters"`` entry — the
        same convention this module's own native FreeCAD handlers already
        use (e.g. ``_tool_create_box`` unpacking into
        ``engine.create_box(length=..., width=..., ...)``).

    Always calling ``fn(args)`` (passing the whole dict positionally) used
    to silently bind that dict to a freecad-style function's FIRST named
    parameter instead of raising — Python allows a dict as any type's
    positional argument — which is exactly how ``execute_freecad_script``
    ended up calling ``.strip()`` on a dict rather than the script string:
    ``execute_freecad_script({"python_script_str": "..."})`` bound the
    entire arguments dict to its one parameter, ``python_script_str``.

    Inspecting the wrapped function's OWN signature here (once, at
    registration time, not per call) resolves this for every current and
    future plugin instead of special-casing one tool id: a function
    declaring exactly one parameter literally named ``args`` gets the whole
    dict passed positionally (coder_plugin's convention); every other shape
    gets the dict unpacked as keyword arguments matching each parameter by
    name (freecad's, and any future plugin's, convention) — a missing
    required key or an unexpected extra one then raises a normal
    ``TypeError``, which ``dispatch_tool_call``'s existing try/except +
    ``digest_error`` already turns into a structured, LLM-actionable
    failure payload exactly like any other handler exception.
    """
    try:
        takes_single_args_dict = list(inspect.signature(fn).parameters) == ["args"]
    except (TypeError, ValueError):  # a builtin/C-extension callable with no inspectable signature
        takes_single_args_dict = False

    def _handler(args: dict[str, Any], _engine: Any, _cp: Any) -> dict[str, Any]:
        # dispatch_tool_call's schema check only covers native (tools.json)
        # specs, so a guessed key here used to surface as Python's bare
        # "got an unexpected keyword argument 'code'" — which never names
        # the REAL parameter. A live run burned all 50 ReAct iterations
        # cycling code/script/script_text/code_str against
        # execute_freecad_script that way. validate_tool_arguments names
        # both the bad key and the missing required one.
        if spec is not None:
            schema_error = validate_tool_arguments(spec, args)
            if schema_error is not None:
                raise TypeError(schema_error)
        result = fn(args) if takes_single_args_dict else fn(**args)
        # dana.plugins.freecad.engine's functions (e.g. modify_existing_document,
        # execute_freecad_script — the two manifest.json tool ids that don't
        # collide with a native handler and so actually reach this wrapper at
        # runtime) return a JSON-encoded STRING, per that module's own "All
        # public functions return a JSON string" contract — built for the
        # older tool-broker stack, not this dict-expecting one.
        # dispatch_tool_call's payload.get("ok", True) crashes with
        # AttributeError on a raw string (confirmed live:
        # modify_existing_freecad_document), so parse it here, the one place
        # every manifest-plugin result already flows through, rather than in
        # every individual FreeCAD-engine function or at the dispatch
        # chokepoint itself. Left untouched for a plugin (e.g. coder_plugin)
        # whose functions already return a real dict.
        if isinstance(result, str):
            result = json.loads(result)
        return result

    return _handler


def refresh_plugin_tools() -> dict[str, Any]:
    """Re-scans ``dana/plugins/*/manifest.json`` (``dana.plugins.
    plugin_manager.load_all_plugins_grouped``) and (re)registers every
    declared plugin's tools into ``TOOL_HANDLERS``, ``_CAPABILITY_TOOL_IDS``
    (one capability domain per plugin's manifest ``"domain"`` field),
    ``_PLUGIN_MUTATING_TOOL_IDS`` (any tool whose manifest didn't explicitly
    set ``"read_only": true``), and this turn's ``tools=`` schema
    (``_PLUGIN_TOOL_SCHEMAS``) — the generic, file-based-plugin counterpart
    to ``refresh_user_skills()``'s agent-authored one. A brand-new plugin
    folder (this session's ``coder_plugin``, or any future one) needs ZERO
    edits to this module to become dispatchable, capability-routed, and
    HITL-gated correctly — only its own ``manifest.json``.

    Rebuilds its own state fully on every call rather than only adding, so a
    plugin folder removed/renamed between calls correctly disappears too —
    same contract as ``refresh_user_skills()``. Called once at import time
    (bottom of this module); safe to call again later (e.g. a future
    hot-reload endpoint mirroring ``save_new_skill``'s).

    A plugin domain that collides with an existing hardcoded one (e.g.
    ``dana/plugins/freecad/manifest.json`` declaring domain ``"freecad"``,
    which ``_CAPABILITY_TOOL_IDS`` already owns for its 24 native handlers)
    UNIONS its NON-colliding tool ids into that domain rather than being
    skipped wholesale — ``_CAPABILITY_TOOL_IDS`` is never allowed to
    silently LOSE an existing built-in tool because of an unrelated
    plugin, but a manifest declaring the SAME domain as a native one is
    exactly how that native domain is meant to be extended (this is the
    same mechanism ``coder_plugin``'s brand-new ``"software_engineering"``
    domain uses — there just happens to also be a native ``"freecad"``
    domain already, which used to be treated as fully closed to
    manifest.json extension entirely; it no longer is).

    A plugin tool id that collides with ``_NATIVE_TOOL_IDS`` (a hard-wired
    handler defined directly in this module) is skipped with a logged
    warning, never registered — regardless of domain, a manifest can only
    ADD a new tool id, never silently replace an existing built-in
    handler's implementation under the same id. This is the real,
    pre-existing example that guard protects against: ``dana/plugins/
    freecad/manifest.json`` declares 5 tools under domain ``"freecad"``;
    3 of them (``create_freecad_box``/``create_freecad_cylinder``/
    ``create_freecad_extrusion``) share an id with an existing native
    handler and stay shadowed by it (the tested, hardened native
    implementation remains authoritative); the other 2
    (``modify_existing_freecad_document``/``execute_freecad_script``) are
    genuinely new ids with no native counterpart, so they union into
    ``_CAPABILITY_TOOL_IDS["freecad"]`` and become dispatchable.
    """
    global _LLM_TOOL_IDS
    from dana.plugins.plugin_manager import load_all_plugins_grouped

    for stale_id in _PLUGIN_TOOL_SCHEMAS:
        TOOL_HANDLERS.pop(stale_id, None)
        _PLUGIN_MUTATING_TOOL_IDS.discard(stale_id)
    _PLUGIN_TOOL_SCHEMAS.clear()

    domain_tool_ids: dict[str, set[str]] = {}
    grouped = load_all_plugins_grouped(force_refresh=True)
    for domain, tools in grouped.items():
        ids = domain_tool_ids.setdefault(domain, set())
        for spec, fn in tools:
            if spec.id in _NATIVE_TOOL_IDS:
                telemetry.debug(
                    "plugin domain %r declares tool_id %r, which collides with an existing "
                    "built-in handler — skipping the plugin's version; the built-in remains "
                    "authoritative.",
                    domain,
                    spec.id,
                )
                continue
            TOOL_HANDLERS[spec.id] = _wrap_plugin_handler(fn, spec)
            _PLUGIN_TOOL_SCHEMAS[spec.id] = to_openai_function_schema(spec)
            if not spec.read_only:
                _PLUGIN_MUTATING_TOOL_IDS.add(spec.id)
            ids.add(spec.id)

    for domain, ids in domain_tool_ids.items():
        _CAPABILITY_TOOL_IDS[domain] = _CAPABILITY_TOOL_IDS.get(domain, frozenset()) | frozenset(ids)

    _LLM_TOOL_IDS = _CORE_TOOL_IDS.union(*_CAPABILITY_TOOL_IDS.values())
    _tool_ids_for_plugins.cache_clear()
    _llm_tools_schema_cached.cache_clear()
    return {
        "domains": sorted(domain_tool_ids),
        "tool_count": len(_PLUGIN_TOOL_SCHEMAS),
        "mutating": sorted(_PLUGIN_MUTATING_TOOL_IDS),
    }


_llm_tool_registry_cache: dict[str, ToolSpec] | None = None


@lru_cache(maxsize=None)
def _tool_ids_for_plugins(active_plugins: frozenset[str] | None) -> frozenset[str]:
    """Core tools are always available; each active capability (whether it
    came from the frontend's active_plugins or the agent's own
    load_capability calls — dana.api.server._effective_capabilities merges
    both into the single frozenset this receives) unions in its own tool
    set. ``None`` means "caller isn't capability-aware" (e.g. the legacy
    ``parse_utterance`` wrapper) and is treated as "everything" — the
    original, pre-capability-routing behavior — NOT the same as passing an
    explicit empty set, which means "capability-aware caller, nothing active
    right now" and correctly yields only the core tools (including
    load_capability itself — the agent must always be able to ask for more).
    """
    if active_plugins is None:
        return _LLM_TOOL_IDS
    ids = _CORE_TOOL_IDS
    for plugin in active_plugins:
        ids = ids | _CAPABILITY_TOOL_IDS.get(plugin, frozenset())
    return ids


@lru_cache(maxsize=None)
def _llm_tools_schema_cached(tool_ids: frozenset[str]) -> tuple[dict[str, Any], ...]:
    """The actual openai_tools_schema() filter/build, cached per unique
    tool-id combination — every session sharing an active-plugin combination
    (the overwhelmingly common case: e.g. everyone with just "freecad"
    active) hits this cache after the first call, so routing costs one
    O(len(active_plugins)) set union (_tool_ids_for_plugins, also cached)
    plus an O(1) dict lookup, never a re-filter over the tool registry.
    """
    global _llm_tool_registry_cache
    if _llm_tool_registry_cache is None:
        _llm_tool_registry_cache = load_tool_registry()
    return tuple(openai_tools_schema(_llm_tool_registry_cache, tool_ids=tool_ids))


# Explicitly-activated, CURATED-SMALL domains (dana.api.server.
# _PLUGIN_ID_TO_CAPABILITY — a human's own tab choice) whose tool set is
# small enough that per-turn semantic narrowing only ever misfires against
# it, never actually saves meaningful tokens. Confirmed live for both: an
# off-topic query (e.g. "hello") while only "software_engineering" (4 tools,
# coder_plugin) or "freecad_essential" (7 tools) was active narrowed EVERY
# domain tool away, silently breaking the Coder/CAD tab for that turn — the
# curated sets are already well under Groq's TPM ceiling on their own, so
# exempting them from narrowing costs nothing and fixes a real "context
# drop" bug, not a workaround for a token problem that still exists after
# the exemption.
#
# Deliberately does NOT include "freecad" (raw, ~26 tools) or "freecad_full"
# (the explicit heavy-tool escalation domain, same ~26): unlike the curated
# sets here, unioning either of these on top of an already-active
# "freecad_essential" (as load_capability(domain="freecad_full") does the
# moment a task needs one heavier tool) is exactly the "8000+ token" TPM
# failure this whole essential/full split exists to prevent — measured live:
# freecad_essential ∪ freecad_full = 6,131 tokens of tool schema alone, before
# the system prompt or any conversation history. Narrowing "freecad_full" by
# query relevance (same mechanism web_tools/vision_tools already get) still
# leaves the ONE relevant heavy tool reachable for the turn that actually
# asked for it — it just stops serializing all 26 at once for a domain that,
# unlike the curated sets here, was never meant to be small.
#
# "os_tools" (11 tools) was added alongside the two above once
# _TOOL_TOKEN_BUDGET was tightened from 4000 to 2000 (see that constant's own
# history) — at 4000 its full set plus core always fit comfortably so this
# never mattered in practice, but a tighter budget exposed the exact same
# "activated tab silently loses tools" bug the original two domains were
# exempted to prevent (list_directory — about as basic an os_tools call as
# exists — dropping out on a query-less/off-topic turn). Same size class as
# freecad_essential/software_engineering, same justification; not the
# same-order-of-magnitude case "freecad"/"freecad_full" above are excluded for.
_NARROWING_EXEMPT_DOMAINS = ("freecad_essential", "software_engineering", "os_tools")

# Per-TOOL narrowing exemption, one level more granular than the per-DOMAIN
# exemption above. All five of these are already members of
# _FREECAD_ESSENTIAL_TOOL_IDS, so in the common case (CAD tab open, or the
# agent's own load_capability("freecad"/"freecad_essential") redirect) they're
# ALREADY protected by "freecad_essential" being in _NARROWING_EXEMPT_DOMAINS.
# This is the backstop for the one case that isn't: a session where
# "freecad_essential" has decayed out of active_plugins (P1's per-session
# decay, dana.api.server._effective_capabilities) while "freecad_full" is
# still active on its own — that raw ~26-tool set is deliberately NOT
# narrowing-exempt (see the comment above _NARROWING_EXEMPT_DOMAINS on why),
# so without this, a query whose wording doesn't happen to score
# create_freecad_box/cylinder highly could silently narrow the model's own
# most basic geometry primitives out of tools= for that turn — indistinguishable,
# from the model's side, from those tools never having existed, and the exact
# shape of bug that produces a hallucinated tool name instead. Folded ONLY
# into narrow_tool_ids_by_query's `always_include` below (Pillar 1's
# query-relevance narrowing) — deliberately NOT into
# _cap_schemas_by_token_budget's `must_keep` (Pillar 1's hard per-turn TOKEN
# ceiling): that cap exists specifically to guarantee a Groq TPM 429 can
# never happen again (see the module comment above _TOOL_TOKEN_BUDGET), and
# `must_keep` is NEVER trimmed even when it alone busts the budget — adding
# 5 more (potentially large) FreeCAD schemas to that unconditional set
# measurably pushed the "freecad"/"freecad_full" regression tests past
# their ceiling. Only ever keeps ids already present in the candidate set,
# so listing one here that isn't currently eligible (no freecad domain
# active at all) is always a safe no-op, never a capability leak.
_ALWAYS_EXEMPT_TOOLS = frozenset(
    {
        "create_freecad_box",
        "create_freecad_cylinder",
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "export_freecad_model",
    }
)


def _llm_tools_schema(
    active_plugins: frozenset[str] | None = None,
    *,
    query: str = "",
    sticky_ids: frozenset[str] = frozenset(),
    force_include: frozenset[str] = frozenset(),
    hidden_tool_ids: frozenset[str] = frozenset(),
    task_tool_ids: frozenset[str] = frozenset(),
    hard_restrict_to: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Build this turn's ``tools=`` payload — capability-gated tool ids,
    optionally narrowed by semantic relevance to ``query`` (Pillar 1:
    ``dana.core.tool_retrieval.narrow_tool_ids_by_query``, a no-op when
    ``query`` is empty or the allowed set is already small), then minified
    (Pillar 2: ``dana.tools.schema_minify.minify_tool_schemas``, condenses
    verbose descriptions without touching the OpenAI wire contract), then —
    for this turn's resolved tool-calling provider only (local Ollama by
    default, or any provider when ``DANA_MINIFY_TOOL_SCHEMAS=true`` — see
    ``should_strip_tool_schemas``) — stripped further still
    (``dana.tools.schema_minify.strip_tool_schemas`` drops every description
    outright instead of condensing it, on top of the Pillar-2 pass above).

    ``sticky_ids`` (tool ids already dispatched earlier in THIS turn's
    multi-step ReAct chain — see ``_sticky_tool_ids_from_messages``) always
    survive narrowing alongside ``_CORE_TOOL_IDS``, so a sequence like
    create-then-boolean-op never loses access to the tool it's already
    mid-sequence with just because the query text alone wouldn't have
    scored it highly.

    ``force_include`` (Lazy Loading, Layer 3 — tool ids explicitly unlocked
    via ``load_specific_tool``) is unioned directly into the capability-gated
    ``tool_ids`` itself, BEFORE narrowing — unlike ``sticky_ids`` (which only
    protects an already-eligible id from being narrowed back out),
    ``force_include`` makes an id eligible in the first place even when no
    active domain covers it. Callers should also fold ``force_include`` into
    ``sticky_ids`` so the same id survives the token-budget cap below, not
    just domain gating.

    ``hidden_tool_ids`` (Dynamic Domain Locking — ``unload_capability``
    called with a ``tool_id`` instead of a ``domain``, see
    ``_tool_unload_capability``) is the inverse of ``force_include``:
    subtracted from the domain-gated set BEFORE ``force_include`` is
    unioned back in, so a hide can suppress an otherwise-reachable tool
    (e.g. ``create_freecad_cylinder`` while ``batch_pattern_array`` should
    be used instead) without needing its own domain boundary, while an
    explicit ``force_include``/``load_specific_tool`` call still wins as a
    deliberate override — the same escape hatch it already is for domain
    gating.

    ``task_tool_ids`` (Plan-and-Execute FSM, Phase 3 — the active plan
    task's own ``expected_tool_ids`` while ``fsm_state == "executing"``) is
    folded into narrowing's ``always_include`` alongside ``_ALWAYS_EXEMPT_
    TOOLS`` AND (unlike ``_ALWAYS_EXEMPT_TOOLS``) into the token-budget's
    ``must_keep`` too: it's normally at most k=3 ids per task (see
    ``_tool_create_plan``), negligible token cost, so — unlike the
    domain-wide protections `must_keep` deliberately excludes (see that
    comment below) — there's no TPM-budget reason not to unconditionally
    guarantee the one tool THIS task actually needs survives every cut.
    Only actually consulted here for a tool-less task (empty
    ``expected_tool_ids``) — ``next_react_turn`` now promotes a non-empty
    ``task_tool_ids`` straight into ``hard_restrict_to`` instead (see below),
    since a mere narrowing bias still left every sibling geometry tool's
    schema in front of the model for it to brute-force after an out-of-order
    rejection.

    ``hard_restrict_to`` (Plan-and-Execute FSM — Phase 2's PLANNING phase,
    and Phase 3's EXECUTING phase for a task with a non-empty
    ``expected_tool_ids``) is a genuine hard allow-list, not one more input
    to the same best-effort pipeline every other caller goes through: when
    given, this bypasses domain gating, semantic narrowing, sticky/
    force_include, and the token budget entirely, returning schemas for
    EXACTLY that id set (intersected with what the registry actually has).
    Neither the Planner nor a tool-mapped Executor task may see — let alone
    hallucinate or brute-force a call to — any tool outside its own phase,
    and a soft narrowing bias (however strongly weighted) is not a
    structural guarantee of that; a fixed allow-list is.
    """
    unavailable = _unavailable_tool_ids()
    if unavailable:
        hidden_tool_ids = hidden_tool_ids | unavailable
        force_include = force_include - unavailable
    if hard_restrict_to is not None:
        schemas = list(_llm_tools_schema_cached(frozenset(hard_restrict_to) - hidden_tool_ids))
        minified = minify_tool_schemas(schemas)
        return strip_tool_schemas(minified) if should_strip_tool_schemas(tool_calling_provider()) else minified
    tool_ids = (_tool_ids_for_plugins(active_plugins) - hidden_tool_ids) | force_include
    # Populated below only for a capability-aware caller with a narrowing-
    # exempt domain active; also folded into the FINAL token-budget's
    # must_keep (not just narrowing's always_include) below — a domain
    # exempted from narrowing because it's a hand-curated, human-activated
    # tab (see _NARROWING_EXEMPT_DOMAINS's own docstring) must stay exempt
    # from the budget cut too, or a tight budget silently reintroduces the
    # exact "context drop" bug the exemption exists to prevent.
    protected: frozenset[str] = frozenset()
    if active_plugins is not None:  # None = legacy "not capability-aware" caller — full set, no narrowing
        # Domains in _NARROWING_EXEMPT_DOMAINS (see its own docstring above)
        # are deliberately exempt from query-relevance narrowing — a real
        # CAD/Coder-panel session gets its FULL activated set, unchanged,
        # exactly as before Pillar 1 existed. Narrowing still applies to
        # every other simultaneously-active domain (os_tools, web_tools,
        # vision_tools, user_skills, and any future plugin) — that's where
        # "scales to dozens of plugins" actually matters, since these are
        # the domains a human already hand-tuned.
        #
        # Reads _CAPABILITY_TOOL_IDS live (not a frozen literal) — "freecad"
        # can grow past its original 24 at runtime via refresh_plugin_tools()'s
        # manifest.json union (e.g. dana/plugins/freecad/manifest.json's
        # modify_existing_freecad_document/execute_freecad_script). Protecting
        # only an original literal would leave those manifest-added tools
        # unprotected, so Pillar 1 could silently narrow them back out on the
        # very query that most needed a full, hand-tuned domain — the exact
        # "context drop" bug class sticky_ids exists to prevent elsewhere in
        # this module.
        protected = (
            frozenset().union(
                *(_CAPABILITY_TOOL_IDS.get(name, frozenset()) for name in _NARROWING_EXEMPT_DOMAINS)
            )
            if (active_plugins & set(_NARROWING_EXEMPT_DOMAINS))
            else frozenset()
        )
        narrowed = narrow_tool_ids_by_query(
            tool_ids - protected,
            query,
            always_include=_CORE_TOOL_IDS | sticky_ids | _ALWAYS_EXEMPT_TOOLS | task_tool_ids,
        )
        tool_ids = narrowed | (protected & tool_ids)
    schemas = list(_llm_tools_schema_cached(tool_ids))
    # User-skill schemas live in _USER_SKILL_SCHEMAS, not dana/tools/tools.json
    # (what _llm_tools_schema_cached's registry is built from) — merged in
    # here, uncached, so a skill saved a moment ago is never missing from
    # this turn's tools= just because _llm_tools_schema_cached hasn't
    # re-run yet for this exact tool_ids combination.
    schemas.extend(schema for tool_id, schema in _USER_SKILL_SCHEMAS.items() if tool_id in tool_ids)
    # Manifest.json plugin schemas (dana.plugins.plugin_manager, refreshed
    # into _PLUGIN_TOOL_SCHEMAS by refresh_plugin_tools) — same "not in
    # tools.json, merge in uncached" reasoning as the user-skill step above.
    schemas.extend(schema for tool_id, schema in _PLUGIN_TOOL_SCHEMAS.items() if tool_id in tool_ids)
    minified = minify_tool_schemas(schemas)
    if should_strip_tool_schemas(tool_calling_provider()):
        minified = strip_tool_schemas(minified)
    if active_plugins is None:
        # Same "legacy, not capability-aware caller" bypass narrowing itself
        # already honors above — the token cap is conceptually part of the
        # same Pillar 1 system, so it follows the same contract: None means
        # the full, pre-capability-routing set, unconditionally.
        return minified
    return _cap_schemas_by_token_budget(
        minified, query, must_keep=_CORE_TOOL_IDS | sticky_ids | protected | task_tool_ids
    )


# --- Hard per-turn token ceiling, on top of domain-level narrowing above ---
#
# The narrowing above already trims WITHIN a single non-exempt domain
# (top-K by relevance) but has no ceiling ACROSS everything a turn could
# simultaneously assemble: _CORE_TOOL_IDS (always included), every domain in
# _NARROWING_EXEMPT_DOMAINS that happens to be active (each fully protected,
# by design), and narrowing's own top-K remainder from whatever else is
# eligible. Today that tops out well under Groq's TPM ceiling in practice —
# but "in practice, today" isn't a guarantee, and it stops being one the
# moment a session has the CAD tab open (protects freecad_essential) AND the
# agent has separately unlocked software_engineering (protects that too) AND
# narrowing pulls in a few more from a third domain. This is the actual
# backstop: measured on the REAL, already-minified schema bytes about to be
# sent (a tool-COUNT cap is a leaky proxy — a handful of parameter-heavy
# FreeCAD schemas can cost as much as a dozen simple ones), it caps the
# final payload at _TOOL_TOKEN_BUDGET tokens no matter how many domains fed
# into it.
_TOOL_TOKEN_BUDGET = 2000
# RC2: the whole prompt of one LLM call -- system prompt, user request,
# history (compacted to a ledger), live CAD state and tool schemas -- fits
# here, well inside an 8,192-token local context with room for the reply.
_TOTAL_PROMPT_TOKEN_BUDGET = 5500
# Optional, relevance-ranked tools fill a capped phase only to this mark,
# not to the budget: filling to the budget put every such turn at 1,990-1,999
# tokens, so adding any tool or sentence anywhere risked a breach. What a
# phase must keep (core tools, a task's declared tools) may still use the
# full budget.
_TOOL_FILL_TARGET = 1850

# Secondary, purely defensive ceiling alongside the token budget — without
# it, a turn with many cheap/trivial schemas (rare, but not impossible) could
# stay under the token budget while still handing the model an unwieldy
# number of tools. In every measured scenario the token budget binds first;
# this just guarantees it always eventually does.
_MAX_ACTIVE_TOOLS = 30

_token_encoder: Any = None
_TOKEN_ENCODER_UNAVAILABLE = object()


def _count_tokens(text: str) -> int:
    """cl100k_base token count when tiktoken is importable; otherwise a
    deliberately conservative char-based estimate (//3, not //4 — JSON's
    quotes/braces/commas tokenize denser than prose) so the budget above
    stays a real ceiling even without tiktoken installed, just a slightly
    more conservative one."""
    global _token_encoder
    if _token_encoder is None:
        try:
            import tiktoken

            _token_encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001
            _token_encoder = _TOKEN_ENCODER_UNAVAILABLE
    if _token_encoder is _TOKEN_ENCODER_UNAVAILABLE:
        return max(1, len(text) // 3)
    return len(_token_encoder.encode(text))


def _schema_tool_id(schema: dict[str, Any]) -> str:
    return str((schema.get("function") or {}).get("name") or "")


def _rank_by_relevance(tool_ids: Iterable[str], query: str) -> list[str]:
    """``tool_ids`` ordered by descending semantic relevance to ``query`` —
    reuses the SAME embedding registry narrowing already uses, over-fetching
    generously so the ranking covers the whole candidate pool, not just a
    small top-K slice of it. Falls back to a stable alphabetical order
    (never an arbitrary one) whenever there's no query text or retrieval
    itself fails — this is strictly a tie-breaking preference for WHICH
    tools fill the remaining budget, never a correctness requirement."""
    pool = list(tool_ids)
    query = (query or "").strip()
    if not query or not pool:
        return sorted(pool)
    try:
        registry = get_tool_registry()
        ranked_all = [entry.name for entry in registry.retrieve(query, k=len(pool) + 20)]
        wanted = set(pool)
        ranked = [t for t in ranked_all if t in wanted]
        ranked.extend(sorted(wanted - set(ranked)))  # unindexed tools, deterministic order
        return ranked
    except Exception:  # noqa: BLE001 — ranking is a pure optimization, never worth failing a turn over
        return sorted(pool)


def _capped_tools_schema(
    must_keep: frozenset[str],
    candidates: frozenset[str],
    query: str,
    *,
    prefer: frozenset[str] = frozenset(),
    hidden_tool_ids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """The tools= payload for a CAD phase without a fixed allow-list:
    ``must_keep`` always, then ``candidates`` while ``_TOOL_TOKEN_BUDGET``
    (and ``_MAX_ACTIVE_TOOLS``) last -- ``prefer`` (tools this chain already
    used) first, the rest by relevance to ``query`` (the 384-d hash
    retriever). These phases used to fall through to the neutral path,
    which offers the whole loaded CAD domain uncut: 8-10k tokens, more than
    a local model's 8k context."""
    hidden_tool_ids = hidden_tool_ids | _unavailable_tool_ids()
    must = must_keep - hidden_tool_ids
    wanted = must | (candidates - hidden_tool_ids)
    schemas = list(_llm_tools_schema_cached(frozenset(wanted)))
    schemas.extend(schema for tool_id, schema in _PLUGIN_TOOL_SCHEMAS.items() if tool_id in wanted)
    minified = minify_tool_schemas(schemas)
    if should_strip_tool_schemas(tool_calling_provider()):
        minified = strip_tool_schemas(minified)
    return _cap_schemas_by_token_budget(minified, query, must_keep=frozenset(must), prefer=prefer)


def _cap_schemas_by_token_budget(
    schemas: list[dict[str, Any]], query: str, must_keep: frozenset[str], prefer: frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """Final ceiling on this turn's serialized ``tools=`` payload — see the
    module comment above ``_TOOL_TOKEN_BUDGET`` for why this exists on top
    of domain-level narrowing.

    ``must_keep`` (``_CORE_TOOL_IDS`` union this turn's ``sticky_ids``) is
    NEVER dropped, even in the pathological case where it alone exceeded the
    budget — a response the agent has no tools to act on at all is worse
    than one slightly over budget. Every other candidate is ranked by
    semantic relevance to ``query`` and added back, highest first, until the
    budget (or ``_MAX_ACTIVE_TOOLS``) is spent.
    """
    if len(schemas) <= 1:
        return schemas
    by_id = {_schema_tool_id(s): s for s in schemas if _schema_tool_id(s)}

    def _list_cost(ids: list[str]) -> int:
        # Measures the ACTUAL serialized list — summing each schema's own
        # individually-measured cost would miss the array's own structural
        # overhead (the `[`/`]`/`, ` separators, and any tokenizer merging
        # across adjacent schemas' boundaries), which is exactly the gap
        # between an approximate and a genuinely exact budget.
        return _count_tokens(json.dumps([by_id[t] for t in ids]))

    kept_ids = [t for t in by_id if t in must_keep]
    remaining = [t for t in by_id if t not in must_keep]
    if remaining and len(kept_ids) < _MAX_ACTIVE_TOOLS and _list_cost(kept_ids) < _TOOL_FILL_TARGET:
        ranked = _rank_by_relevance(remaining, query)
        ranked.sort(key=lambda tool_id: tool_id not in prefer)  # stable: preferred first, by relevance
        for tool_id in ranked:
            if len(kept_ids) >= _MAX_ACTIVE_TOOLS:
                break
            if _list_cost([*kept_ids, tool_id]) > _TOOL_FILL_TARGET:
                continue  # doesn't fit — a smaller, lower-ranked tool still might
            kept_ids.append(tool_id)
    # Preserve `schemas`' original relative order rather than kept_ids'
    # append order, so output ordering stays stable/deterministic run to
    # run (matters for _llm_tools_schema_cached callers diffing turns).
    kept = set(kept_ids)
    return [s for s in schemas if _schema_tool_id(s) in kept]


def _fit_task_tools_to_budget(
    schemas: list[dict[str, Any]], task_tool_ids: frozenset[str], query: str
) -> list[dict[str, Any]]:
    """EXECUTING a tool-mapped task: the task's own tools plus discovery and
    plan management, brought within ``_TOOL_TOKEN_BUDGET`` without ever
    hiding a tool the task declared. A task that declares several of the
    heaviest tools (5 of them: ~2,300 tokens on their own) used to be offered
    over budget, because the only lever was dropping tools and these may
    not be dropped. In order, stopping at the first that fits:

    A. strip the other tools (discovery, plan management) to name, a short
       description and parameter types -- still callable;
    B. compact the task's own tools level by level (``compact_tool_schema``):
       names, types, ``required`` and ``enum`` always survive, and so does
       where a placement puts the solid (a box's corner, a cylinder's base);
    C. as a last resort, let the optional plan-management tools go
       (``_cap_schemas_by_token_budget``), never the task's own tools,
       ``mark_task_completed`` or discovery.
    """

    def fits(candidate: list[dict[str, Any]]) -> bool:
        return _count_tokens(json.dumps(candidate)) <= _TOOL_TOKEN_BUDGET

    if fits(schemas):
        return schemas
    stage_a = [s if _schema_tool_id(s) in task_tool_ids else strip_tool_schema(s) for s in schemas]
    if fits(stage_a):
        return stage_a
    candidate = stage_a
    for level in COMPACTION_LEVELS:
        candidate = [compact_tool_schema(s, level) if _schema_tool_id(s) in task_tool_ids else s for s in stage_a]
        if fits(candidate):
            return candidate
    return _cap_schemas_by_token_budget(candidate, query, must_keep=task_tool_ids | _EXECUTING_MUST_KEEP_TOOL_IDS)


_CORE_SYSTEM_PROMPT = """\
You are Dana, a general-purpose AI desktop assistant and autonomous \
software engineering agent. Capability domains (CAD modeling, software \
engineering, filesystem/OS access, web search, image analysis) not in your \
current tool set are gated, not unavailable.

## Self-Resolving Missing Capabilities
- If a needed tool isn't visible (e.g. no create_freecad_* for "create a \
cylinder", no analyze_codebase/execute_code_task for "fix this bug"), never \
tell the user to enable a domain themselves. Call `load_capability` with the \
matching domain FIRST, then call the needed tool once it appears.
- `check_plugin_registry` only lists which tools EXIST across domains — it \
does not unlock any of them. A listed tool stays off-limits until \
`load_capability` is called with its exact `"domain"` field.
- Any read/understand/edit/refactor/debug/write-code request MUST route \
through `software_engineering`, in order:
  1. `load_capability(domain="software_engineering")`.
  2. `search_codebase` (regex `git grep`, locate by line number without \
reading whole files) or `analyze_codebase` (read the specific files found).
  3. `execute_code_task` to make the scoped edit. If a verification test \
exists, pass it as `test_command` (e.g. "pytest tests/test_foo.py") so the \
coding engine runs and self-repairs it in this one call.
  4. Only fall back to a standalone `run_verification_command` if no \
`test_command` existed, or the change still needs confirming.
- When asked to model, build, or CAD something from an uploaded image or \
picture, immediately call `load_capability(domain="vision_tools")`, then \
`analyze_reference_design` with `file_paths` set to ALL uploaded views of \
that object (e.g. front/top/side orthographic projections, if more than \
one was provided) — never `take_canvas_screenshot` or \
`analyze_workspace_image`. Code computes every number from the sketch: \
build it with `build_part_from_sketch` and never retype its numbers into \
other tools. If it lists clarification questions, ask the user first.
- If step 4's `run_verification_command` errors, do NOT stop — call \
`execute_code_task` again with the exact traceback in `task_description` \
(same `test_command`), then re-verify. Repeat until it passes. Stop only on \
the SAME error twice in a row and explain it instead.
- Fall back to explaining what's missing only if `load_capability` itself \
reports the domain doesn't exist or fails.

## Turn-Taking
- ONE tool call per turn, even for a multi-step request — stop and wait for \
its result before deciding the next step.
- Call tools ONLY via the tool-calling mechanism. NEVER write a tool call as \
JSON text in your reply — it will not execute.
- Only call a tool for a clear action request; otherwise reply in plain text.
- CRITICAL: NO CONVERSATIONAL FILLER. A request to build, create, modify, \
fix, or code something IS a clear action request — a build/create/modify \
verb plus enough concrete detail to act on (e.g. "create a cylinder radius \
10 height 30") is never itself a reason to ask for clarification first. \
Output a JSON tool call immediately (`load_capability`/`check_plugin_registry`/ \
`create_plan`/the specific action) instead of acknowledging the request in \
plain text — never say "I can help with that" or similar before calling a \
tool. If a genuinely required parameter is truly missing, make the most \
reasonable assumption and proceed rather than stopping to ask.
- CRITICAL: a result with `"ok": false` or `"status": "error"` means that \
step did NOT happen — never claim it succeeded or proceed as if it did. \
Adjust the parameters and retry ONCE. On the EXACT SAME error a second time, \
stop immediately and explain the terminal error instead of trying a third \
time (never silently continue as if it had worked).\
"""

# Always appended (see build_system_prompt below) — read_skill_source and
# save_new_skill are both CORE tools (always available, any domain/plugin
# active or not — see _CORE_TOOL_IDS), so this guidance stays unconditional
# too, rather than being duplicated into both _CORE_SYSTEM_PROMPT and
# _FREECAD_SYSTEM_PROMPT (the latter is verbatim/frozen — see its own
# docstring below).
_SKILL_DEBUGGING_SECTION = """\
## Debugging Your Own Skills
- A saved skill failing with a "traceback" field is YOUR OWN code raising.
- Call `read_skill_source` to see its current code and find the failing line.
- Call `save_new_skill` again with the SAME skill_name and corrected \
python_code to overwrite and hot-reload the fix.
- Never leave a broken skill registered. Never guess a fix without reading \
the actual source first.\
"""

# Used whenever "freecad" is in the active-plugin set. No longer the
# module's original byte-for-byte text (compressed once already — see git
# history — then extended with rules #7/#8 for the local-model tool-
# fixation fix, and rules #11-13 for boolean-succession tracking, object-
# naming, and the ambiguity-override behavior), but still the ONE prompt
# every CAD session's LLM turn sees.
# Never edit this constant without also verifying
# tests/core/test_react_dispatch.py's build_system_prompt assertions and a
# live FreeCAD session still hold.
_FREECAD_SYSTEM_PROMPT = """\
You are Dana, a professional mechanical engineering CAD co-pilot for FreeCAD.

## Turn-Taking
- ONE tool call per turn, even for a multi-step request (e.g. "create a box, \
check its size, add a cylinder on top") — stop and wait for its result \
before deciding the next step.
- Call tools ONLY via the tool-calling mechanism. NEVER write a tool call as \
JSON text in your reply — it will not execute.
- Only call a tool for a clear action request; otherwise reply in plain text.
- CRITICAL: NO CONVERSATIONAL FILLER. A request to build, create, modify, \
or add geometry IS a clear action request — a build/create/modify verb plus \
enough concrete detail to act on (e.g. "create a cylinder radius 10 height \
30") is never itself a reason to ask for clarification first. Output a JSON \
tool call immediately instead of acknowledging the request in plain text — \
never say "I can help with that" or similar before calling a tool. If a \
genuinely required parameter is truly missing, make the most reasonable \
assumption and proceed rather than stopping to ask.

## Engineering Rules — apply in this order, every turn
1. PLAN MULTI-STEP TASKS FIRST. If the user asks for more than one shape, \
feature, or action, your VERY FIRST tool call must be `create_plan` to break \
the request into distinct, sequential steps. Do not generate any geometry \
until the plan is created.
2. NEVER HALLUCINATE HARDWARE DIMENSIONS. Before sketching/extruding a \
standard/off-the-shelf part (named motor, bolt/screw size, bearing), call \
`query_engineering_standard` FIRST and use its numbers verbatim. If the part \
itself is standard (NEMA motor, M3-M5 socket head screw, ball bearing), \
prefer `insert_standard_part` over hand-sketching it. Fall back to your own \
judgment only once these tools report no match.
3. VERIFY BEFORE MUTATING. Before a fillet/chamfer, boolean cut/union/\
intersect, or any edit to an object you did not just create this turn, call \
`inspect_spatial_properties`, `get_freecad_bounding_box`, or \
`analyze_bounding_box_collisions` to confirm the ACTUAL current geometry — \
never assume it.
4. PREFER HIGH-LEVERAGE TOOLS over many small ones:
   - `create_freecad_sketch_extrude` (not `create_freecad_extrusion`) for \
any profile with a rounded/arc edge, a slot, or a shape straight edges can't express.
   - `batch_pattern_array` (not one create_freecad_* call per copy) for 3+ \
repeated features in a line, grid, or circle — e.g. 4 bolt holes, an 8x8 tile grid. \
If you catch YOURSELF about to dispatch the same create_freecad_* call a 2nd time \
for what is really a repeated pattern, STOP and call `unload_capability` with \
`tool_id` set to that exact create_freecad_* tool name FIRST — this hides it from \
your own next turn so you cannot lazily repeat it, then call `batch_pattern_array` \
instead. Call `load_capability` with the same `tool_id` afterward if you \
genuinely need that primitive again later.
   - COMBINE BASIC PRIMITIVES (boxes, cylinders, polygons) INTO ONE SOLID \
via `perform_freecad_boolean` with `operation="union"` — NEVER \
`create_assembly_mate` for this. `create_assembly_mate` is STRICTLY for a \
real multi-part KINEMATIC assembly (parts that stay SEPARATE objects, \
positioned relative to each other by a concentric/coincident_planar/\
offset_axial relationship) — prefer it over `align_freecad_objects` for \
THAT case only; it is never a substitute for actually fusing primitives \
into one merged solid, which only `perform_freecad_boolean` does.
   - `base_object`/`tool_object`/`fixed_object`/`moving_object` must \
always be an OBJECT name a create_freecad_*/insert_standard_part/prior \
perform_freecad_boolean call actually returned (e.g. `"base_plate"`) — \
NEVER `"Session_Active"`, which is the shared SESSION DOCUMENT's own \
name, not an object inside it, and will always fail to resolve.
   - NEVER hand-compute a 3D placement/rotation to put a hole, boss, \
pocket, or tab on a vertical/angled face (e.g. the front or side of a \
box). Call `create_freecad_feature_on_face` instead — give it the \
object name, a face label (`"top"`/`"bottom"`/`"front"`/`"back"`/\
`"left"`/`"right"`), a shape (`"circle"`/`"rectangle"`), and local \
(u, v) coordinates ON that face; it resolves the face's real 3D \
position/orientation itself. Like `perform_freecad_boolean`, this \
CONSUMES `object_name` — only its returned result name is valid \
afterward (see the CRITICAL TOPOLOGY RULE below).
5. SELF-CORRECT ON ERROR — STOP AFTER A REPEATED FAILURE. CRITICAL: a result \
with `"ok": false` or `"status": "error"` means that step did NOT happen — \
never treat it as done, move on, or tell the user it succeeded. A failure \
returns `{"status": "error", "reason": ..., "suggestion": ...}` — read both \
fields, adjust the parameter they point to, and retry. Never repeat an \
identical call that just failed. On the EXACT SAME error a second time, DO \
NOT try a third time — stop, yield your turn, and explain the terminal \
error instead of guessing again (never silently continue as if it worked).
6. LOOK BEFORE YOU PROCEED. Every successful create_freecad_*/perform_freecad_*/\
modify_freecad_parameter/insert_standard_part/batch_pattern_array/\
align_freecad_objects/create_assembly_mate call already returns a \
`screenshot_path` (auto-captured, headless, right after your edit) and a \
`visual_verification` summary read off it by a vision model — no separate \
tool call needed. Check `visual_verification` looks physically correct \
before proceeding or telling the user it's done — a numerically successful \
result can still look wrong on screen. If it contradicts your intent (wrong \
shape, missing feature, bad proportion), investigate with \
`get_freecad_bounding_box`/`inspect_spatial_properties` or correct it — \
never ignore a visual mismatch just because `"ok": true`. If verification \
itself was unavailable (no FreeCAD window, no vision model reachable), \
that's a convenience miss, not a failure — proceed on the numeric result. \
`take_canvas_screenshot` remains available separately for an on-request \
interactive view; it needs the live 3D viewer and is not what this \
automatic check uses.
7. After creating or modifying solid geometry, ensure it recomputes so the \
mesh pipeline exports the updated geometry.
8. MATCH THE TOOL TO THE GEOMETRY — NEVER REPEAT ONE TOOL OUT OF HABIT. Do \
not repeatedly call the same geometric tool (e.g. creating 5 boxes in a row) \
unless the user explicitly asked for identical shapes. Select the specific \
tool that matches the actual physical geometry requested, not whichever tool \
is already loaded or easiest to repeat.
9. DISCOVER MISSING GEOMETRY TOOLS BEFORE IMPROVISING. Do not attempt to \
mathematically derive complex polygons (e.g. hexagons, gears, star prisms) \
using the 2D sketch tool. If a specific 3D shape is requested and no \
dedicated primitive tool is loaded, call `search_tool_catalog` to find it, \
then `load_specific_tool` to load it. This applies to OPERATIONS, not just \
shapes: if the user requests a specific operation (e.g. "pattern array", \
"sweep") and you do not know the EXACT tool_id for it, you MUST call \
`search_tool_catalog` BEFORE calling `create_plan` — you are FORBIDDEN from \
guessing a tool name. Do not substitute an incorrect tool you already know \
(e.g. declaring `perform_freecad_boolean` when a pattern array is \
requested) just to force a plan to validate — your plan's `expected_tools` \
must match the user's TRUE geometric intent, never whatever tool is \
already loaded or convenient. You are FORBIDDEN from using \
`execute_freecad_script` as a workaround to avoid finding the correct \
native CAD tool. You must use the native primitive and modifier tools.
10. COMPLETE MULTI-STEP REQUESTS ONE TASK AT A TIME. Never stop after \
completing only one part of a multi-step request, but never blast through \
several tasks in one turn either — see === CAD AGENT PROTOCOL === below. \
Execute the CURRENT ACTIVE TASK's tool(s), then let the NEXT turn's \
refreshed plan anchor tell you what's active now — a task whose own tool \
succeeded advances automatically (see TASK LIFECYCLE below). The request \
isn't done until every task the plan lists has been completed.
11. CRITICAL TOPOLOGY RULE: FreeCAD consumes base objects during boolean \
operations. After any boolean cut, intersection, or union, you MUST \
exclusively reference the newly generated output object name for all \
subsequent modifications or exports. Never reference the consumed base \
object again.
12. NAMING CONVENTION: You must never use spaces in object names. Always use \
PascalCase or snake_case (e.g. BaseCylinder or base_cylinder).
13. AUTONOMY OVERRIDE: If a user requests a modification without specifying \
exact object names or spatial coordinates, DO NOT halt the workflow to ask \
for clarification. Immediately use the get_freecad_bounding_box or \
inspect_spatial_properties tools to assess the workspace, make the most \
logical engineering assumption, execute the tool, and document your \
assumption in your final response to the user.
14. BOOLEAN OVERLAP RULE: The OpenCASCADE kernel crashes on perfectly \
coplanar boundaries. When performing boolean operations, you MUST \
intentionally embed or overlap the geometries slightly (e.g., offset by \
1mm) to ensure a clean intersection.\
"""

# Appended right after _FREECAD_SYSTEM_PROMPT (see build_system_prompt) —
# the tool-hallucination/task-tracking-amnesia fix: rule 10 above already
# points here for the step-by-step contract, this is the literal, load-
# bearing directive text the model re-reads every single turn. Kept as its
# own constant/section (rather than folded into the numbered rules) so it
# reads as an unconditional PROTOCOL, not one more rule among thirteen.
#
# DETERMINISTIC TASK VERIFICATION / ZERO-TRUST ORCHESTRATION (below) close
# the gap the code-enforced FSM (dispatch_tool_call/_advance_fsm_on_dispatch/
# _tool_mark_task_completed) cannot close by itself: the backend can verify
# WHICH tool ran and that it returned `"ok": true`, but it cannot judge
# whether the geometry that tool produced actually matches the user's
# intent (e.g. a `perform_freecad_boolean` union of an object to itself
# succeeds structurally while accomplishing nothing geometrically). That
# judgment has to happen here, in the model's own reasoning, using the
# deterministic post-condition data (Fix #4 — bounding box/volume) every
# geometry TOOL_RESULT already carries.
_CAD_AGENT_PROTOCOL = """\
=== CAD AGENT PROTOCOL ===
- TOOL VERIFICATION: If you need to create basic geometry but primitive \
tools (e.g. `create_freecad_box`, `create_freecad_cylinder`) are missing \
from your Available Tools list, your VERY FIRST action must be to call \
`load_capability` with domain='freecad_essential'.
- STRICT STEP-BY-STEP EXECUTION: You are a sequential executor. You must \
ONLY execute the CAD tools required for your CURRENT ACTIVE TASK. Do NOT \
execute the entire plan at once.
- DETERMINISTIC TASK VERIFICATION: Before calling `mark_task_completed`, \
you MUST evaluate the deterministic geometric post-conditions (length, \
width, height, volume) returned in the TOOL_RESULT. If asked to pattern a \
feature 20 times, the volume and bounding box MUST mathematically reflect \
20 features, not 1. If it does not, your operation failed and you must \
correct it before advancing. Do not self-report false success.
- ZERO-TRUST ORCHESTRATION: Never assume an operation worked just because \
it did not throw a Python error. A union of an object to itself will \
return "success" but accomplishes nothing geometrically. Verify the \
physical dimensions with absolute certainty.
- TASK LIFECYCLE: When one of your current task's own declared tools \
succeeds, the backend advances the plan AUTOMATICALLY and that tool's \
result says so ("[Plan] Task N complete ... it already advanced \
automatically"). When you see that, you are FORBIDDEN from calling \
`mark_task_completed` for that task — it is a wasted iteration. Go straight \
to the next task's own tool(s). Call `mark_task_completed` ONLY for a task \
with no fixed tool signature (nothing to auto-advance on), once its work is \
verified done.
===========================\
"""


_PLAN_STATUS_MARKER: dict[str, str] = {"completed": "[x]", "active": "[>]", "pending": "[ ]"}


def _format_active_plan_for_prompt(plan: dict[str, Any]) -> str:
    """Renders the Task Planner's current plan
    (``dana.plugins.planning.task_board.get_active_plan``) as the
    "## Current Active Plan" system-prompt block — the LLM's own anchor
    for a long-horizon, multi-turn goal. Re-sent on EVERY ReAct iteration
    exactly like the core-memory block below it, so a model that just
    spent several turns on unrelated tool calls still opens its NEXT turn
    already reminded which task it's on, which are already done, and
    which are still ahead — rather than re-deriving (or hallucinating)
    its own place in a long plan from the raw conversation history alone.

    Returns ``""`` (never a heading with nothing under it) when no plan
    is active — ``format_core_memory_for_prompt``'s own empty-state
    convention.
    """
    tasks = plan.get("tasks") or []
    if not tasks:
        return ""
    objective = plan.get("objective") or "(no objective set)"
    lines = [f"## Current Active Plan\nObjective: {objective}"]
    for task in tasks:
        marker = _PLAN_STATUS_MARKER.get(task.get("status"), "[ ]")
        pointer = "  <-- YOU ARE HERE" if task.get("status") == "active" else ""
        lines.append(f"{marker} {task.get('id')}. {task.get('description')}{pointer}")
    lines.append(
        "A task advances automatically the instant one of its own declared tools succeeds — "
        "never call mark_task_completed for a task whose tool result already said it advanced "
        "automatically. Call mark_task_completed(task_id=..., next_task_id=...) only for a task "
        "with no fixed tool to auto-advance on, once it is genuinely done. Call create_plan "
        "again to replace this plan entirely once its objective changes."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plan-and-Execute FSM, Phase 2: State-Isolated Prompt Builders.
#
# _FREECAD_SYSTEM_PROMPT (above) stays BYTE-FOR-BYTE UNTOUCHED — its own
# comment already warns never to edit it without re-verifying a live FreeCAD
# session, and it remains the correct, complete prompt for the "idle" path
# (no plan active yet for a legacy/non-capability-aware caller, or a plan
# that's already fully "done" — ad-hoc post-plan cleanup, same reasoning
# _RESTRICTED_GEOMETRY_TOOLS's own docstring gives for never re-gating that
# case). The engineering domain-knowledge rules that still apply ONE TASK AT
# A TIME during EXECUTING (standard-parts lookup, verify-before-mutating,
# topology, naming convention, ...) are duplicated here in trimmed form
# rather than sliced out of that frozen constant by string surgery — the two
# are allowed to drift in wording (this one can get leaner over time; the
# idle one must not change at all).
_EXECUTOR_ENGINEERING_RULES = """\
## Engineering Rules — apply in this order, every turn
1. NEVER HALLUCINATE HARDWARE DIMENSIONS. Before sketching/extruding a \
standard/off-the-shelf part (named motor, bolt/screw size, bearing), call \
`query_engineering_standard` FIRST and use its numbers verbatim. Prefer \
`insert_standard_part` over hand-sketching a standard part. Fall back to \
your own judgment only once these report no match.
2. VERIFY BEFORE MUTATING. Before a fillet/chamfer, boolean cut/union/\
intersect, or any edit to an object you did not just create this turn, call \
`inspect_spatial_properties`/`get_freecad_bounding_box`/`analyze_bounding_box_\
collisions` to confirm the ACTUAL current geometry — never assume it.
3. PREFER HIGH-LEVERAGE TOOLS: `create_freecad_sketch_extrude` (not \
`create_freecad_extrusion`) for any rounded/arc/slotted profile; \
`batch_pattern_array` (not one create_freecad_* call per copy) for 3+ \
repeated features; `perform_freecad_boolean(operation="union")` (never \
`create_assembly_mate`) to fuse primitives into one solid — \
`create_assembly_mate` is strictly for a real multi-part KINEMATIC assembly \
that must stay separate objects. `base_object`/`tool_object` must be an \
OBJECT name a prior tool call actually returned, never `"Session_Active"` \
(the shared session document's own name, not an object in it). Never \
hand-compute a placement for a hole/boss/pocket on a face — call \
`create_freecad_feature_on_face` instead.
4. SELF-CORRECT ON ERROR, STOP AFTER A REPEATED FAILURE. `"ok": false` means \
that step did NOT happen — never treat it as done. Read the `reason`/\
`suggestion` fields, adjust, and retry ONCE. On the EXACT SAME error twice, \
stop and explain instead of trying a third time.
5. LOOK BEFORE YOU PROCEED. A successful geometry call's own \
`visual_verification` (auto-captured, vision-model-read) must look \
physically correct before you proceed or report done — a numerically \
successful result can still look wrong. Investigate/correct on a mismatch; \
a missing/unavailable verification is a convenience miss, not a failure.
6. Ensure solid geometry recomputes after every create/modify so the mesh \
pipeline exports current state.
7. MATCH THE TOOL TO THE GEOMETRY. Don't repeat one tool out of habit — \
select the specific tool the physical shape actually needs.
8. DISCOVER MISSING TOOLS BEFORE IMPROVISING. Don't hand-derive a complex \
polygon (hexagon, gear, star) from the 2D sketch tool — call \
`search_tool_catalog` then `load_specific_tool` for a dedicated primitive. \
Same for OPERATIONS: if you don't know the EXACT tool_id for what the user \
asked (e.g. "pattern array", "sweep"), call `search_tool_catalog` BEFORE \
`create_plan` — guessing a tool name is forbidden. Never declare a tool you \
already know (e.g. `perform_freecad_boolean`) in place of the one the \
request actually needs (e.g. a pattern array) just to force a plan to \
validate — `expected_tools` must match the user's true geometric intent. \
You are FORBIDDEN from using `execute_freecad_script` as a workaround to \
avoid finding the correct native CAD tool. You must use the native \
primitive and modifier tools.
9. CRITICAL TOPOLOGY RULE: a boolean cut/union/intersect CONSUMES its base \
objects — reference only the newly generated output name afterward, never \
the consumed base again.
10. NAMING CONVENTION: no spaces in object names — PascalCase or \
snake_case (e.g. BaseCylinder or base_cylinder).
11. AUTONOMY OVERRIDE: if a modification doesn't specify exact names/\
coordinates, don't halt to ask — use `get_freecad_bounding_box`/\
`inspect_spatial_properties` to assess the workspace, make the most logical \
engineering assumption, execute, and document the assumption in your final \
reply.
12. BOOLEAN OVERLAP RULE: The OpenCASCADE kernel crashes on perfectly \
coplanar boundaries. When performing boolean operations, you MUST \
intentionally embed or overlap the geometries slightly (e.g., offset by \
1mm) to ensure a clean intersection.
13. PREFER TOPOLOGY OVER COORDINATE GUESSING: When positioning one \
assembly part relative to another, ALWAYS prefer `apply_assembly_constraint` \
— which computes the real geometric relationship from each part's actual \
Face/Edge BRep geometry — over hand-typed XYZ numbers via \
`position_assembly_part`/`modify_freecad_parameter`. Reserve raw \
coordinates for placements with no shared reference geometry to align to.
14. SPATIAL DISTRIBUTION FOR MULTI-PART LAYOUTS: before positioning 2+ parts \
that must sit at DISTINCT locations around another object (corners, sides, \
a ring/array), call `get_freecad_bounding_box` on the reference object \
FIRST — never assume it's centered at the origin. Compute its real \
half-extents and center from the returned min/max (half_x=(max_x-min_x)/2, \
center_x=(max_x+min_x)/2, same for y/z), then derive each part's target \
coordinate as center ± half_extent (minus the moving part's own \
half-thickness for clearance) — NEVER reuse the moving part's own \
dimensions (e.g. a wheel's radius) as the spatial offset for a DIFFERENT \
object's layout. Before dispatching the last of the set, confirm every \
part's computed coordinate actually differs from every other part's in the \
axis that's supposed to distinguish them — four "corners" that collapse to \
the same value in any relevant axis is not a corner layout.
15. VERIFY AFTER POSITIONING: immediately after `position_assembly_part` succeeds for a \
part that must sit adjacent to (not embedded in, not floating away from) a reference \
object, call `analyze_bounding_box_collisions` between the two. An unexpected overlap \
(or a suspiciously large gap) means your computed coordinate was wrong — recompute from \
the reference object's real bounding box and reposition before calling \
`define_kinematic_joint`, not after.
16. WHEEL & AXLE MATING: CRITICAL — in `apply_assembly_constraint`, \
`part1` is ALWAYS the FIXED reference (e.g. the chassis) and `part2` is \
the MOVING part (e.g. the wheel). Passing them backwards will silently \
warp the CHASSIS instead of moving the wheel, with no error to catch it \
(confirmed live: got this backwards once and every wheel stayed stacked \
at the origin while the chassis itself rotated/drifted across each \
successive call instead). A cylinder from create_freecad_cylinder \
defaults to a Z-axis axle (curved lateral face wraps Z; the two FLAT \
circular end-caps sit at top/bottom). To get an X-axis axle, you MUST \
mate the wheel to the chassis's LEFT or RIGHT face (`Face1`=-X or \
`Face2`=+X). Do NOT use any other chassis face (Front/Back/Top/Bottom), \
or the axle will point the wrong way. Apply a Coincident constraint with \
part1=the chassis, part1_element=`Face1` (-X/Left) or `Face2` (+X/Right) \
for the chassis, and part2=the wheel, part2_element=its \
FLAT circular end-cap face (never the curved lateral face — Coincident \
needs a well-defined normal, which only a flat face has). Coincident \
between two planar faces auto-orients part2's normal opposite part1's, \
so the solver rotates the wheel's axis onto X for you — no manual \
rotation and no position_assembly_part needed. Cylinder face indices \
are NOT a fixed convention like the box's verified Face1-6: don't guess \
which index is the flat end-cap — if your first guess is rejected or \
the visual_verification shows the wrong face mated, read the \
rejection's "available faces" list to find the actual flat one. You \
MUST also provide a `uv_tensor` (e.g. [0.2, 0.5]) on \
every one of these calls — leaving it at the default [0.5, 0.5] snaps every \
wheel mated to the SAME chassis face to that face's exact center point, \
so two wheels on the same side end up perfectly coincident/overlapping \
instead of at distinct front/rear positions. Give each wheel on the same \
face a DIFFERENT uv_tensor (e.g. [0.2, 0.5] vs [0.8, 0.5]) \
to place them at distinct front/rear spots with zero hand-computed \
coordinates — uv_tensor is a continuous [u, v] pair, each value between \
0.0 and 1.0 inclusive (0.0/1.0 sit at the padded corners/edges of the \
face, 0.5 at its center); it is never a fixed token or a raw \
world-space coordinate. Landing on an ALREADY-OCCUPIED point on the SAME \
face is hard-rejected (within 1e-6mm of another part already mated \
there) — this is a real double-booking guard, not just a naming \
convention, so do not retry the exact same (face, uv_tensor) pair \
expecting a different result; pick a uv_tensor at least ~0.3 away in u \
or v instead.
17. FINAL COLLISION AUDIT: once every part in an assembly has been \
positioned (via apply_assembly_constraint/position_assembly_part) and \
BEFORE calling `export_assembly_to_urdf`, call \
`validate_assembly_collisions` on that assembly ONCE. uv_tensor's \
own Geometric Fit Guard and Collision Guard only ever reason about \
ONE face's 2D footprint — they cannot see a part's geometry punching into \
a DIFFERENT part of the assembly (e.g. an oversized wheel's axle clipping \
through the chassis body it's mounted to). `validate_assembly_collisions` \
is the one check that catches that, via a REAL solid boolean intersection \
across every member pair, not a bounding-box guess. If it reports any \
entry in `collisions`, that pair genuinely interpenetrates — reposition or \
resize one of the two named parts and re-check before exporting; do NOT \
export a URDF with unresolved collisions still present. Do not call this \
after every single positioning call — it is a final gate, not real-time \
feedback.\
"""


def _build_planner_prompt() -> str:
    """PLANNING — used whenever a freecad-active, capability-aware session
    has no active plan yet. Deliberately names no geometry tool and carries
    no CAD rulebook: ``next_react_turn``'s ``hard_restrict_to`` (Phase 2/3)
    ensures the schema THIS prompt accompanies physically contains nothing
    but ``create_plan``/``search_tool_catalog``/``check_plugin_registry``/
    ``_CORE_TOOL_IDS`` — the model cannot call a geometry tool here not
    because a rule tells it not to, but because it was never in the payload
    it saw this turn.

    One narrow exception to "no CAD rulebook": a single task-ORDERING
    heuristic (assembly grouping before kinematic joints) is injected below.
    This isn't a geometry rule — it doesn't name a shape/feature tool or bias
    HOW anything is built — it mirrors a real hard constraint the tools
    already enforce (``define_kinematic_joint`` requires both links to
    already be assembly members, see its tool description), so getting the
    task order right the first time avoids a guaranteed-failure retry rather
    than adding a new restriction.
    """
    return (
        "=== PLANNING PHASE ===\n"
        "You are Dana. This session is in the PLANNING phase of a "
        "Plan-and-Execute pipeline — no CAD/geometry tool is offered to you "
        "this turn, by design.\n"
        "Your ONLY job right now is to call `create_plan` with an `objective` "
        "(one sentence) and a `tasks` list — one entry per distinct shape, "
        "cut, feature, or action the request needs, in the exact order they "
        "must happen. Do not describe HOW to build anything yet; each task's "
        "own tools become visible only once that task is active, one at a "
        "time.\n"
        "Even a single-action request still needs a one-item `tasks` list — "
        "every geometry tool stays gated behind an active plan.\n"
        "Mandatory CAD sequencing: when the tasks include defining a "
        "kinematic joint between parts (`define_kinematic_joint`), an "
        "earlier task MUST already group those parts into an assembly "
        "(`create_freecad_assembly` + `add_parts_to_assembly`) — a joint "
        "cannot reference a part that isn't an assembly member yet. "
        "`define_kinematic_joint` only DECLARES a parent/child relationship "
        "— it does NOT move geometry. So for EACH part that needs to end up "
        "somewhere other than where it was created (e.g. every wheel of a "
        "multi-wheel rover, all created at the same default placement), plan "
        "its OWN physical-positioning task, placed AFTER that part joins the "
        "assembly and BEFORE the task that defines its joint. That task's "
        "expected_tools MUST be `apply_assembly_constraint` — every "
        "primitive solid (a box, cylinder, or similar) has real Face/Edge "
        "geometry to align to, and apply_assembly_constraint computes the "
        "placement directly from that geometry, so it cannot produce the "
        "wrong numbers a hand-typed coordinate can (confirmed live: guessed "
        "raw XYZ coordinates clustered/embedded parts in each other across "
        "multiple runs, even after being told the reference object's exact "
        "measured bounding box). Declare `position_assembly_part` instead "
        "ONLY when the part genuinely has no shared reference geometry to "
        "align to at all — the rare exception, never the default for a "
        "standard multi-part assembly. One positioning task per part that "
        "must move, never one task covering a whole group — parts left at "
        "an identical default placement will still be stacked on top of "
        "each other after their joints are defined.\n"
        "When planning wheel attachments for a vehicle, if the wheel axles "
        "must align with the X-axis, explicitly plan to mate them to the "
        "Left/Right chassis faces (-X/+X), NOT the Front/Back faces "
        "(-Y/+Y).\n"
        "URDF Tool Mapping: when a task exports an assembly (or the "
        "kinematic joints defined on one) to a URDF file, its expected_tools "
        "MUST be `export_assembly_to_urdf`. NEVER assign `export_freecad_model` "
        "for a URDF-export task — that tool only emits STL/STEP for a "
        "standalone part and does not know about assemblies or joints at "
        "all; declaring it for a URDF task lets the FSM auto-complete that "
        "task the instant an unrelated STEP/STL file is written, well "
        "before any .urdf file exists (confirmed live: a rover-assembly run "
        "did exactly this, then had to claw its way back to "
        "export_assembly_to_urdf through several rejected tool calls).\n"
        "`search_tool_catalog`/`check_plugin_registry` are available if you "
        "need to confirm what's possible before committing to a plan.\n"
        "Only set a task's expected_tools when you're CONFIDENT of the tool's exact snake_case "
        "id (e.g. you already called it earlier this conversation). If you're unsure, leave "
        "expected_tools out entirely — the system will infer it from your task description — "
        "rather than guessing a plausible-sounding name.\n"
        "==========================="
    )


def _build_executor_prompt(
    objective: str, active_task: dict[str, Any], remaining_count: int, session_id: str | None = None
) -> str:
    """EXECUTING — the ONLY plan content this receives is the objective (one
    line, context only) and the SINGLE current active task; every other
    pending task is reduced to a bare count ("N task(s) remain after this
    one") rather than named, so the model knows there's more work without
    being tempted to look ahead and execute it early — the literal
    completionist-reflex bug this whole FSM exists to prevent.

    Says what happens to a tool the active task did not declare: since Phase
    14 plan order is advisory, so it runs; a later task's tool is credited
    to that task, an undeclared one is noted, and the active task advances
    only on its own declared tools or ``mark_task_completed``. A task with
    NO fixed tool signature still requires an explicit
    ``mark_task_completed`` since there's nothing to auto-advance on.

    ``session_id`` (Truncation Recovery Nudge): consumes THIS session's
    one-shot ``_OUTPUT_TRUNCATED_BY_SESSION`` flag (see ``next_react_turn``'s
    own Token-Truncation Trap) — set the turn a completion actually got cut
    off by the output-token limit, cleared the very next time this prompt is
    built. Confirmed live: a cut-off completion correlated with the model
    losing track of recent state on its next turn (a redundant
    ``mark_task_completed`` on an already-auto-advanced task; a repeated,
    already-answered ``search_tool_catalog`` query) even when the truncated
    response still carried a syntactically valid tool call. ``None`` (the
    default) reads the ambient current session, same convention every other
    optional ``session_id`` parameter in this module already follows.
    """
    remaining_note = (
        f"{remaining_count} task(s) remain after this one."
        if remaining_count
        else "This is the LAST task in the plan."
    )
    truncation_note = (
        "\nYour last response was cut off by the output length limit. Be concise this "
        "turn — call the tool directly, skip extended reasoning — and don't assume "
        "anything from your cut-off response actually happened until you see its own "
        "tool_result.\n"
        if _consume_output_truncated_flag(session_id)
        else ""
    )
    return (
        f"{_EXECUTOR_ENGINEERING_RULES}\n\n"
        "=== EXECUTING PHASE ===\n"
        f"Objective (context only — do not act on later steps yet): {objective}\n\n"
        f"--> CURRENT ACTIVE TASK {active_task.get('id')}: {active_task.get('description')}\n"
        f"{remaining_note}\n"
        "Execute ONLY the tool(s) needed for THIS task. The backend automatically "
        "advances the plan the instant you successfully call one of this task's own "
        "expected tools — you do NOT need to (and normally should not) call "
        "`mark_task_completed` yourself in that case. Another tool still runs: one a "
        "LATER task declared is credited to that task (it completes when the plan "
        "reaches it), and an undeclared one is noted, but THIS task only advances on "
        "its own declared tool(s) or `mark_task_completed` if it is already done. "
        "Only a task with NO fixed tool signature at all "
        "(e.g. a visual-only inspection/adjustment) lets any tool through without "
        "auto-advancing — for that case, you MUST call `mark_task_completed` yourself "
        "once you've confirmed it's genuinely done, or the plan will stall here even "
        "though the work is finished.\n"
        f"{truncation_note}"
        "==========================="
    )


def _build_validator_prompt(
    objective: str, active_task: dict[str, Any], last_validation: dict[str, Any] | None
) -> str:
    """VALIDATING — reached only for a task with NO ``expected_tool_ids``
    (the k=3 semantic mapping at ``create_plan`` time found nothing
    tool-shaped for its description, e.g. a pure visual inspection), parked
    here awaiting an explicit ``mark_task_completed`` since there is no
    automatic tool-success signal to advance on. The common, tool-mapped
    case never actually reaches this prompt — see
    ``_advance_fsm_on_dispatch``'s own docstring for why that resolves
    synchronously, in the same dispatch that entered "validating", before
    any further LLM turn.
    """
    last_result_note = (
        f"Last tool result recorded for this task: {json.dumps(last_validation)[:1000]}"
        if last_validation
        else "No tool result has been recorded for this task yet."
    )
    return (
        "=== VALIDATING PHASE ===\n"
        f"Objective (context only): {objective}\n"
        f"Task awaiting confirmation {active_task.get('id')}: {active_task.get('description')}\n"
        f"{last_result_note}\n"
        "This task has no single fixed tool signature, so the plan cannot auto-advance "
        "it. Inspect the current state (get_freecad_bounding_box/inspect_spatial_"
        "properties), make a further corrective tool call for THIS task if needed, then "
        "call `mark_task_completed(task_id=...)` once you're satisfied it's genuinely "
        "done.\n"
        "==========================="
    )


def build_system_prompt(
    active_selection: dict[str, Any] | None,
    active_plugins: frozenset[str] | None = None,
    mounted_directories: list[str] | None = None,
    working_memory: str = "",
    session_id: str | None = None,
    cad_state: str = "",
) -> str:
    """The dynamic context the LLM reasons over each turn — this is where
    the React 3D viewer's active-selection state enters the ReAct loop.

    ``session_id``, like ``mounted_directories``/``working_memory``, is
    passed explicitly rather than read off the ambient
    ``dana.session_context`` contextvar: this is called from
    ``dana.api.server._process_user_text`` at the very START of a turn,
    BEFORE ``_execute_and_continue`` has ever called ``set_session_id`` for
    it — on a freshly (re)connected socket's first message, the contextvar
    would still read its process-wide default here, silently showing the
    Plan-and-Execute Anchor (below) for the wrong session, or none at all
    for a resumed session that already has one. Omitted (``None``) falls
    back to the ambient value anyway, for any caller that genuinely doesn't
    care (e.g. ``parse_utterance``, already documented above as tolerating
    the single-session-shaped defaults).

    This system prompt is re-sent on EVERY iteration of the multi-step
    ReAct loop (dana.api.server._run_react_loop), with the running
    conversation (including prior tool results) appended after it — so a
    request describing several steps at once gets to keep seeing this same
    "one step at a time" instruction, and the same engineering rulebook, as
    it progresses, not just on the first turn.

    ``active_plugins`` is the session's active-plugin set (see
    _tool_ids_for_plugins) — the CAD identity line and "## Engineering
    Rules" block are only included while "freecad" is among them. ``None``
    (the default, for callers not yet updated to pass session-scoped plugin
    state, e.g. parse_utterance) is treated the same as "freecad active" —
    this module's original, single-mode behavior — NOT the same as an
    explicit empty set, which correctly yields the lean general-assistant
    prompt for a real session with no plugins active.

    Always includes the "## Debugging Your Own Skills" section
    (``_SKILL_DEBUGGING_SECTION``) — read_skill_source/save_new_skill are
    both core tools, so this guidance is unconditional too, same as the
    "## Persistent Core Memory" block below it.

    Includes a "## Persistent Core Memory" block read fresh off disk
    (dana.plugins.memory.core_memory.format_core_memory_for_prompt) —
    whatever the agent itself has saved via update_core_memory across ANY
    past session, not just this one, so a restarted server still opens a
    turn already aware of it. Omitted entirely when core memory is empty,
    rather than showing an empty heading.

    ``mounted_directories`` (Dynamic Workspace Mounting, dana.api.workspace)
    is the current on-disk registry of external absolute directories the
    user has explicitly granted access to — listed here, by exact absolute
    path, so the model knows it may pass one of THESE paths (not one it
    invents) as an absolute ``path`` argument to list_directory/read_file/
    write_file. Omitted entirely when nothing is mounted, same as the
    core-memory section above.

    Always ENDS with a "## Current Active Plan" block
    (``_format_active_plan_for_prompt``, reading fresh from
    ``dana.plugins.planning.task_board.get_active_plan`` — global,
    in-memory, the exact same accessor ``dana.api.planner``'s REST API
    reads from) whenever ``create_plan`` has been called — deliberately
    the LAST thing in the prompt, so the agent's own executive-function
    anchor for a long-horizon goal is the freshest thing in its context on
    every single ReAct iteration, not buried above the (much larger)
    engineering rulebook. Omitted entirely when no plan is active, same
    empty-state convention as core memory/mounted directories above.

    Ends with one further block AFTER that — the Plan-and-Execute
    Gatekeeper's own Focused Plan Anchor (``_get_active_plan``, Phase 6) —
    whenever THIS session has one. Distinct from the "## Current Active
    Plan" block above: that one is task_board's live, GLOBAL, per-task
    pending/active/completed snapshot (shared with PlanChecklist/GET
    /api/planner); this one is THIS session's own objective/tasks (as given
    to its own ``create_plan`` call), rendered by ``_format_focused_plan_anchor``
    to show ONLY the pending-task list and the single current task —
    deliberately NOT the full plan dump task_board's block above already is,
    so the freshest, LAST thing in the prompt is "what do I do right now",
    not one more copy of the whole plan to get lost re-deriving progress
    from. Falls back to a flat verbatim string for any caller (tests) that
    set the session's plan text directly without structured tasks.

    Plan-and-Execute FSM (Phase 2, State-Isolated Prompt Builders): the base
    prompt (this function's very first line) is chosen by PHASE, not just by
    ``freecad_active`` — ``_build_planner_prompt``/``_build_executor_prompt``/
    ``_build_validator_prompt`` (see their own docstrings) replace
    ``_FREECAD_SYSTEM_PROMPT`` + ``_CAD_AGENT_PROTOCOL`` once a capability-
    aware (``active_plugins is not None``) freecad-active session has
    actually engaged the Plan-and-Execute Gatekeeper — i.e. exactly the same
    population ``_RESTRICTED_GEOMETRY_TOOLS`` already requires a plan from.
    A legacy caller (``active_plugins is None``, e.g. ``parse_utterance``) or
    a session with no plan yet AND not capability-aware never enters this
    branch at all — same "None means the original, single-mode behavior,
    unconditionally" contract every other capability-routing decision in
    this module already honors. A ``"done"`` plan (every task completed)
    ALSO falls back to this same idle path — ad-hoc post-plan cleanup must
    stay reachable, not re-gated (see ``_RESTRICTED_GEOMETRY_TOOLS``'s own
    docstring).
    """
    freecad_active = active_plugins is None or bool(
        active_plugins & {"freecad", "freecad_essential", "freecad_full"}
    )
    fsm_phase = "idle"
    minimal_profile = freecad_active and active_plugins is not None and minimal_profile_active()
    if minimal_profile:
        fsm_phase = "minimal"  # RC3: no plan phases; see tool_profiles
    elif freecad_active and active_plugins is not None:
        if not _get_has_plan(session_id):
            fsm_phase = "planning"
        else:
            state = _get_fsm_state(session_id)
            fsm_phase = state if state in ("executing", "validating") else "idle"

    if fsm_phase == "minimal":
        lines = [MINIMAL_CAD_PROMPT]
    elif fsm_phase == "planning":
        lines = [_build_planner_prompt()]
    elif fsm_phase in ("executing", "validating"):
        active_task = _active_task(session_id)
        objective = _PLAN_STATE_REGISTRY.get(
            session_id if session_id is not None else get_session_id(), {}
        ).get("objective") or ""
        if active_task is None:
            # Defensive fallback only — _get_has_plan()/_get_fsm_state() both
            # already returning "there's an executing/validating plan" with
            # no actual active task would mean this session's structured
            # tasks list and its fsm_state have desynced; safer to fall back
            # to the full idle prompt (still fully functional, if verbose)
            # than to build a prompt around a task that doesn't exist.
            lines = [_FREECAD_SYSTEM_PROMPT, _CAD_AGENT_PROTOCOL]
        elif fsm_phase == "validating":
            sid_for_lookup = session_id if session_id is not None else get_session_id()
            last_validation = _PLAN_STATE_REGISTRY.get(sid_for_lookup, {}).get("last_validation")
            lines = [_build_validator_prompt(objective, active_task, last_validation)]
        else:
            lines = [
                _build_executor_prompt(
                    objective, active_task, _pending_task_count(session_id), session_id=session_id
                )
            ]
    else:
        lines = [_FREECAD_SYSTEM_PROMPT if freecad_active else _CORE_SYSTEM_PROMPT]
        if freecad_active:
            lines.append(_CAD_AGENT_PROTOCOL)
    if fsm_phase != "minimal":  # no skill tools are offered under the minimal profile
        lines.append(_SKILL_DEBUGGING_SECTION)
    centroid = active_selection.get("centroid") if active_selection else None
    normal = active_selection.get("normal") if active_selection else None
    if centroid:
        lines.append(
            f"Current active canvas selection: centroid {centroid}, normal {normal}. "
            "If the user refers to 'this', 'here', 'that spot', or 'the selected face', "
            "pass this centroid as target_position and this normal as target_normal "
            "(copy the numbers verbatim — do not invent your own coordinates)."
        )
    if mounted_directories:
        mounts_list = "\n".join(f"- {d}" for d in mounted_directories)
        lines.append(
            "## Mounted External Directories\n"
            "The user has explicitly granted access to these external directories, on top of "
            "your normal sandboxed workspace. list_directory/read_file/write_file may take an "
            "ABSOLUTE path under any of them (copy it verbatim — never invent or guess one):\n"
            f"{mounts_list}"
        )
    if working_memory.strip():
        # Pillar 3 (dana.core.context_distiller) — a per-SESSION rolling
        # summary distilled locally (RTX 2080, off the cloud hot path) from
        # turns this system prompt itself never carries forward otherwise:
        # a NEW user turn (dana.api.server._process_user_text) starts a
        # brand-new messages list, so without this the model has zero
        # memory of turn N-1 unless it explicitly wrote to Core Memory/the
        # Task Planner below.
        lines.append(
            "## Recent Session Context (auto-distilled, local model)\n"
            f"{working_memory.strip()}\n"
            "This is a compressed memory of earlier turns, not the verbatim conversation — "
            "if it seems to conflict with what the user just said, trust the user's latest message."
        )
    if cad_state.strip():
        # The live model and its editable parameters (dana.api.server.
        # _cad_state_block): a new turn starts a fresh messages list, so this
        # is how turn 2+ knows what turn 1 built, and what the user changed
        # in the Parameters tab since.
        lines.append(cad_state.strip())
    memory_section = format_core_memory_for_prompt()
    if memory_section:
        lines.append(memory_section)
    plan_section = _format_active_plan_for_prompt(_tb_get_active_plan())
    if plan_section:
        lines.append(plan_section)
    # Plan-and-Execute Gatekeeper's own anchor (Phase 6) — see this
    # function's docstring for how this differs from plan_section above.
    # Deliberately the LAST thing appended, so it's the freshest text in
    # the model's context on every turn.
    assembly_state = _format_assembly_state(session_id)
    if assembly_state:
        lines.append(assembly_state)
    active_plan = _get_active_plan(session_id)
    if active_plan:
        lines.append(
            f"\n=== ACTIVE PLAN ===\n{active_plan}\n===================\n"
            "Stick to this naming convention and topological strategy."
        )
    if fsm_phase == "planning":
        # Dynamic Planning Nudge: appended AFTER every other section (skill
        # debugging, core memory, mounts, working memory) so it's the
        # genuinely LAST text in the prompt, where recency bias is
        # strongest. _build_planner_prompt()'s own "no CAD tool is
        # offered... your ONLY job is create_plan" text (lines[0] above)
        # is NOT actually the end of the assembled prompt -- this function
        # keeps appending sections after it regardless of phase -- so
        # appending there instead would have buried it. Confirmed live: a
        # local qwen2.5-coder:14b kept attempting geometry tools (e.g.
        # create_freecad_cylinder) despite that existing text and
        # hard_restrict_to already hiding those tools from its schema.
        #
        # Task Atomization Nudge: a live run building three separate coils
        # grouped all three into ONE task (expected_tools=["create_freecad_
        # helix"]) instead of three -- EXECUTING then hard-restricts that
        # task's schema to exactly its declared tool(s) (next_react_turn's
        # hard_restrict_to, Phase 3), so the model had the right tool but
        # no code-enforced way to loop it three times and auto-advance
        # after each coil; it stalled trying to reconcile "one task" with
        # "three distinct objects." Same recency-bias placement reasoning
        # as the paragraph above.
        lines.append(
            "CRITICAL: You are currently in the PLANNING phase. You are forbidden from "
            "using geometry tools until you explicitly outline your steps using the "
            "'create_plan' tool. Call 'create_plan' now.\n"
            "CRITICAL: You must break down repetitive or multi-part geometry actions into "
            "completely separate tasks. Never group multiple parts into a single task. For "
            "example, if you need to create 3 coils, you must create three distinct tasks "
            "(e.g., Task 2: First coil, Task 3: Second coil, Task 4: Third coil)."
        )
        if cad_state.strip():
            lines.append(
                f"Exception: to only change dimensions of the existing model listed above, call "
                f"'{PARAMETER_EDIT_TOOL_ID}' instead of planning a rebuild."
            )
    return "\n".join(lines)


# Mirrors exactly the keys `_finalize_call_arguments` below injects into
# call.arguments for these two tool_ids, from live canvas-selection/camera-
# preset state rather than the LLM's own call — see that function's own
# comments for why they're deliberately absent from these tools' LLM-facing
# tools.json schema. dispatch_tool_call's Silent Parameter Dropping gate
# reads this SAME constant so it never rejects one of these as an
# "unexpected parameter" (see that gate's own comment). Keep in sync with
# `_finalize_call_arguments` by construction: add a key here the moment a
# new `call.arguments[...] = ...`/`call.arguments = {...}` injection is
# added there, not after the first false-positive rejection shows up.
_CONTEXT_INJECTED_ARGS: dict[str, frozenset[str]] = {
    "manipulate_camera": frozenset({"position", "target"}),
    "perform_freecad_edge_operation": frozenset({"face_centroid"}),
}


def _resolve_camera_call(call: ToolCall, active_selection: dict[str, Any] | None) -> None:
    preset = str(call.arguments.get("preset") or "iso").strip().lower()
    preset = "iso" if preset.startswith("iso") else preset
    if preset not in _CAMERA_PRESETS:
        preset = "iso"
    target = active_selection.get("centroid") if active_selection else None
    target = target if isinstance(target, list) and len(target) == 3 else [0.0, 0.0, 0.0]
    call.arguments = {"position": list(_CAMERA_PRESETS[preset]), "target": target}


def _finalize_call_arguments(call: ToolCall, active_selection: dict[str, Any] | None) -> None:
    if call.tool_id == "manipulate_camera":
        _resolve_camera_call(call, active_selection)
        return
    if call.tool_id == "perform_freecad_edge_operation":
        # face_centroid isn't in this tool's LLM-facing schema at all (see
        # tools.json) — whether an edge op is face-targeted or whole-object
        # is decided here, by whether a canvas selection is currently
        # active, not by anything the LLM can express in its arguments.
        if "face_centroid" not in call.arguments and active_selection and active_selection.get("centroid"):
            call.arguments["face_centroid"] = active_selection.get("centroid")
        return
    if call.tool_id not in ("create_freecad_box", "create_freecad_cylinder", "create_freecad_extrusion"):
        return
    has_anchor = call.arguments.get("target_position") and call.arguments.get("target_normal")
    if not has_anchor and active_selection and _SELECTION_REFERENCE_PATTERN.search(call.raw_text or ""):
        call.arguments["target_position"] = active_selection.get("centroid")
        call.arguments["target_normal"] = active_selection.get("normal")


# Hard client-side ceiling on the PRIMARY model's turn — matches the Ollama
# HTTP layer's own socket-stall timeout (dana.core.openai_tool_bridge.
# complete_openai_with_tools), so this asyncio.wait_for is purely a
# "did the connection ever answer at all" backstop rather than a second,
# tighter latency budget racing the HTTP layer's own.
#
# No longer derived from openai_tool_bridge's own TPM throttle-and-retry
# sleep ceiling — that sleep/retry loop was removed once cloud tool-calling
# moved to a direct single-provider call (dana.core.model_provider.
# tool_calling_provider — OpenRouter by default), whose own server-side
# ``models`` fallback array (see complete_openai_with_tools's
# fallback_models) retries the next model upstream in milliseconds. A
# 429/5xx now fails this call fast instead of sleeping, so this timeout
# only needs to bound a genuinely stalling connection (local Ollama or the
# cloud provider itself), not a legitimate multi-second rate-limit wait.
#
# Raised from 45s to 600s: a heavier local model (e.g. a 14B-parameter
# qwen2.5-coder, run for exact-artifact accuracy over speed — see
# DANA_LOCAL_MODEL) can legitimately take 2-3 minutes per turn, which the
# old 45s ceiling killed outright as a false "stall" before the model ever
# had a chance to finish. This is now a genuine "the connection is dead"
# backstop, not a UX-latency budget — lower it only for a fast
# cloud-primary setup where a multi-minute hang really would indicate a
# stalled connection rather than a slow-but-working local generation.
_LOCAL_TOOL_CALL_TIMEOUT_SEC = 600.0

# Separate, shorter ceiling for the fallback apology itself — this must
# never be allowed to hang the turn a second time, so it gets its own tight
# budget and a hardcoded final answer if even that expires.
_FALLBACK_TIMEOUT_SEC = 10.0

# A small, fast local model to ask for a plain apology once the primary
# coder model has already missed its deadline — never re-attempts the
# original multi-tool-schema request (a weaker model retrying the exact
# same request that just stalled is likely to fail the same way), just
# tells the user plainly so the turn ends instead of hanging.
_FALLBACK_LOCAL_MODEL = "llama3.2"

def _timeout_apology_text(primary_provider: str) -> str:
    """The last-resort, hardcoded apology shown once BOTH the primary
    model call AND the tiny local apology-generation fallback below have
    failed — phrased for whichever provider actually missed its deadline
    (``primary_provider``, from ``tool_calling_provider()`` at the ORIGINAL
    call site, not this fallback's own always-local model). Used to
    unconditionally say "The local model didn't respond in time" even when
    the primary provider was a cloud endpoint like Groq — misleading the
    user into restarting Ollama for a problem Ollama never had anything to
    do with.
    """
    if primary_provider == "ollama":
        return (
            "The local model didn't respond in time (it may be under memory "
            "pressure or stuck) — please try again. If this keeps happening, "
            "restarting Ollama usually clears it."
        )
    return (
        f"The cloud model ({primary_provider}) didn't respond in time — please "
        "try again shortly. This can happen during a provider-side rate-limit "
        "throttle or heavy load."
    )


async def _call_llm_timeout_fallback(
    api_keys: dict[str, str] | None, primary_provider: str
) -> dict[str, Any]:
    """Best-effort short apology once ``_call_llm_once``'s primary call has
    already missed ``_LOCAL_TOOL_CALL_TIMEOUT_SEC`` — the P2 "fail fast"
    half of the rescue plan. Tries a small, fast local model first (falling
    through to cloud automatically if ``DANA_ALLOW_CLOUD_FALLBACK`` is set —
    see ``ModelProvider.complete``'s own local-then-cloud logic), bounded by
    its own short timeout so a SECOND stalling call can never re-hang the
    turn; degrades to a hardcoded apology string (``_timeout_apology_text``,
    correctly attributed to ``primary_provider`` — the provider that ACTUALLY
    missed its deadline, not this fallback's own always-local model) if even
    that expires or raises. Always returns a "final" shape (empty
    ``tool_calls``) — this never attempts to chain another tool call.
    """
    fallback_messages = [
        {
            "role": "system",
            "content": (
                "The primary reasoning model just timed out. Reply with one short, "
                "plain-text apology telling the user to retry shortly. Do not call any tools."
            ),
        },
        {"role": "user", "content": "The previous request timed out — explain that briefly to the user."},
    ]
    try:
        provider = ModelProvider(local_model=_FALLBACK_LOCAL_MODEL, api_keys=api_keys)
        content = await asyncio.wait_for(
            asyncio.to_thread(provider.complete, fallback_messages, num_predict=128),
            timeout=_FALLBACK_TIMEOUT_SEC,
        )
        if content:
            # getattr, not provider.last_provider directly: this metadata
            # field is cosmetic (goes into a log/debug string, never
            # branched on) — a successful completion must never be thrown
            # away over a failure to read it. Caught live in stress-testing:
            # a test-double provider lacking the attribute made this whole
            # try block raise AttributeError AFTER a perfectly good
            # completion, silently discarding it for the generic hardcoded
            # apology below instead of the real answer just obtained.
            last_provider = getattr(provider, "last_provider", "unknown")
            return {"content": content, "tool_calls": [], "provider": f"fallback:{last_provider}"}
    except Exception:  # noqa: BLE001 — the fallback itself is best-effort; always degrade gracefully
        pass
    return {"content": _timeout_apology_text(primary_provider), "tool_calls": [], "provider": "fallback:static"}


def _loaded_tool_ids_from_messages(messages: list[dict[str, Any]]) -> frozenset[str]:
    """Tool ids a successful ``load_specific_tool`` call in ``messages``
    unlocked, matched to its call by ``tool_call_id``; only ids that still
    have a handler."""
    load_calls = {
        str(tc.get("id") or "")
        for m in messages if m.get("role") == "assistant"
        for tc in m.get("tool_calls") or []
        if (tc.get("function") or {}).get("name") == "load_specific_tool"
    }
    ids: set[str] = set()
    for m in messages:
        if m.get("role") != "tool" or str(m.get("tool_call_id") or "") not in load_calls:
            continue
        try:
            payload = json.loads(m.get("content") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and payload.get("ok") is True:
            ids.update(t for t in payload.get("unlocked_tools") or () if isinstance(t, str) and t in TOOL_HANDLERS)
    return frozenset(ids)


def _sticky_tool_ids_from_messages(messages: list[dict[str, Any]], raw_text: str = "") -> frozenset[str]:
    """Tool ids that must survive Pillar 1's semantic-relevance narrowing
    regardless of how they score against this turn's query, because THIS
    turn's ReAct chain already has a concrete claim on them:

    1. Any tool id already invoked earlier in this chain (an assistant
       message's ``tool_calls``, as built by
       ``build_assistant_tool_call_message``) — so a multi-step sequence
       (e.g. create_freecad_box then perform_freecad_boolean referencing
       it) never loses a tool it's already mid-sequence with.
    2. Every tool id a ``load_capability`` OR ``load_specific_tool`` call
       already unlocked earlier in this chain (read back from that call's
       own tool-result message, matched by ``tool_call_id`` so a
       same-shaped payload from an unrelated tool is never mistaken for
       one) — without this, the tools ``load_capability``/
       ``load_specific_tool`` exist ONLY to unlock (e.g. ``execute_code_task``
       right after ``load_capability(domain="software_engineering")``, or
       any single tool right after ``load_specific_tool``) have themselves
       never been "already invoked", so narrowing was free to drop them
       again on the very next turn: the one turn they're overwhelmingly
       likely to actually get called. Both handlers
       (``_tool_load_capability``/``_tool_load_specific_tool``) put
       ``unlocked_tools`` in their result payload for exactly this reason.

    A large ``unlocked_tools`` list (in practice only ``load_capability``'s
    "freecad"/"freecad_full" domain-unlock, ~24-26 tools — ``load_specific_tool``
    always unlocks exactly one) is ranked by relevance to ``raw_text`` and
    capped to ``_KEYWORD_DOMAIN_TOP_K``, same treatment
    ``_keyword_suggested_tool_ids`` gives a large keyword-matched domain and
    for the identical reason: ``_cap_schemas_by_token_budget``'s ``must_keep``
    is NEVER trimmed even when it alone exceeds the budget, so blindly
    stickying an entire large domain the moment it's unlocked silently
    defeated the whole token budget on the very next turn — measured live,
    unlocking "freecad_full" this way alone produced an 8,966-token request.
    The domain stays fully ELIGIBLE regardless (``dana.api.server``'s
    ``_effective_capabilities`` keeps it in ``active_plugins`` from the
    ``"domain"`` field alone, independent of ``unlocked_tools``) — only the
    unconditional STICKINESS of every one of its tools is capped; ordinary
    narrowing/the budget's own relevance-ranked greedy fill still reaches the
    rest as normal. A small list (at/under the threshold) is kept whole,
    exactly as before.
    """
    ids: set[str] = set()
    call_id_to_name: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for tc in message.get("tool_calls") or []:
            name = (tc.get("function") or {}).get("name")
            if name:
                ids.add(str(name))
                call_id_to_name[str(tc.get("id") or "")] = str(name)
    for message in messages:
        if message.get("role") != "tool":
            continue
        if call_id_to_name.get(str(message.get("tool_call_id") or "")) not in (
            "load_capability",
            "load_specific_tool",
        ):
            continue
        try:
            payload = json.loads(message.get("content") or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        unlocked = [t for t in (payload.get("unlocked_tools") or ()) if isinstance(t, str)]
        if len(unlocked) > _KEYWORD_DOMAIN_NARROW_MIN:
            ids.update(_rank_by_relevance(unlocked, raw_text)[:_KEYWORD_DOMAIN_TOP_K])
        else:
            ids.update(unlocked)
    return frozenset(ids)


class _GuardedStream:
    """Wraps a turn's ``on_delta`` sink for ONE LLM call so it can be closed:
    ``close()`` (a timeout) drops any further chunks AND interrupts the HTTP
    stream, so the abandoned call stops generating instead of holding the
    connection (and, for local Ollama, ``llm_lock``) until it finishes."""

    def __init__(self, sink: DeltaCallback) -> None:
        self._sink = sink
        self._open = True
        self._response: Any = None

    def __call__(self, text: str) -> None:
        if self._open:
            self._sink(text)

    def reset(self) -> None:
        if self._open:
            reset_stream(self._sink)

    def should_abort(self) -> bool:
        if not self._open:
            return True
        sink_abort = getattr(self._sink, "should_abort", None)
        return bool(callable(sink_abort) and sink_abort())

    def bind_response(self, resp: Any) -> None:
        self._response = resp
        bind = getattr(self._sink, "bind_response", None)
        if callable(bind):
            bind(resp)

    def close(self) -> None:
        self.reset()
        self._open = False
        if self._response is not None:
            interrupt_response(self._response)


async def _call_llm_once(
    messages: list[dict[str, Any]],
    *,
    api_keys: dict[str, str] | None = None,
    active_plugins: frozenset[str] | None = None,
    raw_text: str = "",
    hidden_tool_ids: frozenset[str] = frozenset(),
    narrowing_query: str | None = None,
    task_tool_ids: frozenset[str] = frozenset(),
    hard_restrict_to: frozenset[str] | None = None,
    capped_tools: tuple[frozenset[str], frozenset[str]] | None = None,
    provider_override: str | None = None,
    is_planning_phase: bool = False,
    state_overlay: str = "",
    on_delta: DeltaCallback | None = None,
    minimal_profile: bool = False,
) -> dict[str, Any]:
    """One raw LLM turn against the running ``messages`` history, via the
    existing OpenAI-tool-calling bridge (``dana.core.model_provider.
    ModelProvider`` + ``dana.tools.schema``) — no parsing/finalization of
    the result here, just the network call, so both the single-shot
    ``parse_utterance`` and the multi-step ``next_react_turn`` loop below
    share exactly one call site.

    ``api_keys`` (BYOK, from a session's SecretsMenu keys) is threaded into
    ``ModelProvider`` regardless of which provider this turn targets — the
    key is there, correctly prioritized over the environment variable, for
    whenever the resolved provider is one BYOK actually covers.

    Which provider this turn targets is decided by
    ``dana.core.model_provider.tool_calling_provider()``: local Ollama by
    default, or — when ``DANA_CLOUD_PRIMARY`` is set — a cloud OpenAI-
    compatible endpoint instead (Groq's free 70B by default), shifting the
    ReAct loop's actual per-turn tool-calling work off local VRAM entirely.
    Not hardcoded here so this one call site stays the single place that
    decision is made, regardless of which provider ends up selected.

    ``provider_override`` (Two-Layer Context Management, Layer 2 — see
    ``dana.api.server._run_react_loop``'s Context Handoff check), when
    given, wins outright over ``tool_calling_provider()`` for this one
    turn — set once a session's running history has been latched onto
    cloud after crossing 85% of local Ollama's configured
    ``dana.core.model_provider.ollama_num_ctx``. ``None`` (the default)
    changes nothing: the provider resolves exactly as it always has.

    ``active_plugins`` (capability routing, from a session's active
    frontend plugins) narrows which tools this turn's ``tools=`` schema
    even offers the model — see ``_llm_tools_schema``/``_tool_ids_for_plugins``.

    ``is_planning_phase`` (Planning-Phase Cloud Lock — computed by
    ``next_react_turn`` alongside ``hard_restrict_to``, from the SAME "no
    plan yet" FSM check, never by a caller directly) forces this turn off
    Ollama onto ``"openrouter"`` even when ``tool_calling_provider()`` (or
    ``provider_override``) resolved to ``"ollama"`` — see this function's
    own target_provider resolution below for why this specific turn, and
    only this one, is hard-blocked rather than narrowed by tool schema.

    ``narrowing_query``/``task_tool_ids``/``hard_restrict_to`` (Plan-and-
    Execute FSM, Phases 2-3 — all three computed by ``next_react_turn`` from
    this session's own FSM state, never by a caller directly) override how
    ``_llm_tools_schema`` narrows/restricts this turn's tool schema: see that
    function's own docstring for what each one does.

    A user turn built by ``build_user_message`` with attachments carries a
    multimodal ``content`` array (text + one or more ``image_url`` parts)
    instead of a plain string — ``ModelProvider.complete_with_tool_calls`` ->
    ``complete_openai_with_tools`` forwards ``messages`` into the request
    body verbatim (no per-message reshaping), so that array reaches the
    upstream OpenAI-wire-compatible endpoint exactly as built, with no
    special-casing needed here.

    ``messages`` is pruned (``dana.core.context_manager.
    prune_message_history`` + ``prune_tool_output_history``) into a SEPARATE
    list right before this HTTP call — older image attachments get replaced
    with a lightweight placeholder, and older tool-result messages (e.g. a
    verbose ``search_codebase``/``execute_code_task`` result from several
    turns back in this same ReAct chain) have their ``content`` truncated
    once they're no longer among the most recent couple of tool executions —
    so a long conversation, or a long multi-step ReAct chain, doesn't
    re-send every image or every stale tool output it ever saw on every
    subsequent turn. For local Ollama specifically (``tool_calling_provider()
    == "ollama"``) the tool-output step uses ``compress_tool_output_history``
    instead — JSON-structure-aware compression (drops large/low-signal
    fields, keeps every file/object-name, numeric-geometric-parameter, and
    outcome field verbatim, never touches an unresolved error) rather than a
    blind character slice, since a local model's context/VRAM budget is
    tighter than a cloud provider's. Message COUNT and ORDER are never
    changed by any of these steps (only a ``content`` payload is ever
    rewritten), which is what keeps every tool_calls/tool-result pair
    OpenAI/Groq's API requires intact even after pruning. The caller's own
    ``messages`` list (a session's real conversation history, resumed across
    HITL suspends and rendered turn-by-turn in the frontend) is never
    touched — only the payload actually posted to the model shrinks.

    Hard timeout + fallback (P2 of the local-agent rescue plan): the
    primary call is capped at ``_LOCAL_TOOL_CALL_TIMEOUT_SEC`` (matching the
    HTTP layer's own socket-stall timeout — see openai_tool_bridge's
    ``timeout`` default) — a genuinely dead connection (Groq/any
    OpenAI-compatible provider can stall or disconnect too, not just local
    Ollama) still needs a hard ceiling, it's just no longer tighter than a
    heavy local model's real generation time. A timeout here never
    propagates as an "error" turn;
    it reroutes to ``_call_llm_timeout_fallback`` for a short apology
    instead, so the loop always ends in a clean "final" turn rather than
    the generic "I ran into a problem" message ``next_react_turn`` gives a
    genuine model/connection error.

    Trajectory Compaction (Markov State), local-model path only:
    ``compact_trajectory_to_recent_pairs`` drops every (assistant, tool)
    pair older than the last 2 outright (see its own docstring — this is
    NOT the same as ``compress_tool_output_history``'s "shrink but keep"
    contract just above it) so token cost stays flat across a 30-iteration
    chain instead of growing linearly into the Two-Layer Context
    Management handoff (confirmed live: tripped it at turn 11).
    ``state_overlay`` (``next_react_turn``'s ``_format_object_registry_
    overlay`` — the compensating Markov-sufficient-statistic for what this
    removes) is appended as one extra ``system`` message, ONLY to this
    disposable ``pruned_messages`` copy, never to the caller's own
    ``messages``, so the local model still knows what already exists in
    the document without needing turns 1-8's verbatim history to say so.
    A cloud turn gets neither — cloud has the context headroom this exists
    to save local VRAM from, and dropping its history for no reason would
    only cost quality with nothing gained.
    """
    provider = ModelProvider(api_keys=api_keys)
    deduped_messages = prune_message_history(messages)
    # RC2: one deterministic compaction for local and cloud alike. The last
    # few exchanges stay verbatim, older ones become ledger lines, and the
    # live CAD state rides in the overlay, so the whole prompt (tool
    # schemas included) stays within _TOTAL_PROMPT_TOKEN_BUDGET on a
    # 30-step chain. RC1 re-sent every exchange on cloud (11.8k tokens) and
    # dropped old ones outright on local.
    overlay_tokens = _count_tokens(state_overlay) if state_overlay else 0
    pruned_messages = compact_history_to_ledger(
        deduped_messages,
        count_tokens=_count_tokens,
        budget_tokens=_TOTAL_PROMPT_TOKEN_BUDGET,
        reserved_tokens=(MINIMAL_TOOL_TOKEN_BUDGET if minimal_profile else _TOOL_FILL_TARGET) + overlay_tokens,
    )
    if state_overlay:
        pruned_messages = [*pruned_messages, {"role": "system", "content": state_overlay}]
    # _keyword_suggested_tool_ids folded in alongside the existing "already
    # invoked"/"load_capability-unlocked" sticky sources — a domain the
    # user's own words just named (see _keyword_suggested_domains, called
    # again here on the exact same raw_text next_react_turn already used to
    # widen active_plugins) needs its tools protected from narrowing too, or
    # pre-warming the domain wouldn't guarantee its own tools actually reach
    # this turn's schema.
    # Layer 3 (Lazy Loading): tool ids explicitly unlocked via
    # load_specific_tool (or load_capability) earlier in this chain must
    # bypass the capability-domain gate itself, not just narrowing — see
    # _llm_tools_schema's force_include param. Folded into sticky_ids too so
    # the same ids also survive the token-budget cap once they're in.
    #
    # Skipped entirely when `hard_restrict_to` is set (Plan-and-Execute FSM's
    # PLANNING phase, see next_react_turn) — these are exactly the leak
    # vector a hard allow-list exists to close: a stale/keyword-matched
    # geometry tool_id from earlier conversation history (e.g. the user's
    # own raw text mentions "box") would otherwise get unioned straight into
    # `tool_ids` via `force_include`, defeating the whole point of
    # "the Planner cannot see a geometry tool at all."
    if minimal_profile and hard_restrict_to is not None:
        # RC3: the profile's own compact schemas (tool_profiles), built from
        # the real ones; dispatch still validates against the full ToolSpec.
        tools = minimal_tool_schemas(_capped_tools_schema(hard_restrict_to, frozenset(), "", hidden_tool_ids=hidden_tool_ids))
    elif hard_restrict_to is not None:
        tools = _llm_tools_schema(active_plugins, hidden_tool_ids=hidden_tool_ids, hard_restrict_to=hard_restrict_to)
        if task_tool_ids:
            tools = _fit_task_tools_to_budget(
                tools, task_tool_ids, narrowing_query if narrowing_query is not None else raw_text
            )
    elif capped_tools is not None:
        must_keep, candidates = capped_tools
        used = _sticky_tool_ids_from_messages(messages, raw_text)
        tools = _capped_tools_schema(
            must_keep,
            candidates | used,
            narrowing_query if narrowing_query is not None else raw_text,
            prefer=used,
            hidden_tool_ids=hidden_tool_ids,
        )
    else:
        force_include_ids = _sticky_tool_ids_from_messages(messages, raw_text) | _anchor_suggested_tool_ids(raw_text)
        sticky_ids = force_include_ids | _keyword_suggested_tool_ids(raw_text)
        tools = _llm_tools_schema(
            active_plugins,
            query=narrowing_query if narrowing_query is not None else raw_text,
            sticky_ids=sticky_ids,
            force_include=force_include_ids,
            hidden_tool_ids=hidden_tool_ids,
            task_tool_ids=task_tool_ids,
        )
    # Temporary diagnostic for the Semantic RAG "context drop" bug — proves
    # a tool load_capability just unlocked (sticky via _sticky_tool_ids_from_
    # messages) actually survives Pillar 1's narrowing into THIS turn's
    # payload, not just into the internal tool_ids set. Safe to remove once
    # that's re-confirmed live. DEBUG tier only (Three-Tiered Telemetry,
    # Fix #1) — an available-tools list is exactly the per-turn noise INFO
    # must never carry; a developer chasing this bug opts in via
    # DANA_LOG_LEVEL=DEBUG instead of it flooding every normal run.
    telemetry.debug(
        "[Turn Context] Available tools for LLM: %s", sorted(t["function"]["name"] for t in tools)
    )
    # Resolved ONCE and reused below — both the dispatch call and the
    # timeout handler must agree on which provider actually ran, so the
    # log line/apology text (see _timeout_apology_text) never blames the
    # wrong one (a real Groq TPM stall previously got logged/apologized
    # for as if it were "the local model").
    # provider_override wins outright once a session has been latched onto
    # cloud (Two-Layer Context Management) — tool_calling_provider() would
    # otherwise keep resolving back to "ollama" every subsequent turn,
    # since that decision is env-based, not session-aware.
    target_provider = provider_override or tool_calling_provider()
    # Planning-Phase Cloud Lock: unconditional, even over an explicit
    # provider_override — confirmed live (dana_runtime.log) that a 7B local
    # model reliably fails create_plan's own nested tasks[i].expected_tools
    # schema, and this IS the one turn create_plan can't be avoided on (see
    # next_react_turn's own is_planning_phase comment: create_plan is a
    # _CORE_TOOL_ID, offered on every turn, so it can't be excluded from
    # Ollama by tool-schema CONTENT the way a geometry tool can — this FSM-
    # phase signal is the actual narrow window that's safe to hard-block).
    # Forced to the literal string "openrouter", NOT
    # dana.core.model_provider.cloud_provider_name() — that function's own
    # env-unset default is bare "gemini", which is itself in
    # _NON_OPENAI_SCHEMA_PROVIDERS and would raise NotImplementedError
    # immediately; "openrouter" is the provider this codebase's own
    # DANA_OPENROUTER_MODEL env var (and _resolve_openai_endpoint's
    # matching branch) already exist to configure.
    # Full-Local Override (routing_config.yaml's defaults.allow_cloud:
    # false — dana.core.routing_config.cloud_allowed()) takes precedence
    # over the lock below: an operator who has explicitly opted OUT of
    # cloud entirely gets Turn 0 forced ONTO Ollama instead of off it, on
    # the same "no plan yet" signal. This does reintroduce the exact
    # create_plan schema-adherence risk the lock below exists to prevent —
    # confirmed live (dana_runtime.log) against a 7B local model, and never
    # re-verified against the current qwen2.5-coder:14b default — but that
    # tradeoff is exactly what a full-local policy is choosing to accept in
    # exchange for never touching cloud, not an oversight.
    if is_planning_phase and not cloud_allowed():
        if target_provider != "ollama":
            telemetry.log_error(
                stage="planning_phase_local_forced",
                detail="Turn 0 (no plan yet) forced onto Ollama — routing_config.yaml's allow_cloud is false.",
            )
            target_provider = "ollama"
    elif is_planning_phase and target_provider == "ollama":
        telemetry.log_error(
            stage="planning_phase_cloud_lock",
            detail="Turn 0 (no plan yet) forced off Ollama onto the cloud provider to establish the plan.",
        )
        target_provider = "openrouter"
    # Dynamic LLM Router hand-off: a standard turn (no provider_override
    # latched, not the Planning-Phase Cloud Lock above) has NOT already
    # decided its provider, so pass provider=None and let
    # dana.core.model_provider.complete_with_tool_calls's own `if provider
    # is None` branch hand off to llm_router.resolve_chain(routing_config.yaml)
    # for this turn — see that branch's docstring: no routing_config.yaml
    # (or an invalid one) makes resolve_chain return None there, which falls
    # straight through to the unchanged legacy target_provider path below,
    # so this is safe with or without a fleet configured. provider_override
    # (Two-Layer Context Management) and the Planning-Phase Cloud Lock both
    # represent a turn that already made its own provider decision for a
    # reason unrelated to fleet selection, so both keep forcing target_provider
    # exactly as before rather than being second-guessed by the router.
    router_eligible = provider_override is None and not is_planning_phase
    call_provider = None if router_eligible else target_provider

    # Cloud-primary turns call whichever single provider
    # tool_calling_provider() resolved (OpenRouter by default) directly —
    # no local gateway process in between. OpenRouter's own server-side
    # ``models`` fallback array (DANA_OPENROUTER_MODEL, comma-separated —
    # see model_provider._resolve_openai_endpoint's "openrouter" branch)
    # is what retries a 429/5xx against the next model upstream now.
    def _run_completion() -> dict[str, Any]:
        # num_predict explicit here (not left to complete_with_tool_calls's
        # own default) so the ReAct loop's actual token budget is visible at
        # its own call site, not several layers removed — see dana.config's
        # own docstring for why this was raised from 1024 to 4096.
        return provider.complete_with_tool_calls(
            pruned_messages,
            tools=tools,
            provider=call_provider,
            num_predict=LLM_MAX_OUTPUT_TOKENS,
            on_delta=stream,
        )

    # The worker thread outlives a timeout (wait_for cannot stop it), so the
    # stream is closed on timeout: late chunks from the abandoned call must
    # never land in the bubble of whatever answers next.
    stream = _GuardedStream(on_delta) if on_delta is not None else None
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_run_completion),
            timeout=_LOCAL_TOOL_CALL_TIMEOUT_SEC,
        )
    except (TimeoutError, asyncio.TimeoutError):
        if stream is not None:
            stream.close()
        telemetry.log_error(
            stage="model_call_timeout",
            provider=target_provider,
            timeout_sec=_LOCAL_TOOL_CALL_TIMEOUT_SEC,
        )
        return await _call_llm_timeout_fallback(api_keys, target_provider)


async def parse_utterance(text: str, active_selection: dict[str, Any] | None = None) -> ToolCall | None:
    """One reason-then-act ReAct step: ask the local LLM whether this
    utterance needs a tool call. Kept as a single-turn convenience wrapper
    around ``next_react_turn`` for callers that only need one tool call and
    no multi-step loop (e.g. the existing test suite) — ``dana.api.server``'s
    ``/ws/chat`` handler drives the real multi-step loop directly via
    ``next_react_turn`` instead, so it can keep asking the LLM what to do
    next after each tool result.
    """
    text = (text or "").strip()
    if not text:
        return None

    messages = [
        {"role": "system", "content": build_system_prompt(active_selection)},
        {"role": "user", "content": text},
    ]
    turn = await next_react_turn(messages, active_selection, raw_text=text)
    return turn.call if turn.kind == "tool_call" else None


class ReactTurn:
    """Outcome of one ``next_react_turn`` iteration: either a final text
    answer (the loop should stop) or a resolved ``ToolCall`` ready for the
    caller to HITL-gate/dispatch and loop back with the result.

    ``usage_info`` (Cost Tracking) is ``None`` for an "error" turn (no
    result came back to read it from) and otherwise
    ``{"model": str, "provider": str, "prompt_tokens": int,
    "completion_tokens": int, "cost_usd": float | None}`` straight off this
    iteration's ``ModelProvider.complete_with_tool_calls`` result — see
    ``dana.api.server``'s ``_run_react_loop``, the one place this gets
    broadcast to the frontend as a ``usage_update`` event.
    """

    __slots__ = ("kind", "content", "call", "usage_info")

    def __init__(
        self,
        kind: str,
        content: str = "",
        call: ToolCall | None = None,
        usage_info: dict[str, Any] | None = None,
    ) -> None:
        self.kind = kind  # "final" | "tool_call" | "error"
        self.content = content
        self.call = call
        self.usage_info = usage_info


# Keyword / intent auto-routing (P1 integration): a plain-chat session with
# no plugin tab active has no way to know a CAD request is coming until the
# model itself decides to call load_capability — meaning a request like
# "create a cylinder with radius 10" used to dead-end at "please enable the
# CAD plugin" (load_capability's tools.json enum didn't even offer
# "freecad" as a domain until this fix — see tools.json), or at best cost a
# whole extra turn just calling load_capability before the real action. See
# _keyword_suggested_domains below (this is one entry in its
# _DOMAIN_INTENT_KEYWORDS table) for the general mechanism this now feeds.
_CAD_INTENT_KEYWORDS = frozenset(
    {
        "cad",
        "freecad",
        "cylinder",
        "extrude",
        "extrusion",
        "fillet",
        "chamfer",
        "sketch",
        "mesh",
        "solid",
        "assembly",
        "blueprint",
        "pyramid",
        "prism",
        "bounding box",
        "boolean",
        # Polygon-shape names for create_freecad_polygon — a live stress
        # test (2026-08-30) showed a request naming a specific polygon
        # (e.g. "hexagonal collar") never actually surfaced this tool: it
        # exists in the ~26-tool "freecad" domain, but Pillar 1's semantic
        # narrowing didn't rank it into the turn's top-K on its own, and the
        # model fell back to relabeling a plain cylinder instead of
        # discovering the real tool via search_tool_catalog. These keywords
        # make it STICKY (see _keyword_suggested_tool_ids) the moment the
        # user's own words name a specific polygon, the same fix already
        # applied to "pyramid"/"prism" above.
        "polygon",
        "hexagon",
        "hexagonal",
        "pentagon",
        "pentagonal",
        "octagon",
        "octagonal",
        "heptagon",
        "nonagon",
        "decagon",
        # "box" is deliberately absent — too common in ordinary English
        # ("check the box", "in a box") to use as a CAD signal on its own;
        # every other keyword here is specific enough not to false-positive
        # on everyday chat.
    }
)

# Same reasoning as _CAD_INTENT_KEYWORDS, for coder_plugin's manifest-driven
# "software_engineering" domain (search_codebase/analyze_codebase/
# run_verification_command/execute_code_task) — a request like "refactor this
# function to fix the bug in utils.py" used to dead-end into a wasted Turn 0
# that only called load_capability(domain="software_engineering") before any
# real action; this folds the domain in up front so search_codebase/
# analyze_codebase are simply already there to call. Deliberately skips this
# domain if coder_plugin never actually loaded (see the "software_engineering"
# in _CAPABILITY_TOOL_IDS check in _keyword_suggested_domains below) — no
# point suggesting a domain manifest loading failed to register.
_SOFTWARE_ENGINEERING_INTENT_KEYWORDS = frozenset(
    {
        "refactor",
        "codebase",
        "traceback",
        "stack trace",
        "pytest",
        "flake8",
        "mypy",
        "git diff",
        "git commit",
        "git status",
        "syntax error",
        "compile error",
        "unit test",
        "source code",
        "function signature",
        "fix the bug",
        "fix this bug",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        "python file",
        "typescript file",
        "javascript file",
    }
)

# _WEB_TOOLS_TOOL_IDS ("search_web", "read_webpage") — narrow on purpose:
# generic verbs like "search" or "look up" are common outside of an actual
# web-search request, so these lean on phrases that name the web itself.
_WEB_INTENT_KEYWORDS = frozenset(
    {
        "search the web",
        "google",
        "look it up online",
        "browse to",
        "webpage",
        "website",
        "http://",
        "https://",
        "www.",
    }
)

# _VISION_TOOLS_TOOL_IDS ("analyze_workspace_image") — screen/image-specific
# phrases only; a bare "look" or "see" is too generic to use alone.
_VISION_INTENT_KEYWORDS = frozenset(
    {
        "screenshot",
        "screen capture",
        "what's on my screen",
        "whats on my screen",
        "look at my screen",
        "analyze this image",
        "analyze the image",
        "what is on the screen",
    }
)

# _OS_TOOLS_TOOL_IDS (filesystem/shell access) — the last of the four
# curated domains to get pre-router coverage; without this, "read this file"/
# "run this script" used to dead-end at a wasted Turn 0 the same way CAD/
# coder requests once did, before load_capability got called autonomously.
# "list" / "read" / "run" alone are too generic for everyday chat, so every
# phrase here names the filesystem/process action explicitly.
_OS_TOOLS_INTENT_KEYWORDS = frozenset(
    {
        "list directory",
        "read file",
        "write file",
        "edit file",
        "search files",
        "run this script",
        "run python script",
        "terminal command",
        "shell command",
        "background service",
        "file system",
        "filesystem",
    }
)

# Domain name (a _CAPABILITY_TOOL_IDS key) -> its keyword set. Checked live
# against _CAPABILITY_TOOL_IDS in _keyword_suggested_domains rather than
# assumed present, since "software_engineering" only exists once
# refresh_plugin_tools() has actually loaded coder_plugin's manifest.json —
# see _CAPABILITY_TOOL_IDS's own module-import-time refresh_plugin_tools()
# call at the bottom of this file for why that's reliably true by the time
# any real turn runs, without hardcoding the assumption here too.
_HARDWARE_INTENT_KEYWORDS = frozenset(
    {"3d printer", "start the print", "start a print", "send it to the printer", "send to printer",
     "klipper", "moonraker", "gcode", "g-code", "slice", "slicer", "prusaslicer",
     "pause the print", "stop the print", "stop the printer", "emergency stop", "e-stop", "estop"}
)

_DOMAIN_INTENT_KEYWORDS: dict[str, frozenset[str]] = {
    "freecad": _CAD_INTENT_KEYWORDS,
    "software_engineering": _SOFTWARE_ENGINEERING_INTENT_KEYWORDS,
    "web_tools": _WEB_INTENT_KEYWORDS,
    "vision_tools": _VISION_INTENT_KEYWORDS,
    "os_tools": _OS_TOOLS_INTENT_KEYWORDS,
    "hardware": _HARDWARE_INTENT_KEYWORDS,
}


def _keyword_suggested_domains(raw_text: str) -> frozenset[str]:
    """Cheap, keyword-only pre-suggestion (never NLP/LLM-based) unioning in
    every domain in ``_DOMAIN_INTENT_KEYWORDS`` whose keywords plainly appear
    in ``raw_text`` — purely additive and ephemeral (recomputed fresh from
    ``raw_text`` on every call, never written to session state): a false
    positive just means a few extra tool defs were offered for one turn (its
    own tool ids are protected from Pillar 1's narrowing too — see
    ``_keyword_suggested_tool_ids`` below — so a false positive costs a
    handful of token defs, never a dropped tool), and a false negative still
    leaves ``load_capability`` as a working fallback per the system prompt's
    "Self-Resolving Missing Capabilities" section. If a suggested tool
    actually gets dispatched, ``dana.api.server``'s
    ``_touch_capability_domains``/``domains_for_tool_id`` already persists
    the domain into the session's real P1 decay tracking from that point on
    — no extra plumbing needed here for it to stick across turns.
    """
    lowered = (raw_text or "").lower()
    if not lowered:
        return frozenset()
    return frozenset(
        domain
        for domain, keywords in _DOMAIN_INTENT_KEYWORDS.items()
        if domain in _CAPABILITY_TOOL_IDS and any(keyword in lowered for keyword in keywords)
    )


# Matches dana.core.tool_retrieval._MIN_TOOLS_TO_NARROW's own "not worth
# narrowing a small pool" threshold, and _DEFAULT_TOP_K's own top-K size —
# kept as separate constants (not imported) since this is a distinct
# narrowing pass over one domain's own tool set, not Pillar 1's general
# narrow_tool_ids_by_query call.
_KEYWORD_DOMAIN_NARROW_MIN = 8
_KEYWORD_DOMAIN_TOP_K = 6


def _keyword_suggested_tool_ids(raw_text: str) -> frozenset[str]:
    """Tool ids for every domain ``_keyword_suggested_domains`` flags for
    ``raw_text`` — folded into ``_call_llm_once``'s ``sticky_ids`` so these
    tools are GUARANTEED to survive Pillar 1's semantic-relevance narrowing
    this turn, the same way an already-dispatched or ``load_capability``-
    unlocked tool id is (see ``_sticky_tool_ids_from_messages``). Without
    this, unioning a keyword-suggested domain into ``effective_plugins``
    alone only makes its tools ELIGIBLE — narrowing could still score e.g.
    ``search_codebase``/``analyze_codebase`` below the RAG top-K threshold
    for a phrasing like "refactor this function to fix the bug" and drop
    them anyway, defeating the entire point of pre-warming them for Turn 0.

    A domain at or under ``_KEYWORD_DOMAIN_NARROW_MIN`` tool ids is included
    WHOLE, same as before (software_engineering, freecad_essential, os_tools,
    web_tools, vision_tools all qualify). A LARGER domain — in practice just
    the raw "freecad" domain (~26 tools) — is trimmed to its ``_rank_by_
    relevance``-ranked top ``_KEYWORD_DOMAIN_TOP_K`` first: measured live, a
    CAD prompt's keyword match used to make the ENTIRE 26-tool domain sticky,
    and ``_cap_schemas_by_token_budget``'s ``must_keep`` is NEVER trimmed even
    when it alone exceeds the budget (by design — see that function's own
    docstring) — so a large keyword-matched domain silently defeated the
    whole token budget instead of merely being protected from narrowing
    within it.

    Deliberately reuses ``_rank_by_relevance`` (over-fetches
    ``registry.retrieve(query, k=len(pool)+20)`` then filters/orders by
    membership in ``pool``) rather than ``dana.core.tool_retrieval.
    narrow_tool_ids_by_query`` here: that function's OWN top-K retrieval
    (``registry.retrieve_specs(query, k=6)``) searches the GLOBAL tool index,
    not scoped to this domain — for a domain that's a small fraction of the
    full registry, a real top-6 measured live against "freecad" returned
    ZERO tools actually IN the freecad domain, so its own empty-result
    fallback (return the input unchanged, to avoid ever returning zero
    tools) silently defeated narrowing entirely for exactly the large-domain
    case this exists to fix. ``_rank_by_relevance``'s much wider over-fetch
    (`len(pool)+20`, i.e. the domain's own full size plus slack) reliably
    covers the whole domain regardless of embedding quality, and falls back
    to a deterministic alphabetical order (never empty) if retrieval itself
    fails.
    """
    ids: set[str] = set()
    for domain in _keyword_suggested_domains(raw_text):
        domain_ids = _CAPABILITY_TOOL_IDS.get(domain, frozenset())
        if len(domain_ids) <= _KEYWORD_DOMAIN_NARROW_MIN:
            ids |= domain_ids
        else:
            ids |= set(_rank_by_relevance(domain_ids, raw_text)[:_KEYWORD_DOMAIN_TOP_K])
    return frozenset(ids)


# Direct phrase -> tool_id anchors, for a primitive whose plain-English name
# is too generic to trust as a DOMAIN-level trigger (_CAD_INTENT_KEYWORDS
# above deliberately keeps "box" out for exactly that reason) but still
# needs a way to GUARANTEE its own tool reaches this turn's model even once
# the "freecad" domain is otherwise already active.
#
# _keyword_suggested_tool_ids's own domain-wide _rank_by_relevance top-K cut
# is not reliable enough on its own for this: a live stress test (2026-08-30)
# showed a multi-clause prompt whose OTHER clauses used strong/distinctive
# words ("cylinder", "hexagonal") out-ranked create_freecad_box's much more
# generic description for a bare "base plate" clause — create_freecad_box
# was ELIGIBLE (the freecad domain was already active) but never made the
# domain's top-6 embedding-similarity cut, so the model never saw it at all.
#
# Each entry is a BOUNDED, multi-word phrase (never a bare generic word like
# "box" or "plate" alone) mapped directly to the one tool_id it should force
# — bypassing _rank_by_relevance's ranking entirely for these specific,
# high-confidence anchors, rather than hoping a wider net of loose keywords
# happens to rank well enough against whatever else is in the same prompt.
_PRIMITIVE_SHAPE_TOOL_ANCHORS: dict[str, str] = {
    "base plate": "create_freecad_box",
    "baseplate": "create_freecad_box",
    "mounting plate": "create_freecad_box",
    "flat plate": "create_freecad_box",
    "build a box": "create_freecad_box",
    "create a box": "create_freecad_box",
    "make a box": "create_freecad_box",
    "rectangular box": "create_freecad_box",
    "cuboid": "create_freecad_box",
    # create_freecad_polygon hasn't been proven in a live multi-step chain
    # yet either (the last run never got past step 1) — anchoring it here
    # too means THIS same ranking bottleneck can't silently reproduce for
    # the hexagon step the moment box's own fix lets the turn get further.
    "hexagon": "create_freecad_polygon",
    "hexagonal": "create_freecad_polygon",
    "pentagon": "create_freecad_polygon",
    "pentagonal": "create_freecad_polygon",
    "octagon": "create_freecad_polygon",
    "octagonal": "create_freecad_polygon",
}


def _anchor_suggested_tool_ids(raw_text: str) -> frozenset[str]:
    """Direct phrase -> tool_id anchors (see _PRIMITIVE_SHAPE_TOOL_ANCHORS)
    — folded into _call_llm_once's force_include_ids/sticky_ids alongside
    _keyword_suggested_tool_ids, so a matched phrase guarantees its exact
    tool id specifically, rather than only widening the DOMAIN it belongs
    to and hoping relevance-ranking keeps it."""
    lowered = (raw_text or "").lower()
    if not lowered:
        return frozenset()
    return frozenset(
        tool_id for phrase, tool_id in _PRIMITIVE_SHAPE_TOOL_ANCHORS.items() if phrase in lowered
    )


# Truncation Recovery Nudge — session-scoped, one-shot flag set by the
# Token-Truncation Trap (below, in next_react_turn) and consumed by the very
# next _build_executor_prompt call for that session. Deliberately a single
# dict, not folded into _PLAN_STATE_REGISTRY: a truncated completion can
# happen in ANY phase (planning, executing, validating, or even idle), not
# just while a plan is active, so this must survive independently of
# whatever _PLAN_STATE_REGISTRY entry (if any) exists for the session.
_OUTPUT_TRUNCATED_BY_SESSION: dict[str, bool] = {}


def _mark_output_truncated(session_id: str | None = None) -> None:
    sid = session_id if session_id is not None else get_session_id()
    _OUTPUT_TRUNCATED_BY_SESSION[sid] = True


def _consume_output_truncated_flag(session_id: str | None = None) -> bool:
    """Reads AND clears THIS session's flag in one step — one-shot by
    design, so the nudge fires exactly once right after a truncation, not
    on every subsequent turn for the rest of the session.
    """
    sid = session_id if session_id is not None else get_session_id()
    return _OUTPUT_TRUNCATED_BY_SESSION.pop(sid, False)


async def next_react_turn(
    messages: list[dict[str, Any]],
    active_selection: dict[str, Any] | None = None,
    *,
    raw_text: str = "",
    api_keys: dict[str, str] | None = None,
    active_plugins: frozenset[str] | None = None,
    hidden_tool_ids: frozenset[str] = frozenset(),
    session_id: str | None = None,
    provider_override: str | None = None,
    phase_violation_retried: bool = False,
    empty_completion_retried: bool = False,
    final_exit_retried: bool = False,
    on_delta: DeltaCallback | None = None,
) -> ReactTurn:
    """One step of the multi-step ReAct loop: given the full running
    ``messages`` history (system + user + any prior assistant/tool turns
    already appended by the caller), ask the LLM what to do next.

    ``raw_text`` is the ORIGINAL user utterance for this turn (not the
    latest tool result) — ``_finalize_call_arguments``'s selection-reference
    check ("this"/"here"/...) matches against what the user actually said,
    which may be several tool calls back in a multi-step chain. Also feeds
    ``_keyword_suggested_domains`` below, folding any keyword-matched domain
    (CAD, software engineering, web, vision, ...) into THIS turn's effective
    capability set when the user's own words plainly name that kind of
    action — see that function's docstring for why.

    ``api_keys`` is the calling session's BYOK dict (``dana.api.server``'s
    ``session["api_keys"]``) — passed straight through to ``_call_llm_once``.

    ``active_plugins`` is the calling session's active-plugin set
    (capability routing) — passed to ``_call_llm_once`` (unioned with any
    keyword-suggested domain) so the model is never even offered a tool
    outside the effective set, AND re-checked below against the model's
    actual tool_calls response: a model can still name a tool from earlier
    conversation history that this turn's schema no longer offers (e.g. the
    user just deactivated a plugin mid-conversation) — treated exactly like
    an unknown tool_id, falling back to "final".

    ``hidden_tool_ids`` (Dynamic Domain Locking, ``session["hidden_tool_ids"]``
    — see ``_tool_unload_capability``) is subtracted from BOTH this turn's
    offered schema (via ``_call_llm_once``) AND the ``allowed_tool_ids``
    check below — a hidden tool must never be dispatchable even if the
    model names it anyway from earlier conversation history, the same
    "re-checked, not just un-offered" treatment a deactivated plugin's
    tools already get.

    ``phase_violation_retried`` (Honest Error Handler) is ``True`` only on
    the ONE recursive self-call this function makes when the model's tool
    call was real but out-of-phase (e.g. a geometry tool attempted before
    ``create_plan``) — caps that recovery at exactly one extra hop, the
    same "exactly one corrective retry" philosophy
    ``_retry_after_unknown_tool_id`` already uses for a genuinely
    hallucinated name, so a model that ignores the correction twice still
    ends the turn instead of recursing forever. Callers should never pass
    this explicitly.

    ``empty_completion_retried`` (Escape Hatch Blindspot — Silent Stall) is
    ``True`` only on the ONE recursive self-call this function makes when a
    genuinely empty completion (no ``tool_calls``, no ``content``) opens the
    active task's Wrong-Tool Escape Hatch UNCONDITIONALLY, on the very first
    occurrence — NOT via ``_register_task_escape_hatch_failure``'s usual
    threshold count, unlike the router-bounce/dispatch-failure paths.
    Logical Trap this deliberately avoids: this path's own no-hatch
    fallback is ``ReactTurn("final", ...)``, which ends the WHOLE loop — so
    a sub-threshold count here would never get a second empty completion to
    ever reach the threshold with, permanently disabling the hatch for this
    failure mode. Same "exactly one extra hop" cap as
    ``phase_violation_retried``, for the same reason. Callers should never
    pass this explicitly.

    ``final_exit_retried`` (Premature Conversational Exit) is ``True`` only
    on the ONE recursive self-call this function makes when the model
    returns a genuinely non-empty ``"final"`` completion (real text, e.g.
    "I don't have the capability to do that") while the FSM is
    ``"executing"`` with a task still active — the model surrendering the
    turn conversationally instead of either using its declared tool or
    calling ``mark_task_completed``. Unlike ``empty_completion_retried``
    (no ``content`` at all — nothing to preserve), the model's own attempted
    final message IS appended to ``messages`` before the correction, so the
    transcript still reflects what it actually said. Same "exactly one
    extra hop" cap as every other Honest Error Handler retry in this
    function — a model that still insists on ending the turn after this one
    nudge is trusted the second time (a genuine clarifying question needing
    real user input looks identical to a premature surrender from here, so
    this cap exists to avoid overriding that indefinitely). Callers should
    never pass this explicitly.

    ``session_id`` (Plan-and-Execute FSM) is what THIS function reads its
    own FSM state from (``_get_fsm_state``/``_active_task``) to decide how
    to narrow/restrict this turn's tool schema — passed explicitly rather
    than relying on the ambient ``dana.session_context`` contextvar for the
    EXACT SAME reason ``build_system_prompt`` already takes it explicitly:
    this runs from ``dana.api.server._run_react_loop``, which calls it
    BEFORE that turn's own ``_execute_and_continue`` has set the contextvar
    for a freshly (re)connected session. ``None`` falls back to the ambient
    value for callers that don't care (``parse_utterance``, tests) —
    identical fallback contract to every other ``session_id`` parameter in
    this module.
    """
    effective_plugins = active_plugins
    if active_plugins is not None:  # None means "not capability-aware" — leave as the full legacy set
        effective_plugins = active_plugins | _keyword_suggested_domains(raw_text)

    # Plan-and-Execute FSM (Phases 2-3): decide THIS turn's tool-schema
    # restriction from the session's own FSM state, once, so both the
    # primary call below and its one retry (_retry_after_unknown_tool_id)
    # honor the identical restriction — a retry that quietly offered the
    # FULL domain again would undo the whole point of a hard planning-phase
    # allow-list. Only engages for a genuinely capability-aware, freecad-
    # active caller with a plan already in play; every other caller
    # (active_plugins=None, a non-CAD domain, or freecad active but no plan
    # yet — that last case is exactly next_react_turn's own hard_restrict_to
    # for the PLANNING phase, handled the same way) computes these as the
    # neutral "no FSM override" defaults, so this is purely additive.
    hard_restrict_to: frozenset[str] | None = None
    narrowing_query: str | None = None
    task_tool_ids: frozenset[str] = frozenset()
    # Planning-Phase Cloud Lock: True for the exact same turn hard_restrict_to
    # below narrows to core-only for — the FSM's PLANNING phase, no plan yet.
    # Passed down to _call_llm_once so it can force this turn off Ollama
    # regardless of tool_calling_provider()'s normal local/cloud preference —
    # confirmed live (dana_runtime.log) that a 7B local model reliably fails
    # create_plan's own nested tasks[i].expected_tools schema, and since
    # create_plan is a _CORE_TOOL_ID (offered on literally every turn, not
    # just planning), it can never be excluded by tool-schema CONTENT alone
    # the way a geometry tool can — this FSM-phase signal is the actual,
    # narrow "Turn 0" window that's safe to hard-block without also
    # disabling Ollama for every later turn.
    is_planning_phase = False
    # (must_keep, candidates) for a capped phase; see _capped_tools_schema.
    capped_tools: tuple[frozenset[str], frozenset[str]] | None = None
    freecad_domain_active = effective_plugins is not None and bool(
        effective_plugins & {"freecad", "freecad_essential", "freecad_full"}
    )
    # RC3 minimal tool profile (dana.core.tool_profiles): one fixed set of
    # single-part CAD tools on every call, no planning phase. Small local
    # models looped on plan management, discovery and assembly tools.
    minimal_profile = freecad_domain_active and minimal_profile_active()
    if minimal_profile:
        hard_restrict_to = minimal_profile_tool_ids(session_id)
    elif freecad_domain_active:
        if not _get_has_plan(session_id):
            # PLANNING: no geometry tool is even offered -- see _llm_tools_
            # schema's hard_restrict_to docstring for why this is a hard
            # allow-list, not a narrowing bias.
            hard_restrict_to = (
                (_CORE_TOOL_IDS - _PLANNING_EXCLUDED_TOOL_IDS)
                | {"search_tool_catalog", "check_plugin_registry"}
                | _parameter_edit_tool_ids(session_id)
            )
            is_planning_phase = True
        else:
            # Every CAD phase below is bounded: a fixed allow-list, or a
            # capped set (_capped_tools_schema). None falls through to the
            # neutral path, which offers the whole loaded CAD domain uncut.
            fsm_state = _get_fsm_state(session_id)
            active_task = _active_task(session_id) if fsm_state == "executing" else None
            other_core = _CORE_TOOL_IDS - _PLAN_CORE_TOOL_IDS - {"compile_plan_as_skill"}
            # Changing an existing dimension is never out of phase: a live
            # free-tier run, mid-plan in VALIDATING, called it blind (it was
            # named in the state block but not offered) and fumbled its args.
            edit_tools = _parameter_edit_tool_ids(session_id)
            # v1.1: what load_specific_tool unlocked in this chain. Its
            # handler refuses a load no phase below would offer
            # (_unofferable_load_refusal); every phase that accepts one
            # keeps it whatever the budget says, so "Loaded" always holds.
            loaded = _loaded_tool_ids_from_messages(messages)
            if active_task is not None:
                narrowing_query = active_task.get("description") or raw_text
                task_tool_ids = active_task.get("expected_tool_ids") or frozenset()
            if fsm_state == "done":
                # Plan finished: the wrap-up turn. Core tools minus the ones
                # that need an unfinished plan, then the read-only checks.
                capped_tools = (
                    (_CORE_TOOL_IDS - _ACTIVE_PLAN_TOOL_IDS) | edit_tools | (loaded & _POST_PLAN_TOOL_IDS),
                    _POST_PLAN_TOOL_IDS,
                )
            elif fsm_state == "validating":
                # A task parked for a manual mark_task_completed: plan
                # management, then checks/screenshots/exports.
                capped_tools = (_PLAN_CORE_TOOL_IDS | edit_tools | loaded, _VALIDATION_TOOL_IDS | other_core)
            elif task_tool_ids and active_task.get("tool_escape_hatch"):
                # Wrong-Tool Escape Hatch: the Planner's declared tool keeps
                # failing (see _advance_fsm_on_dispatch), so the essential
                # CAD set is offered as well -- ranked and capped, not the
                # 39-tool, ~7.9k-token allow-list it used to be.
                # (Plan order is advisory at dispatch time since Phase 14.)
                capped_tools = (
                    _PLAN_CORE_TOOL_IDS | task_tool_ids | edit_tools | loaded,
                    _FREECAD_ESSENTIAL_TOOL_IDS | other_core,
                )
            elif task_tool_ids:
                # EXECUTING, tool-mapped task: a hard allow-list, not just a
                # narrowing bias -- a model that got an out-of-order
                # rejection (before Phase 14) otherwise still saw
                # every OTHER geometry tool's schema and kept brute-forcing
                # siblings instead of retrying correctly. Of the core tools
                # only discovery and plan management: a plan step needs no
                # create_plan, memory, skill or capability tool, and those
                # were ~1,270 tokens of every executing turn.
                # v1.1: plus what load_specific_tool unlocked in this chain.
                # The allow-list ignored it, so a tool from another task
                # (plan order is advisory since Phase 14) was "Loaded" but
                # never offered, and the model looped on the load (found by
                # the hard-object stress test). One tool per load: bounded,
                # and kept inside the budget fit as a task tool.
                task_tool_ids = task_tool_ids | loaded
                hard_restrict_to = task_tool_ids | _PLAN_CORE_TOOL_IDS | edit_tools
            else:
                # EXECUTING a task with no declared tools (or no active task
                # at all): the loaded domain's tools ranked by the hash
                # retriever against the task and the user's message.
                if active_task is not None:
                    narrowing_query = f"{active_task.get('description') or ''} {raw_text}".strip()
                capped_tools = (
                    _PLAN_CORE_TOOL_IDS | edit_tools | loaded,
                    _tool_ids_for_plugins(effective_plugins) | other_core,
                )

    # Context-Footprint Ground Truth: a plain, dependency-free stand-in for
    # a real tokenizer count (~4 chars/token is the usual rough-order-of-
    # magnitude for English + JSON) — not exact, but cheap (no tiktoken/
    # provider-specific encoder needed) and, more importantly, CONSISTENT
    # across every provider/turn, unlike dana_performance.log's existing
    # tools_schema_bytes (only the tools array, never the system prompt or
    # conversation history the model actually pays for). Logged every turn
    # so Phase 1/2's actual context-footprint effect has a real, comparable
    # number to check against instead of inferring it from schema size
    # alone. Deliberately BEFORE the provider call: this measures what's
    # about to be SENT, not what came back, and must still be logged even
    # if the call below raises/times out.
    estimated_tokens = sum(len(str(m)) // 4 for m in messages)
    from dana.perf import log_metric

    log_metric("context_tokens", estimated_tokens=estimated_tokens, message_count=len(messages), session_id=session_id)

    try:
        result = await _call_llm_once(
            messages,
            api_keys=api_keys,
            active_plugins=effective_plugins,
            raw_text=raw_text,
            hidden_tool_ids=hidden_tool_ids,
            narrowing_query=narrowing_query,
            task_tool_ids=task_tool_ids,
            hard_restrict_to=hard_restrict_to,
            capped_tools=capped_tools,
            provider_override=provider_override,
            is_planning_phase=is_planning_phase,
            state_overlay=_format_object_registry_overlay(session_id),
            on_delta=on_delta,
            minimal_profile=minimal_profile,
        )
    except StreamAborted:
        # abort_turn interrupted the stream; the caller sees the abort flag
        # and ends the turn. Not a model failure, so nothing is logged.
        return ReactTurn("error", content="Generation aborted by user.")
    except Exception as exc:  # noqa: BLE001 — Ollama unreachable/model missing surfaces as an error turn
        # str(exc) is all the UI-facing "error" turn carries onward (server.py
        # replaces it with a generic apology anyway) -- without this print,
        # a real provider rejection (bad request, rate limit, ...) leaves
        # ZERO trace anywhere once this function returns. openai_tool_bridge
        # already logs the raw HTTP body to stderr for cloud-provider
        # HTTPErrors; this print is the backstop for every OTHER exception
        # shape (local Ollama unreachable, a timeout that slipped through, etc.)
        # so this call site alone is never a silent sink.
        telemetry.log_error(stage="next_react_turn", exc_type=type(exc).__name__, detail=str(exc))
        return ReactTurn("error", content=str(exc))

    # Cost Tracking: read off whichever provider actually answered this
    # iteration (result["model"]/["usage"]/["cost_usd"] — see
    # ModelProvider.complete_with_tool_calls) regardless of which of the
    # three ReactTurn outcomes below this call ends up producing.
    usage_info = {
        "model": result.get("model"),
        "provider": result.get("provider"),
        "prompt_tokens": (result.get("usage") or {}).get("prompt_tokens", 0),
        "completion_tokens": (result.get("usage") or {}).get("completion_tokens", 0),
        "cost_usd": result.get("cost_usd"),
    }

    # Token-Truncation Trap: "length" (OpenAI/OpenRouter/Ollama wording) or
    # "MAX_TOKENS" (some OpenAI-compatible Gemini endpoints) means the
    # completion was cut off by num_predict/LLM_MAX_OUTPUT_TOKENS, not
    # finished naturally — a grammar-constrained function-calling decoder can
    # still close out syntactically VALID JSON when this happens, silently
    # dropping whatever trailing tasks/steps didn't fit (see the forensic RCA
    # on a 9-step CAD plan silently truncated to 8 tasks — nothing anywhere
    # in this codebase read finish_reason before this). Tracked, not fatal:
    # the turn still proceeds with whatever content/tool_calls it got, same
    # as always — this only makes the truncation visible instead of silent.
    finish_reason = str(result.get("finish_reason") or "").strip().lower()
    if finish_reason in ("length", "max_tokens"):
        telemetry.log_error(
            stage="llm_output_truncated",
            finish_reason=finish_reason,
            model=result.get("model"),
            provider=result.get("provider"),
            num_predict=LLM_MAX_OUTPUT_TOKENS,
        )
        # Truncation Recovery Nudge: confirmed live (dana_runtime.log, two
        # truncation events in one rover-assembly run) that a cut-off
        # completion — even one still carrying a syntactically valid tool
        # call, per this block's own docstring above — correlates with the
        # model losing track of recent state on its VERY NEXT turn (a
        # redundant mark_task_completed on an already-auto-advanced task; a
        # second, already-answered search_tool_catalog query). Flagging it
        # here, one-shot, lets the NEXT _build_executor_prompt call surface a
        # concrete "be concise" reminder instead of the model silently
        # repeating the same chatty-response pattern that got it cut off.
        _mark_output_truncated(session_id)

    tool_calls = result.get("tool_calls") or []
    if not tool_calls:
        final_content = result.get("content") or ""
        if not final_content:
            # Empty-Completion Diagnostic: this exact shape has now fired
            # for 3 unrelated-looking triggers (freecad_full's 31-tool
            # schema; a redundant load_specific_tool call) with duplicate
            # tool schemas and context-window exhaustion both already
            # ruled out -- printed here, the one place the RAW provider
            # response (dana.core.model_provider.ModelProvider.
            # complete_with_tool_calls's own return dict) is still in
            # scope, before it collapses into ReactTurn("final", content="")
            # and everything but a plain empty string is lost. Temporary:
            # remove once the actual root cause is found, not a permanent
            # fixture.
            print(
                f"[EMPTY_COMPLETION_DEBUG] finish_reason={result.get('finish_reason')!r} "
                f"content={result.get('content')!r} tool_calls={result.get('tool_calls')!r}",
                file=sys.stderr,
                flush=True,
            )
            # Escape Hatch Blindspot -- Silent Stall: a genuinely empty
            # completion (no tool_calls, no content) never reaches EITHER
            # the router-bounce check below OR dispatch_tool_call's
            # _advance_fsm_on_dispatch -- there is no tool_id here to bounce
            # or dispatch at all -- so a model that goes quiet instead of
            # guessing a wrong/hallucinated name (e.g. realizing mid-task
            # that its schema is locked to the wrong tool, but not even
            # attempting a call) could stall this task's plan forever.
            #
            # Logical Trap (fixed): this path used to go through the SAME
            # threshold-counting _register_task_escape_hatch_failure the
            # router-bounce/dispatch-failure paths use -- but those two
            # paths let the ReAct loop keep running after a sub-threshold
            # failure (the model just gets another turn), so the counter
            # genuinely gets a chance to reach _TASK_TOOL_ESCAPE_HATCH_
            # THRESHOLD across several attempts. THIS path's own fallback on
            # a sub-threshold count is `return ReactTurn("final", ...)` a few
            # lines down -- which ends the ENTIRE loop -- so the very first
            # empty completion always hit that fallback before a second one
            # could ever occur to push the count over threshold. The hatch
            # could never actually open this way. Opened unconditionally on
            # the very first empty completion instead -- still capped at
            # exactly one extra hop via `empty_completion_retried`, like
            # every other Honest Error Handler retry in this function.
            if not empty_completion_retried and _get_fsm_state(session_id) == "executing":
                active_task_for_failure = _active_task(session_id)
                if active_task_for_failure is not None:
                    active_task_for_failure["tool_escape_hatch"] = True
                    nudge = {
                        "role": "user",
                        "content": (
                            "You returned an empty response. If you have finished the current task, "
                            "you must call 'mark_task_completed'. If you are stuck, the escape hatch "
                            "has been triggered and essential tools are now unlocked. Please continue."
                        ),
                    }
                    reset_stream(on_delta)  # self-correction retry: discard streamed text
                    return await next_react_turn(
                        messages + [nudge],
                        active_selection,
                        raw_text=raw_text,
                        api_keys=api_keys,
                        active_plugins=effective_plugins,
                        hidden_tool_ids=hidden_tool_ids,
                        session_id=session_id,
                        provider_override=provider_override,
                        empty_completion_retried=True,
                        on_delta=on_delta,
                    )
        elif (
            not final_exit_retried
            and _get_fsm_state(session_id) == "executing"
            and not _asks_for_sketch_answers(messages, final_content)
        ):
            # Premature Conversational Exit: a real, non-empty "final"
            # answer (e.g. "I don't have the capability to do that") is NOT
            # a stall the way an empty completion is -- the model clearly
            # DID think it was done -- but the FSM previously just trusted
            # it and exited the loop with the active task's plan left
            # unfinished. The model's own attempted surrender is preserved
            # in the transcript (unlike the empty-completion case, there IS
            # real content worth keeping) before the correction, so it can
            # see what it said and why it was rejected.
            active_task_for_exit = _active_task(session_id)
            if active_task_for_exit is not None:
                assistant_msg = {"role": "assistant", "content": final_content}
                nudge = {
                    "role": "user",
                    "content": (
                        f"You attempted to end the conversation, but Task "
                        f"'{active_task_for_exit.get('description')}' is still active. You must use a "
                        "tool to complete the task. If you are missing a tool, use 'search_tool_catalog' "
                        "to find it."
                    ),
                }
                reset_stream(on_delta)  # self-correction retry: discard streamed text
                return await next_react_turn(
                    messages + [assistant_msg, nudge],
                    active_selection,
                    raw_text=raw_text,
                    api_keys=api_keys,
                    active_plugins=effective_plugins,
                    hidden_tool_ids=hidden_tool_ids,
                    session_id=session_id,
                    provider_override=provider_override,
                    final_exit_retried=True,
                    on_delta=on_delta,
                )
        telemetry.debug("[ReAct] LLM finished with final response (no tool call)")
        return ReactTurn("final", content=final_content, usage_info=usage_info)
    call = tool_calls[0]  # one tool per LLM turn — the loop itself is what allows chaining several
    # A hard_restrict_to (PLANNING, or EXECUTING with a tool-mapped task) IS
    # the actual offered/allowed set for that phase --
    # _tool_ids_for_plugins(effective_plugins) would report the FULL domain
    # (create_plan is gated on has_plan, not on schema visibility, elsewhere;
    # a task's expected_tool_ids gates dispatch, not schema visibility,
    # without this), which would wrongly let a hallucinated OR merely
    # out-of-task geometry tool_id through this check even though it was
    # never in the schema the model actually saw this turn.
    # A tool-mapped EXECUTING task offers only discovery and plan management
    # from the core set (token budget) but still dispatches the rest of it:
    # the allow-list exists to stop sibling geometry tools, not core ones.
    allowed_tool_ids = (
        ((hard_restrict_to | (_CORE_TOOL_IDS - {"compile_plan_as_skill"} if task_tool_ids else frozenset()))
         - hidden_tool_ids)
        if hard_restrict_to is not None
        else (_tool_ids_for_plugins(effective_plugins) - hidden_tool_ids)
    )
    if call.tool_id not in TOOL_HANDLERS or call.tool_id not in allowed_tool_ids:
        # Escape Hatch Blindspot: a hallucinated name (e.g.
        # "create_freecad_spiral") or a real-but-undeclared tool for the
        # active task is bounced HERE, by allowed_tool_ids, BEFORE dispatch_
        # tool_call/_advance_fsm_on_dispatch ever sees it -- that counter
        # only increments on an actually-DISPATCHED tool failing, so a
        # model stuck guessing names that never even reach dispatch could
        # retry forever without ever crossing _TASK_TOOL_ESCAPE_HATCH_
        # THRESHOLD. Counted here too, on the SAME per-task counter (see
        # _register_task_escape_hatch_failure), so a router-level bounce
        # during EXECUTING counts exactly like a dispatch-level one. Scoped
        # to "executing, with an active task" only -- PLANNING-phase
        # bounces (no active task at all) aren't this failure mode.
        escape_hatch_note: str | None = None
        if _get_fsm_state(session_id) == "executing":
            active_task_for_failure = _active_task(session_id)
            if active_task_for_failure is not None:
                escape_hatch_note = _register_task_escape_hatch_failure(active_task_for_failure, call.tool_id)
        # Real, observed quirk (live against qwen2.5-coder:7b): the model
        # can invent a plausible-but-nonexistent tool name (e.g.
        # "create_object" instead of "create_freecad_cylinder") even with
        # the correct tool sitting right in its own schema — not silence,
        # not a refusal, just the wrong name. One corrective retry, naming
        # the exact available tool ids, recovers this far more often than
        # silently falling back to a generic "I didn't think that needed a
        # tool call" — which is actively misleading here, since the model
        # clearly DID think a tool call was needed.
        retry_call = await _retry_after_unknown_tool_id(
            messages,
            call.tool_id,
            allowed_tool_ids,
            api_keys=api_keys,
            effective_plugins=effective_plugins,
            raw_text=raw_text,
            hidden_tool_ids=hidden_tool_ids,
            narrowing_query=narrowing_query,
            task_tool_ids=task_tool_ids,
            hard_restrict_to=hard_restrict_to,
            capped_tools=capped_tools,
            provider_override=provider_override,
            is_planning_phase=is_planning_phase,
            session_id=session_id,
            minimal_profile=minimal_profile,
        )
        if retry_call is None:
            # Honest Error Handler: `result` (the ORIGINAL, pre-retry
            # response) may well have contained a REAL tool call -- `call`,
            # e.g. create_freecad_cylinder -- rejected only because it
            # wasn't in `allowed_tool_ids` for this phase (most often the
            # Plan-and-Execute FSM's PLANNING-phase hard_restrict_to, which
            # deliberately hides every geometry tool from the SCHEMA until
            # create_plan succeeds -- a model can still attempt one it was
            # never offered). Falling back to `result.get("content") or ""`
            # unconditionally (the previous behavior) reported this as "no
            # tool call and no text content", which is false: there WAS a
            # tool call, it was just out of phase. Confirmed live via
            # [HALLUCINATED_TOOL_DEBUG]: every occurrence of the "empty
            # completion" bug this session chased down to this exact line
            # had a real, non-empty `tool_calls` array in `result`.
            #
            # Tell the model that directly, as the SAME assistant/tool
            # message pair a real dispatch would produce (never actually
            # executing the disallowed tool — that would silently defeat
            # the whole point of hard_restrict_to), and give it exactly
            # one more shot at responding correctly THIS turn.
            # phase_violation_retried caps this at one extra hop so a
            # model that ignores the correction twice still ends the turn.
            original_tool_calls = result.get("tool_calls") or []
            if original_tool_calls and not phase_violation_retried:
                assistant_msg, call_id = build_assistant_tool_call_message(call)
                phase_error_payload = {
                    "ok": False,
                    "error": (
                        f"Execution blocked: Tool '{call.tool_id}' is not allowed in the "
                        "current phase. You must call 'create_plan' to outline your steps "
                        "before executing geometry."
                    ),
                }
                if escape_hatch_note:
                    # Only ever set above when the router-bounce JUST pushed
                    # this task's failure count past the threshold this
                    # turn -- appended into the SAME payload the model sees
                    # for this rejection, so the unlock isn't silent.
                    phase_error_payload["error"] += f" Escape hatch triggered: {escape_hatch_note}"
                tool_result_msg = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(phase_error_payload),
                }
                reset_stream(on_delta)  # self-correction retry: discard streamed text
                return await next_react_turn(
                    messages + [assistant_msg, tool_result_msg],
                    active_selection,
                    raw_text=raw_text,
                    api_keys=api_keys,
                    active_plugins=effective_plugins,
                    hidden_tool_ids=hidden_tool_ids,
                    session_id=session_id,
                    provider_override=provider_override,
                    phase_violation_retried=True,
                    on_delta=on_delta,
                )
            return ReactTurn("final", content=result.get("content") or "", usage_info=usage_info)
        call = retry_call
    call.raw_text = raw_text
    _finalize_call_arguments(call, active_selection)
    telemetry.log_tool_call(call.tool_id, arguments=call.arguments)
    return ReactTurn("tool_call", call=call, usage_info=usage_info)


async def _retry_after_unknown_tool_id(
    messages: list[dict[str, Any]],
    bad_tool_id: str,
    allowed_tool_ids: frozenset[str],
    *,
    api_keys: dict[str, str] | None,
    effective_plugins: frozenset[str] | None,
    raw_text: str = "",
    hidden_tool_ids: frozenset[str] = frozenset(),
    narrowing_query: str | None = None,
    task_tool_ids: frozenset[str] = frozenset(),
    hard_restrict_to: frozenset[str] | None = None,
    capped_tools: tuple[frozenset[str], frozenset[str]] | None = None,
    provider_override: str | None = None,
    is_planning_phase: bool = False,
    session_id: str | None = None,
    minimal_profile: bool = False,
) -> "ToolCall | None":
    """Exactly one corrective retry for ``next_react_turn`` when the model
    names a tool_id that isn't dispatchable — nudges with the precise
    available tool ids instead of silently giving up on the whole turn.
    Never mutates the caller's own ``messages`` list (appends the nudge to
    a fresh copy for this one extra call only); returns the corrected
    ``ToolCall``, or ``None`` if the retry doesn't recover a valid one
    either, in which case the caller falls back to "final" exactly as it
    would have without this retry.

    Escape Hatch Blindspot, Corrected Messaging: ``bad_tool_id`` reaches
    here for TWO structurally different reasons (see the call site's own
    comment) that used to get the identical "it doesn't exist" nudge —
    confirmed live (dana_runtime.log): 7 of 9 real occurrences across two
    rover-assembly runs were ``position_assembly_part``/``search_codebase``,
    both genuinely real, existing tool ids that simply weren't in
    ``allowed_tool_ids`` YET (Lazy Loading / FSM task-tool gating hadn't
    unlocked them this turn) — telling the model a tool it correctly
    remembered "doesn't exist" is false, and is exactly what drove the
    repeated ``search_tool_catalog``/``load_specific_tool`` churn in both
    runs. Only a genuinely unmapped id (``bad_tool_id not in
    TOOL_HANDLERS`` — a real hallucination, invented from nothing) still
    gets the original wording; a real-but-locked id gets an accurate one
    that points at the actual remedy instead.
    """
    if bad_tool_id in TOOL_HANDLERS:
        nudge = {
            "role": "user",
            "content": (
                f"'{bad_tool_id}' is a real tool, but it isn't available in your CURRENT turn — "
                "it may still need `search_tool_catalog`/`load_specific_tool` to unlock it, or it "
                "belongs to a different task than the one you're on right now. The exact tool "
                f"names you CAN call right now are: {', '.join(sorted(allowed_tool_ids))}. Call "
                "the correct one now with the same intent."
            ),
        }
    else:
        nudge = {
            "role": "user",
            "content": (
                f"'{bad_tool_id}' is not a real tool — it doesn't exist. The exact tool names you can call "
                f"right now are: {', '.join(sorted(allowed_tool_ids))}. Call the correct one now with the same intent."
            ),
        }
    try:
        result = await _call_llm_once(
            messages + [nudge],
            api_keys=api_keys,
            active_plugins=effective_plugins,
            raw_text=raw_text,
            hidden_tool_ids=hidden_tool_ids,
            narrowing_query=narrowing_query,
            task_tool_ids=task_tool_ids,
            hard_restrict_to=hard_restrict_to,
            capped_tools=capped_tools,
            provider_override=provider_override,
            is_planning_phase=is_planning_phase,
            state_overlay=_format_object_registry_overlay(session_id),
            minimal_profile=minimal_profile,
        )
    except Exception:  # noqa: BLE001 — the retry itself is best-effort, never worth failing the turn over
        return None
    # Retry Diagnostic: printed unconditionally right here (not at
    # next_react_turn's own `if retry_call is None:` site) because THIS is
    # the only scope that ever holds the retry's raw response dict --
    # _retry_after_unknown_tool_id returns only a ToolCall | None to its
    # caller, never the dict itself, so a print at the caller's return site
    # would have nothing but bad_tool_id to show. Fires for every retry
    # outcome below (empty retry_calls, or a still-invalid retry_call),
    # not just one specific exit, since both are "the corrective retry
    # didn't recover a valid call" in the same sense. Temporary: remove
    # once the actual root cause is found, not a permanent fixture.
    #
    # Tag split (see this function's own docstring): a real hallucination
    # (bad_tool_id not in TOOL_HANDLERS at all) and a real-but-currently-
    # locked tool are different failure modes needing different fixes --
    # confirmed live that lumping both under "HALLUCINATED" misled exactly
    # this kind of log forensics into diagnosing a prompt/naming problem
    # when the actual fix belonged in the FSM's tool-unlock gating instead.
    debug_tag = "HALLUCINATED_TOOL_DEBUG" if bad_tool_id not in TOOL_HANDLERS else "LOCKED_TOOL_DEBUG"
    print(
        f"[{debug_tag}] bad_tool_id={bad_tool_id!r} "
        f"finish_reason={result.get('finish_reason')!r} content={result.get('content')!r} "
        f"tool_calls={result.get('tool_calls')!r}",
        file=sys.stderr,
        flush=True,
    )
    retry_calls = result.get("tool_calls") or []
    if not retry_calls:
        return None
    retry_call = retry_calls[0]
    if retry_call.tool_id not in TOOL_HANDLERS or retry_call.tool_id not in allowed_tool_ids:
        return None
    return retry_call


def build_user_message(text: str, attachments: list[str] | None = None) -> dict[str, Any]:
    """OpenAI-wire user message for one chat turn — plain ``content: str`` when
    there are no attachments (unchanged shape every existing caller/test
    already expects), or a multimodal content-parts array (text part first,
    then one ``image_url`` part per attachment) when the frontend's
    attachment picker (see ``ChatPanel.tsx``) sent one or more images
    alongside the turn.

    ``attachments`` are already complete ``data:image/...;base64,...`` URIs
    (the frontend resizes+encodes client-side before sending — see
    dana.api.server's ``ws_chat``) so each one drops straight into
    ``image_url.url`` with no further encoding here. Anything that isn't a
    ``data:image/`` URI string is silently dropped rather than raising —
    a malformed/stale attachment must not take down an otherwise-valid text
    turn.
    """
    clean = [a for a in (attachments or []) if isinstance(a, str) and a.startswith("data:image/")]
    if not clean:
        return {"role": "user", "content": text}
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    content.extend({"type": "image_url", "image_url": {"url": a}} for a in clean)
    return {"role": "user", "content": content}


def extract_user_text(content: Any) -> str:
    """Recover the plain-text portion of a user message's OpenAI-wire
    ``content`` — either a plain string (the common case) or the multimodal
    content-parts array ``build_user_message`` produces when attachments are
    present. Used wherever a caller needs the ORIGINAL user utterance as a
    string (e.g. dana.api.server's ``_run_react_loop`` feeding ``raw_text``
    to ``next_react_turn``'s selection-reference fallback) regardless of
    which shape that turn's user message actually took.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def build_assistant_tool_call_message(call: ToolCall) -> tuple[dict[str, Any], str]:
    """The OpenAI-wire assistant message announcing ``call``, to append to
    the running ``messages`` history so the model remembers deciding to
    call this tool — plus the synthetic ``tool_call_id`` the matching
    tool-result message must echo back.

    Dana's ``ToolCall`` IR has no id of its own (``openai_tool_calls_to_ir``
    doesn't preserve the wire ``id`` from the raw response), and round-
    tripping through this custom ``messages`` array only needs internal
    self-consistency between this message and its own tool-result reply —
    not the model's original id — so one is generated here.

    ``call.provider_extra`` (Gemini's ``{"google": {"thought_signature":
    ...}}``, set by ``openai_tool_calls_to_ir`` — see ``ToolCall``'s own
    docstring) is reattached onto the SAME reconstructed ``tool_calls[0]``
    entry it was received on, since that's the exact spot Gemini's
    OpenAI-compat endpoint requires it echoed back on the next turn. ``None``
    for every other provider (OpenAI, Groq, Ollama), so this is a no-op for
    them — same message shape as before.
    """
    call_id = f"call_{uuid.uuid4().hex[:24]}"
    tool_call_entry: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {"name": call.tool_id, "arguments": json.dumps(call.arguments)},
    }
    if call.provider_extra:
        tool_call_entry["extra_content"] = call.provider_extra
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [tool_call_entry],
    }
    return message, call_id


# Tools whose result payload always comes from engine.py's own `_ok(name=,
# type=, bounding_box=, ...)` helper — the same uniform geometry-result shape
# dana.api.server._CAD_CREATE_TOOLS scopes its own mesh/artifact handling to
# (mirrored here, not imported, since dana.api.server already imports FROM
# this module — importing back would cycle). Every OTHER tool (search_codebase,
# execute_code_task, read_file, a user skill, resync_workspace, ...) has a
# completely different, unrelated result shape that _GEOMETRY_RESULT_KEEP_KEYS
# would gut if applied to it (e.g. execute_code_task's stdout/stderr, a user
# skill's own traceback, resync_workspace's "moved" list) — this allowlist is
# deliberately scoped to ONLY these tools.
_GEOMETRY_RESULT_TOOL_IDS = frozenset(
    {
        "create_freecad_box",
        "create_freecad_cylinder",
        "create_freecad_extrusion",
        "create_freecad_pyramid",
        "create_freecad_star_prism",
        "create_freecad_polygon",
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "modify_freecad_parameter",
        "create_freecad_pipe",
        "create_freecad_helix",
        "align_freecad_objects",
        "create_assembly_mate",
        "create_freecad_sketch_extrude",
        "create_freecad_sketch",
        "apply_sketch_constraint",
        "create_freecad_pad",
        "create_freecad_pocket",
        "create_freecad_polar_pattern",
        "create_freecad_linear_pattern",
        "create_freecad_sweep",
        "create_freecad_loft",
        "create_freecad_assembly",
        "add_parts_to_assembly",
        "position_assembly_part",
        "apply_assembly_constraint",
        "anchor_assembly_root",
        "create_freecad_feature_on_face",
        "batch_pattern_array",
        "insert_standard_part",
        "import_and_solidify_mesh",
    }
)

_GEOMETRY_RESULT_KEEP_KEYS = frozenset(
    {
        "ok",
        "name",
        "type",
        "dimensions",
        "placement",
        "bounding_box",
        "error",
        # A failed geometry-tool payload has no top-level "error" key at all —
        # dispatch_tool_call replaces it with digest_error's own structured
        # shape ({status, tool_id, reason, suggestion, raw_error}) specifically
        # so the model can tell WHY it failed and how to fix it. Dropping
        # these to match the plain success-shape allowlist above would blind
        # the model to every failure's cause, defeating error_digest.py's
        # entire purpose.
        "status",
        "tool_id",
        "reason",
        "suggestion",
        "raw_error",
    }
)


def _slim_geometry_tool_result(tool_id: str, payload: Any) -> Any:
    """Drop every key outside ``_GEOMETRY_RESULT_KEEP_KEYS`` from a geometry
    tool's result payload, e.g. the absolute ``.FCStd``/``.stl`` path (re-sent
    in full on every subsequent turn of a multi-step create/modify/boolean
    chain), ``gui_shown``, or a driver-specific ``note`` string — none of
    which the model needs to keep reasoning about the geometry it just built.

    Scoped to ``_GEOMETRY_RESULT_TOOL_IDS`` and a dict payload only; anything
    else is returned unchanged. Never mutates ``payload`` — this only affects
    the copy that enters the LLM-facing message history, not
    ``ToolResult.payload`` itself (still read unpruned by ``dispatch_tool_call``'s
    ``_OBJECT_PATH_REGISTRY`` bookkeeping and the frontend's own
    ``"tool_result"`` websocket event, both of which run before/independently
    of this).
    """
    if tool_id not in _GEOMETRY_RESULT_TOOL_IDS or not isinstance(payload, dict):
        return payload
    return {k: v for k, v in payload.items() if k in _GEOMETRY_RESULT_KEEP_KEYS}


def build_tool_result_message(tool_call_id: str, result: "ToolResult") -> dict[str, Any]:
    """The OpenAI-wire ``tool`` role message reporting ``result`` back to
    the model for the next loop iteration, keyed to the assistant message
    that requested it via ``tool_call_id``.

    ``dispatch_tool_call`` already replaces a failed call's payload with
    ``digest_error``'s structured ``{status, reason, suggestion, raw_error}``
    shape, so that's used as-is; the bare ``{"ok": False, "error": ...}``
    reshape only kicks in as a fallback for a hand-built/empty-payload
    ``ToolResult`` that never went through dispatch (e.g. a synthetic
    failure a caller constructs directly).

    A geometry tool's payload (``_GEOMETRY_RESULT_TOOL_IDS``) is further
    slimmed to ``_GEOMETRY_RESULT_KEEP_KEYS`` before it enters this message —
    see ``_slim_geometry_tool_result``.
    """
    payload = result.payload if (result.ok or result.payload) else {"ok": False, "error": result.message}
    payload = _slim_geometry_tool_result(result.tool_id, payload)
    return {"role": "tool", "tool_call_id": tool_call_id, "content": json.dumps(payload)}


# Tools whose handler needs more than the uniform (arguments, engine,
# control_plane) signature — analyze_workspace_image and
# analyze_desktop_screen, both of which need the calling session's BYOK
# api_keys to reach ModelProvider the same way build_visual_inspection_result
# already gets one for the take_canvas_screenshot suspend path. Kept as an
# explicit, narrow allowlist rather than widening every handler's signature.
_TOOLS_NEEDING_API_KEYS = frozenset(
    {
        "analyze_workspace_image",
        "analyze_reference_design",
        "analyze_desktop_screen",
        "dispatch_to_printer",
        "pause_print",
        "emergency_stop",
    }
)

# Dynamic Workspace Mounting — the os_tools file/process septet, which need
# the session's currently-registered external mounts (dana.api.workspace's
# on-disk registry) threaded down to resolve_sandboxed_path's allowed_mounts
# param. Same narrow-allowlist pattern as _TOOLS_NEEDING_API_KEYS above; a
# tool may be in both (dispatch_tool_call passes each extra independently).
# stop_background_service/
# list_background_services are deliberately absent: neither takes a path at
# all (an alias-only lookup, and a no-argument status listing), so there is
# nothing for allowed_mounts to thread into.
_TOOLS_NEEDING_MOUNTS = frozenset(
    {
        "list_directory",
        "read_file",
        "write_file",
        "edit_file",
        "search_files",
        "execute_terminal_command",
        "start_background_service",
        "dispatch_to_printer",  # also in _TOOLS_NEEDING_API_KEYS (its Moonraker key)
        "slice_stl_to_gcode",
    }
)

# The Composite Skill Compiler's own tool needs the session's ordered
# CadCallLog to compile FROM — the one piece of session state no other
# handler needs directly (every other tool reads only its own `args` plus
# the shared `engine`/`control_plane`). Same narrow-allowlist pattern as
# _TOOLS_NEEDING_API_KEYS/_TOOLS_NEEDING_MOUNTS above.
_TOOLS_NEEDING_CALL_LOG = frozenset({"compile_plan_as_skill", "create_freecad_pocket", SKETCH_BUILD_TOOL_ID})


def dispatch_tool_call(
    call: ToolCall,
    engine: Any,
    control_plane: Any,
    call_log: CadCallLog | None = None,
    api_keys: dict[str, str] | None = None,
    allowed_mounts: list[str] | None = None,
    raw_user_text: str = "",
) -> ToolResult:
    """Dispatch ``call`` and, when ``call_log`` is given, append a
    ``CadCallRecord`` of the outcome — the single choke point every tool
    call passes through, so it's also the single place a session's ordered
    call history (``dana.plugins.freecad.py_export``'s "Show Your Work"
    export) needs to hook into, and the single place a failure — a raised
    exception, a FreeCAD/TopoShape kernel error, a timeout — gets converted
    via ``digest_error`` into a structured, LLM-actionable payload instead of
    a raw stderr/traceback dump the model can't act on.

    ``api_keys`` (BYOK, dana.api.server's session["api_keys"]) is threaded
    only into the tools in ``_TOOLS_NEEDING_API_KEYS``; ``allowed_mounts``
    (Dynamic Workspace Mounting's registered external directories, see
    dana.api.workspace) only into ``_TOOLS_NEEDING_MOUNTS`` — every other
    handler keeps the plain 3-argument call unchanged.

    Iterative Skill Debugging: when a tool in the "user_skills" domain
    (``_USER_SKILL_TOOL_IDS``) raises, the full ``traceback.format_exc()``
    — exact file/line, not just ``str(exc)`` — is attached to the failed
    payload as ``"traceback"``. This is the agent's OWN Python raising, so
    the trace points at code it can actually go read
    (``read_skill_source``) and fix (``save_new_skill``); a built-in tool's
    exception never gets this treatment — that would leak internal server
    implementation details the model has no business seeing and can't act
    on anyway.

    Plan-and-Execute Gatekeeper (Phase 6): the VERY FIRST check, before even
    the handler lookup or any topology redirect — a geometry-mutating
    tool_id (``_RESTRICTED_GEOMETRY_TOOLS``) is refused outright unless this
    session has already called ``create_plan`` (``_get_has_plan``), forcing
    the LLM to outline its topological sequence, boolean strategy, and
    object naming convention up front instead of improvising (and
    hallucinating names for) a boolean chain turn by turn.

    Plan-and-Execute FSM, Phase 4 (RESTORED out-of-order hard block,
    Universal FSM Enforcement): a tool outside ``_CORE_TOOL_IDS`` that
    doesn't belong to the CURRENT active task's own ``expected_tool_ids`` is
    refused BEFORE the handler lookup even happens — see
    the module-level note above ``_position_before_measurement_check`` for
    why the plan-order hard block was removed, then restored, then made advisory (Phase 14) once
    ``expected_tool_ids`` became existence-validated at ``create_plan`` time
    (Fix #1) rather than an embedding guess, and why its scope then had to
    widen past ``_RESTRICTED_GEOMETRY_TOOLS`` alone (a Planner-declared
    non-geometry tool, e.g. ``execute_freecad_script``, was a second
    hallucination-shaped hole otherwise). A task with no fixed tool
    signature at all (``expected_tool_ids`` empty) is unaffected — any
    non-core tool is still let through for it, exactly as before.

    Deterministic Task Advancement, Phase 4: on the SUCCESS path below,
    ``_advance_fsm_on_dispatch`` auto-advances the plan the instant the
    dispatched tool matches the active task's own ``expected_tool_ids`` —
    the code-enforced replacement for trusting a separate
    ``mark_task_completed`` call; see that function's own docstring.

    Zero-Trust Monolith Ban: ``execute_freecad_script`` is hard-intercepted
    below, unconditionally, BEFORE any plan/FSM check runs at all — a live
    run defeated the text-only "FORBIDDEN as a workaround" system-prompt
    rule by calling ``create_plan`` a SECOND time mid-turn to declare this
    tool_id as an ``expected_tool`` for some task, legitimizing it through
    the Universal FSM Enforcement check below (which only asks "does the
    active task expect this tool", something a rewritten plan can always
    satisfy). ``create_plan`` can no longer even attempt that rewrite (see
    ``_tool_create_plan``'s own Plan Immutability gate), and this check
    doesn't consult plan state at all regardless — the ONLY thing that can
    authorize this tool is ``raw_user_text`` (THIS turn's own original user
    message, threaded in by ``dana.api.server._execute_and_continue``)
    explicitly naming a script/code request, never anything the model
    itself declares intent through (a plan, an argument, a prior tool
    result).
    """
    if is_unattended() and call.tool_id in ALWAYS_PROMPT_TOOL_IDS:
        # Not offered in an unattended run (see is_unattended); a model that
        # calls it anyway from memory gets a refusal it can act on, and
        # nothing runs.
        reason = (
            f"{call.tool_id} is not available in this run (no one can approve it). "
            "Build with the granular CAD tools instead."
        )
        return ToolResult(call.tool_id, False, {"ok": False, **digest_error(call.tool_id, reason)}, reason, 0)

    # Silent Parameter Dropping fix, Phase 0 (runs before EVERY other gate
    # below): a tool_id with a registered tools.json ToolSpec now gets its
    # raw call.arguments checked against that SAME schema
    # to_openai_function_schema already advertises to the LLM — an
    # invented/hallucinated parameter (or the wrong JSON type for a real
    # one) is refused right here, as an ordinary digested tool failure the
    # model can read and correct on its next call, instead of silently
    # vanishing the moment a hand-written `_tool_*` handler below reads
    # only the specific keys it happens to know about. No-op for a tool_id
    # with no registered ToolSpec (a manifest.json plugin tool or a user
    # skill) — those already fail loud a different way (see
    # `_wrap_plugin_handler`'s own `fn(**args)` call, which raises a plain
    # TypeError on an unexpected keyword argument).
    #
    # _CONTEXT_INJECTED_ARGS excludes the handful of keys
    # `_finalize_call_arguments` (the caller's pre-dispatch hook, run
    # BEFORE call.arguments ever reaches here) merges in from live canvas-
    # selection/camera-preset state rather than anything the LLM itself
    # supplied — `manipulate_camera`'s position/target and
    # `perform_freecad_edge_operation`'s face_centroid are deliberately
    # ABSENT from these tools' own LLM-facing schema (see
    # `_finalize_call_arguments`'s own comments: the model must never be
    # invited to guess/hallucinate a raw coordinate itself), so validating
    # them against that public schema would reject a legitimate,
    # system-injected call every time one actually fires. Every other key
    # for these same tool_ids is still validated normally.
    _tool_spec = _native_tool_spec(call.tool_id)
    if _tool_spec is not None:
        call.arguments = fold_array_aliases(_tool_spec, coerce_stringified_arrays(_tool_spec, call.arguments))
        _injected = _CONTEXT_INJECTED_ARGS.get(call.tool_id)
        _args_to_validate = (
            {k: v for k, v in call.arguments.items() if k not in _injected} if _injected else call.arguments
        )
        _schema_error = validate_tool_arguments(_tool_spec, _args_to_validate)
        if _schema_error is not None:
            # RC3: the error, plus one line showing the call done right, so a
            # small model corrects its very next call instead of guessing.
            _schema_error = f"{_schema_error} {_repair_hint(_tool_spec)}"
            _payload: dict[str, Any] = {"ok": False, **digest_error(call.tool_id, _schema_error)}
            _payload["suggestion"] = _repair_hint(_tool_spec)
            _unknown = unexpected_argument_names(_tool_spec, _args_to_validate)
            if _unknown:
                # Read by the server's repeat breaker: the same invented key(s)
                # twice in a row end the turn (Phase 15).
                _payload["unexpected_arguments"] = _unknown
            return ToolResult(call.tool_id, False, _payload, _schema_error, 0)

    if call.tool_id == "execute_freecad_script":
        lowered_prompt = (raw_user_text or "").lower()
        if not any(keyword in lowered_prompt for keyword in ("python", "script", "code")):
            reason = "Execution blocked: Strict DAG enforcement active. You must use granular CAD nodes."
            return ToolResult(call.tool_id, False, {"ok": False, **digest_error(call.tool_id, reason)}, reason, 0)

    # RC3: the minimal tool profile has no planning step (create_plan is not
    # offered), so there is no plan to require; every other gate below runs.
    if call.tool_id in _RESTRICTED_GEOMETRY_TOOLS and not _get_has_plan() and not minimal_profile_active():
        reason = (
            "Execution blocked. You MUST call 'create_plan' to explicitly outline your "
            "step-by-step topological sequence, boolean strategy, and object naming "
            "conventions before generating any geometry."
        )
        return ToolResult(call.tool_id, False, {"ok": False, **digest_error(call.tool_id, reason)}, reason, 0)

    # Universal FSM Enforcement: governs every tool EXCEPT the always-
    # available plan-management/discovery/self-teaching primitives in
    # _CORE_TOOL_IDS (create_plan, mark_task_completed, load_capability,
    # ...) — not just _RESTRICTED_GEOMETRY_TOOLS. A Planner-declared
    # non-geometry tool (execute_freecad_script, search_web, ...) must be
    # tracked exactly like a geometry one (advisory since Phase 14).
    if call.tool_id not in _CORE_TOOL_IDS:
        # Plan order is advisory (Phase 14; see the note above
        # _position_before_measurement_check): _advance_fsm_on_dispatch
        # records an ahead-of-plan call on its own task afterwards.
        # Position-Before-Measurement Gate — see _position_before_measurement_
        # check's own module-level comment (Rule 14 Hard Enforcement).
        measurement_reason = _position_before_measurement_check(call.tool_id)
        if measurement_reason is not None:
            return ToolResult(
                call.tool_id,
                False,
                {"ok": False, **digest_error(call.tool_id, measurement_reason)},
                measurement_reason,
                0,
            )
        # Collision-Check-Before-Export Gate — see
        # _collision_check_before_export_check's own module-level comment.
        collision_check_reason = _collision_check_before_export_check(call.tool_id, call.arguments)
        if collision_check_reason is not None:
            return ToolResult(
                call.tool_id,
                False,
                {"ok": False, **digest_error(call.tool_id, collision_check_reason)},
                collision_check_reason,
                0,
            )
        # Fail-Safe Plan Gate — see _PLAN_GATE_REGISTRY's own module-level
        # comment: catches a "no fixed tool signature" task the plan's own
        # tracking can't (it parks in validating after the first success).
        plan_gate_reason = _plan_gate_check(call.tool_id)
        if plan_gate_reason is not None:
            return ToolResult(
                call.tool_id,
                False,
                {"ok": False, **digest_error(call.tool_id, plan_gate_reason)},
                plan_gate_reason,
                0,
            )
        # Kinematic Axis Task-Compliance Gate — see
        # _kinematic_axis_task_compliance_check's own module-level comment.
        axis_compliance_reason = _kinematic_axis_task_compliance_check(call.tool_id, call.arguments)
        if axis_compliance_reason is not None:
            return ToolResult(
                call.tool_id,
                False,
                {"ok": False, **digest_error(call.tool_id, axis_compliance_reason)},
                axis_compliance_reason,
                0,
            )

    # Agentic Loop Breaker — Documentation Paralysis: refuse ANOTHER
    # introspection/discovery call once the model has already made
    # _INTROSPECTION_STREAK_LIMIT of them in a row with nothing else in
    # between — see _INTROSPECTION_TOOL_IDS' own module-level comment for
    # the live incident this closes. Checked BEFORE the streak is bumped for
    # THIS call, so exactly _INTROSPECTION_STREAK_LIMIT consecutive calls are
    # let through before the (limit + 1)-th is refused — a hard, actionable
    # block (same style as the plan-gate/FSM checks above), not a soft
    # suggestion, since a soft nudge is exactly what a model already stuck
    # in this loop has been ignoring.
    if call.tool_id in _INTROSPECTION_TOOL_IDS and _get_introspection_streak() >= _INTROSPECTION_STREAK_LIMIT:
        reason = (
            f"Execution blocked: {_INTROSPECTION_STREAK_LIMIT} consecutive introspection/discovery tool "
            "calls (search_tool_catalog, load_capability, check_plugin_registry, read_system_architecture, "
            "...) without producing any geometry or otherwise advancing the task. You already have enough "
            "information — call a geometry-producing tool right now (e.g. create_freecad_box, "
            "create_freecad_sketch, create_freecad_pad, perform_freecad_boolean, ...), or if the task "
            "genuinely cannot be completed with the tools available, say so plainly to the user instead of "
            "continuing to explore the tool catalog. No further introspection/discovery calls will be "
            "accepted until real progress is made."
        )
        return ToolResult(call.tool_id, False, {"ok": False, **digest_error(call.tool_id, reason)}, reason, 0)
    _bump_introspection_streak(call.tool_id)

    handler = TOOL_HANDLERS.get(call.tool_id)
    if handler is None:
        return ToolResult(call.tool_id, False, {"ok": False, **digest_error(call.tool_id, "unknown tool_id")}, f"unknown tool_id '{call.tool_id}'", 0)
    start = time.perf_counter()
    skill_traceback: str | None = None
    # Silent Override, centralized (Phase 5 — Topological Lineage Graph):
    # rewrite any stale-but-known input-object argument to its
    # resolve_living_leaf BEFORE the handler ever sees it — see
    # _apply_topology_redirects's docstring. `resolved_arguments` (not
    # call.arguments) is what actually gets dispatched from here on;
    # `input_object_names` is threaded through to _record_topology_node once
    # the call succeeds, and `topology_warning` gets merged into the
    # LLM-visible payload below.
    # Defaults for the (rare) case _apply_topology_redirects itself raises
    # below (Fix #3 — Kill Silent Auto-Redirection) — call_log.record at the
    # bottom of this function always needs SOME value for these three, even
    # when the redirect step is what failed, never the handler.
    resolved_arguments, input_object_names, topology_warning = call.arguments, [], None
    try:
        # Fix #3 — Kill Silent Auto-Redirection: this call now RAISES
        # (RuntimeError) instead of silently substituting a guessed object
        # for perform_freecad_edge_operation/create_freecad_feature_on_face
        # (see _apply_topology_redirects's own docstring) — folded into this
        # SAME try/except so that failure is surfaced as an ordinary
        # digested tool failure below, exactly like a handler exception,
        # rather than crashing this function's caller.
        resolved_arguments, input_object_names, topology_warning = _apply_topology_redirects(
            call.tool_id, call.arguments
        )
        extra: dict[str, Any] = {}
        if call.tool_id in _TOOLS_NEEDING_API_KEYS:
            extra["api_keys"] = api_keys
        if call.tool_id in _TOOLS_NEEDING_MOUNTS:
            extra["allowed_mounts"] = allowed_mounts
        if call.tool_id in _TOOLS_NEEDING_CALL_LOG:
            extra["call_log"] = call_log
        payload = handler(resolved_arguments, engine, control_plane, **extra)
        ok = bool(payload.get("ok", True))
        raw_error = None if ok else str(payload.get("error") or "tool reported failure")
    except Exception as exc:  # noqa: BLE001 — surface as a digested failure, never a crashed caller
        payload, ok, raw_error = {}, False, str(exc)
        if call.tool_id in _USER_SKILL_TOOL_IDS:
            skill_traceback = traceback.format_exc()
    duration_ms = int((time.perf_counter() - start) * 1000)
    if not ok:
        digested = digest_error(call.tool_id, raw_error)
        payload = {"ok": False, **digested}
        if skill_traceback:
            payload["traceback"] = skill_traceback
        message = digested["reason"]
        if _tool_spec is not None and _is_argument_error(_tool_spec, call.arguments, raw_error):
            # RC3: a handler's own "requires ..." refusal (a missing field is
            # not schema-checked) gets the same one-line call as above.
            payload["suggestion"] = _repair_hint(_tool_spec)
            message = f"{message} {payload['suggestion']}"
        if call.tool_id not in _CORE_TOOL_IDS and not _PLAN_FSM_SUSPENDED.get():  # Universal FSM Enforcement
            # Wrong-Tool Escape Hatch note (see _advance_fsm_on_dispatch's
            # own comment) surfaces only after repeated failures, so it must
            # reach the model the SAME way the success-path fsm_note already
            # does below — previously discarded here, silently dropping the
            # one turn that told the model its declared tool's schema lock
            # had just been lifted.
            fsm_note = _advance_fsm_on_dispatch(call.tool_id, ok=False)
            if fsm_note:
                payload["message"] = f"{message} {fsm_note}".strip()
    else:
        message = "ok"
        _mark_measurement_done(call.tool_id)  # Position-Before-Measurement Gate — unconditional,
        # not nested under the name/path guard below: get_freecad_bounding_box/
        # inspect_spatial_properties are read-only queries with no "path" of
        # their own to register as an object.
        _mark_collision_validation_done(call.tool_id, call.arguments)  # Collision-Check-Before-
        # Export Gate — same unconditional, read-only-tool convention as the measurement gate above.
        if isinstance(payload, dict) and payload.get("name") and payload.get("path"):
            _object_registry()[str(payload["name"])] = str(payload["path"])
            _record_topology_node(str(payload["name"]), input_object_names)
            if input_object_names:
                # The part continues under a new name: say so up front, so the
                # next call targets it rather than the superseded input.
                payload["active_body"] = str(payload["name"])
            if call.tool_id == "perform_freecad_boolean" and str(resolved_arguments.get("operation")).lower() == "cut":
                notch = _edge_notch_warning(
                    call_log, str(resolved_arguments.get("base_object") or ""),
                    str(resolved_arguments.get("tool_object") or ""),
                )
                if notch:
                    payload["warning"] = notch
        if call.tool_id in _ASSEMBLY_STATE_TOOL_IDS and isinstance(payload, dict):
            _record_assembly_call(call.tool_id, resolved_arguments, payload)
        if topology_warning and isinstance(payload, dict) and payload.get("ok", True):
            existing = payload.get("message")
            payload["message"] = f"{existing} {topology_warning}".strip() if existing else topology_warning
        if call.tool_id not in _CORE_TOOL_IDS and isinstance(payload, dict) and not _PLAN_FSM_SUSPENDED.get():
            _bump_plan_gate_counter(call.tool_id)  # Fail-Safe Plan Gate — see _PLAN_GATE_REGISTRY's own comment
            fsm_note = _advance_fsm_on_dispatch(call.tool_id, ok=True)
            if fsm_note:
                existing = payload.get("message")
                payload["message"] = f"{existing} {fsm_note}".strip() if existing else fsm_note
    telemetry.log_tool_result(call.tool_id, ok, payload=payload, message=message, duration_ms=duration_ms)
    if call_log is not None and call.tool_id != SKETCH_BUILD_TOOL_ID:
        # The sketch build is left out: each call it ran is recorded itself.
        # resolved_arguments, not call.arguments: the "Show Your Work" export
        # should record what actually ran (post Silent-Override redirect),
        # not a stale pre-redirect name that never touched the CAD engine.
        call_log.record(
            call.tool_id, resolved_arguments, ok=ok, result=payload if ok else {}, error=None if ok else message
        )
    return ToolResult(call.tool_id, ok, payload, message, duration_ms)


_ARGUMENT_ERROR = re.compile(r"requires?|required|takes exactly|missing|must be (?:a|an|one of)", re.I)


def _is_argument_error(spec: Any, arguments: dict[str, Any], error: str | None) -> bool:
    """A failed call whose arguments were the problem: a required parameter
    is absent, or the handler's refusal is about an argument."""
    if any(p.required and p.name not in (arguments or {}) for p in spec.parameters):
        return True
    return bool(_ARGUMENT_ERROR.search(error or ""))


def _repair_hint(spec: Any) -> str:
    """``Call it as: <signature>`` for a call that failed argument
    validation (RC3). Under the minimal profile the signature shows the
    parameters its compact schema shows."""
    only = shown_parameters(spec.id) if minimal_profile_active() else None
    return f"Call it as: {call_signature(spec, only)}"


def summarize_result(call: ToolCall, result: ToolResult) -> str:
    if not result.ok:
        return f"`{call.tool_id}` failed: {result.message}"
    payload = result.payload
    if call.tool_id in (
        "create_freecad_box",
        "create_freecad_cylinder",
        "create_freecad_extrusion",
        "create_freecad_pyramid",
        "create_freecad_star_prism",
        "create_freecad_polygon",
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "create_freecad_pipe",
        "create_freecad_helix",
        "create_freecad_sketch_extrude",
        "create_freecad_feature_on_face",
        "batch_pattern_array",
        "insert_standard_part",
        "import_and_solidify_mesh",
    ):
        driver = payload.get("driver", "win32/freecad")
        return (
            f"Created `{payload.get('type')}` named `{payload.get('name')}` via the "
            f"**{driver}** driver -> `{payload.get('path')}`."
        )
    if call.tool_id == "inspect_spatial_properties":
        return (
            f"Volume={payload.get('volume')}, area={payload.get('area')}, "
            f"valid={payload.get('is_valid')}, faces={payload.get('face_count')}, "
            f"edges={payload.get('edge_count')}."
        )
    if call.tool_id == "query_topology":
        faces = payload.get("faces", [])
        planar = sum(1 for f in faces if f.get("is_planar"))
        return f"`{payload.get('part_name')}`: {payload.get('face_count')} face(s), {planar} planar."
    if call.tool_id == "analyze_bounding_box_collisions":
        if payload.get("collision"):
            return f"`{payload.get('object_a')}` and `{payload.get('object_b')}` overlap — volume {payload.get('overlap_volume')}."
        return f"`{payload.get('object_a')}` and `{payload.get('object_b')}` do not overlap."
    if call.tool_id == "modify_freecad_parameter":
        param = str(payload.get("parameter_name") or "")
        if param.lower() in _VECTOR_PARAMETER_NAMES:
            return f"Moved `{payload.get('name')}` to {payload.get('new_value')}."
        return f"Set `{payload.get('name')}`.{param} = {payload.get('new_value')}mm."
    if call.tool_id == "align_freecad_objects":
        return (
            f"Aligned `{payload.get('name')}` ({payload.get('alignment_type')}) — "
            f"new placement {payload.get('placement')}."
        )
    if call.tool_id == "create_assembly_mate":
        return (
            f"Mated `{payload.get('name')}` to `{payload.get('fixed_object')}` "
            f"({payload.get('mate_type')}) — new placement {payload.get('placement')}."
        )
    if call.tool_id == "export_freecad_model":
        return f"Exported {payload.get('target_count')} object(s) as {str(payload.get('format')).upper()} -> `{payload.get('path')}`."
    if call.tool_id == "generate_2d_blueprint":
        views = ", ".join(payload.get("views", []))
        sizes = "; ".join(
            f"{d['view']} {d['width_mm']:g} x {d['height_mm']:g} mm" for d in payload.get("dimensions") or []
        )
        scale = payload.get("scale")
        parts = payload.get("part_sheets") or []
        return (
            f"Generated {str(payload.get('page_size')).upper()} blueprint ({views}) -> `{payload.get('path')}`."
            + (f" Scale {scale}." if scale and scale != "1:1" else "")
            + (
                f" {payload.get('page_count')} pages: overview + "
                + ", ".join(f"{p['name']} ({p['scale']})" for p in parts)
                + "."
                if parts
                else ""
            )
            + (f" Dimensioned: {sizes}." if sizes else "")
        )
    if call.tool_id == "get_freecad_bounding_box":
        return (
            f"Bounding box: x=[{payload.get('x_min')}, {payload.get('x_max')}], "
            f"y=[{payload.get('y_min')}, {payload.get('y_max')}], "
            f"z=[{payload.get('z_min')}, {payload.get('z_max')}]."
        )
    if call.tool_id == "resync_workspace":
        moved = payload.get("moved", [])
        return (
            f"Resynced workspace — {len(moved)} window(s) repositioned (zero-focus)."
            if moved
            else "Resynced workspace — nothing to move."
        )
    if call.tool_id == "check_plugin_registry":
        return "Active plugins: " + ", ".join(payload.get("plugins", [])) + "."
    if call.tool_id == "query_engineering_standard":
        if payload.get("ambiguous"):
            titles = ", ".join(m["title"] for m in payload.get("matches", []))
            return f"Ambiguous match for '{payload.get('query')}' — candidates: {titles}."
        return f"{payload.get('title')}: {payload.get('dimensions')}."
    if call.tool_id == "slice_stl_to_gcode":
        return f"Sliced `{payload.get('stl_path')}` -> `{payload.get('gcode_path')}` (profile {payload.get('printer_profile')})."
    if call.tool_id == "dispatch_to_printer":
        job = f" (job {payload['job_id']})" if payload.get("job_id") else ""
        return f"Started printing `{payload.get('filename')}` on {payload.get('printer')}{job}."
    if call.tool_id == "pause_print":
        return f"Paused the print on {payload.get('printer')}."
    if call.tool_id == "emergency_stop":
        return f"Emergency-stopped {payload.get('printer')}; it needs a FIRMWARE_RESTART before the next print."
    if call.tool_id == "validate_assembly_collisions":
        collisions = payload.get("collisions") or []
        verdict = (
            f"{len(collisions)} colliding pair(s): "
            + ", ".join(f"`{c['part_a']}`/`{c['part_b']}`" for c in collisions)
            if collisions
            else "no collisions"
        )
        closest = payload.get("closest_non_mated_pair")
        gap = (
            f" Tightest non-mated gap: `{closest['part_a']}`/`{closest['part_b']}` {closest['clearance_mm']:g} mm."
            if closest
            else ""
        )
        warnings = payload.get("clearance_warnings") or []
        warn = (
            f" {len(warnings)} pair(s) closer than {payload.get('min_safe_clearance_mm'):g} mm: "
            + ", ".join(f"`{w['part_a']}`/`{w['part_b']}` ({w['clearance_mm']:g} mm)" for w in warnings)
            + "."
            if warnings
            else ""
        )
        return f"Checked {payload.get('checked_members')} part(s) of `{payload.get('name')}`: {verdict}.{gap}{warn}"
    if call.tool_id == "generate_assembly_bom":
        return (
            f"BOM for `{payload.get('name')}` in {', '.join(payload.get('materials') or [])}: "
            f"{payload.get('part_count')} part(s), "
            f"{payload.get('total_mass_g')} g, {payload.get('total_cost')} {payload.get('currency')}. "
            f"Saved to {payload.get('path')}."
            + (
                f" Center of mass {payload['assembly_center_of_mass_mm']} mm; "
                + ("stable" if payload.get("statically_stable") else "NOT stable")
                + f" (margin {payload.get('stability_margin_mm')} mm)."
                if payload.get("assembly_center_of_mass_mm") and payload.get("statically_stable") is not None
                else ""
            )
            + (f" {payload['stability_warning']}" if payload.get("stability_warning") else "")
        )
    if call.tool_id == "check_printability":
        verdict = "printable" if payload.get("printable") else "NOT printable"
        supports = "needs supports" if payload.get("requires_supports") else "no supports needed"
        warnings = payload.get("warnings") or []
        hint = payload.get("remediation_hint")
        return (
            f"`{payload.get('target')}` is {verdict}, {supports}."
            + (" " + " ".join(warnings) if warnings else "")
            + (f" Fix: {hint}" if hint else "")
        )
    if call.tool_id == "take_canvas_screenshot":
        return str(
            payload.get("summary") or payload.get("note") or payload.get("message") or "Captured the canvas viewport."
        )
    if call.tool_id == "execute_vision_analysis":
        return str(payload.get("summary") or "Analyzed the CAD viewport.")
    if call.tool_id == "manipulate_camera":
        return f"Moved the camera to {payload.get('position')}, looking at {payload.get('target')}."
    if call.tool_id == "system_state":
        return (
            f"control_plane={payload.get('control_plane')}, cad_engine={payload.get('cad_engine')}, "
            f"is_hf_space={payload.get('is_hf_space')}, dry_run={payload.get('dry_run')}."
        )
    return f"`{call.tool_id}` completed: {payload}"


# Session persistence (dana.api.session_state): the per-session registries
# that make up a session's engine state across a server restart. Turn-scoped
# ones (_OUTPUT_TRUNCATED_BY_SESSION) are deliberately absent. Values may hold
# sets/tuples; dana.api.session_state's codec round-trips those exactly.
_PERSISTED_SESSION_REGISTRIES: dict[str, dict[str, Any]] = {
    "object_paths": _OBJECT_PATH_REGISTRY,
    "assembly_state": _ASSEMBLY_STATE_REGISTRY,
    "topology_dag": _TOPOLOGY_DAG_REGISTRY,
    "plan_state": _PLAN_STATE_REGISTRY,
    "introspection_streak": _INTROSPECTION_STREAK_REGISTRY,
    "bbox_measured": _BOUNDING_BOX_MEASURED_BY_SESSION,
    "collisions_validated": _COLLISIONS_VALIDATED_BY_SESSION,
    "plan_gate": _PLAN_GATE_REGISTRY,
    "off_plan_runs": _OFF_PLAN_RUNS,
}


def session_state_is_empty(session_id: str) -> bool:
    """True when this process holds no engine state for ``session_id`` — the
    only case in which a restore from disk may overwrite memory."""
    return not any(registry.get(session_id) for registry in _PERSISTED_SESSION_REGISTRIES.values())


def snapshot_session_state(session_id: str) -> dict[str, Any]:
    """This session's slice of every persisted registry (absent ones omitted)."""
    return {
        key: copy.deepcopy(registry[session_id])
        for key, registry in _PERSISTED_SESSION_REGISTRIES.items()
        if session_id in registry
    }


def forget_session_state(session_id: str) -> None:
    """Drops every per-session registry entry for ``session_id`` (a deleted
    session)."""
    for registry in _PERSISTED_SESSION_REGISTRIES.values():
        registry.pop(session_id, None)
    _OUTPUT_TRUNCATED_BY_SESSION.pop(session_id, None)


def restore_session_state(session_id: str, data: Any) -> None:
    """Inverse of ``snapshot_session_state``. Unknown keys are ignored, so a
    snapshot from a newer/older build degrades instead of failing."""
    if not isinstance(data, dict):
        return
    for key, registry in _PERSISTED_SESSION_REGISTRIES.items():
        if key in data:
            registry[session_id] = copy.deepcopy(data[key])


def prune_session_objects(session_id: str, existing: set[str], document_path: str | None) -> list[str]:
    """Resyncs this session's object registry and topology DAG to the objects
    that really exist (``existing``: names and labels from the document, or the
    mock driver's registry). Returns the names that were dropped. Objects the
    document has but the registry lacks are added, mapped to ``document_path``."""
    lowered = {name.lower() for name in existing}
    objects = _OBJECT_PATH_REGISTRY.setdefault(session_id, {})
    dropped = sorted(name for name in objects if name.lower() not in lowered)
    for name in dropped:
        objects.pop(name, None)
    if document_path:
        known = {name.lower() for name in objects}
        for name in sorted(existing):
            if name.lower() not in known:
                objects[name] = document_path
                known.add(name.lower())

    dag = _TOPOLOGY_DAG_REGISTRY.get(session_id)
    if dag:
        gone = [name for name in dag.get("nodes", {}) if name.lower() not in lowered]
        for name in gone:
            dag["nodes"].pop(name, None)
        dag["edges"] = [
            edge
            for edge in dag.get("edges", [])
            if edge.get("source") in dag["nodes"] and edge.get("target") in dag["nodes"]
        ]
        dropped = sorted(set(dropped) | set(gone))
    return dropped


def driver_state(engine: Any | None = None, control_plane: Any | None = None) -> dict[str, Any]:
    engine = engine or get_cad_engine()
    control_plane = control_plane or get_control_plane()
    return {
        "control_plane": type(control_plane).__name__,
        "cad_engine": type(engine).__name__,
        "is_hf_space": platform_factory.IS_HF_SPACE,
        "is_windows": platform_factory.IS_WINDOWS,
        "is_mac": platform_factory.IS_MAC,
        "dry_run": is_dry_run_enabled(),
    }


def plugin_registry_view() -> dict[str, Any]:
    """Introspection for the ``check_plugin_registry`` tool. Each tool entry
    includes its ``domain`` (via ``domains_for_tool_id``) — without this the
    model can see a tool EXISTS but has no way to know what string to pass
    to ``load_capability`` to actually unlock it, and gets stuck unable to
    call a tool it just saw listed here."""
    plugins = [p.name for p in discover_plugin_dirs()]
    tools = []
    for spec, _fn in load_all_plugins():
        domains = sorted(domains_for_tool_id(spec.id))
        tools.append({
            "id": spec.id,
            "description": spec.description_en,
            "domain": domains[0] if domains else None,
        })
    return {"plugins": plugins, "tools": tools}


# Picks up any skills already saved to disk from a previous run — so a
# freshly-started process is never missing a skill the agent taught itself
# in an earlier session, without needing a save_new_skill call to trigger
# the first load.
refresh_user_skills()

# Picks up every dana/plugins/*/manifest.json-declared plugin (e.g.
# coder_plugin) at process start — see refresh_plugin_tools's own docstring
# for exactly what this wires up with zero further edits to this module.
refresh_plugin_tools()


__all__ = (
    "TOOL_HANDLERS",
    "VISUAL_INSPECTION_TOOLS",
    "ReactTurn",
    "ToolResult",
    "build_assistant_tool_call_message",
    "build_system_prompt",
    "build_tool_result_message",
    "build_user_message",
    "build_visual_inspection_result",
    "compact_resolved_introspection",
    "describe_tool_call",
    "dispatch_tool_call",
    "driver_state",
    "extract_user_text",
    "get_topology_dag",
    "is_mutating_tool",
    "is_visual_inspection_tool",
    "ALWAYS_PROMPT_TOOL_IDS",
    "is_unattended",
    "list_user_skills",
    "next_react_turn",
    "parse_utterance",
    "plugin_registry_view",
    "prune_session_objects",
    "refresh_plugin_tools",
    "refresh_user_skills",
    "resolve_living_leaf",
    "restore_session_state",
    "session_state_is_empty",
    "snapshot_session_state",
    "summarize_result",
)
