"""RC3: the minimal single-part tool profile (dana.core.tool_profiles).

RC2's truly local runs failed on tool choice, not context: 54 of the 157
qwen2.5-coder responses went to plan management, discovery or assembly
tools on single-part jobs. The minimal profile offers one fixed set of
eight single-part CAD tools in a compact form, with no planning step. These
tests pin its exact tool set and token budget, that its compact schemas
never drift from the real ones, how it is selected, and that the default
(full) profile is untouched."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from dana.core import react_dispatch as rd
from dana.core import routing_config, tool_profiles
from dana.core.tool_profiles import MINIMAL_TOOL_IDS, MINIMAL_TOOL_TOKEN_BUDGET
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall

_CAD = frozenset({"freecad_essential"})


@pytest.fixture
def no_routing_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No routing_config.yaml: cloud allowed, no profile configured."""
    path = tmp_path / "routing_config.yaml"
    monkeypatch.setattr(routing_config, "ROUTING_CONFIG_PATH", path)
    routing_config.load_routing_config(force_reload=True)
    yield path
    routing_config.load_routing_config(force_reload=True)


def _write_routing(path: Path, defaults: dict[str, Any]) -> None:
    import yaml

    fleet = [{"id": "local", "provider": "ollama", "model": "qwen2.5-coder:7b", "context_window": 8192, "priority": 1}]
    path.write_text(yaml.safe_dump({"version": 1, "defaults": defaults, "fleet": fleet}), encoding="utf-8")
    routing_config.load_routing_config(force_reload=True)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------


def test_the_default_is_the_full_profile(no_routing_config: Path) -> None:
    assert tool_profiles.resolve_tool_profile() == "full"


def test_the_air_gapped_local_lane_defaults_to_minimal(no_routing_config: Path) -> None:
    _write_routing(no_routing_config, {"allow_cloud": False})
    assert tool_profiles.resolve_tool_profile() == "minimal"


def test_routing_config_and_the_environment_override_the_default(
    no_routing_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_routing(no_routing_config, {"allow_cloud": False, "tool_profile": "full"})
    assert tool_profiles.resolve_tool_profile() == "full"
    _write_routing(no_routing_config, {"allow_cloud": True, "tool_profile": "minimal"})
    assert tool_profiles.resolve_tool_profile() == "minimal"
    monkeypatch.setenv("DANA_TOOL_PROFILE", "full")
    assert tool_profiles.resolve_tool_profile() == "full"
    monkeypatch.setenv("DANA_TOOL_PROFILE", "bogus")  # an unknown value falls through
    assert tool_profiles.resolve_tool_profile() == "minimal"


# --------------------------------------------------------------------------
# The schemas
# --------------------------------------------------------------------------


def _real(tool_id: str) -> dict[str, Any]:
    return rd._capped_tools_schema(frozenset({tool_id}), frozenset(), "")[0]["function"]


def test_the_minimal_schemas_fit_the_1000_token_budget() -> None:
    schemas = tool_profiles.minimal_tool_schemas(rd._capped_tools_schema(frozenset(MINIMAL_TOOL_IDS), frozenset(), ""))
    assert [s["function"]["name"] for s in schemas] == list(MINIMAL_TOOL_IDS)
    tokens = rd._count_tokens(json.dumps(schemas))
    assert tokens <= MINIMAL_TOOL_TOKEN_BUDGET == 1000, tokens


@pytest.mark.parametrize("tool_id", MINIMAL_TOOL_IDS)
def test_a_compact_schema_never_drifts_from_the_real_one(tool_id: str) -> None:
    """Every shown parameter is a real one with the real type and enum, and
    no required parameter is hidden: a call the compact schema invites is a
    call the full ToolSpec accepts."""
    real = _real(tool_id)["parameters"]
    compact = tool_profiles.minimal_tool_schema({"type": "function", "function": _real(tool_id)})["function"]
    assert compact["name"] == tool_id
    for name, prop in compact["parameters"]["properties"].items():
        assert name in real["properties"], name
        assert prop["type"] == real["properties"][name]["type"]
        assert prop.get("enum") == real["properties"][name].get("enum")
    assert set(real.get("required") or []) <= set(compact["parameters"]["properties"])
    assert compact["parameters"].get("required", []) == list(real.get("required") or [])


def test_a_tool_outside_the_profile_is_left_unchanged() -> None:
    schema = {"type": "function", "function": _real("create_plan")}
    assert tool_profiles.minimal_tool_schema(schema) is schema


# --------------------------------------------------------------------------
# What a call offers
# --------------------------------------------------------------------------


class _Capture:
    def __init__(self) -> None:
        self.tools: list[list[dict[str, Any]]] = []
        self.messages: list[list[dict[str, Any]]] = []

    def complete_with_tool_calls(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]],
                                 provider: str | None = None, **_k: Any) -> dict[str, Any]:
        self.tools.append(tools)
        self.messages.append(messages)
        return {"content": "done", "tool_calls": [], "provider": "test"}


def _offered(monkeypatch: pytest.MonkeyPatch, sid: str, *, geometry: bool = False) -> list[dict[str, Any]]:
    capture = _Capture()
    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: capture)
    monkeypatch.setattr(rd, "tool_calling_provider", lambda: "ollama")
    if geometry:
        monkeypatch.setitem(rd._OBJECT_PATH_REGISTRY, sid, {"Plate": "Session_Active.FCStd"})
    set_session_id(sid)
    try:
        system = rd.build_system_prompt(None, active_plugins=_CAD, session_id=sid)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": "Make a 100 x 60 x 5 mm plate with four 5 mm holes."}]
        asyncio.run(rd.next_react_turn(messages, active_plugins=_CAD, session_id=sid,
                                       raw_text=messages[1]["content"]))
    finally:
        set_session_id(DEFAULT_SESSION_ID)
    return capture.tools[0]


def _names(tools: list[dict[str, Any]]) -> list[str]:
    return [t["function"]["name"] for t in tools]


def test_minimal_offers_exactly_its_tools_with_no_planning_step(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
    fresh = _offered(monkeypatch, "rc3-minimal-fresh")
    # No geometry yet: everything but the parameter edit, as the full profile does.
    assert _names(fresh) == [t for t in MINIMAL_TOOL_IDS if t != "update_cad_parameters"]
    built = _offered(monkeypatch, "rc3-minimal-built", geometry=True)
    assert _names(built) == list(MINIMAL_TOOL_IDS)
    assert rd._count_tokens(json.dumps(built)) <= MINIMAL_TOOL_TOKEN_BUDGET
    assert "create_plan" not in _names(built) and "mark_task_completed" not in _names(built)


def test_the_full_profile_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """No profile set: the planning phase still offers create_plan and no geometry."""
    planning = _names(_offered(monkeypatch, "rc3-full-planning"))
    assert "create_plan" in planning
    assert not {"create_freecad_box", "create_freecad_feature_on_face"} & set(planning)


def test_the_system_prompt_follows_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    full = rd.build_system_prompt(None, active_plugins=_CAD, session_id="rc3-prompt")
    assert "Call 'create_plan' now" in full
    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
    minimal = rd.build_system_prompt(None, active_plugins=_CAD, session_id="rc3-prompt")
    assert minimal.startswith(tool_profiles.MINIMAL_CAD_PROMPT)
    assert "create_plan" not in minimal
    assert rd._count_tokens(minimal) < rd._count_tokens(full)


def test_minimal_builds_without_a_plan_and_keeps_every_other_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.platform.mock import MockControlPlane, MockFreeCADEngine

    set_session_id("rc3-dispatch")
    try:
        engine, cp = MockFreeCADEngine(), MockControlPlane()
        box = ToolCall("create_freecad_box", {"name": "Plate", "length": 100, "width": 60, "height": 5})
        blocked = rd.dispatch_tool_call(box, engine, cp)
        assert blocked.ok is False and "create_plan" in blocked.message  # full: plan first

        monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
        assert rd.dispatch_tool_call(box, engine, cp).ok
        # Argument validation still runs against the full ToolSpec ...
        bad = rd.dispatch_tool_call(ToolCall("perform_freecad_boolean", {"operation": "cut", "target_objects": ["Plate"]}),
                                    engine, cp)
        assert bad.ok is False and "target_objects" in bad.message
        # ... and so does name resolution.
        missing = rd.dispatch_tool_call(
            ToolCall("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "Nope", "value": 1}),
            engine, cp)
        assert missing.ok is False
    finally:
        set_session_id(DEFAULT_SESSION_ID)


def test_a_minimal_turn_seeds_no_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.api import server

    request = "Make a plate, then drill four holes and then fillet it."
    assert server._should_seed_plan(request, "rc3-seed")  # full: a multi-step request is seeded
    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
    assert not server._should_seed_plan(request, "rc3-seed")


def test_feature_on_face_takes_positions_without_u_and_v(monkeypatch: pytest.MonkeyPatch) -> None:
    """RC3 benchmark: the 14b sent positions alone (u, v are ignored then)
    and was refused "requires numeric u, v, extent" in three cases."""
    from dana.platform.mock import MockControlPlane, MockFreeCADEngine

    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
    set_session_id("rc3-positions")
    try:
        engine, cp = MockFreeCADEngine(), MockControlPlane()
        box = {"name": "Plate", "length": 100, "width": 60, "height": 5}
        assert rd.dispatch_tool_call(ToolCall("create_freecad_box", box), engine, cp).ok
        holes = rd.dispatch_tool_call(ToolCall("create_freecad_feature_on_face", {
            "object_name": "Plate", "face": "top", "shape": "circle", "operation": "cut", "radius": 2.5,
            "extent": 5, "positions": [[-42, -22], [42, -22], [-42, 22], [42, 22]]}), engine, cp)
        assert holes.ok, holes.message
        neither = rd.dispatch_tool_call(ToolCall("create_freecad_feature_on_face", {
            "object_name": holes.payload["name"], "face": "top", "shape": "circle", "operation": "cut",
            "radius": 1, "extent": 5}), engine, cp)
        assert neither.ok is False and "u, v (or positions=[[u, v], ...])" in neither.message
    finally:
        set_session_id(DEFAULT_SESSION_ID)
