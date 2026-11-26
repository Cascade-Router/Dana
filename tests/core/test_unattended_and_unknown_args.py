"""Phase 15, two harness/tool leaks Phase 14's live runs exposed:

* an unattended run (``DANA_UNATTENDED``, the live benchmark) advertised
  ``execute_freecad_script`` and then denied it at the approval prompt,
  which ended the turn; such tools are now left out of ``tools=`` and
  refused at dispatch;
* an invented argument key got a rejection whose text also depended on the
  other values, so a model repeating the same invented key never produced
  an identical failure; the rejection is now deterministic, names exactly
  the unknown keys and the allowed names, and carries
  ``unexpected_arguments`` for the server's repeat breaker.
"""

from __future__ import annotations

import json

import pytest

import dana.core.react_dispatch as rd
from dana.platform.mock import MockControlPlane, MockFreeCADEngine
from dana.tools.schema import ToolCall, load_tool_registry, unexpected_argument_names, validate_tool_arguments

_SCRIPT_TOOLS = {"execute_freecad_script", "modify_existing_freecad_document", "dispatch_to_printer"}


def _ids(schemas: list[dict]) -> set[str]:
    return {rd._schema_tool_id(s) for s in schemas}


@pytest.mark.parametrize("unattended", [False, True])
def test_always_prompt_tools_are_offered_only_when_someone_can_approve(
    monkeypatch: pytest.MonkeyPatch, unattended: bool
) -> None:
    rd.refresh_plugin_tools()
    monkeypatch.setenv("DANA_UNATTENDED", "true" if unattended else "false")
    allow = frozenset({"execute_freecad_script", "create_freecad_box", "mark_task_completed"})
    # The capped CAD phases (where Phase 14's live run was offered it, at 1,830 tokens).
    capped = _ids(rd._capped_tools_schema(frozenset({"create_freecad_box"}), allow, "a box"))
    assert ("execute_freecad_script" in capped) is not unattended
    assert "create_freecad_box" in capped
    # The neutral path, even when a load_specific_tool unlock force-includes it.
    neutral = _ids(rd._llm_tools_schema(frozenset({"freecad"}), query="run a python script",
                                        force_include=frozenset({"execute_freecad_script"})))
    assert ("execute_freecad_script" in neutral) is not unattended
    if unattended:
        assert not neutral & _SCRIPT_TOOLS


def test_an_unattended_capped_phase_still_fills_only_to_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hiding the script tool frees its tokens for the next relevant optional
    tool: the turn stays at or under _TOOL_FILL_TARGET, never over budget."""
    rd.refresh_plugin_tools()
    monkeypatch.setenv("DANA_UNATTENDED", "true")
    candidates = frozenset(rd._tool_ids_for_plugins(frozenset({"freecad"})))
    schemas = rd._capped_tools_schema(frozenset({"mark_task_completed"}), candidates, "fillet the plate edges")
    assert not _ids(schemas) & _SCRIPT_TOOLS
    assert rd._count_tokens(json.dumps(schemas)) <= rd._TOOL_FILL_TARGET


def test_an_unattended_script_call_is_refused_and_never_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import dana.plugins.freecad.engine as engine

    monkeypatch.setenv("DANA_UNATTENDED", "true")
    ran: list[str] = []
    monkeypatch.setattr(engine, "execute_freecad_script", lambda *a, **k: ran.append("ran") or "{}")
    call = ToolCall(tool_id="execute_freecad_script", arguments={"python_script_str": "print(1)"})
    result = rd.dispatch_tool_call(call, MockFreeCADEngine(), MockControlPlane(), raw_user_text="run this python script")
    assert result.ok is False
    assert "not available in this run" in result.message
    assert ran == []


def test_unknown_keys_get_a_deterministic_message_naming_them_and_the_allowed_names() -> None:
    spec = load_tool_registry()["create_freecad_box"]
    allowed = [p.name for p in spec.parameters]
    first = validate_tool_arguments(spec, {"length": 10, "width": 5, "height": 2, "target": "A", "new_name": "B"})
    second = validate_tool_arguments(spec, {"length": "oops", "new_name": 1, "target": [1]})
    assert first == second  # only the tool and the unknown keys decide the text
    assert first.startswith("create_freecad_box: unknown argument(s): new_name, target. Allowed: ")
    assert all(name in first for name in allowed)
    assert "length (required)" in first or "length" in first
    assert unexpected_argument_names(spec, {"target": 1, "length": 2}) == ["target"]
    # Type errors without unknown keys keep the detailed message.
    assert "unknown argument" not in (validate_tool_arguments(spec, {"length": "oops"}) or "")


def test_dispatch_returns_the_unknown_keys_for_the_repeat_breaker() -> None:
    call = ToolCall(tool_id="system_state", arguments={"target": "Plate", "diameter": 5})
    result = rd.dispatch_tool_call(call, MockFreeCADEngine(), MockControlPlane())
    assert result.ok is False
    assert result.payload["unexpected_arguments"] == ["diameter", "target"]
    assert result.message.startswith("system_state: unknown argument(s): diameter, target. Allowed: ")
