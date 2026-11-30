"""RC3: per-tool, one-line argument repair hints.

RC2's local models retried bad calls blindly: perform_freecad_boolean with
target_objects, create_plan with invented keys, update_cad_parameters with
ids like '3,4'. A call that fails argument validation now carries the exact
error plus one line showing the call done right, generated from the tool's
own ToolSpec (so it never drifts), and identical for an identical mistake
(so the server's repeat breaker still sees byte-identical text)."""

from __future__ import annotations

import pytest

from dana.core import react_dispatch as rd
from dana.platform.mock import MockControlPlane, MockFreeCADEngine
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall, call_signature

_BOOLEAN = (
    'Call it as: perform_freecad_boolean(operation="cut"|"union"|"intersect", base_object="<base_object>", '
    'tool_object="<tool_object>", objects=["<name>", ...], name="<name>")'
)


def _dispatch(tool_id: str, arguments: dict) -> rd.ToolResult:
    set_session_id("rc3-repair")
    try:
        return rd.dispatch_tool_call(ToolCall(tool_id, arguments), MockFreeCADEngine(), MockControlPlane())
    finally:
        set_session_id(DEFAULT_SESSION_ID)


def test_an_invented_key_gets_the_error_and_the_one_line_signature() -> None:
    result = _dispatch("perform_freecad_boolean", {"operation": "cut", "target_objects": ["Plate", "Hole"]})
    assert result.ok is False
    assert "unknown argument(s): target_objects" in result.message  # the exact error, kept
    assert result.message.endswith(_BOOLEAN)
    assert result.payload["suggestion"] == _BOOLEAN
    assert "\n" not in result.payload["suggestion"]  # one line


def test_a_missing_required_field_or_a_wrong_type_gets_the_signature_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")  # no plan gate in front of the handler
    missing = _dispatch("create_freecad_feature_on_face", {"object_name": "Plate", "shape": "circle"})
    assert missing.ok is False
    hint = missing.payload["suggestion"]
    assert hint.startswith('Call it as: create_freecad_feature_on_face(object_name="<object_name>", face="top"|')
    assert "u=<number>, v=<number>" in hint and "positions=[[u, v], ...]" in hint
    assert missing.message.endswith(hint)
    # A handler's own refusal keeps its words and gains the same line.
    export = _dispatch("export_freecad_model", {"format": "stl", "filename": "part"})
    assert "requires a non-empty target_objects list" in export.message
    assert export.payload["suggestion"] == (
        'Call it as: export_freecad_model(format="stl"|"step", target_objects=["<name>", ...], filename="<filename>")'
    )
    wrong_type = _dispatch("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "Plate",
                                                              "value": "two"})
    assert wrong_type.ok is False
    assert wrong_type.payload["suggestion"] == (
        'Call it as: perform_freecad_edge_operation(operation="fillet"|"chamfer", target_object="<target_object>", '
        "value=<number>)"
    )
    # update_cad_parameters never reaches dispatch_tool_call in a session: the
    # server runs it and already answers "Call it as update_cad_parameters(...)".


def test_the_same_mistake_twice_gets_byte_identical_text() -> None:
    first = _dispatch("perform_freecad_boolean", {"operation": "cut", "target_objects": ["A"]})
    second = _dispatch("perform_freecad_boolean", {"operation": "cut", "target_objects": ["B", "C"]})
    assert first.message == second.message  # the repeat breaker keys on this


def test_under_the_minimal_profile_the_signature_shows_its_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
    result = _dispatch("perform_freecad_boolean", {"operation": "cut", "target_objects": ["Plate"]})
    assert result.payload["suggestion"] == (
        'Call it as: perform_freecad_boolean(operation="cut"|"union"|"intersect", base_object="<base_object>", '
        'tool_object="<tool_object>")'
    )


def test_every_registered_tool_has_a_single_line_signature() -> None:
    for spec in rd.load_tool_registry().values():
        line = call_signature(spec)
        assert line.startswith(f"{spec.id}(") and line.endswith(")") and "\n" not in line
        required = [p.name for p in spec.parameters if p.required]
        assert all(f"{name}=" in line for name in required[:10]), spec.id
