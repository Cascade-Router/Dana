"""v1.1 issue #3: ``load_specific_tool`` returns the loaded tool's schema.

Before, the result only confirmed the unlock; the schema reached the model on
the next turn's tool list. RC4's cloud bracket loaded the face tool, the
provider errored before that turn, and the model was left without argument
details. The result now carries a compact, authoritative schema (name,
required arguments, types, enums) taken from the wire schema, and its
message leads with a one-line signature that a compacted ledger line keeps.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from dana.core import react_dispatch as rd
from dana.core.context_manager import compact_history_to_ledger
from dana.core.tool_profiles import MINIMAL_TOOL_TOKEN_BUDGET, shown_parameters
from dana.plugins.freecad import engine
from dana.plugins.freecad.call_log import CadCallLog
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall

_FACE = "create_freecad_feature_on_face"
_CLOUD_CEILING = 2000


def _load(tool_id: str) -> dict:
    return rd._tool_load_specific_tool({"tool_id": tool_id}, None, None)


def test_a_valid_load_returns_name_required_types_and_enums() -> None:
    result = _load(_FACE)
    assert result["ok"] is True and result["unlocked_tools"] == [_FACE]
    schema = result["schema"]
    assert schema["name"] == _FACE
    assert schema["description"].startswith("Cuts a hole, slot or countersink")
    assert schema["required"] == ["object_name", "face", "shape", "extent", "operation"]
    params = schema["parameters"]
    assert params["face"] == {"type": "string", "enum": ["top", "bottom", "front", "back", "left", "right"]}
    assert params["shape"]["enum"] == ["circle", "rectangle"] and params["operation"]["enum"] == ["cut", "add"]
    assert params["radius"] == {"type": "number"} and params["countersink_diameter"] == {"type": "number"}
    assert params["positions"]["type"] == "array"
    # The signature a model (or a ledger line) reads first.
    assert result["message"].startswith(
        "Loaded; call create_freecad_feature_on_face(object_name: string, face: top|bottom|front|back|left|right, "
        "shape: circle|rectangle, extent: number, operation: cut|add; optional: u, v, radius,")


def test_the_schema_matches_what_dispatch_validates() -> None:
    """Same source as the wire schema: every required argument dispatch
    insists on is listed, and the property set is the offered one."""
    wire = rd._wire_schema_for(_FACE)["function"]["parameters"]
    schema = _load(_FACE)["schema"]
    assert set(schema["parameters"]) == set(wire["properties"])
    assert schema["required"] == wire["required"]


def test_unknown_tool_ids_stay_a_hard_refusal() -> None:
    result = _load("not_a_real_tool")
    assert result["ok"] is False and "FATAL: Tool does not exist" in result["error"]
    assert "schema" not in result and "unlocked_tools" not in result


def test_every_loadable_schema_fits_both_ceilings() -> None:
    worst = 0
    for tool_id in rd.TOOL_HANDLERS:
        schema = rd.loaded_tool_schema(tool_id)
        if schema is None:
            continue
        tokens = rd._count_tokens(json.dumps(schema))
        worst = max(worst, tokens)
        assert set(schema["required"]) <= set(schema["parameters"]), tool_id  # required are never trimmed
        assert len(rd.loaded_tool_signature(schema)) + len("ok (Loaded; call )") <= 450, tool_id
    assert worst <= rd.LOADED_SCHEMA_TOKEN_CAP < MINIMAL_TOOL_TOKEN_BUDGET < _CLOUD_CEILING


def test_the_cap_drops_optional_parameters_never_required_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rd, "LOADED_SCHEMA_TOKEN_CAP", 120)
    schema = rd.loaded_tool_schema(_FACE)
    assert schema["required"] == ["object_name", "face", "shape", "extent", "operation"]
    assert set(schema["required"]) <= set(schema["parameters"])
    assert schema["omitted_optional"] and not set(schema["omitted_optional"]) & set(schema["parameters"])
    assert rd._count_tokens(json.dumps(schema)) <= 120 or set(schema["parameters"]) == set(schema["required"])


def test_the_minimal_profile_returns_its_own_parameter_subset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")
    schema = _load(_FACE)["schema"]
    assert set(schema["parameters"]) == set(shown_parameters(_FACE) or ())
    assert rd._count_tokens(json.dumps(schema)) <= rd.LOADED_SCHEMA_TOKEN_CAP < MINIMAL_TOOL_TOKEN_BUDGET


def test_a_loaded_tool_still_passes_normal_dispatch_validation(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("trimesh")
    pytest.importorskip("manifold3d")
    from dana.platform.mock import MockFreeCADEngine

    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    set_session_id(f"load-{uuid.uuid4().hex[:8]}")
    try:
        cad, log = MockFreeCADEngine(), CadCallLog()
        assert rd.dispatch_tool_call(ToolCall("create_freecad_box", {"name": "Plate", "length": 40, "width": 30,
                                                                     "height": 5}), cad, None, call_log=log).ok
        schema = _load(_FACE)["schema"]
        args = {"object_name": "Plate", "face": schema["parameters"]["face"]["enum"][0], "shape": "circle",
                "extent": 5, "operation": "cut", "u": 0, "v": 0, "radius": 3}
        assert rd.dispatch_tool_call(ToolCall(_FACE, args), cad, None, call_log=log).ok
        bad = rd.dispatch_tool_call(ToolCall(_FACE, {**args, "object_name": log.records[-1].result["name"],
                                                     "bogus_arg": 1}), cad, None, call_log=log)
        assert bad.ok is False  # unknown arguments are still refused
    finally:
        set_session_id(DEFAULT_SESSION_ID)


def _exchange(call_id: str, name: str, arguments: dict, result: dict) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
    ]


def test_the_normal_continuation_carries_the_schema_and_the_unlock() -> None:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "drill a hole"},
                *_exchange("c1", "load_specific_tool", {"tool_id": _FACE}, _load(_FACE))]
    assert _FACE in rd._sticky_tool_ids_from_messages(messages)  # next turn's tools= still includes it
    payload = json.loads(messages[-1]["content"])
    assert payload["schema"]["required"][0] == "object_name"


def test_an_interrupted_continuation_keeps_the_signature_in_the_ledger() -> None:
    """The load scrolled out of the verbatim window (a provider error and
    retry, then more steps): the compacted ledger line still names every
    required argument and its enum."""
    filler = [_exchange(f"c{i}", "get_freecad_status", {}, {"ok": True, "message": "x" * 300}) for i in range(2, 6)]
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "drill a hole"},
                *_exchange("c1", "load_specific_tool", {"tool_id": _FACE}, _load(_FACE)),
                *[m for ex in filler for m in ex]]
    compacted = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=10_000,
                                          keep_recent=1)
    ledger = next(m["content"] for m in compacted if m["role"] == "system" and "[step 1]" in m["content"])
    line = next(ln for ln in ledger.splitlines() if ln.startswith("[step 1]"))
    assert "operation: cut|add; optional: u, v, radius" in line
    assert "…" not in line


def test_a_loaded_tool_is_offered_in_a_tool_mapped_executing_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """Found by the v1.1 hard-object stress test: the active task offered only
    its own tools, so a face feature needed after its task had auto-completed
    was "Loaded" by load_specific_tool but never offered, and the model
    looped on the load. The unlock now joins the allow-list, inside the
    budget; an unrelated tool still is not offered, and PLANNING stays closed."""
    import asyncio

    seen: list[list[dict]] = []

    class _Provider:
        def complete_with_tool_calls(self, messages, *, tools, provider=None, **_k):  # noqa: ANN001
            seen.append(tools)
            return {"content": "ok", "tool_calls": [], "provider": "test"}

    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: _Provider())

    monkeypatch.setenv("DANA_CLOUD_PRIMARY", "1")
    sid = f"load-exec-{uuid.uuid4().hex[:8]}"
    set_session_id(sid)
    rd._PLAN_STATE_REGISTRY[sid] = {"has_plan": True, "plan_text": "plan", "fsm_state": "executing", "tasks": [
        {"id": 1, "description": "Fuse the wall and ribs", "status": "active",
         "expected_tool_ids": frozenset({"perform_freecad_boolean"})}]}
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "build the bracket"},
                *_exchange("c1", "load_specific_tool", {"tool_id": _FACE}, _load(_FACE))]

    def offered(msgs: list[dict]) -> set[str]:
        asyncio.run(rd.next_react_turn(msgs, None, raw_text="build the bracket",
                                       active_plugins=frozenset({"freecad_essential", "freecad_full"}),
                                       session_id=sid))
        tools = seen[-1]
        assert rd._count_tokens(json.dumps(tools)) <= _CLOUD_CEILING
        return {t["function"]["name"] for t in tools}

    try:
        before = offered(messages[:2])
        assert _FACE not in before and "perform_freecad_boolean" in before
        after = offered(messages)
        assert {_FACE, "perform_freecad_boolean"} <= after
        assert "create_freecad_cylinder" not in after  # not loaded, not offered
        refused = [*messages[:2], *_exchange("c2", "load_specific_tool", {"tool_id": "nope"}, _load("nope"))]
        assert offered(refused) == before  # a refused load unlocks nothing
    finally:
        rd._PLAN_STATE_REGISTRY.pop(sid, None)
        set_session_id(DEFAULT_SESSION_ID)
