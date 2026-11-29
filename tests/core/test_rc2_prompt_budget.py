"""RC2: the total-prompt budget and the 8 GB air-gapped local lane.

RC1's "local" benchmark reported 11,847-token prompts against num_ctx 8,192.
They were not Ollama's: the Context Handoff had moved each long session to
OpenRouter (allow_cloud: false notwithstanding), whose calls re-sent every
earlier exchange, and routed local calls used /v1, which carries no
num_ctx. These tests pin the fixes: num_ctx on the wire for every local
call, no handoff when cloud is not allowed, a ledger compaction that keeps
a 20-step session's whole prompt within 5,500 tokens without losing the CAD
state, and the plan deadlock behind RC1's cancel_active_task loops."""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any

import pytest

import dana.core.openai_tool_bridge as bridge
from dana.core import react_dispatch as rd
from dana.core.context_manager import LEDGER_HEADER, compact_history_to_ledger, ledger_line
from dana.session_context import DEFAULT_SESSION_ID, set_session_id
from dana.tools.schema import ToolCall

# --------------------------------------------------------------------------
# (a) num_ctx reaches Ollama
# --------------------------------------------------------------------------


class _FakeStream(io.BytesIO):
    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *_a: Any) -> None:
        self.close()


def test_the_native_ollama_call_sends_num_ctx_in_options(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    def fake_urlopen(req: Any, timeout: float = 0) -> _FakeStream:
        sent.append({"url": req.full_url, "body": json.loads(req.data)})
        done = {"message": {"content": "ok"}, "done": True, "prompt_eval_count": 1200, "eval_count": 3}
        return _FakeStream((json.dumps(done) + "\n").encode())

    monkeypatch.setattr(bridge.urllib.request, "urlopen", fake_urlopen)
    out = bridge.complete_ollama_native_with_tools(
        [{"role": "user", "content": "hi"}], base_url="http://127.0.0.1:11434/v1", model="qwen2.5-coder:7b",
        tools=[], num_ctx=8192)
    assert sent[0]["url"] == "http://127.0.0.1:11434/api/chat"  # native, not /v1
    assert sent[0]["body"]["options"]["num_ctx"] == 8192
    assert out["usage"] == {"prompt_tokens": 1200, "completion_tokens": 3}


def test_no_cloud_handoff_when_routing_forbids_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.api import server

    monkeypatch.setattr(server, "tool_calling_provider", lambda: "ollama")
    monkeypatch.setattr(server, "estimate_message_tokens", lambda *_a, **_k: 50_000)  # far past 85 % of num_ctx
    monkeypatch.setattr(server, "cloud_allowed", lambda: False)
    session: dict[str, Any] = {"session_id": "rc2-airgap", "active_provider": None}
    server._maybe_hand_off_to_cloud(session, [])
    assert session["active_provider"] is None  # stays local: RC1 latched onto "openrouter" here

    monkeypatch.setattr(server, "cloud_allowed", lambda: True)
    server._maybe_hand_off_to_cloud(session, [])
    assert session["active_provider"] is not None  # the handoff itself still works when cloud is allowed


# --------------------------------------------------------------------------
# (b) the ledger compaction
# --------------------------------------------------------------------------


def _exchange(call_id: str, tool: str, args: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
    ]


def _box_result(name: str, size: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "ok": True, "name": name, "type": "Part::Box",
        "bounding_box": [0.0, 0.0, 0.0, *size], "solids": 1, "volume": size[0] * size[1] * size[2],
        "message": f"{name} created; it is a loose solid until it is fused or cut.",
        "unlocked_tools": [f"tool_{i}_with_a_fairly_long_descriptive_name" for i in range(28)],
        "path": "C:/Users/example/DANA/freecad_output/sessions/abc/Session_Active.FCStd",
    }


def _session(n: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": "SYSTEM PROMPT"},
                                      {"role": "user", "content": "Make a 120 x 50 x 8 mm plate with holes."}]
    for i in range(1, n + 1):
        messages += _exchange(f"c{i}", "create_freecad_box",
                              {"name": f"Box{i}", "length": 10 + i, "width": 5, "height": 2},
                              _box_result(f"Box{i}", (10 + i, 5, 2)))
    return messages


def _tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        total += rd._count_tokens(str(m.get("content") or "") + json.dumps(m.get("tool_calls") or []))
    return total


def test_short_histories_are_sent_unchanged() -> None:
    messages = _session(3)
    assert compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=5500) == messages


def test_older_exchanges_become_ledger_lines_and_the_last_three_stay_verbatim() -> None:
    messages = _session(8)
    out = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=50_000)
    assert out[:2] == messages[:2]  # system prompt and the user's request, verbatim
    assert out[2]["role"] == "system" and out[2]["content"].startswith(LEDGER_HEADER)
    lines = out[2]["content"].splitlines()[1:]
    assert lines[0] == "[step 1] create_freecad_box(name=Box1, length=11, width=5, height=2) -> ok: Box1"
    assert [line.split("]")[0] for line in lines] == [f"[step {i}" for i in range(1, 6)]
    assert out[3:] == messages[-6:]  # exchanges 6, 7, 8 untouched


def test_an_old_error_keeps_its_reason_in_the_ledger() -> None:
    messages = _session(1)
    messages += _exchange("bad", "perform_freecad_boolean", {"operation": "cut", "base_object": "Plate"},
                          {"ok": False, "error": "cut takes exactly 2 objects, got 3"})
    messages += _session(4)[2:]
    out = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=50_000)
    assert "[step 2] perform_freecad_boolean(operation=cut, base_object=Plate) -> ERROR: cut takes exactly 2 " \
           "objects, got 3" in out[2]["content"]


def test_over_budget_the_window_shrinks_but_the_newest_result_is_never_altered() -> None:
    messages = _session(6)
    big = {"ok": True, "name": "Huge", "listing": ["x" * 80] * 120}
    messages += _exchange("c7", "inspect_spatial_properties", {"target": "Huge"}, big)
    out = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=2500,
                                    reserved_tokens=1850)
    assert out[-1] == messages[-1] and out[-2] == messages[-2]  # the newest exchange, verbatim
    assert out[:2] == messages[:2]
    assert len([m for m in out if m.get("role") == "tool"]) == 1  # window shrank to one exchange


def test_compaction_is_deterministic_and_never_mutates_its_input() -> None:
    messages = _session(12)
    before = json.dumps(messages)
    a = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=3000, reserved_tokens=1850)
    b = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=3000, reserved_tokens=1850)
    assert a == b and json.dumps(messages) == before


def test_ledger_line_keeps_scalar_arguments_and_elides_structures() -> None:
    a, t = _exchange("x", "create_plan", {"objective": "Plate", "tasks": [{"description": "box"}]}, {"ok": True})
    assert ledger_line(4, a, t) == "[step 4] create_plan(objective=Plate, tasks=…) -> ok"


# --------------------------------------------------------------------------
# (b) end to end: a 20-step session through next_react_turn
# --------------------------------------------------------------------------

_STATE = "\n".join([
    "## Current CAD model (live; trust this over earlier turns)",
    "Solids: Plate x 0..120, y 0..50, z 0..8",
    "Parameters (call: name = value):",
    "create_freecad_box Plate: length = 120, width = 50, height = 8",
    "create_freecad_feature_on_face HoleL: u = -40, v = 0, depth = 8, radius = 4",
    "create_freecad_feature_on_face HoleR: u = 40, v = 0, depth = 8, radius = 4",
    "perform_freecad_edge_operation Fillet: value = 2",
])


class _Capture:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete_with_tool_calls(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]],
                                 provider: str | None = None, **_k: Any) -> dict[str, Any]:
        self.calls.append({"messages": messages, "tools": tools})
        return {"content": "done", "tool_calls": [], "provider": "test"}


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_a_twenty_step_session_stays_under_5500_tokens_and_keeps_every_cad_parameter(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = f"rc2-budget-{provider}"
    set_session_id(sid)
    capture = _Capture()
    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: capture)
    monkeypatch.setattr(rd, "tool_calling_provider", lambda: provider)
    rd.set_live_cad_state(sid, _STATE)
    system = rd.build_system_prompt(None, active_plugins=frozenset({"freecad_essential"}), session_id=sid,
                                    cad_state=_STATE)
    messages = [{"role": "system", "content": system}, *_session(20)[1:]]
    uncompacted = _tokens(messages)
    try:
        asyncio.run(rd.next_react_turn(messages, session_id=sid))
    finally:
        set_session_id(DEFAULT_SESSION_ID)
    sent = capture.calls[0]["messages"]
    # Tool schemas count at their enforced ceiling (_TOOL_FILL_TARGET; the
    # offline evals fail any turn over 2,000). This bare next_react_turn has
    # no server-side phase, so its own tool list is not representative.
    total = _tokens(sent) + rd._TOOL_FILL_TARGET
    assert uncompacted > 9000  # without compaction this session alone overflows an 8k window
    assert total <= 5500, total
    overlay = sent[-1]["content"]
    assert all(line in overlay for line in _STATE.splitlines())  # every CAD parameter, current
    ledger = next(m["content"] for m in sent if m["content"].startswith(LEDGER_HEADER))
    assert "[step 1] create_freecad_box(name=Box1" in ledger or "earlier step(s), summarized away" in ledger
    assert "Box20" in json.dumps(sent[-3:])  # the newest exchange is there verbatim


# --------------------------------------------------------------------------
# (c) the cancel_active_task loop
# --------------------------------------------------------------------------


def _plan(sid: str, tasks: list[str]) -> tuple[Any, Any]:
    from dana.platform.mock import MockControlPlane, MockFreeCADEngine

    set_session_id(sid)
    engine, cp = MockFreeCADEngine(), MockControlPlane()
    assert rd.dispatch_tool_call(ToolCall("create_plan", {"objective": "plate", "tasks": tasks}), engine, cp).ok
    return engine, cp


def test_a_replan_attempt_is_told_which_task_to_continue_not_to_cancel() -> None:
    engine, cp = _plan("rc2-replan", ["Create the plate", "Drill the holes"])
    refused = rd.dispatch_tool_call(ToolCall("create_plan", {"objective": "again", "tasks": ["a", "b"]}), engine, cp)
    text = json.dumps(refused.payload)
    assert refused.ok is False
    assert "Cannot overwrite an active plan; do not re-plan. Continue task 1 ('Create the plate')" in text
    assert text.index("Continue task 1") < text.index("cancel_active_task")


def test_the_same_cancel_reason_twice_is_refused_instead_of_draining_the_plan() -> None:
    engine, cp = _plan("rc2-cancel-loop", ["one", "two", "three"])
    reason = {"reason": "The current plan needs to be canceled to create a new one."}  # RC1's exact words
    first = rd.dispatch_tool_call(ToolCall("cancel_active_task", dict(reason)), engine, cp)
    assert first.ok and first.payload["cancelled_task_id"] == 1
    again = rd.dispatch_tool_call(ToolCall("cancel_active_task", dict(reason)), engine, cp)
    assert again.ok is False
    assert "cancels one task, not the plan" in json.dumps(again.payload)
    assert rd._active_task("rc2-cancel-loop")["id"] == 2  # task 2 survives
    # A different, real reason still cancels: legitimate cancellation is intact.
    other = rd.dispatch_tool_call(ToolCall("cancel_active_task", {"reason": "two is redundant"}), engine, cp)
    assert other.ok and other.payload["cancelled_task_id"] == 2
    set_session_id(DEFAULT_SESSION_ID)


def test_a_plan_whose_tasks_are_all_cancelled_or_done_can_be_replaced() -> None:
    """RC1's deadlock: with every task cancelled, create_plan still refused
    'an active plan' while cancel_active_task said nothing was active."""
    engine, cp = _plan("rc2-deadlock", ["one", "two"])
    assert rd.dispatch_tool_call(ToolCall("cancel_active_task", {"reason": "wrong part"}), engine, cp).ok
    assert rd.dispatch_tool_call(ToolCall("cancel_active_task", {"reason": "also wrong"}), engine, cp).ok
    idle = rd.dispatch_tool_call(ToolCall("cancel_active_task", {"reason": "anything"}), engine, cp)
    assert idle.ok is False and "no task is currently active" in json.dumps(idle.payload)
    replanned = rd.dispatch_tool_call(ToolCall("create_plan", {"objective": "plate", "tasks": ["Create the plate"]}),
                                      engine, cp)
    assert replanned.ok, replanned.payload
    assert rd._active_task("rc2-deadlock")["id"] == 1
    set_session_id(DEFAULT_SESSION_ID)


def test_a_runaway_reply_in_the_window_is_cut_but_its_tool_call_kept() -> None:
    """RC2's first local run: a 4,096-token reply (finish_reason "length")
    rode along in every later prompt until one reached 8,149 tokens."""
    messages = _session(2)
    messages.insert(4, {"role": "assistant", "content": "plate " * 3000})
    messages += _exchange("c3", "create_freecad_box", {"name": "Box3"}, _box_result("Box3", (1, 1, 1)))
    out = compact_history_to_ledger(messages, count_tokens=rd._count_tokens, budget_tokens=50_000)
    prose = next(m for m in out if m.get("role") == "assistant" and not m.get("tool_calls"))
    assert len(prose["content"]) < 1300 and "more characters of this reply omitted" in prose["content"]
    assert [m for m in out if m.get("tool_calls")] == [m for m in messages if m.get("tool_calls")]
