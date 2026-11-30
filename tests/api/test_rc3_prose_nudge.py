"""RC3: the bounded raw-text-plan nudge, end to end over /ws/chat.

RC2's local models answered CAD requests with prose (a described plan, an
intention) and no tool call, and after a failed boolean the 7b sent 19
prose replies in a row, each bounced by the uncapped unacknowledged-failure
override, until the 30-step limit. A reply with no tool call that leaves a
CAD request untouched is now sent back with one concise nudge, at most twice
per turn (the override shares the cap), and the turn then ends with the
failure or the missing work stated."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from dana.api import server as server_module
from dana.platform.mock import MockControlPlane, MockFreeCADEngine
from dana.tools.schema import ToolCall


class _Scripted:
    """Replies in order, then "Done."; records every prompt it was sent."""

    def __init__(self, turns: list[Any]) -> None:
        self.turns = list(turns)
        self.prompts: list[list[dict[str, Any]]] = []

    def complete_with_tool_calls(self, messages: Any, *, tools: Any, provider: Any = None, **_k: Any) -> dict:
        self.prompts.append(list(messages))
        turn = self.turns.pop(0) if self.turns else "Done."
        if isinstance(turn, str):
            return {"content": turn, "tool_calls": [], "provider": "test"}
        return {"content": "", "tool_calls": turn, "provider": "test"}


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Any:
    import dana.core.react_dispatch as rd

    monkeypatch.setenv("DANA_TOOL_PROFILE", "minimal")  # no plan step to script around
    monkeypatch.setenv("DANA_OS_DRY_RUN", "1")
    monkeypatch.setattr(server_module, "get_cad_engine", lambda: MockFreeCADEngine())
    monkeypatch.setattr(server_module, "get_control_plane", lambda: MockControlPlane())

    def install(*turns: Any) -> _Scripted:
        fake = _Scripted(list(turns))
        monkeypatch.setattr(rd, "ModelProvider", lambda **_k: fake)
        return fake

    return install


def _turn(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with TestClient(server_module.app).websocket_connect("/ws/chat") as ws:
        ws.receive_json()  # ready
        ws.send_json({"type": "update_context", "active_plugins": ["freecad"]})
        ws.send_json({"text": text})
        for _ in range(400):
            events.append(ws.receive_json())
            if events[-1].get("type") == "assistant_message":
                return events
    raise AssertionError("never received an 'assistant_message'")


def _reply(events: list[dict[str, Any]]) -> str:
    return next(e for e in events if e.get("type") == "assistant_message")["content"]


def _nudges(fake: _Scripted) -> int:
    return sum(m.get("content") == server_module._PROSE_NUDGE for m in fake.prompts[-1])


_PLATE = "Make a 100 x 60 x 5 mm mounting plate."
_BOX = ToolCall("create_freecad_box", {"name": "Plate", "length": 100, "width": 60, "height": 5})


def test_a_text_plan_is_nudged_once_and_the_turn_recovers_when_a_tool_call_follows(scripted: Any) -> None:
    fake = scripted("Step 1: create a 100 x 60 x 5 box. Step 2: done.", [_BOX], "The plate is built.")
    events = _turn(_PLATE)
    assert _reply(events) == "The plate is built."
    assert any(e.get("type") == "tool_dispatch_end" and e.get("status") == "success" for e in events)
    assert len(fake.prompts) == 3  # plan, (nudge) box, final
    assert server_module._PROSE_NUDGE in [m.get("content") for m in fake.prompts[1]]


def test_the_nudge_stops_cleanly_after_two_prose_only_replies(scripted: Any) -> None:
    fake = scripted("1. Create the box.\n2. Done.", "I will now create the box.", "Here is my plan again.",
                    "never reached")
    reply = _reply(_turn(_PLATE))
    assert len(fake.prompts) == 3  # the original reply and two nudged ones; no fourth call
    assert _nudges(fake) == 2
    assert reply.startswith("Here is my plan again.")
    assert "Note: no CAD tool call succeeded this turn, so nothing was built or changed." in reply


def test_a_question_or_an_admitted_failure_ends_the_turn_without_a_nudge(scripted: Any) -> None:
    fake = scripted("What thickness should the plate be?")
    assert _reply(_turn("Make a mounting plate with four holes.")) == "What thickness should the plate be?"
    assert len(fake.prompts) == 1
    fake = scripted("I cannot build a part larger than the printer.")
    assert _reply(_turn("Make a 5 m plate.")) == "I cannot build a part larger than the printer."
    assert len(fake.prompts) == 1


def test_a_reply_after_real_progress_is_not_nudged(scripted: Any) -> None:
    fake = scripted([_BOX], "Built a 100 x 60 x 5 mm plate.")
    assert _reply(_turn(_PLATE)) == "Built a 100 x 60 x 5 mm plate."
    assert len(fake.prompts) == 2


def test_a_non_cad_message_is_not_nudged(scripted: Any) -> None:
    fake = scripted("Hello! How can I help?")
    assert _reply(_turn("hi there")) == "Hello! How can I help?"
    assert len(fake.prompts) == 1


def test_the_unacknowledged_failure_override_shares_the_cap(scripted: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """RC2's 7b loop: a failed boolean, then prose that never admits it."""
    bad = ToolCall("perform_freecad_boolean", {"operation": "cut", "base_object": "Ghost", "tool_object": "Nope"})
    fake = scripted([bad], "The holes are cut.", "The holes are cut.", "The holes are cut.", "never reached")
    reply = _reply(_turn("Cut the holes into the plate."))
    assert len(fake.prompts) == 4  # the tool call, then three prose replies: two overrides, then the end
    assert reply.startswith("The holes are cut.")
    assert "Note: the last tool call (perform_freecad_boolean) failed:" in reply
