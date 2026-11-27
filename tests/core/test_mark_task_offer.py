"""mark_task_completed is offered only when a manual close can do something.

Phase 15's 12-case live run (real FreeCAD) spent 45 of 252 LLM calls on
mark_task_completed for tasks their own tool had already advanced; 13 of
them were inside t2_enclosure's 30-step cap."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

import dana.core.react_dispatch as rd
from dana.session_context import set_session_id


def _plan(sid: str, *, fsm: str = "executing", tasks: list[dict[str, Any]]) -> None:
    rd._PLAN_STATE_REGISTRY[sid] = {"has_plan": True, "plan_text": "plan", "fsm_state": fsm, "tasks": tasks}
    rd._PLAN_GATE_REGISTRY.pop(sid, None)
    rd._OFF_PLAN_RUNS.pop(sid, None)


def _task(task_id: int, status: str, tools: frozenset[str] = frozenset()) -> dict[str, Any]:
    return {"id": task_id, "description": f"task {task_id}", "status": status, "expected_tool_ids": tools}


_BOX = frozenset({"create_freecad_box"})


@pytest.fixture
def sid() -> str:
    sid = "mark-task-offer"
    set_session_id(sid)
    yield sid
    rd._PLAN_STATE_REGISTRY.pop(sid, None)
    rd._PLAN_GATE_REGISTRY.pop(sid, None)
    rd._OFF_PLAN_RUNS.pop(sid, None)


def test_hidden_while_the_active_task_advances_on_its_own_tool(sid: str) -> None:
    _plan(sid, tasks=[_task(1, "completed", _BOX), _task(2, "active", _BOX), _task(3, "pending", _BOX)])
    assert "mark_task_completed" in rd._unavailable_tool_ids()


def test_offered_once_another_tool_did_the_tasks_work(sid: str) -> None:
    _plan(sid, tasks=[_task(1, "active", _BOX), _task(2, "pending", _BOX)])
    rd._bump_plan_gate_counter("create_freecad_cylinder")  # a tool the task did not declare
    assert "mark_task_completed" not in rd._unavailable_tool_ids()


@pytest.mark.parametrize(
    ("fsm", "tasks"),
    [
        ("executing", [_task(1, "active")]),  # no fixed tool: the only way forward
        ("validating", [_task(1, "active", _BOX)]),  # parked for a manual close
        ("executing", [_task(1, "completed", _BOX), _task(2, "pending", _BOX)]),  # stalled, none active
        ("executing", [{**_task(1, "active", _BOX), "tool_escape_hatch": True}]),  # its tool keeps failing
    ],
)
def test_offered_when_a_manual_close_is_the_way_forward(sid: str, fsm: str, tasks: list[dict[str, Any]]) -> None:
    _plan(sid, fsm=fsm, tasks=tasks)
    assert "mark_task_completed" not in rd._unavailable_tool_ids()


def test_hidden_once_the_plan_is_finished(sid: str) -> None:
    _plan(sid, fsm="done", tasks=[_task(1, "completed", _BOX)])
    assert "mark_task_completed" in rd._unavailable_tool_ids()


def test_no_plan_changes_nothing(sid: str) -> None:
    rd._PLAN_STATE_REGISTRY.pop(sid, None)
    assert "mark_task_completed" not in rd._unavailable_tool_ids()


def test_the_anchor_no_longer_asks_for_a_manual_mark_on_a_tool_mapped_task() -> None:
    mapped = rd._format_focused_plan_anchor("o", [_task(1, "active", _BOX)])
    assert "mark_task_completed" not in mapped and "advances by itself" in mapped
    free = rd._format_focused_plan_anchor("o", [_task(1, "active")])
    assert "call `mark_task_completed` to advance" in free


def test_the_executing_payload_drops_it_and_frees_tokens(sid: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real executing turn: the tools= payload sent to the model."""
    rd._OBJECT_PATH_REGISTRY[sid] = {"Plate": "plate.glb"}
    _plan(sid, tasks=[_task(1, "completed", _BOX), _task(2, "active", _BOX), _task(3, "pending", _BOX)])
    captured: list[list[dict]] = []

    class _Fake:
        def complete_with_tool_calls(self, messages: Any, *, tools: Any, **_k: Any) -> dict:
            captured.append(tools)
            return {"content": "ok", "tool_calls": [], "provider": "test"}

    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: _Fake())

    def offered() -> tuple[set[str], int]:
        captured.clear()
        asyncio.run(
            rd.next_react_turn(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "add the second plate"}],
                None, raw_text="add the second plate", active_plugins=frozenset({"freecad"}), session_id=sid,
            )
        )
        return {t["function"]["name"] for t in captured[-1]}, rd._count_tokens(json.dumps(captured[-1]))

    names, tokens = offered()
    assert "mark_task_completed" not in names and "create_freecad_box" in names
    assert tokens <= rd._TOOL_TOKEN_BUDGET
    rd._bump_plan_gate_counter("create_freecad_cylinder")
    names_after, tokens_after = offered()
    assert "mark_task_completed" in names_after and tokens_after > tokens
    rd._OBJECT_PATH_REGISTRY.pop(sid, None)


def test_a_tasks_own_first_tool_does_not_bring_it_back(sid: str) -> None:
    """Phase 16 still spent 8.4 % of calls on it: a task declaring cylinder
    + boolean got it back after the cylinder, though the boolean advances
    the task by itself."""
    _plan(sid, tasks=[_task(1, "active", frozenset({"create_freecad_cylinder", "perform_freecad_boolean"})),
                      _task(2, "pending", _BOX)])
    rd._OFF_PLAN_RUNS.pop(sid, None)
    rd._bump_plan_gate_counter("create_freecad_cylinder")  # declared: the task is half done
    assert rd._plan_gate_count(sid) == 1
    assert "mark_task_completed" in rd._unavailable_tool_ids()
    rd._bump_plan_gate_counter("create_freecad_sketch")  # not declared: maybe done another way
    assert "mark_task_completed" not in rd._unavailable_tool_ids()


def test_a_new_plan_forgets_an_old_plans_off_plan_run(sid: str) -> None:
    _plan(sid, tasks=[_task(1, "active", _BOX)])
    rd._bump_plan_gate_counter("create_freecad_sketch")
    assert "mark_task_completed" not in rd._unavailable_tool_ids()
    rd._set_has_plan(True, "new plan")
    rd._PLAN_STATE_REGISTRY[sid].update(fsm_state="executing", tasks=[_task(1, "active", _BOX)])
    assert "mark_task_completed" in rd._unavailable_tool_ids()
