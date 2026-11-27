"""live_check's checkpoints and --resume (Phase 17).

A full real-FreeCAD run is 24 case runs on a free API with a daily quota.
Each finished case run is flushed at once, a quota 429 stops the run
cleanly (that case marked unmeasured, not failed), and --resume runs only
what is missing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import live_check


def _record(case_id: str, run: int, *, passed: bool = True, error: str | None = None,
            transient: bool = False) -> dict[str, Any]:
    call = {"tool_schema_tokens": 1500, "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.0}
    if error:
        call.update(error=error, transient=transient)
    return {"id": case_id, "tier": 1, "title": case_id, "run": run, "passed": passed, "error": None,
            "duration_s": 10.0, "failure_modes": [] if passed else ["turn 1: volume in range"],
            "dfm": {"status": "pass"}, "llm_calls": 1, "max_tool_schema_tokens": 1500, "calls_over_budget": 0,
            "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.0, "provider_errors": int(bool(error)),
            "provider_retries": 0, "provider_transport_failures": 0,
            "turns": [{"index": 1, "calls": [call], "tool_schema_tokens_per_call": [1500]}]}


QUOTA = 'RuntimeError: cloud HTTP 429: Too Many Requests -- {"error":{"message":"Rate limit exceeded: free-models-per-day"}}'
CASES = [SimpleNamespace(id="a"), SimpleNamespace(id="b"), SimpleNamespace(id="c")]


def test_each_case_run_is_flushed_and_a_finished_one_is_not_rerun() -> None:
    records = [_record("a", 1), _record("a", 2)]
    ran: list[tuple[str, int]] = []
    flushes: list[int] = []

    def run_one(case: Any, run: int) -> dict[str, Any]:
        ran.append((case.id, run))
        return _record(case.id, run)

    status = live_check.run_pending(CASES, 2, records, run_one, lambda: flushes.append(len(records)))
    assert status == "complete"
    assert ran == [("b", 1), ("b", 2), ("c", 1), ("c", 2)]
    assert flushes == [3, 4, 5, 6]  # one flush per finished case run


def test_a_quota_429_stops_the_run_and_marks_the_case_unmeasured() -> None:
    records: list[dict[str, Any]] = []
    ran: list[str] = []

    def run_one(case: Any, run: int) -> dict[str, Any]:
        ran.append(case.id)
        return _record(case.id, run, passed=False, error=QUOTA) if case.id == "b" else _record(case.id, run)

    status = live_check.run_pending(CASES, 1, records, run_one, lambda: None)
    assert status == "stopped_rate_limited" and ran == ["a", "b"]  # c never spun on 429s
    assert records[-1]["unmeasured"] == "rate_limited"
    report = live_check.build_report(records, {}, 2000)
    assert report["summary"]["case_runs"] == 1 and report["summary"]["passed"] == 1
    assert report["unmeasured"] == [{"id": "b", "run": 1, "reason": "rate_limited"}]
    assert "UNMEASURED" in live_check.render_table(report)


def test_a_transient_429_retried_by_the_harness_is_not_a_quota_stop() -> None:
    assert not live_check.rate_limited(_record("a", 1, error="HTTP 429 slow down", transient=True))
    assert not live_check.rate_limited(_record("a", 1, error="HTTP 500 upstream"))
    assert live_check.rate_limited(_record("a", 1, error=QUOTA))


def test_resume_keeps_finished_runs_and_drops_unmeasured_ones(tmp_path: Path) -> None:
    unmeasured = {**_record("b", 1, passed=False, error=QUOTA), "unmeasured": "rate_limited"}
    report = live_check.build_report([_record("a", 1), unmeasured],
                                     {"model": "m:free", "settings": {"engine": "freecad"}, "started_at": "x"}, 2000)
    path = tmp_path / "live.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    kept, meta = live_check.load_resume(path, model="m:free", engine="freecad")
    assert [(r["id"], r["run"]) for r in kept] == [("a", 1)] and meta["started_at"] == "x"
    # Then only b (and c) run.
    ran: list[str] = []
    live_check.run_pending(CASES, 1, kept, lambda case, run: ran.append(case.id) or _record(case.id, run),
                           lambda: None)
    assert ran == ["b", "c"]


@pytest.mark.parametrize(("model", "engine"), [("other:free", "freecad"), ("m:free", "mock")])
def test_resume_refuses_another_model_or_engine(tmp_path: Path, model: str, engine: str) -> None:
    path = tmp_path / "live.json"
    path.write_text(json.dumps({"model": "m:free", "settings": {"engine": "freecad"}, "cases": []}), encoding="utf-8")
    with pytest.raises(live_check.ConfigError, match="--resume"):
        live_check.load_resume(path, model=model, engine=engine)


def test_the_report_counts_dfm_verdicts() -> None:
    warn = {**_record("b", 1), "dfm": {"status": "warn"}}
    none = {**_record("c", 1, passed=False), "dfm": None}
    summary = live_check.build_report([_record("a", 1), warn, none], {}, 2000)["summary"]
    assert summary["dfm"] == {"pass": 1, "warn": 1, "none": 1}
