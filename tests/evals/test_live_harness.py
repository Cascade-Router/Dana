"""scripts/live_check.py and its harness, with no network: the CLI, case
selection, provider pinning, scoring and reporting on synthetic data, and
every benchmark case's reference solution played offline through the real
/ws/chat loop (scripted model, mock engine), which must pass every check;
so no case asks for something Dana cannot build or the checks cannot see.
"""

from __future__ import annotations

import argparse
import math
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")
pytest.importorskip("shapely")

import trimesh  # noqa: E402

import live_check  # noqa: E402 — scripts/ is on pytest's pythonpath
from eval_harness import Check, Run, ScriptedModel, install  # noqa: E402
from live_cases import CASES  # noqa: E402
from live_harness import (  # noqa: E402
    CaseResult,
    Expect,
    Feature,
    Holes,
    Probe,
    RecordingModel,
    TurnResult,
    around,
    final_solids,
    geometry_checks,
    genus,
    redact,
    run_case,
)

# --- the suite itself -----------------------------------------------------------------------


def test_suite_shape() -> None:
    assert 12 <= len(CASES) <= 15
    assert len({c.id for c in CASES}) == len(CASES)
    for tier in (1, 2, 3):
        assert 4 <= sum(c.tier == tier for c in CASES) <= 5, tier
    for case in CASES:
        assert (2 <= len(case.turns) <= 3) if case.tier == 3 else len(case.turns) == 1, case.id
        for turn in case.turns:
            lo, hi = turn.expect.volume
            assert 0 < lo < hi, case.id
            assert len(turn.expect.extents) == 3 and turn.reference, case.id


@pytest.fixture
def run_ref(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    import dana.core.react_dispatch as rd

    ref: list[Run] = []
    install(monkeypatch.setattr, monkeypatch.setenv, ref)
    if rd._token_encoder is rd._TOKEN_ENCODER_UNAVAILABLE:
        pytest.skip("tiktoken's cl100k encoding is unavailable; the budget is in cl100k tokens")
    return ref


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_reference_solution_passes(case: Any, run_ref: list[Run]) -> None:
    result = run_case(case, run_ref, ScriptedModel)
    report = "\n".join(
        f"turn {t.index} {'ok ' if c.passed else 'BAD'} {c.name}: {c.detail}" for t in result.turns for c in t.checks
    )
    assert result.error is None, result.error
    assert run_ref[0].blocked == [], run_ref[0].blocked
    assert result.passed, f"{case.title}\n{report}"
    assert all(any(c.name.startswith("STEP export") and c.passed for c in t.checks) for t in result.turns)


# --- geometry checks: they must also fail what is wrong -----------------------------------


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Any:
    size = [h - low for low, h in zip(lo, hi)]
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation([low + s / 2 for low, s in zip(lo, size)])
    return mesh


def _open_box(wall_lo: float, wall_hi: float, floor: float) -> Any:
    """60 x 40 x 25 with x-walls ``wall_lo`` (at x=0) and ``wall_hi`` (at x=60)."""
    cavity = _box((wall_lo, 3.5, floor), (60 - wall_hi, 36.5, 26))
    return _box((0, 0, 0), (60, 40, 25)).difference(cavity)


def test_wall_probes_catch_a_one_sided_thickening() -> None:
    from live_cases import T3_WALL_THICKNESS

    expect = T3_WALL_THICKNESS.turns[1].expect
    good, _ = geometry_checks(expect, [_open_box(3.5, 3.5, 3.5)], [])
    # What a corner-anchored cavity edit gives: the walls move to one side.
    lopsided, _ = geometry_checks(expect, [_open_box(2.0, 5.0, 3.5)], [])
    assert all(c.passed for c in good), [c for c in good if not c.passed]
    failed = {c.name for c in lopsided if not c.passed}
    assert "probe: -x wall" in failed and "probe: inside the +x wall" in failed
    # The volume is the same, so only the probes can tell.
    assert next(c for c in lopsided if c.name == "volume in range").passed


def _plate_with_holes(thickness: float, depth: float, centres: list[tuple[float, float]], d: float) -> Any:
    plate = _box((0, 0, 0), (120, 50, thickness))
    for x, y in centres:
        hole = trimesh.creation.cylinder(radius=d / 2, height=depth, sections=64)
        hole.apply_translation([x, y, thickness - depth / 2 + 0.01])
        plate = plate.difference(hole)
    return plate


def test_holes_genus_and_span() -> None:
    expect = Expect(extents=(120, 50, 8), volume=around(48000 - 2 * math.pi * 16 * 8, 1.0), through_holes=2,
                    holes=(Holes(count=2, diameters={8.0: 2}, span=(90, 0)),))
    through = _plate_with_holes(8, 9, [(15, 25), (105, 25)], 8)
    checks, measured = geometry_checks(expect, [through], [])
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]
    assert measured["through_holes"] == 2
    # Holes 80 mm apart: the span check fails, nothing else.
    narrow, _ = geometry_checks(expect, [_plate_with_holes(8, 9, [(20, 25), (100, 25)], 8)], [])
    assert {c.name for c in narrow if not c.passed} == {"holes @ z=4.00: centre span"}
    # A plate thickened without lengthening its holes: blind, not through.
    blind = _plate_with_holes(10, 8, [(15, 25), (105, 25)], 8)
    assert genus(blind) == 0 and genus(through) == 2


def test_bolt_circle_and_diameters() -> None:
    disc = trimesh.creation.cylinder(radius=40, height=10, sections=128)
    for x, y, r in [(0, 0, 15), *((30 * math.cos(a), 30 * math.sin(a), 4) for a in (0, math.pi / 2, math.pi, 1.5 * math.pi))]:
        cut = trimesh.creation.cylinder(radius=r, height=12, sections=64)
        cut.apply_translation([x, y, 0])
        disc = disc.difference(cut)
    ok, _ = geometry_checks(Expect((80, 80, 10), (1, 1e9), holes=(Holes(diameters={30.0: 1, 8.0: 4}, bolt_circle=60),)),
                            [disc], [])
    assert all(c.passed for c in ok), [c for c in ok if not c.passed]
    wrong, _ = geometry_checks(Expect((80, 80, 10), (1, 1e9), holes=(Holes(diameters={30.0: 1, 8.0: 6}, bolt_circle=50),)),
                               [disc], [])
    assert {c.name for c in wrong if not c.passed} == {"holes @ z=0.00: diameters", "holes @ z=0.00: bolt circle"}


def test_solid_count_and_empty_session() -> None:
    expect = Expect((10, 10, 10), (900, 1100))
    two, _ = geometry_checks(expect, [_box((0, 0, 0), (10, 10, 10)), _box((20, 0, 0), (30, 10, 10))], [])
    assert not next(c for c in two if c.name == "solid count").passed
    none, measured = geometry_checks(expect, [], [])
    assert [c.name for c in none] == ["solid count"] and not none[0].passed and measured == {"solids": 0}


def _rec(tool_id: str, ok: bool = True, **result: Any) -> Any:
    return SimpleNamespace(tool_id=tool_id, ok=ok, arguments=result.pop("args", {}), result=result)


def test_final_solids_follow_consumption_and_lineage() -> None:
    records = [
        _rec("load_capability"),
        _rec("create_freecad_box", name="Plate"),
        _rec("create_freecad_cylinder", name="Bore"),
        _rec("perform_freecad_boolean", name="Bored", args={"base_object": "Plate", "tool_object": "Bore"}),
        _rec("create_freecad_box", name="Spare"),
        _rec("perform_freecad_edge_operation", name="Fillet", args={"target_object": "Bored", "operation": "fillet",
                                                                     "value": 2}),
        _rec("perform_freecad_edge_operation", ok=False, args={"target_object": "Fillet"}),
        _rec("query_topology", name="Fillet"),
        _rec("create_freecad_sketch", name="Profile"),
    ]
    solids = final_solids(records)
    assert set(solids) == {"Fillet", "Spare"}
    assert solids["Fillet"] == frozenset({1, 2, 3, 5}) and solids["Spare"] == frozenset({4})
    fillet = Feature("2 mm fillet", "perform_freecad_edge_operation", {"operation": "fillet"}, value_range=(1.9, 2.1))
    lineage = [records[i] for i in sorted(solids["Fillet"])]
    checks, _ = geometry_checks(Expect((10, 10, 10), (1, 1e9), solids=1, features=(fillet,)),
                                [_box((0, 0, 0), (10, 10, 10))], lineage)
    assert next(c for c in checks if c.name == "feature: 2 mm fillet").passed
    checks, _ = geometry_checks(Expect((10, 10, 10), (1, 1e9), features=(fillet,)),
                                [_box((0, 0, 0), (10, 10, 10))], [records[4]])
    assert not next(c for c in checks if c.name == "feature: 2 mm fillet").passed


def test_partdesign_tip_replaces_the_previous_feature() -> None:
    records = [
        _rec("create_freecad_sketch", name="S1"),
        _rec("create_freecad_pad", name="Pad", args={"sketch_name": "S1"}),
        _rec("create_freecad_sketch", name="S2"),
        _rec("create_freecad_pocket", name="Pocket", args={"sketch_name": "S2"}),
    ]
    assert set(final_solids(records)) == {"Pocket"}


def test_probe_offsets_are_from_the_bounding_box() -> None:
    box = _box((10, 0, 0), (20, 10, 10))
    checks, _ = geometry_checks(Expect((10, 10, 10), (999, 1001), probes=(
        Probe("inside", (0, 0, 0), (1, 1, 1)), Probe("outside", (1, 1, 1), (1, -5, -5), solid=False))), [box], [])
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


# --- the recording model --------------------------------------------------------------------


class _Inner:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.last_provider = "cloud:openrouter"

    def complete_with_tool_calls(self, messages: Any, *, tools: Any, provider: Any = None, **_k: Any) -> dict:
        if self.fail:
            raise RuntimeError("402 from https://x?key=abc123 with Bearer sk-or-v1-0123456789abcdef")
        return {"content": "", "tool_calls": [SimpleNamespace(tool_id="create_freecad_box")], "provider": "cloud:openrouter",
                "model": "m:free", "usage": {"prompt_tokens": 900, "completion_tokens": 40}, "cost_usd": 0.0}


def test_recording_model_measures_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    import dana.core.react_dispatch as rd

    monkeypatch.setattr(rd, "_get_has_plan", lambda _sid=None: False)
    run = Run(CASES[0].reference_scenario())
    tools = [{"type": "function", "function": {"name": "create_freecad_box", "description": "x" * 50}}]
    model = RecordingModel(_Inner(), run)
    model.complete_with_tool_calls([{"role": "user", "content": "hi"}], tools=tools)
    call = run.extra["calls"][0]
    assert call["tool_schema_tokens"] == run.tool_tokens[0] > 0 and call["phase"] == "planning"
    assert call["prompt_tokens"] == 900 and call["tool_calls"] == ["create_freecad_box"] and call["cost_usd"] == 0.0
    assert model.last_provider == "cloud:openrouter"  # everything else is the real provider's
    failing = RecordingModel(_Inner(fail=True), run)
    with pytest.raises(RuntimeError):
        failing.complete_with_tool_calls([], tools=tools)
    error = run.extra["calls"][1]["error"]
    assert "sk-or" not in error and "abc123" not in error and "[redacted]" in error


def test_redact() -> None:
    assert redact("Authorization: Bearer abc.def") == "Authorization: [redacted]"


class _FakeSocket:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = list(events)
        self.sent: list[dict[str, Any]] = []

    def receive_json(self) -> dict[str, Any]:
        return self.events.pop(0)

    def send_json(self, data: dict[str, Any]) -> None:
        self.sent.append(data)


def test_an_approval_prompt_is_denied_and_recorded() -> None:
    from live_harness import _receive_turn

    ws = _FakeSocket([
        {"type": "hitl_approval_required", "payload": {"request_id": "r1", "action_name": "execute_freecad_script"}},
        {"type": "tool_dispatch_end", "tool_id": "create_freecad_box", "status": "success"},
        {"type": "assistant_message", "content": "Built without the script."},
    ])
    run = Run(CASES[0].reference_scenario())
    denied: list[str] = []
    reply, timed_out = _receive_turn(ws, run, 30.0, denied)
    assert (reply, timed_out, denied) == ("Built without the script.", False, ["execute_freecad_script"])
    assert ws.sent == [{"type": "hitl_response", "payload": {"request_id": "r1", "approved": False}}]
    assert [e["tool_id"] for e in run.tool_events] == ["create_freecad_box"]


def test_long_tool_arguments_are_cut() -> None:
    from live_harness import _args_text

    assert _args_text({"a": 1}) == '{"a": 1}'
    assert len(_args_text({"code": "x" * 1000})) == 301


# --- the CLI --------------------------------------------------------------------------------


def test_parse_args_requires_a_selection() -> None:
    with pytest.raises(SystemExit):
        live_check.parse_args([])
    with pytest.raises(SystemExit):
        live_check.parse_args(["--tier", "4"])
    with pytest.raises(SystemExit):
        live_check.parse_args(["--all", "--provider", "local"])  # local needs --model
    args = live_check.parse_args(["--tier", "1", "--case", "t3_face_cutout", "--repeat", "2"])
    assert args.tier == [1] and args.case == ["t3_face_cutout"] and args.repeat == 2
    assert args.provider == "openrouter" and args.freecad_readback == "auto"


def test_select_cases() -> None:
    picked = live_check.select_cases(CASES, ids=["t3_face_cutout"], tiers=[1], everything=False)
    assert [c.id for c in picked] == [*(c.id for c in CASES if c.tier == 1), "t3_face_cutout"]
    assert live_check.select_cases(CASES, ids=[], tiers=[], everything=True) == CASES
    with pytest.raises(live_check.ConfigError, match="nope"):
        live_check.select_cases(CASES, ids=["nope"], tiers=[], everything=False)


_ROUTING = {"fleet": [
    {"provider": "deepseek", "model": "deepseek-chat", "cost_per_1m_prompt": 0.28, "cost_per_1m_completion": 0.42},
    {"provider": "openrouter", "model": "vendor/free-one:free", "cost_per_1m_prompt": 0.0, "cost_per_1m_completion": 0.0},
]}


def _ns(**kw: Any) -> argparse.Namespace:
    base = {"provider": "openrouter", "model": None, "allow_paid": False, "base_url": live_check.DEFAULT_LOCAL_URL,
            "num_ctx": 8192, "tool_profile": "auto"}
    return argparse.Namespace(**{**base, **kw})


def test_the_tool_profile_is_minimal_on_the_local_lane_unless_chosen() -> None:
    """RC3: --tool-profile auto leaves the choice to routing (allow_cloud:
    false makes it minimal); an explicit profile is pinned by environment."""
    local = _ns(provider="local", model="qwen2.5-coder:7b")
    assert live_check.resolved_tool_profile(local) == "minimal"
    assert "DANA_TOOL_PROFILE" not in live_check.provider_settings(local, _ROUTING)["env"]
    assert live_check.resolved_tool_profile(_ns()) == "full"
    pinned = _ns(provider="local", model="qwen2.5-coder:7b", tool_profile="full")
    assert live_check.resolved_tool_profile(pinned) == "full"
    assert live_check.provider_settings(pinned, _ROUTING)["env"]["DANA_TOOL_PROFILE"] == "full"
    assert live_check.parse_args(["--case", "t1_mounting_plate", "--tool-profile", "minimal"]).tool_profile == "minimal"


def test_provider_settings_default_to_the_free_fleet_model() -> None:
    settings = live_check.provider_settings(_ns(), _ROUTING)
    assert settings["model"] == "vendor/free-one:free" and settings["key_env"] == "OPENROUTER_API_KEY"
    assert settings["env"]["DANA_FREE_ONLY"] == "true" and settings["env"]["DANA_OLLAMA_FALLBACK"] == "0"
    fleet = settings["routing"]["fleet"]
    assert [e["provider"] for e in fleet] == ["openrouter"] and "terminal_fallback" not in settings["routing"]["defaults"]


def test_provider_settings_refuse_a_paid_model_unless_allowed() -> None:
    with pytest.raises(live_check.ConfigError, match="allow-paid"):
        live_check.provider_settings(_ns(model="vendor/paid"), _ROUTING)
    assert live_check.provider_settings(_ns(model="vendor/paid", allow_paid=True), _ROUTING)["env"]["DANA_FREE_ONLY"] == "false"
    with pytest.raises(live_check.ConfigError):
        live_check.provider_settings(_ns(), {"fleet": []})


def test_provider_settings_local_keeps_every_turn_local() -> None:
    settings = live_check.provider_settings(
        _ns(provider="local", model="qwen2.5-coder:14b", base_url="http://gpu:8080/", num_ctx=8192), _ROUTING)
    assert settings["routing"]["defaults"]["allow_cloud"] is False
    assert settings["routing"]["fleet"][0] == {**settings["routing"]["fleet"][0], "provider": "ollama",
                                              "model": "qwen2.5-coder:14b", "context_window": 8192}
    assert settings["env"]["OLLAMA_URL"] == "http://gpu:8080" and settings["key_env"] is None


def _fake_result(passed: bool, tokens: list[int]) -> CaseResult:
    turn = TurnResult(1, "make a plate", reply="done")
    turn.calls = [{"tool_schema_tokens": t, "prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.0} for t in tokens]
    turn.checks = [Check("volume in range", passed, "x"), Check("holes @ z=2.50: count", passed, "y")]
    return CaseResult(CASES[0], turns=[turn], duration_s=3.0)


def test_report_flags_calls_over_budget_and_counts_failure_modes() -> None:
    records = [live_check.case_record(_fake_result(True, [1500, 1999]), 1, 2000),
               live_check.case_record(_fake_result(False, [1500, 2001]), 2, 2000)]
    report = live_check.build_report(records, {"provider": "openrouter", "model": "m:free"}, 2000)
    assert records[1]["calls_over_budget"] == 1 and records[0]["calls_over_budget"] == 0
    assert report["summary"]["passed"] == 1 and report["summary"]["by_tier"] == {"1": {"passed": 1, "total": 2}}
    assert report["summary"]["cost_usd"] == 0.0 and report["summary"]["max_tool_schema_tokens"] == 2001
    assert report["failure_modes"] == {"volume in range": 1, "holes: count": 1}
    table = live_check.render_table(report)
    assert "| t1_mounting_plate | 1 | 2 | FAIL |" in table and "[1500, 2001]" in table
    assert "1 over the 2,000-token budget" in table


def test_unknown_cost_stays_unknown_unless_the_price_is_known() -> None:
    result = _fake_result(True, [100])
    result.turns[0].calls[0]["cost_usd"] = None
    live_check.price_calls(result.calls, None)  # a local model: no price
    assert live_check.case_record(result, 1, 2000)["cost_usd"] is None
    live_check.price_calls(result.calls, (0.0, 0.0))  # a ':free' model
    assert live_check.case_record(result, 1, 2000)["cost_usd"] == 0.0
    assert result.calls[0]["cost_source"] == "model price"
    assert live_check.provider_settings(_ns(), _ROUTING)["price_per_1m"] == (0.0, 0.0)
    assert live_check.provider_settings(_ns(model="v/paid", allow_paid=True), _ROUTING)["price_per_1m"] is None


def test_report_path_is_timestamped_and_safe(tmp_path: Any) -> None:
    import datetime as dt

    path = live_check.report_path(tmp_path, dt.datetime(2026, 11, 24, 9, 5, 7), "openrouter", "nvidia/x:free")
    assert path.name == "live_20261124-090507_openrouter-nvidia-x-free.json"


def test_main_list_and_config_errors(capsys: pytest.CaptureFixture[str]) -> None:
    import logging

    assert live_check.main(["--list"]) == 0
    assert "t3_flange_bolt_count" in capsys.readouterr().out
    try:
        assert live_check.main(["--case", "nope"]) == 2
    finally:
        logging.disable(logging.NOTSET)  # main() silences logging for its run
    assert "unknown case" in capsys.readouterr().err


def test_a_feature_check_accepts_an_alternative_route() -> None:
    """t2's countersink: a chamfer, or the face feature's countersink_diameter
    (the check predated Phase 13's real countersink and failed a correct part)."""
    countersink = Feature("countersink", "perform_freecad_edge_operation", {"operation": "chamfer"},
                          alternatives=(Feature("countersink", "create_freecad_feature_on_face", {"operation": "cut"},
                                                has_args=("countersink_diameter",)),))
    box = _box((0, 0, 0), (10, 10, 10))
    plain = _rec("create_freecad_feature_on_face", name="Hole", args={"operation": "cut", "radius": 2})
    sunk = _rec("create_freecad_feature_on_face", name="Sunk", args={"operation": "cut", "radius": 2,
                                                                     "countersink_diameter": 9})
    for lineage, ok in (([plain], False), ([plain, sunk], True)):
        checks, _ = geometry_checks(Expect((10, 10, 10), (1, 1e9), features=(countersink,)), [box], lineage)
        assert next(c for c in checks if c.name == "feature: countersink").passed is ok


class _Flaky:
    """A provider that raises the given errors first, then answers."""

    def __init__(self, *errors: BaseException) -> None:
        self.errors = list(errors)
        self.calls = 0

    def complete_with_tool_calls(self, messages: Any, *, tools: Any, provider: Any = None, **kwargs: Any) -> dict:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return {"content": "ok", "tool_calls": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


def _recording(inner: Any) -> tuple[Any, Run]:
    from live_harness import RecordingModel

    run = Run(CASES[0].reference_scenario())
    run.session_id = "live-retry-test"
    model = RecordingModel(inner, run)
    model.sleep = lambda _s: None
    return model, run


def test_a_dropped_connection_is_retried_and_counted() -> None:
    """Phase 15: one Phase 14 turn ended on WinError 10054 from OpenRouter."""
    reset = RuntimeError("LLM Router: every fleet entry failed (1 tried): under_test: [WinError 10054] "
                         "An existing connection was forcibly closed by the remote host")
    inner = _Flaky(reset, RuntimeError("cloud HTTP 502: Bad Gateway -- upstream"))
    model, run = _recording(inner)
    assert model.complete_with_tool_calls([], tools=[])["content"] == "ok"
    call = run.extra["calls"][-1]
    assert inner.calls == 3 and call["retries"] == 2 and "error" not in call
    assert "10054" in call["retry_errors"][0]


def test_retries_are_bounded_and_the_failure_is_marked_transport() -> None:
    from live_harness import CaseResult, TurnResult

    inner = _Flaky(*(TimeoutError("model endpoint unreachable or stalled: timed out") for _ in range(3)))
    model, run = _recording(inner)
    with pytest.raises(TimeoutError):
        model.complete_with_tool_calls([], tools=[])
    call = run.extra["calls"][-1]
    assert inner.calls == 3 and call["retries"] == 2 and call["transient"] is True
    turn = TurnResult(1, "p", calls=[call])
    modes = CaseResult(CASES[0], turns=[turn]).failure_modes()
    assert "turn 1: provider transport error" in modes and "turn 1: provider error" not in modes
    summary = live_check._calls_summary([call], 2000)
    assert summary["provider_retries"] == 2 and summary["provider_transport_failures"] == 1


@pytest.mark.parametrize("error", [
    RuntimeError("cloud HTTP 429: Too Many Requests -- free-models-per-day"),
    RuntimeError("cloud HTTP 400: Bad Request -- invalid tool schema"),
    type("StreamAborted", (Exception,), {})("stopped"),
])
def test_a_non_transient_error_is_not_retried(error: BaseException) -> None:
    inner = _Flaky(error)
    model, run = _recording(inner)
    with pytest.raises(type(error)):
        model.complete_with_tool_calls([], tools=[])
    assert inner.calls == 1 and run.extra["calls"][-1]["transient"] is False


# --- --engine freecad (Phase 15) -------------------------------------------------------------


def test_engine_flag_defaults_to_mock_and_names_the_report() -> None:
    import datetime as dt
    from pathlib import Path

    assert live_check.parse_args(["--tier", "1"]).engine == "mock"
    assert live_check.parse_args(["--tier", "1", "--engine", "freecad"]).engine == "freecad"
    with pytest.raises(SystemExit):
        live_check.parse_args(["--tier", "1", "--engine", "occt"])
    when = dt.datetime(2026, 11, 26, 9, 0, 0)
    assert live_check.report_path(Path("r"), when, "openrouter", "m:free", "freecad").name.startswith(
        "live_20261126-090000_freecad_openrouter-m-free")
    assert "_freecad_" not in live_check.report_path(Path("r"), when, "openrouter", "m:free").name


def _faces(*specs: tuple[str, float | None]) -> list[dict[str, Any]]:
    out = []
    for kind, value in specs:
        face: dict[str, Any] = {"type": kind}
        if kind == "Plane":
            face["normal"] = [0.0, 0.7071, 0.7071] if value else [0.0, 0.0, 1.0]
        elif value is not None:
            face["radius"] = value
        out.append(face)
    return out


def _solid(faces: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    return {"valid": True, "closed": True, "solids": 1, "volume": 100.0, "faces": faces, **over}


def test_brep_checks_fail_what_is_wrong() -> None:
    """On real FreeCAD a fillet must exist as faces of its radius, a
    countersink as cones; an invalid or multi-solid shape fails."""
    from live_harness import brep_checks

    fillet = Expect((1, 1, 1), (0, 1e9), features=(Feature("2 mm fillet", "perform_freecad_edge_operation",
                                                          {"operation": "fillet"}, value_range=(1.9, 2.1)),))
    holes_only = _solid(_faces(("Plane", None), ("Cylinder", 4.0)))  # the hole bore, not a fillet
    filleted = _solid(_faces(("Plane", None), ("Cylinder", 4.0), ("Cylinder", 2.0), ("Toroid", 2.0)))
    assert not next(c for c in brep_checks(fillet, [holes_only]) if c.name.startswith("B-rep: ")).passed
    assert all(c.passed for c in brep_checks(fillet, [filleted]))

    sink = Expect((1, 1, 1), (0, 1e9), features=(Feature("countersink", "perform_freecad_edge_operation",
                                                        {"operation": "chamfer"}, brep_surface="Cone"),))
    bevelled_outside = _solid(_faces(("Plane", None), ("Plane", 1.0)))  # oblique planes: not a countersink
    assert not next(c for c in brep_checks(sink, [bevelled_outside]) if c.name.startswith("B-rep: ")).passed
    assert all(c.passed for c in brep_checks(sink, [_solid(_faces(("Cone", None)))]))
    chamfer = Expect((1, 1, 1), (0, 1e9), features=(Feature("chamfer", "perform_freecad_edge_operation",
                                                           {"operation": "chamfer"}),))
    assert all(c.passed for c in brep_checks(chamfer, [bevelled_outside]))

    for broken in (_solid([], valid=False), _solid([], solids=2), _solid([], volume=0.0), {"error": "missing"}):
        assert not brep_checks(Expect((1, 1, 1), (0, 1e9)), [broken])[0].passed
    assert not brep_checks(Expect((1, 1, 1), (0, 1e9)), [], error="FreeCADCmd not found")[0].passed


def test_use_engine_rejects_an_unknown_engine() -> None:
    from live_harness import use_engine

    with pytest.raises(ValueError):
        use_engine(lambda *_a: None, "occt")


def test_the_live_installer_wires_the_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """--engine freecad: the server and the plugin factory build a
    RealFreeCADEngine, the FreeCAD plugin runs for real, OS actuators stay
    dry, and always-prompt tools are off (DANA_UNATTENDED)."""
    import os

    import dana.api.server as server
    import dana.core.model_provider as model_provider
    import dana.core.routing_config as routing_config
    import dana.plugins.freecad.engine as engine
    from dana.platform import factory
    from dana.platform.win32 import RealFreeCADEngine

    monkeypatch.setattr(model_provider, "ensure_dotenv_loaded", lambda: None)
    monkeypatch.setattr(routing_config, "load_routing_config", lambda **_k: {})
    settings = live_check.provider_settings(live_check.parse_args(["--tier", "1"]), {"fleet": [
        {"provider": "openrouter", "model": "m:free"}]})
    for name in ("freecad", "mock"):
        install = live_check._installer(settings, tmp_path, name)
        install(monkeypatch.setattr, monkeypatch.setenv, [None])
        real = name == "freecad"
        assert isinstance(server.get_cad_engine(), RealFreeCADEngine) is real
        assert isinstance(factory.get_cad_engine(), RealFreeCADEngine) is real
        assert engine.is_dry_run_enabled() is (not real)
        assert os.environ["DANA_OS_DRY_RUN"] == "1" and os.environ["DANA_UNATTENDED"] == "true"
        monkeypatch.undo()
        monkeypatch.setattr(model_provider, "ensure_dotenv_loaded", lambda: None)
        monkeypatch.setattr(routing_config, "load_routing_config", lambda **_k: {})


def test_a_marked_result_is_found_after_mesher_progress_on_the_same_line() -> None:
    """Phase 15: FreeCAD's mesher prints "(94 %)" with no newline, so three
    live runs lost their B-rep result behind it."""
    from live_harness import parse_marked_result

    out = '\t\t\t(93 %)\t\n\t\t\t(94 %)\tLIVECHECK_BREP {"solids": {"A": {"valid": true}}}\n'
    assert parse_marked_result(out, "LIVECHECK_BREP") == {"solids": {"A": {"valid": True}}}
    missing = parse_marked_result("(94 %)", "LIVECHECK_BREP", 0, empty={"solids": {}})
    assert missing["solids"] == {} and missing["error"].startswith("no result (exit 0)")
    assert parse_marked_result('x LIVECHECK {"valid": true}', "LIVECHECK") == {"valid": True}


def test_the_report_names_the_commit_the_run_started_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Phase 15's 12-case report named 85bc8a0, a commit made while it ran
    on 66b7c63: the SHA was read when the run ended."""
    import contextlib
    import json

    import eval_harness
    import live_harness

    shas = iter(["aaa1111", "bbb2222"])
    monkeypatch.setattr(live_check, "_git_sha", lambda: next(shas))

    @contextlib.contextmanager
    def no_environment(_workspace: Any, installer: Any = None) -> Any:
        yield []

    def one_pass(case: Any, _run_ref: Any, **_k: Any) -> Any:
        return SimpleNamespace(case=case, passed=True, error=None, duration_s=1.0,
                               failure_modes=lambda: [], calls=[], turns=[])

    monkeypatch.setattr(eval_harness, "standalone_environment", no_environment)
    monkeypatch.setattr(live_harness, "run_case", one_pass)
    import logging

    try:
        code = live_check.main(["--case", "t1_mounting_plate", "--provider", "local", "--model", "m",
                                "--freecad-readback", "off", "--report-dir", str(tmp_path)])
    finally:
        logging.disable(logging.NOTSET)  # main() silences warnings process-wide
    assert code == 0
    report = json.loads(next(tmp_path.glob("live_*.json")).read_text(encoding="utf-8"))
    assert report["git_sha"] == "aaa1111" and report["git_sha_at_end"] == "bbb2222"


def test_a_dirty_tree_is_marked_in_the_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = {"rev-parse": "abc1234\n", "status": " M dana/api/server.py\n"}

    def fake_run(cmd: list[str], **_k: Any) -> Any:
        return SimpleNamespace(stdout=outputs[cmd[1]])

    monkeypatch.setattr(live_check.subprocess, "run", fake_run)
    assert live_check._git_sha() == "abc1234+dirty"
    outputs["status"] = ""
    assert live_check._git_sha() == "abc1234"
