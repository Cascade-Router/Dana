"""Runs Dana's live-model benchmark (tests/evals/live_cases.py) through the
real /ws/chat turn loop with a real model, the mock CAD engine (or, with
--engine freecad, real headless FreeCAD) and a scratch workspace, and scores every turn with deterministic checks
(tests/evals/live_harness.py): geometry, exports, and the 2,000-token
tool-schema budget on every LLM call.

Prints a table and writes a timestamped JSON report to reports/live_eval/
(gitignored). Exits 0 when every selected case passes, 1 when any fails,
2 on a configuration error.

Routing is pinned for the run: a one-entry routing config (written to the
scratch workspace) names the model under test, and fallbacks to other
providers are off, so a result belongs to that model alone.

Usage::

    python scripts/live_check.py --list
    python scripts/live_check.py --tier 1                      # $0: OpenRouter's free model
    python scripts/live_check.py --case t3_face_cutout --repeat 3
    python scripts/live_check.py --all --model some/other-model:free
    python scripts/live_check.py --tier 1 --engine freecad     # real OpenCASCADE B-rep, checked as B-rep
    python scripts/live_check.py --tier 1 --provider local --model qwen2.5-coder:14b \\
        --base-url http://127.0.0.1:11434 --num-ctx 8192          # Ollama / any OpenAI-compatible server

.env is loaded once for API keys; no value from it is printed or written to
the report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tests", ROOT / "tests" / "evals"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
os.environ.setdefault("DANA_HEADLESS", "true")

DEFAULT_REPORT_DIR = ROOT / "reports" / "live_eval"
DEFAULT_LOCAL_URL = "http://127.0.0.1:11434"


class ConfigError(Exception):
    """A bad flag combination or a missing key: exit 2, nothing run."""


# --- arguments and case selection --------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dana's live-model CAD benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pick = parser.add_argument_group("cases (at least one of --case/--tier/--all, or --list)")
    pick.add_argument("--case", action="append", default=[], metavar="ID", help="run this case (repeatable)")
    pick.add_argument("--tier", action="append", type=int, default=[], choices=(1, 2, 3), help="run a tier (repeatable)")
    pick.add_argument("--all", action="store_true", help="run every case")
    pick.add_argument("--list", action="store_true", help="list the cases and exit")
    model = parser.add_argument_group("model")
    model.add_argument("--provider", choices=("openrouter", "local"), default="openrouter",
                       help="openrouter (default; free models only unless --allow-paid) or local "
                            "(Ollama or any OpenAI-compatible server)")
    model.add_argument("--model", help="model slug (default: routing_config.yaml's free OpenRouter model; "
                                       "required with --provider local)")
    model.add_argument("--base-url", default=DEFAULT_LOCAL_URL,
                       help=f"local server root, without /v1 (default {DEFAULT_LOCAL_URL})")
    model.add_argument("--num-ctx", type=int, default=8192, help="local context window (default 8192, the 8 GB target)")
    model.add_argument("--allow-paid", action="store_true", help="allow an OpenRouter model that is not ':free'")
    run = parser.add_argument_group("run")
    run.add_argument("--repeat", type=int, default=1, help="run each case N times (success rates)")
    run.add_argument("--turn-timeout", type=float, default=600.0, help="seconds before a turn is aborted (default 600)")
    run.add_argument("--engine", choices=("mock", "freecad"), default="mock",
                     help="mock (trimesh + manifold3d, default) or freecad: every CAD call on real headless "
                          "FreeCAD, scored on the real B-rep (validity, exact volume, fillet/chamfer faces)")
    run.add_argument("--freecad-readback", choices=("auto", "on", "off"), default="auto",
                     help="have FreeCAD read each STEP back (auto: when FreeCADCmd is installed)")
    run.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="where the JSON report goes")
    run.add_argument("--keep-artifacts", action="store_true", help="keep the scratch workspace (meshes, exports)")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (args.list or args.all or args.case or args.tier):
        parser.error("choose cases with --case, --tier or --all (or --list)")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.provider == "local" and not args.model:
        parser.error("--provider local needs --model (e.g. qwen2.5-coder:14b)")
    return args


def select_cases(cases: list[Any], *, ids: list[str], tiers: list[int], everything: bool) -> list[Any]:
    """The union of ``ids`` and ``tiers`` (or every case), in suite order."""
    known = {c.id for c in cases}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ConfigError(f"unknown case id(s): {', '.join(unknown)}; see --list")
    if everything:
        return list(cases)
    return [c for c in cases if c.id in ids or c.tier in tiers]


# --- provider configuration ---------------------------------------------------------------


def default_free_model(routing: dict[str, Any] | None) -> str | None:
    """The shipped fleet's free OpenRouter model, so the default follows
    routing_config.yaml instead of repeating a slug that rotates."""
    for entry in (routing or {}).get("fleet") or []:
        if entry.get("provider") == "openrouter" and not entry.get("cost_per_1m_prompt") \
                and not entry.get("cost_per_1m_completion"):
            return str(entry.get("model"))
    return None


def provider_settings(args: argparse.Namespace, routing: dict[str, Any] | None) -> dict[str, Any]:
    """Environment overrides and the one-entry routing config for the model
    under test. Pure: applies nothing."""
    if args.provider == "local":
        model = args.model
        env = {
            "OLLAMA_URL": args.base_url.rstrip("/"),
            "DANA_OLLAMA_NUM_CTX": str(args.num_ctx),
            "DANA_LOCAL_MODEL": model,
            "DANA_OPENAI_TOOLS_MODEL": model,
            "DANA_CLOUD_PRIMARY": "false",
        }
        entry = {"id": "under_test", "provider": "ollama", "model": model, "context_window": args.num_ctx,
                 "cost_per_1m_prompt": 0.0, "cost_per_1m_completion": 0.0, "priority": 1}
        # allow_cloud: false is the only way a planning turn stays local
        # (react_dispatch's Planning-Phase Cloud Lock) and the router stops
        # dropping Ollama from geometry turns.
        routing_out = {"version": 1, "defaults": {"allow_cloud": False, "terminal_fallback": "under_test"},
                       "fleet": [entry]}
        return {"provider": "local", "model": model, "base_url": env["OLLAMA_URL"], "env": env,
                "routing": routing_out, "key_env": None, "price_per_1m": None}
    model = args.model or default_free_model(routing)
    if not model:
        raise ConfigError("no free OpenRouter model in routing_config.yaml; pass --model")
    if not model.endswith(":free") and not args.allow_paid:
        raise ConfigError(f"{model!r} is not a ':free' model; pass --allow-paid to run it anyway")
    env = {
        "DANA_CLOUD_PROVIDER": "openrouter",
        "DANA_OPENROUTER_MODEL": model,
        "DANA_FREE_ONLY": "false" if args.allow_paid else "true",
        # No silent rescue by local Ollama: a failure is the model's.
        "DANA_OLLAMA_FALLBACK": "0",
    }
    entry = {"id": "under_test", "provider": "openrouter", "model": model, "api_key_env": "OPENROUTER_API_KEY",
             "context_window": 128000, "cost_per_1m_prompt": 0.0, "cost_per_1m_completion": 0.0, "priority": 1}
    routing_out = {"version": 1, "defaults": {"allow_cloud": True}, "fleet": [entry]}
    return {"provider": "openrouter", "model": model, "base_url": None, "env": env, "routing": routing_out,
            "key_env": "OPENROUTER_API_KEY",
            # A ':free' model is $0 per token; dana.core.pricing has no row
            # for it, so the provider reports its cost as unknown.
            "price_per_1m": None if args.allow_paid else (0.0, 0.0)}


# --- reporting ----------------------------------------------------------------------------


def _calls_summary(calls: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    tokens = [c.get("tool_schema_tokens", 0) for c in calls]
    costs = [c.get("cost_usd") for c in calls]
    return {
        "llm_calls": len(calls),
        "max_tool_schema_tokens": max(tokens, default=0),
        "calls_over_budget": sum(t > budget for t in tokens),
        "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
        "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
        # None when any call's price is unknown (a local model): unknown is not free.
        "cost_usd": None if any(c is None for c in costs) else round(sum(costs), 6),
        "provider_errors": sum(1 for c in calls if c.get("error")),
        # Transient failures (dropped connection, 5xx, timeout) ridden out by
        # live_harness.RecordingModel's retry: network, not CAD.
        "provider_retries": sum(int(c.get("retries") or 0) for c in calls),
        "provider_transport_failures": sum(1 for c in calls if c.get("error") and c.get("transient")),
    }


def price_calls(calls: list[dict[str, Any]], price_per_1m: tuple[float, float] | None) -> None:
    """Fill a call's unknown cost from the model's known per-token price."""
    if price_per_1m is None:
        return
    for call in calls:
        if call.get("cost_usd") is None and not call.get("error"):
            call["cost_usd"] = (call.get("prompt_tokens", 0) * price_per_1m[0]
                                + call.get("completion_tokens", 0) * price_per_1m[1]) / 1e6
            call["cost_source"] = "model price"


def case_record(result: Any, run_index: int, budget: int) -> dict[str, Any]:
    return {
        "id": result.case.id,
        "tier": result.case.tier,
        "title": result.case.title,
        "run": run_index,
        "passed": result.passed,
        "error": result.error,
        "duration_s": round(result.duration_s, 2),
        "failure_modes": result.failure_modes(),
        **_calls_summary(result.calls, budget),
        "turns": [
            {
                "index": t.index,
                "prompt": t.prompt,
                "passed": t.passed,
                "timed_out": t.timed_out,
                "approvals_denied": t.approvals_denied,
                "duration_s": round(t.duration_s, 2),
                "reply": t.reply[:600],
                "tool_schema_tokens_per_call": [c.get("tool_schema_tokens") for c in t.calls],
                **_calls_summary(t.calls, budget),
                "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in t.checks],
                "measured": t.measured,
                "exports": t.exports,
                "tool_events": t.tool_events,
                "calls": t.calls,
            }
            for t in result.turns
        ],
    }


def build_report(records: list[dict[str, Any]], meta: dict[str, Any], budget: int) -> dict[str, Any]:
    by_tier: dict[str, dict[str, int]] = {}
    for rec in records:
        tier = by_tier.setdefault(str(rec["tier"]), {"passed": 0, "total": 0})
        tier["total"] += 1
        tier["passed"] += int(rec["passed"])
    calls = [c for rec in records for t in rec["turns"] for c in t["calls"]]
    modes = Counter(_mode_family(m) for rec in records for m in rec["failure_modes"])
    return {
        "schema": 1,
        **meta,
        "budget_tool_schema_tokens": budget,
        "summary": {
            "case_runs": len(records),
            "passed": sum(r["passed"] for r in records),
            "by_tier": by_tier,
            **_calls_summary(calls, budget),
            "duration_s": round(sum(r["duration_s"] for r in records), 2),
        },
        "failure_modes": dict(modes.most_common()),
        "cases": records,
    }


def _mode_family(mode: str) -> str:
    """``turn 2: holes @ z=4.00: count`` -> ``holes: count`` (aggregated over turns and cases)."""
    text = re.sub(r"^turn \d+: ", "", mode)
    return re.sub(r" @ [xyz]=[-\d.]+", "", text)


def render_table(report: dict[str, Any]) -> str:
    rows = [
        "| Case | Tier | Run | Result | Turns | LLM calls | Max tool tokens | Over 2,000 | Prompt tok | Completion tok | Cost | Time | First failure |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rec in report["cases"]:
        cost = "?" if rec["cost_usd"] is None else f"${rec['cost_usd']:.4f}"
        first = (rec["failure_modes"] or [""])[0]
        rows.append(
            f"| {rec['id']} | {rec['tier']} | {rec['run']} | {'PASS' if rec['passed'] else 'FAIL'} | "
            f"{len(rec['turns'])} | {rec['llm_calls']} | {rec['max_tool_schema_tokens']} | {rec['calls_over_budget']} | "
            f"{rec['prompt_tokens']:,} | {rec['completion_tokens']:,} | {cost} | {rec['duration_s']:.0f} s | {first} |"
        )
    s = report["summary"]
    lines = [*rows, ""]
    tiers = ", ".join(f"tier {k}: {v['passed']}/{v['total']}" for k, v in sorted(s["by_tier"].items()))
    cost = "unknown" if s["cost_usd"] is None else f"${s['cost_usd']:.4f}"
    lines.append(f"**{s['passed']}/{s['case_runs']} case runs passed** ({tiers}). {s['llm_calls']} LLM calls, "
                 f"{s['calls_over_budget']} over the {report['budget_tool_schema_tokens']:,}-token budget "
                 f"(max {s['max_tool_schema_tokens']}), {s['prompt_tokens']:,} prompt + "
                 f"{s['completion_tokens']:,} completion tokens, cost {cost}, {s['duration_s']:.0f} s; "
                 f"{s.get('provider_retries', 0)} transient provider retries, "
                 f"{s.get('provider_transport_failures', 0)} calls lost to transport.")
    lines.append("")
    lines.append("Tool-schema tokens per LLM call, by user turn:")
    for rec in report["cases"]:
        for turn in rec["turns"]:
            lines.append(f"- {rec['id']} run {rec['run']} turn {turn['index']}: {turn['tool_schema_tokens_per_call']}")
    if report["failure_modes"]:
        lines.append("")
        lines.append("Failure modes (count over all case runs):")
        lines.extend(f"- {mode}: {count}" for mode, count in report["failure_modes"].items())
    return "\n".join(lines)


def report_path(report_dir: Path, started: dt.datetime, provider: str, model: str, engine: str = "mock") -> Path:
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", f"{provider}-{model}").strip("-")[:80]
    if engine != "mock":
        slug = f"{engine}_{slug}"
    return report_dir / f"live_{started.strftime('%Y%m%d-%H%M%S')}_{slug}.json"


def _git_sha() -> str | None:
    """HEAD's short SHA, with "+dirty" when tracked files differ from it.
    Read when the run starts: the code a run executes is what was checked
    out then (Phase 15's 12-case report named a commit made mid-run)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip()
        if not sha:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        return f"{sha}+dirty" if dirty else sha
    except (OSError, subprocess.TimeoutExpired):
        return None


# --- running ------------------------------------------------------------------------------


def _installer(settings: dict[str, Any], workspace: Path, engine: str = "mock") -> Any:
    """The live counterpart of eval_harness.install: same mock engine and
    environment, a real (recorded) model, pinned routing."""

    def install(patch: Any, setenv: Any, run_ref: list[Any]) -> None:
        import yaml

        import dana.core.model_provider as model_provider
        import dana.core.react_dispatch as rd
        import dana.core.routing_config as routing_config
        from eval_harness import install_mock_cad
        from live_harness import RecordingModel, use_engine

        model_provider.ensure_dotenv_loaded()  # keys only; the stub below keeps .env from reloading over our overrides
        # Also sets DANA_UNATTENDED: always-prompt tools (model-written FreeCAD
        # scripts, printer jobs) are left out of tools= and refused at
        # dispatch, never executed (react_dispatch.is_unattended).
        install_mock_cad(patch, setenv)
        use_engine(patch, engine)
        for key, value in settings["env"].items():
            setenv(key, value)
        path = workspace / "routing_config.live.yaml"
        path.write_text(yaml.safe_dump(settings["routing"], sort_keys=False), encoding="utf-8")
        patch(routing_config, "ROUTING_CONFIG_PATH", path)
        routing_config.load_routing_config(force_reload=True)
        real = rd.ModelProvider
        patch(rd, "ModelProvider", lambda **kwargs: RecordingModel(real(**kwargs), run_ref[0]))

    return install


def _freecadcmd(mode: str) -> str | None:
    if mode == "off":
        return None
    from dana.plugins.freecad.engine import detect_freecadcmd

    found = detect_freecadcmd()
    if mode == "on" and not found:
        raise ConfigError("--freecad-readback on, but FreeCADCmd was not found")
    return found


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from live_cases import CASES

    if args.list:
        for case in CASES:
            print(f"{case.id:28} tier {case.tier}  {len(case.turns)} turn(s)  {case.title}")
        return 0
    logging.disable(logging.WARNING)
    try:
        cases = select_cases(CASES, ids=args.case, tiers=args.tier, everything=args.all)
        from dana.core.routing_config import load_routing_config

        settings = provider_settings(args, load_routing_config())
        freecadcmd = _freecadcmd("on" if args.engine == "freecad" else args.freecad_readback)
        if settings["key_env"]:
            from dana.core.model_provider import ensure_dotenv_loaded

            ensure_dotenv_loaded()
            if not (os.environ.get(settings["key_env"]) or "").strip():
                raise ConfigError(f"{settings['key_env']} is not set (in the environment or .env)")
    except ConfigError as exc:
        print(f"live_check: {exc}", file=sys.stderr)
        return 2

    import dana.api.server as server
    from dana.core import react_dispatch as rd
    from eval_harness import standalone_environment
    from live_harness import run_case
    from workspace_isolation import snapshot_real_workspace, workspace_changes

    budget = rd._TOOL_TOKEN_BUDGET
    started = dt.datetime.now()
    sha_at_start = _git_sha()
    print(f"live_check: {len(cases)} case(s) x {args.repeat} on {settings['provider']}:{settings['model']}"
          f" engine={args.engine}{' (FreeCAD STEP read-back on)' if freecadcmd else ''}", flush=True)
    before = snapshot_real_workspace()
    workspace = Path(tempfile.mkdtemp(prefix="dana-live-"))
    records: list[dict[str, Any]] = []
    try:
        with standalone_environment(workspace, installer=_installer(settings, workspace, args.engine)) as run_ref:
            for case in cases:
                for run_index in range(1, args.repeat + 1):
                    print(f"  {case.id} (run {run_index}) ...", end=" ", flush=True)
                    result = run_case(case, run_ref, turn_timeout_s=args.turn_timeout, freecadcmd=freecadcmd,
                                      engine=args.engine)
                    price_calls(result.calls, settings["price_per_1m"])
                    records.append(case_record(result, run_index, budget))
                    print(f"{'PASS' if result.passed else 'FAIL'} in {result.duration_s:.0f} s", flush=True)
    finally:
        if args.keep_artifacts:
            print(f"live_check: artifacts kept in {workspace}")
        else:
            shutil.rmtree(workspace, ignore_errors=True)

    meta = {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": sha_at_start,
        "provider": settings["provider"],
        "model": settings["model"],
        "base_url": settings["base_url"],
        "engine": "mock (trimesh + manifold3d)" if args.engine == "mock" else "freecad (headless FreeCADCmd, OpenCASCADE B-rep)",
        "settings": {"repeat": args.repeat, "engine": args.engine, "turn_timeout_s": args.turn_timeout,
                     "freecad_readback": bool(freecadcmd),
                     "max_react_iterations": server._MAX_REACT_ITERATIONS, "num_ctx": args.num_ctx
                     if settings["provider"] == "local" else None},
    }
    sha_at_end = _git_sha()
    if sha_at_end != sha_at_start:
        meta["git_sha_at_end"] = sha_at_end  # HEAD moved while the run was going
    report = build_report(records, meta, budget)
    leaked = workspace_changes(before, snapshot_real_workspace())
    report["real_workspace_changes"] = leaked[:20]
    out = report_path(args.report_dir, started, settings["provider"], settings["model"], args.engine)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print()
    print(render_table(report))
    if leaked:
        print("\nThe run changed the real workspace:", *leaked[:20], sep="\n  ")
    print(f"\nReport: {out}")
    return 0 if report["summary"]["passed"] == len(records) and not leaked else 1


if __name__ == "__main__":
    raise SystemExit(main())
