"""Starter Sketch-to-CAD eval: image -> Sketch Constraint Graph -> resolver
-> CAD -> DFM gate, on three committed sketches (Phase 18).

For each of ``tests/fixtures/sketches/*.png`` (drawn by
scripts/make_sketch_fixtures.py; ground truth in ``expected.json``):

1. **Read.** ``--live`` sends the PNG to the configured vision model through
   ``analyze_reference_design`` (local Ollama vision first, then the cloud
   vision fallback). Without ``--live`` the ground-truth graph stands in for
   the VLM, which tests everything after the read.
2. **Score the read** against the ground-truth graph: base kind, feature
   kinds and patterns, and each callout's parsed value (``parse_callout``).
3. **Build** with ``build_part_from_sketch`` (the deterministic resolver's
   calls) on real FreeCAD (``--engine freecad``) or the mock.
4. **Check** the exported STL's extents and volume against the expected
   part, and record the DFM gate's verdict.

    python scripts/sketch_eval.py [--live [--local-only] [--vision-model NAME]] [--engine mock|freecad] [--json out.json]

Offline (the default) is free and deterministic; ``--live`` needs a vision
model and never runs in CI. If no vision model answers, the read is
reported as ``skipped_no_vlm`` and the script still exits 0.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests" / "evals")]
os.environ.setdefault("DANA_HEADLESS", "true")
FIXTURES = ROOT / "tests" / "fixtures" / "sketches"
VOLUME_REL_TOL = 0.01  # an STL tessellates the holes; the B-rep volume is exact


def score_graph(read: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, Any]:
    """How much of the ground-truth graph the read got right: the base
    kind, the features (kind, pattern, count), and every callout whose
    parsed value matches the truth's at the same target."""
    from dana.plugins.vision.sketch_constraints import parse_callout

    if not isinstance(read, dict):
        return {"base_kind": False, "features": 0, "features_total": len(truth["features"]), "callouts": 0,
                "callouts_total": len(truth["callouts"]), "score": 0.0}

    def feature_key(f: dict[str, Any]) -> tuple[Any, ...]:
        return (f.get("kind"), f.get("pattern") or "single", f.get("count"))

    read_features = [feature_key(f) for f in read.get("features") or [] if isinstance(f, dict)]
    features = sum(1 for f in truth["features"] if feature_key(f) in read_features)

    def value(text: Any) -> tuple[Any, ...] | None:
        parsed = parse_callout(str(text or ""))
        return None if parsed is None else (parsed["count"], parsed["symbol"], parsed["number"])

    read_callouts = {str(c.get("target")): value(c.get("text")) for c in read.get("callouts") or [] if isinstance(c, dict)}
    callouts = sum(1 for c in truth["callouts"] if read_callouts.get(c["target"]) == value(c["text"]))
    base_kind = (read.get("base") or {}).get("kind") == truth["base"]["kind"]
    total = 1 + len(truth["features"]) + len(truth["callouts"])
    return {
        "base_kind": base_kind,
        "features": features,
        "features_total": len(truth["features"]),
        "callouts": callouts,
        "callouts_total": len(truth["callouts"]),
        "score": round((int(base_kind) + features + callouts) / total, 3),
    }


def evaluate(name: str, expected: dict[str, Any], cad: Any, *, live: bool) -> dict[str, Any]:
    """One sketch through read -> score -> build -> export -> DFM."""
    import trimesh

    import dana.core.react_dispatch as rd
    import dana.plugins.os.file_system as file_system
    from dana.plugins.freecad.call_log import CadCallLog
    from dana.session_context import set_session_id
    from dana.tools.schema import ToolCall

    sid = f"sketch-eval-{name}-{uuid.uuid4().hex[:6]}"
    set_session_id(sid)
    row: dict[str, Any] = {"sketch": name, "title": expected["title"], "read": "ground_truth"}
    graph: dict[str, Any] | None = expected["graph"]
    if live:
        from dana.plugins.vision.image_analysis import analyze_reference_design

        sandbox = Path(file_system._SANDBOX_ROOT)
        sandbox.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FIXTURES / f"{name}.png", sandbox / f"{name}.png")
        read = analyze_reference_design([f"{name}.png"])
        graph = read.get("sketch") if isinstance(read.get("sketch"), dict) else None
        error = None if graph else str(read.get("error") or read.get("reason") or "no graph")
        # A graph the schema refused is a real (failed) read; only no answer at all is a skip.
        row["read"] = "vlm" if graph else ("vlm_graph_rejected" if "rejected" in (error or "") else "skipped_no_vlm")
        row["read_error"] = error[:300] if error else None
        if graph is None:
            row["score"] = score_graph(None, expected["graph"])
            return row
    row["score"] = score_graph(graph, expected["graph"])
    row["graph"] = graph  # what was read, for the --json report (RC3)
    rd._SKETCH_GRAPH_REGISTRY[sid] = graph
    log = CadCallLog()
    built = rd.dispatch_tool_call(ToolCall(rd.SKETCH_BUILD_TOOL_ID, {}), cad, None, call_log=log)
    row["built"] = bool(built.ok)
    if not built.ok:
        row["build_error"] = str(built.message)[:300]
        return row
    part = built.payload["name"]
    source = rd._object_registry().get(part)
    export = cad.export_model([source], "stl", f"sketch_eval_{name}", target_objects=[part])
    if not export.get("ok"):
        row["export_error"] = str(export.get("error"))[:300]
        return row
    mesh = trimesh.load(export["path"], force="mesh")
    extents = sorted(round(float(v), 3) for v in mesh.extents)
    volume = abs(float(mesh.volume))
    row["extents"] = extents
    row["extents_ok"] = all(math.isclose(a, b, abs_tol=0.05) for a, b in zip(extents, sorted(expected["extents"]), strict=True))
    row["volume"] = round(volume, 2)
    row["volume_err_pct"] = round(100 * (volume - expected["volume"]) / expected["volume"], 3)
    row["volume_ok"] = abs(row["volume_err_pct"]) <= 100 * VOLUME_REL_TOL
    dfm = export.get("dfm") or {}
    row["dfm"] = dfm.get("status") or "missing"
    row["dfm_summary"] = dfm.get("summary")
    return row


def passed(row: dict[str, Any]) -> bool:
    return bool(row.get("built") and row.get("extents_ok") and row.get("volume_ok") and row.get("dfm") in ("pass", "warn"))


def render(rows: list[dict[str, Any]]) -> str:
    lines = ["| Sketch | Read | Graph score | Built | Extents | Volume err % | DFM | Result |",
             "|---|---|---:|---|---|---:|---|---|"]
    for r in rows:
        s = r["score"]
        graph = f"{s['score']:.2f} ({int(s['base_kind'])}+{s['features']}/{s['features_total']}+{s['callouts']}/{s['callouts_total']})"
        lines.append(
            f"| {r['sketch']} | {r['read']} | {graph} | {'yes' if r.get('built') else 'no'} | "
            f"{'ok' if r.get('extents_ok') else r.get('extents', '-')} | {r.get('volume_err_pct', '-')} | "
            f"{r.get('dfm', '-')} | {'PASS' if passed(r) else 'FAIL'} |"
        )
    lines.append("")
    lines.append(f"{sum(passed(r) for r in rows)}/{len(rows)} sketches built to the expected part.")
    for r in rows:
        for key in ("read_error", "build_error", "export_error"):
            if r.get(key):
                lines.append(f"- {r['sketch']} {key}: {r[key]}")
    return "\n".join(lines)


def run(*, live: bool, engine: str) -> list[dict[str, Any]]:
    from eval_harness import install_mock_cad, standalone_environment
    from live_harness import use_engine

    import dana.core.react_dispatch as rd

    expected = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))

    def installer(patch: Any, setenv: Any, _run_ref: list[Any]) -> None:
        install_mock_cad(patch, setenv)
        use_engine(patch, engine)
        patch(rd, "_get_has_plan", lambda *_a, **_k: True)  # no planner in this eval: the build is the task

    if engine == "freecad":
        from dana.platform.win32 import RealFreeCADEngine

        cad: Any = RealFreeCADEngine()
    else:
        from dana.platform.mock import MockFreeCADEngine

        cad = MockFreeCADEngine()
    workspace = Path(tempfile.mkdtemp(prefix="dana-sketch-eval-"))
    try:
        with standalone_environment(workspace, installer=installer):
            return [evaluate(name, exp, cad, live=live) for name, exp in expected.items()]
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="read each sketch with the configured vision model")
    parser.add_argument("--local-only", action="store_true",
                        help="with --live: read with the local Ollama vision model only, never a cloud provider ($0)")
    parser.add_argument("--vision-model", help="with --live: the local Ollama vision model, e.g. qwen2.5vl:latest")
    parser.add_argument("--engine", choices=("mock", "freecad"), default="mock")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.disable(logging.WARNING)
    if args.live:
        from dana.core import model_provider
        from dana.plugins.vision import image_analysis

        model_provider.ensure_dotenv_loaded()
        # .env loads with override=True, so these are pinned in code, after it:
        # --local-only can never reach a paid cloud vision model.
        if args.local_only:
            image_analysis._candidate_providers = lambda: ["ollama"]
        if args.vision_model:
            model_provider.local_vision_model_name = lambda: args.vision_model
    rows = run(live=args.live, engine=args.engine)
    print(render(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    if args.live and all(r["read"] == "skipped_no_vlm" for r in rows):
        return 0  # nothing to measure without a vision model; never a CI failure
    return 0 if all(passed(r) for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
