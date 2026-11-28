"""Calibrate the DFM gate on the 12 live-benchmark reference parts (Phase 18).

Each case's scripted reference solution (tests/evals/live_cases.py) is
played through the real ``/ws/chat`` loop on real headless FreeCAD (or the
mock with ``--engine mock``); the part's STL export carries the DFM report
(dana/plugins/manufacturing/dfm.py), which this script tabulates:

    Part | B-rep valid | Min wall mm | Overhang % | Bed fit | DFM | Slicer

The reference parts are correct by construction (every benchmark check
passes on them), so the table shows what the gate's thresholds (1.2 mm
wall, 2 % overhang, 220 x 220 x 250 mm) say about known-good parts. With
PrusaSlicer, OrcaSlicer or CuraEngine on PATH (or ``DANA_SLICER_PATH``),
each export is also sliced for real and the table compares the slicer's
verdict with the DFM status. Without one, the slicer column reads
``skipped_not_installed`` and the script prints the re-run command.

Usage::

    python scripts/calibrate_dfm.py [--engine freecad|mock] [--case ID ...] [--json out.json]

Free and offline: no model is called. Each case costs one FreeCADCmd run
per CAD call (about 1-3 minutes for all 12 on a desktop).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tests" / "evals")]
os.environ.setdefault("DANA_HEADLESS", "true")

RERUN = "python scripts/calibrate_dfm.py"
INSTALL_HINT = ("Install PrusaSlicer (Windows: winget install Prusa3D.PrusaSlicer; or set DANA_SLICER_PATH to "
                "prusa-slicer-console), then re-run: " + RERUN)


def calibration_row(case_id: str, title: str, result: Any) -> dict[str, Any]:
    """One table row from a reference run: the last turn's export DFM and
    B-rep facts."""
    last = result.turns[-1] if result.turns else None
    dfm = ((last.exports if last else {}) or {}).get("dfm") or {}
    brep = ((last.measured if last else {}) or {}).get("brep") or {}
    brep_valid = (all(bool(b.get("valid")) and bool(b.get("closed")) for b in brep.values()) if brep else None)
    slicer = dfm.get("slicer_check")
    return {
        "case": case_id,
        "title": title,
        "reference_passed": bool(result.passed),
        "brep_valid": brep_valid,
        "min_wall_mm": dfm.get("min_wall_mm"),
        "overhang_pct": round(100 * float(dfm.get("overhang_ratio") or 0.0), 2) if dfm else None,
        "fit": dfm.get("fit"),
        "dfm_status": dfm.get("status") or "missing",
        "warnings": dfm.get("warnings") or [],
        "failures": dfm.get("failures") or [],
        "slicer": slicer if isinstance(slicer, str) else (slicer or {}).get("status"),
        "slicer_detail": None if isinstance(slicer, str) else slicer,
        "seconds": round(float(result.duration_s), 1),
    }


def render(rows: list[dict[str, Any]]) -> str:
    def cell(value: Any, fmt: str = "{}") -> str:
        return "-" if value is None else fmt.format(value)

    lines = [
        "| Part | Ref. passes | B-rep valid | Min wall mm | Overhang % | Bed fit | DFM | Slicer | Est. time | Filament g |"
        " Slicer stability issues |",
        "|---|---|---|---:|---:|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        valid = "-" if r["brep_valid"] is None else ("yes" if r["brep_valid"] else "NO")
        detail = r.get("slicer_detail") or {}
        minutes = detail.get("print_time_s")
        est = "-" if minutes is None else f"{int(minutes // 60)}m {int(minutes % 60):02d}s"
        grams = detail.get("filament_g")
        issues = ", ".join(detail.get("stability_issues") or []) or ("none" if detail else "-")
        lines.append(
            f"| {r['case']} | {'yes' if r['reference_passed'] else 'NO'} | {valid} | {cell(r['min_wall_mm'], '{:g}')} | "
            f"{cell(r['overhang_pct'], '{:.1f}')} | {cell(r['fit'])} | {r['dfm_status']} | {cell(r['slicer'])} | "
            f"{est} | {cell(grams, '{:g}')} | {issues} |"
        )
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["dfm_status"]] = counts.get(r["dfm_status"], 0) + 1
    lines += ["", f"DFM over {len(rows)} reference parts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    for r in rows:
        for finding in r["failures"] + r["warnings"]:
            lines.append(f"- {r['case']}: {finding}")
    sliced = [r for r in rows if r["slicer"] in ("ok", "failed")]
    if sliced:
        agree = sum(1 for r in sliced if (r["slicer"] == "ok") == (r["dfm_status"] != "fail"))
        lines.append(f"Slicer vs DFM: {agree}/{len(sliced)} agree (slicer ok <-> DFM not fail).")
        overhang_flag = [r for r in sliced if r["overhang_pct"] is not None and r["overhang_pct"] > 2.0]
        unstable = [r for r in sliced if (r.get("slicer_detail") or {}).get("stability_issues")]
        both = {r["case"] for r in overhang_flag} & {r["case"] for r in unstable}
        lines.append(
            f"Overhang: DFM > 2 % on {sorted(r['case'] for r in overhang_flag)}; the slicer reported stability "
            f"issues on {sorted(r['case'] for r in unstable)}; both on {sorted(both)}."
        )
    else:
        lines.append(f"Slicer: skipped_not_installed. {INSTALL_HINT}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", choices=("freecad", "mock"), default="freecad")
    parser.add_argument("--case", action="append", default=[], metavar="ID", help="only these cases (repeatable)")
    parser.add_argument("--json", type=Path, help="also write the rows here")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.disable(logging.WARNING)

    from eval_harness import ScriptedModel, install_mock_cad, standalone_environment
    from live_cases import CASES
    from live_harness import run_case, use_engine
    from workspace_isolation import snapshot_real_workspace, workspace_changes

    import dana.core.react_dispatch as rd
    from dana.plugins.freecad.engine import detect_freecadcmd

    freecadcmd = detect_freecadcmd() if args.engine == "freecad" else None
    if args.engine == "freecad" and not freecadcmd:
        print("calibrate_dfm: FreeCADCmd not found; use --engine mock or install FreeCAD", file=sys.stderr)
        return 2
    cases = [c for c in CASES if not args.case or c.id in args.case]

    def installer(patch: Any, setenv: Any, run_ref: list[Any]) -> None:
        install_mock_cad(patch, setenv)
        use_engine(patch, args.engine)
        patch(rd, "ModelProvider", lambda **_k: run_ref[0].model)

    before = snapshot_real_workspace()
    workspace = Path(tempfile.mkdtemp(prefix="dana-dfm-cal-"))
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        with standalone_environment(workspace, installer=installer) as run_ref:
            for case in cases:
                print(f"  {case.id} ...", end=" ", flush=True)
                result = run_case(case, run_ref, ScriptedModel, freecadcmd=freecadcmd, engine=args.engine)
                row = calibration_row(case.id, case.title, result)
                rows.append(row)
                print(f"{row['dfm_status']} in {row['seconds']:.0f} s", flush=True)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    print()
    print(render(rows))
    print(f"\n{len(rows)} parts on {args.engine} in {time.perf_counter() - started:.0f} s.")
    leaked = workspace_changes(before, snapshot_real_workspace())
    if leaked:
        print("The run changed the real workspace:", *leaked[:20], sep="\n  ")
    if args.json:
        args.json.write_text(json.dumps({"engine": args.engine, "rows": rows}, indent=2, default=str), encoding="utf-8")
    return 0 if all(r["reference_passed"] for r in rows) and not leaked else 1


if __name__ == "__main__":
    raise SystemExit(main())
