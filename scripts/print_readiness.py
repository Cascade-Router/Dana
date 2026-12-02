"""Print readiness from the command line, no LLM: profiles, per-part checks,
printer recommendations.

    .venv/Scripts/python scripts/print_readiness.py profiles
    .venv/Scripts/python scripts/print_readiness.py check part.stl [more.stl] --printer prusa_mk4s --material pla
    .venv/Scripts/python scripts/print_readiness.py recommend part.stl --material abs --max-time 110

``--mode`` is auto (a verified slicer when one has profiles for the printer,
else analytical), slicer, or analytical. ``--json`` prints the raw reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dana.plugins.manufacturing import profiles as P  # noqa: E402
from dana.plugins.manufacturing.readiness import evaluate_readiness  # noqa: E402
from dana.plugins.manufacturing.slicer_backends import estimate  # noqa: E402


def cmd_profiles(_: argparse.Namespace) -> int:
    print("Printers:")
    for p in P.all_printers().values():
        ux, uy = p.usable_bed_xy()
        print(f"  {p.id:20s} {p.display_name:32s} {p.manufacturer:20s} bed {p.bed_x_mm:g}x{p.bed_y_mm:g}x{p.max_z_mm:g} "
              f"(usable {ux:g}x{uy:g}) {p.kinematics}, {'enclosed' if p.enclosed else 'open'}, "
              f"{'heated' if p.heated_bed else 'cold'} bed, {p.gcode_dialect} G-code, "
              f"{p.max_volumetric_flow_mm3_s:g} mm3/s")
    print("Materials:")
    for m in P.all_materials().values():
        print(f"  {m.id:6s} {m.display_name:8s} {m.density_g_cm3:g} g/cm3, warp {m.warp_risk}, "
              f"{'needs enclosure' if m.requires_enclosure else 'open ok'}, ${m.cost_per_kg_usd:g}/kg, "
              f"{m.nozzle_temp_c}/{m.bed_temp_c} C")
    errors = P.load_custom_profiles()["errors"]
    for error in errors:
        print(f"  skipped custom profile: {error}", file=sys.stderr)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    printer, material = P.get_printer(args.printer), P.get_material(args.material)
    worst = 0
    for path in args.paths:
        r = evaluate_readiness(Path(path), printer, material, args.layer, estimate_mode=args.mode)
        if args.json:
            print(json.dumps(r.to_dict(), indent=2))
            continue
        fit = "fits" + (" (turned 90°)" if r.rotated_90 else "") if r.fits_bed else "DOES NOT FIT"
        print(f"{Path(path).name}: {r.status.upper()} on {printer.display_name} in {material.display_name} "
              f"@ {r.layer_height_mm:g} mm")
        print(f"  bed       {fit}, margin x {r.bed_margin_mm['x']:g} / y {r.bed_margin_mm['y']:g} / z {r.bed_margin_mm['z']:g} mm")
        basis = r.estimate_details.get("printer_settings_id") or (
            f"{r.estimate_details.get('effective_flow_mm3_s')} mm3/s, {r.estimate_details.get('layers')} layers")
        print(f"  time      {r.print_time_label} ({r.estimate_source}, {r.backend_name}: {basis})")
        print(f"  filament  {r.filament_grams:g} g, {r.filament_meters:g} m, ~${r.estimated_material_cost_usd:.2f}")
        print(f"  supports  {'NEEDED: ' if r.supports['needed'] else 'none: '}{r.supports['reason']}")
        print(f"  brim      {str(r.brim['width_mm']) + ' mm: ' if r.brim['recommended'] else 'none: '}{r.brim['reason']}")
        if r.orientation_hint:
            print(f"  orient    {r.orientation_hint}")
        for line in r.warnings + r.estimate_notes:
            print(f"  note      {line}")
        worst = max(worst, {"ready": 0, "needs_attention": 1, "not_printable": 2}[r.status])
    return worst


def cmd_recommend(args: argparse.Namespace) -> int:
    import trimesh

    mesh = trimesh.load(args.path, force="mesh")
    material = P.get_material(args.material)
    times = {}
    for printer in P.all_printers().values():
        est = estimate(Path(args.path), printer, material, P.quality_for_layer(args.layer), mode="analytical")
        times[printer.id] = est.print_time_min
    ranked = P.recommend_printers(list(mesh.extents), args.material, args.max_time, print_time_min=times)
    if args.json:
        print(json.dumps(ranked, indent=2))
        return 0
    for r in ranked:
        print(f"{r['status'].upper():6s} {r['display_name']:32s} {'; '.join(r['reasons'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("profiles", help="list printer and material profiles").set_defaults(func=cmd_profiles)
    check = sub.add_parser("check", help="print-readiness report per part")
    check.add_argument("paths", nargs="+")
    check.add_argument("--printer", default="prusa_mk4s")
    check.add_argument("--material", default="pla")
    check.add_argument("--layer", type=float, default=P.DEFAULT_LAYER_HEIGHT_MM)
    check.add_argument("--mode", choices=["auto", "slicer", "analytical"], default="auto")
    check.add_argument("--json", action="store_true")
    check.set_defaults(func=cmd_check)
    rec = sub.add_parser("recommend", help="rank printers for one part")
    rec.add_argument("path")
    rec.add_argument("--material", default="pla")
    rec.add_argument("--layer", type=float, default=P.DEFAULT_LAYER_HEIGHT_MM)
    rec.add_argument("--max-time", type=float, default=None, help="per-job cap in minutes")
    rec.add_argument("--json", action="store_true")
    rec.set_defaults(func=cmd_recommend)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
