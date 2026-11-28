"""Deterministic DFM / printability gate for an exported part (Phase 17).

``dfm_report`` inspects an exported mesh (STL, 3MF, OBJ or GLB; the engine
writes a temporary STL beside a STEP export) and, when the engine read
them, the B-rep facts of the solids that went into it. It returns one
JSON-safe report: ``status`` is ``"fail"`` when the part cannot be printed
as one piece, ``"warn"`` when it can but a heuristic flags a risk, and
``"pass"`` otherwise. No model is involved and nothing is estimated by an
LLM.

Checks:

* **Integrity (fail):** each B-rep solid ``isValid()`` and ``isClosed()``;
  exactly one B-rep solid; the mesh watertight with consistent winding and
  positive volume; exactly one connected mesh body.
* **Degenerate facets (warn):** zero-area triangles.
* **Build volume (warn):** the bounding box against ``build_volume_mm``
  (default 220 x 220 x 250, or ``DANA_PRINTER_BED_MM``); a part that only
  fits turned 90 degrees about Z is noted, not warned.
* **Thin walls (warn):** from each sampled facet, a ray goes inward along
  the reversed normal to the next surface. That distance is the local wall
  thickness. The minimum below ``min_wall_mm`` (default 1.2 mm, a 0.4 mm
  nozzle's three perimeters) is reported with where it is.
* **Overhangs (warn):** the share of the surface area that faces down
  steeper than ``max_overhang_deg`` from vertical and is not on the bed
  (``printability.find_overhangs``), warned above ``overhang_warn_ratio``
  (default 2 %, so a bridged horizontal hole alone does not warn).
* **Slicer dry run (fail if it runs and fails):** with ``prusa-slicer``,
  ``orca-slicer`` or ``CuraEngine`` on PATH (or ``DANA_SLICER_PATH``), the
  mesh is sliced into a temporary G-code file and the slicer's own print
  time and filament grams are read back. Without one,
  ``"slicer_check": "skipped_not_installed"``. ``DANA_DFM_SLICER=0`` turns
  the dry run off.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_BUILD_VOLUME_MM = (220.0, 220.0, 250.0)
DEFAULT_MIN_WALL_MM = 1.2
DEFAULT_MAX_OVERHANG_DEG = 45.0
DEFAULT_OVERHANG_WARN_RATIO = 0.02
# Facets sampled for the wall-thickness rays; every facet below this.
MAX_THICKNESS_SAMPLES = 2000
# Work bound for the rays (Phase 18): each ray is tested against every
# facet, about 1e7 ray-facet tests a second in numpy here, so a dense
# filleted mesh at 2,000 rays could stall an export for a minute. The rays
# shrink to fit MAX_RAY_FACET_TESTS (about 2 s), down to MIN_THICKNESS_SAMPLES;
# a mesh denser than that is not ray-cast at all ("skipped_dense_mesh"):
# testing fewer facets would let rays miss the far wall and overstate the
# thickness, the unsafe direction.
MAX_RAY_FACET_TESTS = 20_000_000
MIN_THICKNESS_SAMPLES = 200
# Rays start this far inside the surface so they don't hit their own facet.
_RAY_EPS_MM = 1e-4
_DEGENERATE_AREA_MM2 = 1e-9
SLICER_DRY_RUN_TIMEOUT_S = 180.0
SLICER_SKIPPED = "skipped_not_installed"
_SLICERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("prusa", ("prusa-slicer-console", "prusa-slicer", "PrusaSlicer")),
    ("orca", ("orca-slicer", "OrcaSlicer")),
    ("cura", ("CuraEngine",)),
)


def configured_build_volume() -> tuple[float, float, float]:
    """``DANA_PRINTER_BED_MM`` ("x,y,z") when set, else 220 x 220 x 250."""
    raw = (os.environ.get("DANA_PRINTER_BED_MM") or "").strip()
    if raw:
        try:
            x, y, z = (float(v) for v in raw.split(","))
            if min(x, y, z) > 0:
                return (x, y, z)
        except ValueError:
            pass
    return DEFAULT_BUILD_VOLUME_MM


# --- geometry ---------------------------------------------------------------------


def _load_mesh(source: Any) -> Any:
    import trimesh

    if isinstance(source, trimesh.Trimesh):
        return source
    return trimesh.load(str(source), force="mesh")


def thickness_samples(facets: int, *, max_samples: int = MAX_THICKNESS_SAMPLES,
                      max_tests: int = MAX_RAY_FACET_TESTS) -> int:
    """How many rays a mesh of ``facets`` gets: every facet up to
    ``max_samples``, fewer as the mesh grows so rays x facets stays within
    ``max_tests``; 0 (skip) when even MIN_THICKNESS_SAMPLES would not fit."""
    if facets <= 0:
        return 0
    fit = max_tests // facets
    if fit < MIN_THICKNESS_SAMPLES:
        return 0
    return min(facets, max_samples, fit)


def wall_thickness(mesh: Any, *, max_samples: int = MAX_THICKNESS_SAMPLES,
                   max_tests: int = MAX_RAY_FACET_TESTS) -> dict[str, Any]:
    """Local wall thickness from inward rays: ``min_mm`` and where, plus
    each sampled facet's thickness and area for the thin-area share. A
    facet whose ray hits nothing (an open mesh) is skipped. The work is
    bounded by ``max_tests`` ray-facet tests (``thickness_samples``)."""
    import numpy as np

    triangles = np.asarray(mesh.triangles, dtype=float)
    normals = np.asarray(mesh.face_normals, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    count = len(triangles)
    if count == 0:
        return {"min_mm": None, "at": None, "samples": 0, "thickness": [], "areas": []}
    max_samples = thickness_samples(count, max_samples=max_samples, max_tests=max_tests)
    if max_samples == 0:
        return {"min_mm": None, "at": None, "samples": 0, "thickness": [], "areas": [],
                "skipped": "skipped_dense_mesh", "facets": count}
    picks = np.arange(count) if count <= max_samples else np.unique(
        np.linspace(0, count - 1, max_samples).round().astype(int)
    )
    origins = triangles[picks].mean(axis=1) - normals[picks] * _RAY_EPS_MM
    directions = -normals[picks]

    v0 = triangles[:, 0]
    e1 = triangles[:, 1] - v0
    e2 = triangles[:, 2] - v0
    hits = np.full(len(picks), np.inf)
    chunk = max(1, int(500_000 // max(count, 1)))
    for start in range(0, len(picks), chunk):
        o = origins[start:start + chunk, None, :]
        d = directions[start:start + chunk, None, :]
        p = np.cross(d, e2[None, :, :])
        det = np.einsum("rtk,tk->rt", p, e1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - v0[None, :, :]
        u = np.einsum("rtk,rtk->rt", s, p) * inv
        q = np.cross(s, e1[None, :, :])
        v = np.einsum("rk,rtk->rt", d[:, 0, :], q) * inv
        t = np.einsum("tk,rtk->rt", e2, q) * inv
        valid = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
        t = np.where(valid, t, np.inf)
        hits[start:start + chunk] = t.min(axis=1)
    found = np.isfinite(hits)
    thickness = hits + _RAY_EPS_MM
    if not found.any():
        return {"min_mm": None, "at": None, "samples": 0, "thickness": [], "areas": []}
    idx = int(np.argmin(np.where(found, thickness, np.inf)))
    at = triangles[picks[idx]].mean(axis=0)
    return {
        "min_mm": round(float(thickness[idx]), 3),
        "at": [round(float(c), 3) for c in at],
        "samples": int(found.sum()),
        "thickness": thickness[found].tolist(),
        "areas": areas[picks][found].tolist(),
    }


def _overhangs(mesh: Any, max_overhang_deg: float) -> dict[str, Any]:
    import numpy as np

    from dana.plugins.freecad.printability import Facet, find_overhangs

    triangles = np.asarray(mesh.triangles, dtype=float)
    normals = np.asarray(mesh.face_normals, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    z_lo = triangles[:, :, 2].min(axis=1)
    z_hi = triangles[:, :, 2].max(axis=1)
    facets = (Facet(float(n[2]), float(a), float(lo), float(hi)) for n, a, lo, hi in zip(normals, areas, z_lo, z_hi, strict=True))
    found = find_overhangs(facets, bed_z=float(mesh.bounds[0][2]), max_overhang_deg=max_overhang_deg)
    total = float(areas.sum())
    found["ratio"] = round(found["area_mm2"] / total, 4) if total > 0 else 0.0
    return found


# --- slicer dry run --------------------------------------------------------------


def find_dfm_slicer() -> tuple[str, str] | None:
    """``(kind, executable)`` for the first slicer found, or None."""
    override = (os.environ.get("DANA_SLICER_PATH") or "").strip()
    if override:
        lowered = Path(override).name.lower()
        kind = "orca" if "orca" in lowered else "cura" if "cura" in lowered else "prusa"
        return (kind, override)
    for kind, names in _SLICERS:
        for name in names:
            found = shutil.which(name)
            if found:
                return (kind, found)
    from dana.plugins.hardware.slicer import windows_prusa_installs

    installs = windows_prusa_installs()  # not on PATH: a per-user or Program Files install
    return ("prusa", str(installs[0])) if installs else None


_TIME_RES = (
    re.compile(r";\s*estimated printing time(?: \(normal mode\))?\s*[=:]\s*(.+)", re.IGNORECASE),
    re.compile(r";\s*TIME:\s*([0-9.]+)", re.IGNORECASE),
)
# RC1: PrusaSlicer 2.9.7 writes "; total filament used [g] = 12.34" (the
# older "; filament used [g]" too), and Orca "; total filament weight [g]".
# Without a filament profile the density is 0, so grams read 0.00; the
# volume ("; filament used [cm3] = 5.32") is then the real figure.
_GRAMS_RES = (
    re.compile(r";\s*(?:total )?filament used \[g\]\s*[=:]\s*([0-9.]+)", re.IGNORECASE),
    re.compile(r";\s*total filament weight \[g\]\s*[=:]\s*([0-9.]+)", re.IGNORECASE),
)
_CM3_RE = re.compile(r";\s*(?:total )?filament used \[cm3\]\s*[=:]\s*([0-9.]+)", re.IGNORECASE)
# PLA, the gram estimate when the slicer had no density; DANA_FILAMENT_DENSITY overrides.
DEFAULT_FILAMENT_DENSITY_G_CM3 = 1.24


def _duration_s(text: str) -> float | None:
    text = text.strip()
    if re.fullmatch(r"[0-9.]+", text):
        return float(text)
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    parts = re.findall(r"([0-9.]+)\s*([dhms])", text)
    return float(sum(float(n) * units[u] for n, u in parts)) if parts else None


def _filament_density() -> float:
    try:
        value = float(os.environ.get("DANA_FILAMENT_DENSITY") or DEFAULT_FILAMENT_DENSITY_G_CM3)
    except ValueError:
        return DEFAULT_FILAMENT_DENSITY_G_CM3
    return value if value > 0 else DEFAULT_FILAMENT_DENSITY_G_CM3


def parse_gcode_estimates(gcode: str) -> dict[str, Any]:
    """The print time (s) and filament (g, and cm3 when given) a slicer wrote
    into its G-code. Grams the slicer reported as 0 (no filament density in
    its config) are computed from the volume at DANA_FILAMENT_DENSITY (PLA
    1.24 g/cm3 by default), and ``filament_g_source`` says which."""
    time_s = grams = cm3 = None
    source = None
    for regex in _TIME_RES:
        m = regex.search(gcode)
        if m and (time_s := _duration_s(m.group(1))) is not None:
            break
    for regex in _GRAMS_RES:
        m = regex.search(gcode)
        if m:
            grams = float(m.group(1))
            source = "slicer"
            break
    m = _CM3_RE.search(gcode)
    if m:
        cm3 = float(m.group(1))
    if (grams is None or grams <= 0) and cm3:
        density = _filament_density()
        grams, source = round(cm3 * density, 2), f"{cm3:g} cm3 x {density:g} g/cm3"
    out: dict[str, Any] = {"print_time_s": time_s, "filament_g": grams}
    if cm3 is not None:
        out["filament_cm3"] = cm3
    if source:
        out["filament_g_source"] = source
    return out


_STABILITY_RE = re.compile(r"Detected print stability issues:(.*?)(?:Consider enabling supports|\Z)", re.S)


def parse_stability_issues(console: str) -> list[str]:
    """PrusaSlicer's own warnings when it slices a part that needs supports
    it was not given, e.g. "Floating bridge anchors, Loose extrusions" (RC1:
    the real-slicer side of the DFM overhang check)."""
    m = _STABILITY_RE.search(console or "")
    if not m:
        return []
    issues: list[str] = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.lower().endswith((".stl", ".3mf", ".obj")):
            continue
        issues += [part.strip() for part in line.split(",") if part.strip()]
    return issues


def slicer_dry_run(model_path: str | Path, *, timeout: float = SLICER_DRY_RUN_TIMEOUT_S) -> dict[str, Any] | str:
    """Slice ``model_path`` into a temporary G-code file and read its
    estimates, or ``SLICER_SKIPPED`` when no slicer is installed."""
    found = find_dfm_slicer()
    if found is None:
        return SLICER_SKIPPED
    kind, exe = found
    with tempfile.TemporaryDirectory(prefix="dana_dfm_") as tmp:
        out = Path(tmp) / "dry_run.gcode"
        if kind == "prusa":
            command = [exe, "--export-gcode", "--output", str(out), str(model_path)]
        elif kind == "orca":
            command = [exe, "--slice", "0", "--outputdir", tmp, str(model_path)]
        else:
            definition = (os.environ.get("DANA_CURA_DEFINITION") or "").strip()
            if not definition:
                return {"slicer": kind, "status": "skipped_needs_definition",
                        "detail": "CuraEngine needs a printer definition: set DANA_CURA_DEFINITION to its .def.json"}
            command = [exe, "slice", "-j", definition, "-l", str(model_path), "-o", str(out)]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError:
            return SLICER_SKIPPED
        except subprocess.TimeoutExpired:
            return {"slicer": kind, "status": "failed", "detail": f"timed out after {timeout:g} s"}
        gcode_files = [out] if out.is_file() else sorted(Path(tmp).glob("*.gcode"))
        if proc.returncode != 0 or not gcode_files:
            detail = "\n".join(((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()[-3:])
            return {"slicer": kind, "status": "failed", "exit_code": proc.returncode,
                    "detail": detail or "no G-code written"}
        estimates = parse_gcode_estimates(gcode_files[0].read_text(encoding="utf-8", errors="replace"))
    issues = parse_stability_issues((proc.stdout or "") + (proc.stderr or ""))
    return {"slicer": kind, "status": "ok", **estimates, **({"stability_issues": issues} if issues else {})}


def _slicer_enabled() -> bool:
    return (os.environ.get("DANA_DFM_SLICER") or "1").strip().lower() not in {"0", "false", "no", "off"}


# --- report ----------------------------------------------------------------------


def _fit(size: Sequence[float], volume: Sequence[float]) -> str:
    x, y, z = size
    if z > volume[2]:
        return "too_large"
    if x <= volume[0] and y <= volume[1]:
        return "fits"
    if y <= volume[0] and x <= volume[1]:
        return "fits_rotated"
    return "too_large"


def dfm_report(
    mesh_source: Any,
    *,
    brep: Sequence[dict[str, Any]] | None = None,
    build_volume_mm: Sequence[float] | None = None,
    min_wall_mm: float = DEFAULT_MIN_WALL_MM,
    max_overhang_deg: float = DEFAULT_MAX_OVERHANG_DEG,
    overhang_warn_ratio: float = DEFAULT_OVERHANG_WARN_RATIO,
    slicer: bool | None = None,
    slice_path: str | Path | None = None,
) -> dict[str, Any]:
    """The DFM report for one exported part. ``mesh_source`` is a mesh file
    path or a ``trimesh.Trimesh``; ``brep`` is the engine's per-solid facts
    (``name``, ``valid``, ``closed``, ``solids``, ``volume``), absent on
    an engine without a B-rep. ``slicer`` None means "if installed and not
    turned off"; ``slice_path`` is the file to slice (default: the mesh
    file)."""
    volume = tuple(float(v) for v in (build_volume_mm or configured_build_volume()))
    failures: list[str] = []
    warnings: list[str] = []
    mesh = _load_mesh(mesh_source)

    geometry: dict[str, Any] = {}
    if brep:
        geometry["brep_valid"] = all(bool(b.get("valid")) for b in brep)
        geometry["brep_closed"] = all(bool(b.get("closed")) for b in brep)
        geometry["brep_solids"] = int(sum(int(b.get("solids") or 0) for b in brep))
        for b in brep:
            if not b.get("valid"):
                failures.append(f"'{b.get('name')}' is not a valid solid (OpenCASCADE isValid() is False).")
            if not b.get("closed"):
                failures.append(f"'{b.get('name')}' is not closed (an open shell or loose faces).")
        if geometry["brep_solids"] != 1:
            failures.append(f"the export holds {geometry['brep_solids']} B-rep solids, not one.")
    import numpy as np

    areas = np.asarray(mesh.area_faces, dtype=float)
    geometry.update({
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "mesh_bodies": int(mesh.body_count) if len(mesh.faces) else 0,
        "degenerate_facets": int((areas <= _DEGENERATE_AREA_MM2).sum()),
        "facets": int(len(mesh.faces)),
        "volume_mm3": round(abs(float(mesh.volume)), 3) if mesh.is_watertight else None,
    })
    if not geometry["watertight"]:
        failures.append("the mesh is not watertight; a slicer can't fill it.")
    elif not geometry["winding_consistent"] or float(mesh.volume) <= 0:
        failures.append("the mesh is inside out or its facet winding is inconsistent.")
    if geometry["mesh_bodies"] > 1 and not (brep and geometry.get("brep_solids", 0) > 1):
        failures.append(f"the mesh is {geometry['mesh_bodies']} disconnected islands, not one part.")
    if geometry["degenerate_facets"]:
        warnings.append(f"{geometry['degenerate_facets']} zero-area facet(s) in the mesh.")

    size = [float(v) for v in mesh.extents] if len(mesh.faces) else [0.0, 0.0, 0.0]
    fit = _fit(size, volume)
    build = {"size_mm": [round(v, 3) for v in size], "limit_mm": list(volume), "fit": fit}
    if fit == "too_large":
        warnings.append(
            f"the part ({size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm) exceeds the "
            f"{volume[0]:g} x {volume[1]:g} x {volume[2]:g} mm build volume."
        )

    thick = wall_thickness(mesh) if geometry["watertight"] else {"min_mm": None, "at": None, "samples": 0,
                                                                   "thickness": [], "areas": []}
    thin_area = sum(a for t, a in zip(thick["thickness"], thick["areas"], strict=True) if t < min_wall_mm)
    sampled_area = sum(thick["areas"]) or 1.0
    walls = {
        "min_mm": thick["min_mm"],
        "at": thick["at"],
        "threshold_mm": min_wall_mm,
        "thin_area_ratio": round(thin_area / sampled_area, 4) if thick["samples"] else None,
        "samples": thick["samples"],
    }
    if thick.get("skipped"):
        walls["skipped"] = thick["skipped"]
        warnings.append(f"wall thickness not checked: the mesh has {thick['facets']:,} facets, more than the "
                        f"ray budget covers ({MAX_RAY_FACET_TESTS // MIN_THICKNESS_SAMPLES:,}).")
    if thick["min_mm"] is not None and thick["min_mm"] < min_wall_mm:
        warnings.append(
            f"a wall or feature is {thick['min_mm']:g} mm thick near {tuple(thick['at'])}, under the "
            f"{min_wall_mm:g} mm minimum; it may print weak or not at all."
        )

    over = _overhangs(mesh, max_overhang_deg)
    over.update(max_overhang_deg=max_overhang_deg, warn_ratio=overhang_warn_ratio)
    if over["ratio"] > overhang_warn_ratio:
        warnings.append(
            f"{over['ratio'] * 100:.1f}% of the surface faces down steeper than {max_overhang_deg:g} degrees "
            "from vertical; it needs supports or reorienting."
        )

    run_slicer = _slicer_enabled() if slicer is None else slicer
    slicer_check: dict[str, Any] | str = "not_run"
    if run_slicer:
        target = slice_path or (None if hasattr(mesh_source, "faces") else mesh_source)
        slicer_check = slicer_dry_run(target) if target is not None else "not_run"
        if isinstance(slicer_check, dict) and slicer_check.get("status") == "failed":
            failures.append(f"the {slicer_check['slicer']} slicer could not slice it: {slicer_check.get('detail')}")
        if isinstance(slicer_check, dict) and slicer_check.get("stability_issues"):
            warnings.append(f"the {slicer_check['slicer']} slicer reports print stability issues without supports: "
                            f"{', '.join(slicer_check['stability_issues'])}.")

    status = "fail" if failures else "warn" if warnings else "pass"
    summary = _summary(status, geometry, build, walls, over, slicer_check)
    return {
        "status": status,
        "summary": summary,
        "failures": failures,
        "warnings": warnings,
        "geometry": geometry,
        "build_volume": build,
        "thin_walls": walls,
        "overhangs": over,
        "slicer_check": slicer_check,
    }


def _summary(status: str, geometry: dict[str, Any], build: dict[str, Any], walls: dict[str, Any],
             over: dict[str, Any], slicer_check: Any) -> str:
    solids = geometry.get("brep_solids", geometry.get("mesh_bodies"))
    parts = [
        f"DFM {status}: {solids} solid{'s' if solids != 1 else ''}",
        "watertight" if geometry.get("watertight") else "not watertight",
        f"{'fits' if build['fit'] != 'too_large' else 'exceeds'} "
        f"{'x'.join(f'{v:g}' for v in build['limit_mm'])} mm",
    ]
    if walls.get("min_mm") is not None:
        parts.append(f"min wall {walls['min_mm']:g} mm")
    parts.append(f"overhang {over['ratio'] * 100:.1f}%")
    if isinstance(slicer_check, dict) and slicer_check.get("status") == "ok":
        est = []
        if slicer_check.get("print_time_s") is not None:
            est.append(f"{slicer_check['print_time_s'] / 60:.0f} min")
        if slicer_check.get("filament_g") is not None:
            est.append(f"{slicer_check['filament_g']:g} g")
        parts.append(f"sliced ({', '.join(est) or 'no estimate'})")
    elif slicer_check == SLICER_SKIPPED:
        parts.append("no slicer installed")
    return ", ".join(parts)


def checks(report: dict[str, Any]) -> list[dict[str, str]]:
    """One row per gate for the DFM drawer (Phase 18): ``name``, ``status``
    (pass / warn / fail / skipped) and a one-line ``detail``."""
    geometry, walls, over, build = (report["geometry"], report["thin_walls"], report["overhangs"],
                                    report["build_volume"])
    rows: list[dict[str, str]] = []
    if "brep_valid" in geometry:
        ok = geometry["brep_valid"] and geometry["brep_closed"]
        rows.append({"name": "B-rep valid and closed", "status": "pass" if ok else "fail",
                     "detail": "isValid() and isClosed() hold" if ok else "an invalid or open B-rep solid"})
    else:
        rows.append({"name": "B-rep valid and closed", "status": "skipped",
                     "detail": "no B-rep from this engine (mesh only)"})
    solids = geometry.get("brep_solids", geometry.get("mesh_bodies"))
    rows.append({"name": "Single solid", "status": "pass" if solids == 1 else "fail",
                 "detail": f"{solids} solid{'s' if solids != 1 else ''}"})
    rows.append({"name": "Watertight mesh",
                 "status": "pass" if geometry["watertight"] and geometry["winding_consistent"] else "fail",
                 "detail": f"{geometry['facets']:,} facets, {geometry['mesh_bodies']} island(s)"
                 + (f", {geometry['degenerate_facets']} zero-area" if geometry["degenerate_facets"] else "")})
    if walls.get("skipped"):
        rows.append({"name": "Minimum wall", "status": "skipped", "detail": "mesh too dense for the ray budget"})
    elif walls["min_mm"] is None:
        rows.append({"name": "Minimum wall", "status": "skipped", "detail": "not measured (open mesh)"})
    else:
        thin = walls["min_mm"] < walls["threshold_mm"]
        at = ", ".join(f"{c:g}" for c in walls["at"])
        rows.append({"name": "Minimum wall", "status": "warn" if thin else "pass",
                     "detail": f"{walls['min_mm']:g} mm at ({at}); limit {walls['threshold_mm']:g} mm"})
    rows.append({"name": "Overhang", "status": "warn" if over["ratio"] > over["warn_ratio"] else "pass",
                 "detail": f"{over['ratio'] * 100:.1f}% of the surface beyond {over['max_overhang_deg']:g} degrees; "
                           f"limit {over['warn_ratio'] * 100:g}%"})
    size = " x ".join(f"{v:g}" for v in build["size_mm"])
    limit = " x ".join(f"{v:g}" for v in build["limit_mm"])
    rows.append({"name": "Build volume", "status": "warn" if build["fit"] == "too_large" else "pass",
                 "detail": f"{size} mm in {limit} mm" + (" (turned 90 degrees)" if build["fit"] == "fits_rotated" else "")})
    slicer = report["slicer_check"]
    if isinstance(slicer, dict):
        if slicer.get("status") == "ok":
            est = [f"{slicer['print_time_s'] / 60:.0f} min" if slicer.get("print_time_s") is not None else None,
                   f"{slicer['filament_g']:g} g" if slicer.get("filament_g") is not None else None]
            issues = slicer.get("stability_issues") or []
            rows.append({"name": "Slicer dry run", "status": "warn" if issues else "pass",
                         "detail": f"{slicer['slicer']}: " + (", ".join(e for e in est if e) or "sliced, no estimate")
                         + (f"; stability: {', '.join(issues)}" if issues else "")})
        elif slicer.get("status") == "failed":
            rows.append({"name": "Slicer dry run", "status": "fail", "detail": f"{slicer['slicer']}: {slicer.get('detail')}"})
        else:
            rows.append({"name": "Slicer dry run", "status": "skipped", "detail": str(slicer.get("detail") or slicer.get("status"))})
    else:
        detail = {"skipped_not_installed": "no slicer installed (PrusaSlicer, Orca or CuraEngine)",
                  "not_run": "not run for this export"}.get(str(slicer), str(slicer))
        rows.append({"name": "Slicer dry run", "status": "skipped", "detail": detail})
    return rows


def compact(report: dict[str, Any]) -> dict[str, Any]:
    """What a tool result carries: status, summary, findings, the key
    numbers and the itemised checks, without the per-facet detail."""
    return {
        "status": report["status"],
        "summary": report["summary"],
        "failures": report["failures"],
        "warnings": report["warnings"],
        "min_wall_mm": report["thin_walls"]["min_mm"],
        "min_wall_at": report["thin_walls"]["at"],
        "overhang_ratio": report["overhangs"]["ratio"],
        "fit": report["build_volume"]["fit"],
        "size_mm": report["build_volume"]["size_mm"],
        "limit_mm": report["build_volume"]["limit_mm"],
        "slicer_check": report["slicer_check"],
        "checks": checks(report),
    }


__all__ = (
    "DEFAULT_BUILD_VOLUME_MM",
    "SLICER_SKIPPED",
    "checks",
    "compact",
    "configured_build_volume",
    "dfm_report",
    "find_dfm_slicer",
    "parse_gcode_estimates",
    "parse_stability_issues",
    "slicer_dry_run",
    "wall_thickness",
)
