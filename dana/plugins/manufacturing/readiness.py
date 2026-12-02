"""Deterministic print-readiness report for one mesh on one printer + material.

``evaluate_readiness(path, printer, material, layer_height_mm=0.20)`` answers,
without an LLM:

* does it fit the usable bed (keep-out margin applied, 90° turn tried), and by
  how much per axis;
* how long, how much filament, what it costs (``slicer_backends.estimate``,
  labelled slicer-verified or analytical);
* does it need supports. Downward facets steeper than 45° from vertical
  (``printability.find_overhangs``' rule) are grouped into connected regions.
  A region's anchors are its edges that rest on the bed or have solid just
  below them (a wall or pillar going on down, probed by ray parity); its reach is how far its farthest point lies from an anchor
  (an XY raster plus a distance transform). Reach over 6 mm needs support:
  a bridge over 12 mm, a cantilever ledge over 6 mm deep, the roof of a
  horizontal hole over about 17 mm across. A region with no anchor, and a body
  that doesn't touch the bed, need support outright. Regions are labelled
  flat, arch (sloped both ways) or ledge (sloped one way). All
  four print-pack parts, printed on a Prusa MK4S, pass (the clamp's 10.6 mm
  side bore reaches 3.5 mm); PrusaSlicer also reports no stability issue on
  them without supports. A 15 mm cantilever is flagged;
* does it want a brim, from the bed contact (area, the convex hull's narrowest
  width, its height-to-width ratio and the tip-over margin from
  ``stability.py``) and the material's warp risk;
* when supports are needed, would another flat face down (the six principal
  poses, same support rule) avoid them or cut the overhang by half;
* is any wall thinner than the printer's minimum (``dfm.wall_thickness``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dana.plugins.manufacturing.profiles import (
    DEFAULT_LAYER_HEIGHT_MM,
    MaterialProfile,
    PrinterProfile,
    bed_fit,
    quality_for_layer,
)

OVERHANG_DEG = 45.0
CEILING_NORMAL_Z = -math.cos(math.radians(10.0))  # within 10° of facing straight down
# How far (mm) a layer may print from the nearest edge it builds from: half
# a bridge's span, a ledge's full depth, half an arch's projected width.
MAX_REACH_MM = 6.0
REACH_TOLERANCE_MM = 0.5  # raster quantisation: the enclosure's 12 mm window lintel reads 6.0
ANCHOR_PROBE_MM = 0.5  # into the solid behind a boundary's neighbouring face
ANCHOR_DROP_MM = 0.2   # and this far below the edge (less than the probe, so a 45° wall stays solid)
ARCH_SYMMETRY = 0.5  # |sum of area-weighted XY normals| / sum of their lengths below this = arch
FLOATING_GAP_MM = 0.3
BED_TOL_MM = 0.01
RASTER_MM = 0.25
MAX_RASTER_PX = 1600

BRIM_WIDTH_MM = 5.0
MIN_CONTACT_AREA_MM2 = 150.0
MAX_SLENDERNESS = 3.0  # height / narrowest contact width
WARP_SPAN_MM = {"high": 60.0, "medium": 150.0}  # contact span above which corners lift
MIN_TIP_MARGIN_MM = 2.0

ORIENTATION_MIN_GAIN_MM2 = 50.0
ORIENTATION_MIN_GAIN_SHARE = 0.5


@dataclass
class PrintReadinessReport:
    printer_id: str
    material_id: str
    layer_height_mm: float
    part: dict[str, Any]
    fits_bed: bool
    bed_margin_mm: dict[str, float]
    rotated_90: bool
    print_time_min: float
    print_time_label: str
    filament_grams: float
    filament_meters: float
    estimated_material_cost_usd: float
    estimate_source: str
    backend_name: str
    supports: dict[str, Any]
    brim: dict[str, Any]
    orientation_hint: str | None
    walls: dict[str, Any]
    status: str  # "ready" | "needs_attention" | "not_printable"
    warnings: list[str] = field(default_factory=list)
    estimate_notes: list[str] = field(default_factory=list)
    # The backend's own facts: the G-code's printer id when slicer-verified,
    # the flow and layer model when analytical.
    estimate_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- geometry helpers ---------------------------------------------------------------


def _load(source: Any) -> Any:
    import trimesh

    if isinstance(source, trimesh.Trimesh):
        return source
    mesh = trimesh.load(str(source), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{source}: not a triangle mesh")
    return mesh


def _region_reach_mm(triangles_xy: Any, anchors_xy: Any) -> float:
    """Farthest any point of the region (union of XY triangles) lies from its
    nearest anchor segment; inf when there is no anchor."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt

    if len(anchors_xy) == 0:
        return math.inf
    pts = np.concatenate([triangles_xy.reshape(-1, 2), anchors_xy.reshape(-1, 2)])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    res = max(RASTER_MM, float(max(hi - lo)) / MAX_RASTER_PX)
    size = (int(math.ceil((hi[0] - lo[0]) / res)) + 3, int(math.ceil((hi[1] - lo[1]) / res)) + 3)

    def px(xy: Any) -> list[tuple[float, float]]:
        return [((float(x) - lo[0]) / res + 1, (float(y) - lo[1]) / res + 1) for x, y in xy]

    region_img, anchor_img = Image.new("1", size, 0), Image.new("1", size, 0)
    region_draw, anchor_draw = ImageDraw.Draw(region_img), ImageDraw.Draw(anchor_img)
    for tri in triangles_xy:
        region_draw.polygon(px(tri), fill=1, outline=1)
    for seg in anchors_xy:
        anchor_draw.line(px(seg), fill=1, width=1)
    region = np.asarray(region_img, dtype=bool)
    anchor = np.asarray(anchor_img, dtype=bool)
    if not region.any():
        return 0.0
    return float(distance_transform_edt(~anchor)[region].max()) * res


def _inside(tris: Any, points: Any, chunk: int = 2_000_000) -> Any:
    """Point-in-solid by vertical ray parity (closed mesh), numpy only."""
    import numpy as np

    pts = np.asarray(points, dtype=float) + np.array([1.3e-4, 1.7e-4, 0.0])  # dodge exact edges/vertices
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1 = (b - a)[:, :2], (c - a)[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    a, b, c, v0, v1, den = a[ok], b[ok], c[ok], v0[ok], v1[ok], den[ok]
    counts = np.zeros(len(pts), dtype=int)
    step = max(1, chunk // max(len(a), 1))
    for start in range(0, len(pts), step):
        p = pts[start:start + step]
        d = p[:, None, :2] - a[None, :, :2]
        u = (d[..., 0] * v1[None, :, 1] - v1[None, :, 0] * d[..., 1]) / den[None, :]
        v = (v0[None, :, 0] * d[..., 1] - d[..., 0] * v0[None, :, 1]) / den[None, :]
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[None, :, 2] + u * (b[None, :, 2] - a[None, :, 2]) + v * (c[None, :, 2] - a[None, :, 2])
        counts[start:start + step] = (hit & (z > p[:, None, 2])).sum(axis=1)
    return counts % 2 == 1


def support_analysis(mesh: Any) -> dict[str, Any]:
    import numpy as np
    import trimesh

    bed = float(mesh.bounds[0][2])
    normals = np.asarray(mesh.face_normals)
    tris = np.asarray(mesh.triangles)
    areas = np.asarray(mesh.area_faces)
    z_lo = tris[:, :, 2].min(axis=1)
    z_hi = tris[:, :, 2].max(axis=1)
    limit = -math.sin(math.radians(OVERHANG_DEG))
    overhang = (normals[:, 2] < limit) & (z_hi > bed + BED_TOL_MM)
    idx = np.nonzero(overhang)[0]

    reasons: list[str] = []
    regions: list[dict[str, Any]] = []
    if len(idx):
        adjacency = mesh.face_adjacency
        edge_xyz = np.asarray(mesh.vertices)[mesh.face_adjacency_edges]  # (pairs, 2, 3)
        keep = overhang[adjacency[:, 0]] & overhang[adjacency[:, 1]]
        groups = trimesh.graph.connected_components(adjacency[keep], nodes=idx, min_len=1)
        label = np.full(len(normals), -1)
        for n, group in enumerate(groups):
            label[np.asarray(list(group))] = n
        # Boundary edges between a region face and a non-overhang face. An edge
        # anchors the region when it rests on the bed, or when there is solid
        # just below it on the far side of the neighbouring face (a pillar or
        # wall going on down), not air (a shelf's front face or an end cap).
        a, b = adjacency[:, 0], adjacency[:, 1]
        boundary = overhang[a] != overhang[b]
        inside = np.where(overhang[a], a, b)
        outside = np.where(overhang[a], b, a)
        edge_top = edge_xyz[:, :, 2].max(axis=1)
        anchored = boundary & (edge_top <= bed + BED_TOL_MM)
        probe = np.nonzero(boundary & ~anchored)[0]
        if len(probe):
            mid = edge_xyz[probe].mean(axis=1)
            points = mid - normals[outside[probe]] * ANCHOR_PROBE_MM + np.array([0.0, 0.0, -ANCHOR_DROP_MM])
            if mesh.is_watertight:
                solid_below = _inside(tris, points)
            else:  # no inside/outside: fall back to "the neighbour reaches lower"
                solid_below = z_lo[outside[probe]] < edge_top[probe] - ANCHOR_DROP_MM
            anchored[probe] = solid_below
        for n, group in enumerate(groups):
            group = np.asarray(sorted(group))
            area = float(areas[group].sum())
            if area < 1.0:  # tessellation sliver, as in printability.MIN_OVERHANG_AREA_MM2
                continue
            mean_nz = float((normals[group, 2] * areas[group]).sum() / area)
            xy = normals[group, :2] * areas[group][:, None]
            spread = float(np.linalg.norm(xy, axis=1).sum())
            symmetry = float(np.linalg.norm(xy.sum(axis=0))) / spread if spread > 1e-9 else 0.0
            kind = "flat" if mean_nz < CEILING_NORMAL_Z else "arch" if symmetry < ARCH_SYMMETRY else "ledge"
            mine = anchored & (label[inside] == n)
            reach = _region_reach_mm(tris[group][:, :, :2], edge_xyz[mine][:, :, :2])
            needs = reach > MAX_REACH_MM + REACH_TOLERANCE_MM
            z = tris[group][:, :, 2]
            regions.append({
                "kind": kind,
                "area_mm2": round(area, 1),
                "unsupported_reach_mm": round(reach, 1) if math.isfinite(reach) else None,
                "limit_mm": MAX_REACH_MM,
                "z_range_mm": [round(float(z.min()) - bed, 2), round(float(z.max()) - bed, 2)],
                "needs_support": needs,
            })
        regions.sort(key=lambda r: (not r["needs_support"], -r["area_mm2"]))
        for r in regions:
            if not r["needs_support"]:
                continue
            where = f"at {r['z_range_mm'][0]:g}-{r['z_range_mm'][1]:g} mm"
            what = {"flat": "flat overhang", "arch": "arched overhang", "ledge": "sloped ledge (> 45°)"}[r["kind"]]
            if r["unsupported_reach_mm"] is None:
                reasons.append(f"{what} with nothing below it to build from {where}")
            else:
                reasons.append(f"{what} reaches {r['unsupported_reach_mm']:g} mm from the nearest wall or bed "
                               f"(> {MAX_REACH_MM:g} mm; a bridge can span {2 * MAX_REACH_MM:g} mm) {where}")
    floating = 0
    bodies = mesh.split(only_watertight=False) if mesh.body_count > 1 else [mesh]
    for body in bodies:
        if float(body.bounds[0][2]) > bed + FLOATING_GAP_MM:
            floating += 1
    if floating:
        reasons.insert(0, f"{floating} floating island(s) start above the bed")
    return {
        "needed": bool(reasons),
        "reason": "; ".join(reasons[:3]) if reasons else
        f"every overhang is within {MAX_REACH_MM:g} mm of the wall or bed it builds from",
        "overhang_area_mm2": round(float(areas[idx].sum()) if len(idx) else 0.0, 1),
        "floating_islands": floating,
        "regions": regions[:8],
    }


def _hull_area(hull: list[tuple[float, float]]) -> float:
    if len(hull) < 3:
        return 0.0
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(hull, hull[1:] + hull[:1]))) / 2.0


def _hull_min_width(hull: list[tuple[float, float]]) -> float:
    """Narrowest caliper width of a convex polygon."""
    if len(hull) < 3:
        return 0.0
    best = math.inf
    for (x0, y0), (x1, y1) in zip(hull, hull[1:] + hull[:1]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0:
            continue
        far = max(abs((x1 - x0) * (y0 - py) - (x0 - px) * (y1 - y0)) / length for px, py in hull)
        best = min(best, far)
    return best if math.isfinite(best) else 0.0


def brim_analysis(mesh: Any, material: MaterialProfile) -> dict[str, Any]:
    import numpy as np

    from dana.plugins.manufacturing.stability import convex_hull, stability_report

    bed = float(mesh.bounds[0][2])
    normals = np.asarray(mesh.face_normals)
    tris = np.asarray(mesh.triangles)
    on_bed = (normals[:, 2] < -0.999) & (tris[:, :, 2].max(axis=1) <= bed + BED_TOL_MM)
    contact_area = float(np.asarray(mesh.area_faces)[on_bed].sum())
    points = tris[on_bed][:, :, :2].reshape(-1, 2)
    hull = convex_hull(points.tolist()) if len(points) else []
    hull_area = _hull_area(hull)
    min_width = _hull_min_width(hull)
    span = 0.0
    if len(points):
        span = float(np.hypot(*(points.max(axis=0) - points.min(axis=0))))
    height = float(mesh.bounds[1][2] - bed)
    slenderness = height / min_width if min_width > 0 else math.inf
    com = mesh.center_mass if mesh.is_volume else mesh.centroid
    tip = stability_report((float(com[0]), float(com[1])), hull) if hull else {"stability_margin_mm": None}
    margin = tip.get("stability_margin_mm")

    reasons = []
    if contact_area < MIN_CONTACT_AREA_MM2:
        reasons.append(f"small bed contact ({contact_area:.0f} mm² < {MIN_CONTACT_AREA_MM2:g} mm²)")
    if slenderness > MAX_SLENDERNESS:
        reasons.append(f"tall for its base ({height:.0f} mm on a {min_width:.0f} mm-wide footprint, "
                       f"ratio {slenderness:.1f} > {MAX_SLENDERNESS:g})")
    if margin is not None and margin < MIN_TIP_MARGIN_MM:
        reasons.append(f"centre of mass {margin:.1f} mm from the footprint edge")
    warp_span = WARP_SPAN_MM.get(material.warp_risk)
    if warp_span is not None and span > warp_span:
        reasons.append(f"{material.display_name} warps ({material.warp_risk} risk) and the footprint spans {span:.0f} mm")
    return {
        "recommended": bool(reasons),
        "width_mm": BRIM_WIDTH_MM if reasons else 0.0,
        "reason": "; ".join(reasons) if reasons else "base is broad and stable for this material",
        "bed_contact_mm2": round(contact_area, 1),
        "contact_hull_mm2": round(hull_area, 1),
        "min_base_width_mm": round(min_width, 1),
        "height_to_base_ratio": round(slenderness, 2) if math.isfinite(slenderness) else None,
        "tip_margin_mm": margin,
    }


# (face put on the bed, axis, degrees). R_y(+90) sends +X to -Z, R_x(+90)
# sends -Y to -Z; tests pin this.
_POSES = (
    ("-Z", None, 0.0),  # as modelled
    ("+Z", "x", 180.0),
    ("+X", "y", 90.0),
    ("-X", "y", -90.0),
    ("-Y", "x", 90.0),
    ("+Y", "x", -90.0),
)


def orientation_hint(mesh: Any, printer: PrinterProfile, current: dict[str, Any]) -> str | None:
    """Only when the part as modelled needs supports: the first of the other
    five flat poses that fits and needs none, else one that halves the
    overhang area (at least 50 mm² less). Same support rule as above."""
    import numpy as np
    import trimesh

    if not current["needed"]:
        return None
    options = []
    for label, axis, degrees in _POSES[1:]:
        turned = mesh.copy()
        vector = {"x": [1, 0, 0], "y": [0, 1, 0]}[axis]
        turned.apply_transform(trimesh.transformations.rotation_matrix(np.radians(degrees), vector))
        if not bed_fit(turned.extents, printer)["fits"]:
            continue
        found = support_analysis(turned)
        options.append((found["needed"], found["overhang_area_mm2"], float(turned.extents[2]), label, axis, degrees))
    if not options:
        return None
    needed, area, height, label, axis, degrees = min(options)
    rotate = f"rotate {degrees:+g}° about {axis.upper()} so the part's {label} face is on the bed"
    if not needed:
        return f"{rotate}: no supports needed that way ({height:.0f} mm tall)."
    gain = current["overhang_area_mm2"] - area
    if gain >= ORIENTATION_MIN_GAIN_MM2 and gain >= ORIENTATION_MIN_GAIN_SHARE * current["overhang_area_mm2"]:
        return f"{rotate}: overhang drops from {current['overhang_area_mm2']:g} to {area:g} mm² (supports still needed)."
    return None


def wall_check(mesh: Any, printer: PrinterProfile) -> dict[str, Any]:
    from dana.plugins.manufacturing.dfm import wall_thickness

    found = wall_thickness(mesh)
    min_mm = found.get("min_mm")
    return {
        "min_mm": min_mm,
        "printer_min_mm": printer.min_wall_mm,
        "ok": None if min_mm is None else min_mm >= printer.min_wall_mm - 1e-6,
        "at": found.get("at"),
    }


# --- report -------------------------------------------------------------------------------


def evaluate_readiness(
    source: Any,
    printer: PrinterProfile,
    material: MaterialProfile,
    layer_height_mm: float = DEFAULT_LAYER_HEIGHT_MM,
    *,
    estimate_mode: str = "auto",
    name: str | None = None,
    check_walls: bool = True,
) -> PrintReadinessReport:
    """``source`` is an STL/3MF/OBJ path or a trimesh. ``estimate_mode`` is
    passed to ``slicer_backends.estimate`` ("auto", "slicer", "analytical")."""
    from dana.plugins.manufacturing.slicer_backends import (
        SLICER_VERIFIED,
        PrusaSlicerBackend,
        SlicerUnavailable,
        estimate,
        mesh_stats,
    )

    mesh = _load(source)
    quality = quality_for_layer(layer_height_mm)
    extents = [float(v) for v in mesh.extents]
    fit = bed_fit(extents, printer)
    warnings: list[str] = []
    if not mesh.is_watertight:
        warnings.append("mesh is not watertight: slicers may fill or drop open regions")

    path = Path(str(source)) if not hasattr(source, "faces") else None
    stats = mesh_stats(mesh)
    if path is None and estimate_mode != "analytical":
        estimate_mode = "analytical"
        warnings.append("in-memory mesh: estimated analytically")
    est = estimate(path or Path("."), printer, material, quality, mode=estimate_mode, stats=stats)

    supports = support_analysis(mesh)
    if supports["needed"] and est.estimate_source == SLICER_VERIFIED and est.backend_name == "prusaslicer" and path:
        try:
            with_supports = PrusaSlicerBackend().estimate(path, printer, material, quality, supports=True)
            supports["slicer_overhead"] = {
                "extra_time_min": round(with_supports.print_time_min - est.print_time_min, 1),
                "extra_filament_g": round(with_supports.filament_g - est.filament_g, 2),
            }
        except SlicerUnavailable as exc:
            supports["slicer_overhead"] = {"error": str(exc)}
    brim = brim_analysis(mesh, material)
    hint = orientation_hint(mesh, printer, supports)
    walls = wall_check(mesh, printer) if check_walls else {"min_mm": None, "printer_min_mm": printer.min_wall_mm, "ok": None}

    if not fit["fits"]:
        over = [a for a, m in fit["margin_mm"].items() if m < 0]
        warnings.append(f"does not fit the {printer.display_name}: {', '.join(over)} too large")
    if material.requires_enclosure and not printer.enclosed:
        warnings.append(f"{material.display_name} needs an enclosure; the {printer.display_name} is open")
    if walls.get("ok") is False:
        warnings.append(f"thinnest wall {walls['min_mm']:g} mm is under the {printer.min_wall_mm:g} mm minimum")
    if supports["needed"]:
        warnings.append("supports needed: " + supports["reason"])

    status = "not_printable" if not fit["fits"] or not mesh.is_watertight else (
        "needs_attention" if warnings or brim["recommended"] else "ready")
    return PrintReadinessReport(
        printer_id=printer.id, material_id=material.id, layer_height_mm=quality.layer_height_mm,
        part={"name": name or (path.stem if path else "part"), "extents_mm": [round(v, 2) for v in extents],
              "volume_mm3": round(stats["volume_mm3"], 1), "watertight": bool(mesh.is_watertight)},
        fits_bed=fit["fits"], bed_margin_mm=fit["margin_mm"], rotated_90=fit["rotated_90"],
        print_time_min=round(est.print_time_min, 1), print_time_label=est.to_dict()["print_time_label"],
        filament_grams=est.filament_g, filament_meters=est.filament_m,
        estimated_material_cost_usd=est.material_cost_usd, estimate_source=est.estimate_source,
        backend_name=est.backend_name, supports=supports, brim=brim, orientation_hint=hint, walls=walls,
        status=status, warnings=warnings, estimate_notes=est.notes,
        estimate_details={**est.details, "filament_mm3": est.filament_mm3},
    )
