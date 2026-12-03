"""Deterministic multi-part plate packing, universal 3MF plates, gated G-code.

``pack_plates(parts, printer, material)`` lays parts out on build plates:

* each part's footprint is its XY extent, plus a brim on every side when
  ``readiness.brim_analysis`` recommends one, so brims never touch;
* the usable bed is the printer's bed minus its keep-out margin, and parts
  keep ``part_spacing_mm`` between their footprints. The bin is grown by one
  spacing and every footprint by one spacing, so the gap holds between parts
  but not against the keep-out edge;
* rectangles are placed with MaxRects (best short-side fit, 0° or 90°),
  largest first, with every tie broken by name;
* with ``max_plate_time_min`` (e.g. 110 for a 2-hour makerspace cap) parts
  are split into the fewest plates that each fit both the bed and the time
  budget: an exact search for up to 12 parts, first-fit decreasing beyond.
  A plate's time is the sum of its parts' estimates (real two-part MK4 plates
  sliced within 0.5 % of that sum);
* a part taller than the printer, or wider than its bed both ways, is refused
  with a message that names it and the printers that would take it.

Every plate is checked afterwards: no footprint leaves the usable bed and
every pair keeps at least ``part_spacing_mm``.

``export_plate_3mf`` writes a 3MF core-spec package (millimetres, one object
per part with its name, a build transform per placement) in pure Python, so
PrusaSlicer, Bambu Studio, OrcaSlicer and Cura open the arranged plate as is.
With PrusaSlicer presets for the printer it adds Metadata/Slic3r_PE.config,
which other readers ignore.

``export_gcode`` slices a plate or part with a verified slicer backend, and
only when the caller confirms the machine matches; it never fabricates G-code.
"""

from __future__ import annotations

import itertools
import math
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from dana.plugins.manufacturing.profiles import (
    DEFAULT_LAYER_HEIGHT_MM,
    MaterialProfile,
    PrinterProfile,
    all_printers,
    bed_fit,
    quality_for_layer,
)

DEFAULT_SPACING_MM = 6.0
EXACT_SEARCH_MAX_PARTS = 12
_EPS = 1e-6


class PackingError(ValueError):
    """A part can't go on any plate of this printer."""


@dataclass(frozen=True)
class PlatePartSpec:
    path: str
    name: str
    quantity: int = 1
    allow_rotate_90: bool = True


@dataclass
class Placement:
    name: str
    source: str
    x_mm: float  # part footprint min corner on the bed (brim excluded)
    y_mm: float
    rot_z_deg: int  # 0 or 90
    size_mm: tuple[float, float, float]  # footprint after rotation, and height
    brim_mm: float
    print_time_min: float

    def footprint(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) including the brim."""
        return (self.x_mm - self.brim_mm, self.y_mm - self.brim_mm,
                self.x_mm + self.size_mm[0] + self.brim_mm, self.y_mm + self.size_mm[1] + self.brim_mm)


@dataclass
class Plate:
    index: int
    placements: list[Placement]
    print_time_min: float
    filament_g: float
    min_clearance_mm: float | None
    files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["print_time_label"] = _label(self.print_time_min)
        return out


@dataclass
class PackResult:
    printer_id: str
    material_id: str
    layer_height_mm: float
    part_spacing_mm: float
    max_plate_time_min: float | None
    plates: list[Plate]
    estimate_source: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["plates"] = [p.to_dict() for p in self.plates]
        return out


def _label(minutes: float) -> str:
    total = int(round(minutes))
    hours, mins = divmod(total, 60)
    return f"{hours}h {mins:02d}m" if hours else f"{mins} min"


# --- 2D MaxRects ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Item:
    key: str
    w: float
    h: float
    can_rotate: bool


def _maxrects(items: list[_Item], bin_w: float, bin_h: float) -> dict[str, tuple[float, float, bool]] | None:
    """Place every item or return None. Values: (x, y, rotated)."""
    free = [(0.0, 0.0, bin_w, bin_h)]
    placed: dict[str, tuple[float, float, bool]] = {}
    for item in sorted(items, key=lambda i: (-i.w * i.h, -max(i.w, i.h), i.key)):
        best = None
        for fi, (fx, fy, fw, fh) in enumerate(free):
            for rotated in ((False, True) if item.can_rotate else (False,)):
                w, h = (item.h, item.w) if rotated else (item.w, item.h)
                if w <= fw + _EPS and h <= fh + _EPS:
                    score = (min(fw - w, fh - h), max(fw - w, fh - h), fy, fx, rotated, fi)
                    if best is None or score < best[0]:
                        best = (score, fx, fy, w, h, rotated)
        if best is None:
            return None
        _, x, y, w, h, rotated = best
        placed[item.key] = (x, y, rotated)
        used = (x, y, x + w, y + h)
        new_free = []
        for fx, fy, fw, fh in free:
            fx1, fy1 = fx + fw, fy + fh
            if used[0] >= fx1 - _EPS or used[2] <= fx + _EPS or used[1] >= fy1 - _EPS or used[3] <= fy + _EPS:
                new_free.append((fx, fy, fw, fh))
                continue
            if used[0] > fx + _EPS:
                new_free.append((fx, fy, used[0] - fx, fh))
            if used[2] < fx1 - _EPS:
                new_free.append((used[2], fy, fx1 - used[2], fh))
            if used[1] > fy + _EPS:
                new_free.append((fx, fy, fw, used[1] - fy))
            if used[3] < fy1 - _EPS:
                new_free.append((fx, used[3], fw, fy1 - used[3]))
        free = [r for i, r in enumerate(new_free)
                if not any(j != i and _contains(o, r) and (o != r or j < i) for j, o in enumerate(new_free))]
    return placed


def _contains(outer: tuple[float, ...], inner: tuple[float, ...]) -> bool:
    return (inner[0] >= outer[0] - _EPS and inner[1] >= outer[1] - _EPS
            and inner[0] + inner[2] <= outer[0] + outer[2] + _EPS and inner[1] + inner[3] <= outer[1] + outer[3] + _EPS)


# --- packing ------------------------------------------------------------------------------


@dataclass
class _Part:
    key: str
    spec: PlatePartSpec
    w: float
    h: float
    z: float
    brim: float
    minutes: float
    grams: float
    origin: tuple[float, float, float]


def _measure(specs: list[PlatePartSpec], printer: PrinterProfile, material: MaterialProfile,
             layer_height_mm: float, estimate_mode: str) -> tuple[list[_Part], str, list[str]]:
    import trimesh

    from dana.plugins.manufacturing.readiness import brim_analysis
    from dana.plugins.manufacturing.slicer_backends import estimate, mesh_stats

    quality = quality_for_layer(layer_height_mm)
    parts: list[_Part] = []
    sources: set[str] = set()
    notes: list[str] = []
    for spec in specs:
        if spec.quantity < 1:
            raise PackingError(f"{spec.name}: quantity must be at least 1")
        mesh = trimesh.load(spec.path, force="mesh")
        est = estimate(spec.path, printer, material, quality, mode=estimate_mode, stats=mesh_stats(mesh))
        sources.add(est.estimate_source)
        notes += [f"{spec.name}: {n}" for n in est.notes]
        brim = brim_analysis(mesh, material)
        lo, hi = mesh.bounds
        for copy in range(spec.quantity):
            key = spec.name if spec.quantity == 1 else f"{spec.name}#{copy + 1}"
            parts.append(_Part(key, spec, float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2]),
                               float(brim["width_mm"]), est.print_time_min, est.filament_g,
                               (float(lo[0]), float(lo[1]), float(lo[2]))))
    source = sources.pop() if len(sources) == 1 else "mixed"
    return parts, source, notes


def _oversize_error(part: _Part, printer: PrinterProfile) -> PackingError:
    extents = [part.w + 2 * part.brim, part.h + 2 * part.brim, part.z]
    bigger = [p.display_name for p in sorted(all_printers().values(), key=lambda p: p.bed_x_mm * p.bed_y_mm)
              if p.id != printer.id and bed_fit(extents, p)["fits"]]
    ux, uy = printer.usable_bed_xy()
    what = (f"{part.spec.name} is {part.w:g} x {part.h:g} x {part.z:g} mm"
            + (f" with a {part.brim:g} mm brim" if part.brim else "")
            + f"; the {printer.display_name} takes {ux:g} x {uy:g} x {printer.max_z_mm:g} mm")
    tip = f" Printers that fit it: {', '.join(bigger)}." if bigger else " No bundled printer fits it; split the part."
    return PackingError(what + "." + tip)


def _fits_one_plate(parts: list[_Part], bin_w: float, bin_h: float, spacing: float) -> dict | None:
    items = [_Item(p.key, p.w + 2 * p.brim + spacing, p.h + 2 * p.brim + spacing, p.spec.allow_rotate_90) for p in parts]
    return _maxrects(items, bin_w + spacing, bin_h + spacing)


def _partition(parts: list[_Part], bin_w: float, bin_h: float, spacing: float,
               budget: float | None) -> list[list[_Part]]:
    order = sorted(parts, key=lambda p: (-p.minutes, -p.w * p.h, p.key))
    cache: dict[tuple[str, ...], bool] = {}

    def ok(group: list[_Part]) -> bool:
        key = tuple(sorted(p.key for p in group))
        if key not in cache:
            cache[key] = ((budget is None or sum(p.minutes for p in group) <= budget + _EPS)
                          and _fits_one_plate(group, bin_w, bin_h, spacing) is not None)
        return cache[key]

    if len(order) <= EXACT_SEARCH_MAX_PARTS:
        total = sum(p.minutes for p in order)
        lower = max(1, math.ceil(total / budget - 1e-9)) if budget else 1
        for plates in range(lower, len(order) + 1):
            groups: list[list[_Part]] = [[] for _ in range(plates)]

            def place(i: int) -> bool:
                if i == len(order):
                    return True
                seen_empty = False
                for g in groups:
                    if not g:
                        if seen_empty:
                            continue  # empty plates are interchangeable
                        seen_empty = True
                    g.append(order[i])
                    if ok(g) and place(i + 1):
                        return True
                    g.pop()
                return False

            if place(0):
                return [g for g in groups if g]
    plates_ffd: list[list[_Part]] = []
    for part in order:
        for group in plates_ffd:
            if ok([*group, part]):
                group.append(part)
                break
        else:
            plates_ffd.append([part])
    return plates_ffd


def _clearances(placements: list[Placement]) -> float | None:
    best = None
    for a, b in itertools.combinations(placements, 2):
        ax0, ay0, ax1, ay1 = a.footprint()
        bx0, by0, bx1, by1 = b.footprint()
        gap = max(bx0 - ax1, ax0 - bx1, by0 - ay1, ay0 - by1)  # AABB separation along the open axis
        best = gap if best is None else min(best, gap)
    return None if best is None else round(best, 3)


def verify_plate(plate: Plate, printer: PrinterProfile, spacing: float) -> list[str]:
    """Problems with a plate's layout (empty when sound)."""
    problems = []
    ux, uy = printer.usable_bed_xy()
    m = printer.keepout_margin_mm if printer.bed_shape == "rect" else (printer.bed_x_mm - ux) / 2
    for p in plate.placements:
        x0, y0, x1, y1 = p.footprint()
        if x0 < m - _EPS or y0 < m - _EPS or x1 > m + ux + _EPS or y1 > m + uy + _EPS:
            problems.append(f"{p.name} leaves the usable bed")
        if p.size_mm[2] > printer.max_z_mm + _EPS:
            problems.append(f"{p.name} is taller than {printer.max_z_mm:g} mm")
    if plate.min_clearance_mm is not None and plate.min_clearance_mm < spacing - 1e-3:
        problems.append(f"parts only {plate.min_clearance_mm:g} mm apart (< {spacing:g} mm)")
    return problems


def pack_plates(
    parts: list[PlatePartSpec],
    printer: PrinterProfile,
    material: MaterialProfile,
    *,
    part_spacing_mm: float = DEFAULT_SPACING_MM,
    max_plate_time_min: float | None = None,
    layer_height_mm: float = DEFAULT_LAYER_HEIGHT_MM,
    estimate_mode: str = "analytical",
) -> PackResult:
    if not parts:
        raise PackingError("no parts to pack")
    if part_spacing_mm < 0:
        raise PackingError("part spacing can't be negative")
    measured, source, notes = _measure(parts, printer, material, layer_height_mm, estimate_mode)
    ux, uy = printer.usable_bed_xy()
    for part in measured:
        if part.z > printer.max_z_mm + _EPS or _fits_one_plate([part], ux, uy, 0.0) is None:
            raise _oversize_error(part, printer)
        if max_plate_time_min is not None and part.minutes > max_plate_time_min + _EPS:
            raise PackingError(
                f"{part.spec.name} alone takes ~{part.minutes:.0f} min on the {printer.display_name}, over the "
                f"{max_plate_time_min:g} min cap; use a faster printer, a thicker layer, or split the part")
    groups = _partition(measured, ux, uy, part_spacing_mm, max_plate_time_min)
    ox = oy = printer.keepout_margin_mm if printer.bed_shape == "rect" else (printer.bed_x_mm - ux) / 2

    plates = []
    for index, group in enumerate(groups, start=1):
        layout = _fits_one_plate(group, ux, uy, part_spacing_mm)
        assert layout is not None  # _partition only returns groups that fit
        by_key = {p.key: p for p in group}

        def outer(key: str) -> tuple[float, float]:
            part, (_, _, rotated) = by_key[key], layout[key]
            w, h = (part.h, part.w) if rotated else (part.w, part.h)
            return layout[key][0] + w + 2 * part.brim, layout[key][1] + h + 2 * part.brim

        # Centre the packed block on the usable bed (MaxRects packs into a corner).
        used_w = max(outer(k)[0] for k in layout)
        used_h = max(outer(k)[1] for k in layout)
        cx, cy = round((ux - used_w) / 2, 3), round((uy - used_h) / 2, 3)
        placements = []
        for part in sorted(group, key=lambda p: (layout[p.key][1], layout[p.key][0], p.key)):
            x, y, rotated = layout[part.key]
            w, h = (part.h, part.w) if rotated else (part.w, part.h)
            placements.append(Placement(
                name=part.key, source=str(part.spec.path), x_mm=round(ox + cx + x + part.brim, 3),
                y_mm=round(oy + cy + y + part.brim, 3), rot_z_deg=90 if rotated else 0,
                size_mm=(round(w, 3), round(h, 3), round(part.z, 3)), brim_mm=part.brim,
                print_time_min=round(part.minutes, 1)))
        plate = Plate(index, placements, round(sum(p.minutes for p in group), 1),
                      round(sum(p.grams for p in group), 2), _clearances(placements))
        problems = verify_plate(plate, printer, part_spacing_mm)
        if problems:  # a packer bug, never a user error
            raise AssertionError(f"plate {index}: " + "; ".join(problems))
        plates.append(plate)
    return PackResult(printer.id, material.id, layer_height_mm, part_spacing_mm, max_plate_time_min, plates,
                      source, notes)


# --- 3MF ------------------------------------------------------------------------------------

_CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="text/plain"/>
</Types>
"""
_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def _num(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def placement_transform(p: Placement, local_size: tuple[float, float]) -> list[float]:
    """3MF row-vector transform (m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32)
    taking a part whose local min corner is the origin to its bed position."""
    if p.rot_z_deg == 90:
        # (x, y) -> (-y, x), then shift so the turned footprint starts at (x_mm, y_mm)
        return [0, 1, 0, -1, 0, 0, 0, 0, 1, p.x_mm + local_size[1], p.y_mm, 0]
    return [1, 0, 0, 0, 1, 0, 0, 0, 1, p.x_mm, p.y_mm, 0]


def export_plate_3mf(plate: Plate, out_path: str | Path, *, printer: PrinterProfile | None = None,
                     material: MaterialProfile | None = None, layer_height_mm: float = DEFAULT_LAYER_HEIGHT_MM,
                     title: str | None = None) -> Path:
    import numpy as np
    import trimesh

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meshes: dict[str, Any] = {}
    objects, items = [], []
    for obj_id, p in enumerate(plate.placements, start=1):
        if p.source not in meshes:
            mesh = trimesh.load(p.source, force="mesh")
            mesh.apply_translation(-mesh.bounds[0])  # local min corner at the origin, bottom on z=0
            meshes[p.source] = mesh
        mesh = meshes[p.source]
        verts = "".join(f'<vertex x="{_num(x)}" y="{_num(y)}" z="{_num(z)}"/>' for x, y, z in np.asarray(mesh.vertices))
        tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in np.asarray(mesh.faces))
        objects.append(f'<object id="{obj_id}" type="model" name="{escape(p.name, {chr(34): "&quot;"})}">'
                       f"<mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object>")
        local = (float(mesh.extents[0]), float(mesh.extents[1]))
        transform = " ".join(_num(v) for v in placement_transform(p, local))
        items.append(f'<item objectid="{obj_id}" transform="{transform}" printable="1"/>')
    meta = {"Title": title or f"TolerCAD plate {plate.index}", "Application": "TolerCAD",
            "Designer": "TolerCAD plate packer"}
    if printer is not None:
        meta["Description"] = (f"{printer.display_name}, {material.display_name if material else 'any material'}, "
                               f"{layer_height_mm:g} mm layers, ~{_label(plate.print_time_min)}")
    metadata = "".join(f'<metadata name="{k}">{escape(v)}</metadata>' for k, v in meta.items())
    model = (f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="{_CORE_NS}">'
             f"{metadata}<resources>{''.join(objects)}</resources><build>{''.join(items)}</build></model>\n")
    config = None
    if printer is not None and material is not None:
        from dana.plugins.manufacturing.slicer_backends import PrusaSlicerBackend, SlicerUnavailable

        backend = PrusaSlicerBackend()
        if backend.available_for(printer, material):
            try:
                text, _notes, _expected = backend.config_text(printer, material, quality_for_layer(layer_height_mm))
                config = "; generated by TolerCAD from PrusaSlicer vendor presets\n" + "".join(
                    f"; {line}\n" for line in text.splitlines() if line.strip())
            except SlicerUnavailable:
                config = None
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("3D/3dmodel.model", model)
        if config:
            zf.writestr("Metadata/Slic3r_PE.config", config)
    tmp.replace(out_path)
    return out_path


# --- G-code ------------------------------------------------------------------------------------

CONFIRM_MESSAGE = (
    "G-code is machine code for one exact printer, nozzle and material. Confirm that the selected "
    "printer profile matches your machine (confirm_machine_match=True) before exporting it."
)


def export_gcode(
    model_path: str | Path,
    out_path: str | Path,
    *,
    printer_profile_id: str,
    material_id: str,
    layer_height_mm: float,
    confirm_machine_match: bool,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Slice ``model_path`` (an STL, or a plate 3MF whose layout is kept)
    into ``out_path``. Refuses unless ``confirm_machine_match`` is True and a
    real slicer has presets for this printer + material; returns
    ``{"ok": False, "error", "code"}`` instead of raising. ``code`` is
    "unconfirmed" (HTTP 400) or "no_slicer" (HTTP 503)."""
    from dana.plugins.manufacturing.profiles import get_material, get_printer
    from dana.plugins.manufacturing.slicer_backends import SLICE_TIMEOUT_S, SlicerUnavailable, verified_backend_for

    if confirm_machine_match is not True:
        return {"ok": False, "code": "unconfirmed", "error": CONFIRM_MESSAGE}
    try:
        printer, material = get_printer(printer_profile_id), get_material(material_id)
        quality = quality_for_layer(float(layer_height_mm))
    except (KeyError, ValueError) as exc:
        return {"ok": False, "code": "bad_request", "error": str(exc)}
    backend = verified_backend_for(printer, material)
    if backend is None:
        return {"ok": False, "code": "no_slicer", "error": (
            f"No installed slicer has presets for the {printer.display_name} with {material.display_name}, so no "
            "G-code was written (TolerCAD never writes G-code without a real slicer). Export the .3mf plate and "
            "slice it in your printer's own slicer, or install PrusaSlicer/OrcaSlicer.")}
    model_path, out_path = Path(model_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = backend.slice_to(model_path, out_path, printer, material, quality,
                                  keep_positions=model_path.suffix.lower() == ".3mf",
                                  timeout=timeout or SLICE_TIMEOUT_S)
    except SlicerUnavailable as exc:
        out_path.unlink(missing_ok=True)
        return {"ok": False, "code": "slicer_failed", "error": str(exc)}
    if not result["verified"]:
        out_path.unlink(missing_ok=True)
        problems = "; ".join(result.get("problems") or ())
        return {"ok": False, "code": "machine_mismatch", "error": (
            f"The slicer wrote G-code for {result['header_printer']!r}, not {result['expected_printer']!r}"
            + (f" ({problems})" if problems else "") + "; it was deleted.")}
    est = result["estimates"]
    facts = result.get("facts") or {}
    return {
        "ok": True,
        "gcode_path": str(out_path),
        "backend_name": backend.name,
        "estimate_source": "slicer_verified",
        "print_time_s": est.get("print_time_s"),
        "filament_g": est.get("filament_g"),
        "filament_m": est.get("filament_m"),
        "layers": facts.get("layers"),
        "supports_enabled": result.get("supports_enabled", False),
        "brim_width_mm": float(facts["brim_width"]) if facts.get("brim_width") else 0.0,
        "machine": {"printer_settings_id": result["header_printer"], "printer_id": printer.id,
                    "printer_model": facts.get("printer_model"), "print_settings_id": facts.get("print_settings_id"),
                    "filament_settings_id": facts.get("filament_settings_id"), "generated_by": facts.get("generated_by"),
                    "nozzle_diameter_mm": printer.nozzle_diameter_mm, "material_id": material.id,
                    "layer_height_mm": quality.layer_height_mm, "gcode_dialect": printer.gcode_dialect,
                    "gcode_format": "ascii"},
        "warnings": [
            f"Only for a {printer.display_name} with a {printer.nozzle_diameter_mm:g} mm nozzle and "
            f"{material.display_name}; check the first layer before walking away.",
            *result["notes"],
            *(f"slicer stability warning: {s}" for s in result["stability_issues"]),
        ],
    }
