"""Vendor-neutral printer, material and print-quality profiles.

Nothing here talks to a slicer. A ``PrinterProfile`` describes the machine
(bed, height, nozzle, kinematics, a realistic flow ceiling); a
``MaterialProfile`` the filament (density, warp risk, whether it needs an
enclosure, price); a ``PrintQualityPreset`` the layer settings. Slicer-specific
preset names live only in ``PrinterProfile.slicer_hints`` and are used by
``slicer_backends``.

The bundled printers cover the common ecosystems. Users add their own as JSON
or YAML files in ``DANA_PRINTER_PROFILE_DIR`` (default
``<workspace>/printer_profiles/``), one file holding either a single printer,
a list, or ``{"printers": [...], "materials": [...]}``; a file profile with a
bundled id replaces the bundled one. Bad files are skipped and reported, never
raised.

``recommend_printers`` ranks printers for a part deterministically, with a
pass / warn / reject status and plain reasons (bed fit, enclosure need,
time-cap margin).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PROFILE_DIR_ENV = "DANA_PRINTER_PROFILE_DIR"

BED_SHAPES = ("rect", "circle")
WARP_RISKS = ("low", "medium", "high")
DEFAULT_LAYER_HEIGHT_MM = 0.20


@dataclass(frozen=True)
class PrinterProfile:
    id: str
    display_name: str
    manufacturer: str
    bed_shape: str  # "rect" | "circle" (circle: bed_x_mm = bed_y_mm = diameter)
    bed_x_mm: float
    bed_y_mm: float
    max_z_mm: float
    keepout_margin_mm: float
    nozzle_diameter_mm: float
    min_wall_mm: float
    # A realistic hotend ceiling for PLA with the stock nozzle (mm³/s), the
    # figure slicer profiles cap extrusion at; the analytical estimator runs
    # at a fraction of it (see slicer_backends.AnalyticalBackend).
    max_volumetric_flow_mm3_s: float
    kinematics: str  # e.g. "corexy", "bedslinger", "bedslinger_input_shaper", "cartesian_gantry"
    heated_bed: bool
    enclosed: bool
    gcode_dialect: str  # "prusa" | "bambu" | "klipper" | "griffin" | "marlin"
    filament_diameter_mm: float = 1.75
    # Seconds per layer for travel, retraction, layer change and acceleration,
    # on top of extrusion time. 7 s fits real MK4 slices (slicer_backends).
    layer_overhead_s: float = 7.0
    slicer_hints: Mapping[str, Any] = field(default_factory=dict)

    def usable_bed_xy(self) -> tuple[float, float]:
        """Printable XY rectangle after the keep-out margin. A round bed gives
        the square inscribed in its usable circle (conservative)."""
        if self.bed_shape == "circle":
            radius = self.bed_x_mm / 2 - self.keepout_margin_mm
            side = max(0.0, radius * math.sqrt(2))
            return side, side
        return (max(0.0, self.bed_x_mm - 2 * self.keepout_margin_mm),
                max(0.0, self.bed_y_mm - 2 * self.keepout_margin_mm))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["slicer_hints"] = dict(self.slicer_hints)
        out["usable_bed_xy_mm"] = [round(v, 2) for v in self.usable_bed_xy()]
        return out


@dataclass(frozen=True)
class MaterialProfile:
    id: str
    display_name: str
    density_g_cm3: float
    warp_risk: str  # "low" | "medium" | "high"
    requires_enclosure: bool
    cost_per_kg_usd: float
    # Fraction of the printer's PLA flow ceiling this material sustains.
    flow_factor: float = 1.0
    nozzle_temp_c: int = 210
    bed_temp_c: int = 60

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrintQualityPreset:
    id: str
    layer_height_mm: float
    perimeters: int = 2
    infill_fraction: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_PRUSA_MK4S_HINTS = {
    "prusaslicer": {
        "vendor": "PrusaResearch",
        "printer": "Original Prusa MK4S 0.4 nozzle",
        "print": "0.20mm STRUCTURAL @MK4S 0.4",
        "filaments": {
            "pla": "Generic PLA @PGIS",
            "petg": "Generic PETG @PGIS",
            "abs": "Generic ABS @MK4S",
            "asa": "Prusament ASA @MK4S",
            "tpu": "Prusament TPU 95A @MK4S",
        },
    },
}

# The MK4S with Prusa's 0.4 mm high-flow (HF) nozzle. Its start G-code
# declares the nozzle (M862.1 ... F1), so firmware warns when the presets and
# the fitted nozzle disagree; this is the profile for an HF-fitted printer.
# Prusa ships no 0.20 mm STRUCTURAL preset for HF0.4, so 0.20 mm SPEED it is.
# Checked against PrusaSlicer 2.9.7's bundled PrusaResearch.ini; there is no
# TPU preset for the HF nozzle, so TPU falls back to the analytical estimate.
_PRUSA_MK4S_HF_HINTS = {
    "prusaslicer": {
        "vendor": "PrusaResearch",
        "printer": "Original Prusa MK4S HF0.4 nozzle",
        "print": "0.20mm SPEED @MK4S HF0.4",
        "filaments": {
            "pla": "Generic PLA @MK4S HF0.4",
            "petg": "Generic PETG @MK4S HF0.4",
            "abs": "Generic ABS @MK4S HF0.4",
            "asa": "Prusament ASA @MK4S HF0.4",
        },
    },
}

BUNDLED_PRINTERS: tuple[PrinterProfile, ...] = (
    PrinterProfile(
        id="prusa_mk4s", display_name="Prusa MK4S", manufacturer="Prusa Research",
        bed_shape="rect", bed_x_mm=250, bed_y_mm=210, max_z_mm=220, keepout_margin_mm=5,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=15,
        kinematics="bedslinger_input_shaper", heated_bed=True, enclosed=False, gcode_dialect="prusa",
        slicer_hints=_PRUSA_MK4S_HINTS,
    ),
    PrinterProfile(
        id="prusa_mk4s_hf", display_name="Prusa MK4S (HF 0.4 nozzle)", manufacturer="Prusa Research",
        bed_shape="rect", bed_x_mm=250, bed_y_mm=210, max_z_mm=220, keepout_margin_mm=5,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=21,
        kinematics="bedslinger_input_shaper", heated_bed=True, enclosed=False, gcode_dialect="prusa",
        slicer_hints=_PRUSA_MK4S_HF_HINTS,
    ),
    PrinterProfile(
        id="bambu_p1s_x1c", display_name="Bambu Lab P1S / X1C", manufacturer="Bambu Lab",
        bed_shape="rect", bed_x_mm=256, bed_y_mm=256, max_z_mm=256, keepout_margin_mm=5,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=21,
        kinematics="corexy", heated_bed=True, enclosed=True, gcode_dialect="bambu", layer_overhead_s=4.0,
        slicer_hints={"orcaslicer": {"vendor": "BBL", "machine": "Bambu Lab P1S 0.4 nozzle",
                                     "process": "0.20mm Standard @BBL X1C",
                                     "filament": "Bambu PLA Basic @BBL X1C"}},
    ),
    PrinterProfile(
        id="bambu_a1_mini", display_name="Bambu Lab A1 mini", manufacturer="Bambu Lab",
        bed_shape="rect", bed_x_mm=180, bed_y_mm=180, max_z_mm=180, keepout_margin_mm=3,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=18,
        kinematics="bedslinger_input_shaper", heated_bed=True, enclosed=False, gcode_dialect="bambu",
        layer_overhead_s=5.0,
        slicer_hints={"orcaslicer": {"vendor": "BBL", "machine": "Bambu Lab A1 mini 0.4 nozzle",
                                     "process": "0.20mm Standard @BBL A1M",
                                     "filament": "Bambu PLA Basic @BBL A1M"}},
    ),
    PrinterProfile(
        id="voron_2_4_300", display_name="Voron 2.4 (300 mm)", manufacturer="Voron Design (DIY)",
        bed_shape="rect", bed_x_mm=300, bed_y_mm=300, max_z_mm=280, keepout_margin_mm=5,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=24,
        kinematics="corexy", heated_bed=True, enclosed=True, gcode_dialect="klipper", layer_overhead_s=4.0,
        slicer_hints={"orcaslicer": {"vendor": "Voron", "machine": "Voron 2.4 300 0.4 nozzle",
                                     "process": "0.20mm Standard @Voron", "filament": "Voron Generic PLA"}},
    ),
    PrinterProfile(
        id="ultimaker_s7", display_name="UltiMaker S7", manufacturer="UltiMaker",
        bed_shape="rect", bed_x_mm=330, bed_y_mm=240, max_z_mm=300, keepout_margin_mm=5,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=12,
        kinematics="cartesian_gantry", heated_bed=True, enclosed=True, gcode_dialect="griffin",
        filament_diameter_mm=2.85, layer_overhead_s=8.0,
    ),
    PrinterProfile(
        id="generic_marlin_220", display_name="Generic Marlin 220 (bed slinger)", manufacturer="Generic",
        bed_shape="rect", bed_x_mm=220, bed_y_mm=220, max_z_mm=250, keepout_margin_mm=5,
        nozzle_diameter_mm=0.4, min_wall_mm=0.8, max_volumetric_flow_mm3_s=8,
        kinematics="bedslinger", heated_bed=True, enclosed=False, gcode_dialect="marlin", layer_overhead_s=8.0,
    ),
)

BUNDLED_MATERIALS: tuple[MaterialProfile, ...] = (
    MaterialProfile("pla", "PLA", 1.24, "low", False, 20.0, flow_factor=1.0, nozzle_temp_c=215, bed_temp_c=60),
    MaterialProfile("petg", "PETG", 1.27, "medium", False, 22.0, flow_factor=0.8, nozzle_temp_c=240, bed_temp_c=80),
    MaterialProfile("abs", "ABS", 1.04, "high", True, 20.0, flow_factor=0.9, nozzle_temp_c=255, bed_temp_c=100),
    MaterialProfile("asa", "ASA", 1.07, "high", True, 28.0, flow_factor=0.9, nozzle_temp_c=260, bed_temp_c=100),
    MaterialProfile("tpu", "TPU 95A", 1.21, "low", False, 35.0, flow_factor=0.3, nozzle_temp_c=230, bed_temp_c=50),
)

QUALITY_PRESETS: tuple[PrintQualityPreset, ...] = (
    PrintQualityPreset("detail_0.12", 0.12),
    PrintQualityPreset("standard_0.20", 0.20),
    PrintQualityPreset("draft_0.28", 0.28),
)


def quality_for_layer(layer_height_mm: float) -> PrintQualityPreset:
    """The bundled preset at this layer height, or a standard-shaped one."""
    for preset in QUALITY_PRESETS:
        if math.isclose(preset.layer_height_mm, layer_height_mm, abs_tol=1e-6):
            return preset
    if not 0.04 <= layer_height_mm <= 0.6:
        raise ValueError(f"layer height {layer_height_mm} mm is outside 0.04-0.6 mm")
    return PrintQualityPreset(f"custom_{layer_height_mm:g}", float(layer_height_mm))


# --- loading ------------------------------------------------------------------


def profile_dir() -> Path:
    override = (os.environ.get(PROFILE_DIR_ENV) or "").strip()
    if override:
        return Path(override)
    from dana.plugins.os import file_system

    return file_system._SANDBOX_ROOT / "printer_profiles"


def _build(cls: type, raw: Mapping[str, Any]) -> Any:
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - names)
    if unknown:
        raise ValueError(f"unknown field(s) {unknown}")
    obj = cls(**dict(raw))
    _validate(obj)
    return obj


def _validate(obj: PrinterProfile | MaterialProfile) -> None:
    if not str(obj.id).strip() or not str(obj.id).replace("_", "").replace("-", "").replace(".", "").isalnum():
        raise ValueError(f"id {obj.id!r} must be letters, digits, '_', '-' or '.'")
    if isinstance(obj, PrinterProfile):
        if obj.bed_shape not in BED_SHAPES:
            raise ValueError(f"{obj.id}: bed_shape must be one of {BED_SHAPES}")
        positive = ("bed_x_mm", "bed_y_mm", "max_z_mm", "nozzle_diameter_mm", "min_wall_mm",
                    "max_volumetric_flow_mm3_s", "filament_diameter_mm")
        for name in positive:
            if not float(getattr(obj, name)) > 0:
                raise ValueError(f"{obj.id}: {name} must be > 0")
        if obj.keepout_margin_mm < 0 or obj.layer_overhead_s < 0:
            raise ValueError(f"{obj.id}: keepout_margin_mm and layer_overhead_s must be >= 0")
        if min(obj.usable_bed_xy()) <= 0:
            raise ValueError(f"{obj.id}: keepout margin leaves no usable bed")
    else:
        if obj.warp_risk not in WARP_RISKS:
            raise ValueError(f"{obj.id}: warp_risk must be one of {WARP_RISKS}")
        if not obj.density_g_cm3 > 0 or obj.cost_per_kg_usd < 0 or not 0 < obj.flow_factor <= 1.5:
            raise ValueError(f"{obj.id}: density must be > 0, cost >= 0, flow_factor in (0, 1.5]")


def _read_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml

    return yaml.safe_load(text)


def load_custom_profiles(directory: Path | None = None) -> dict[str, Any]:
    """``{"printers": [...], "materials": [...], "errors": [...]}`` from the
    JSON/YAML files in ``directory`` (default ``profile_dir()``)."""
    directory = directory or profile_dir()
    printers: list[PrinterProfile] = []
    materials: list[MaterialProfile] = []
    errors: list[str] = []
    if not directory.is_dir():
        return {"printers": printers, "materials": materials, "errors": errors}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".json", ".yaml", ".yml"} or not path.is_file():
            continue
        try:
            data = _read_file(path)
        except Exception as exc:  # noqa: BLE001 - a bad file is reported, not fatal
            errors.append(f"{path.name}: unreadable ({exc})")
            continue
        if isinstance(data, Mapping) and ("printers" in data or "materials" in data):
            groups = [(PrinterProfile, data.get("printers") or []), (MaterialProfile, data.get("materials") or [])]
        else:
            groups = [(PrinterProfile, data if isinstance(data, list) else [data])]
        for cls, items in groups:
            for i, raw in enumerate(items):
                try:
                    if not isinstance(raw, Mapping):
                        raise ValueError("entry is not an object")
                    obj = _build(cls, raw)
                except (TypeError, ValueError) as exc:
                    errors.append(f"{path.name}[{i}]: {exc}")
                    continue
                (printers if cls is PrinterProfile else materials).append(obj)
    return {"printers": printers, "materials": materials, "errors": errors}


def all_printers(directory: Path | None = None) -> dict[str, PrinterProfile]:
    out = {p.id: p for p in BUNDLED_PRINTERS}
    out.update({p.id: p for p in load_custom_profiles(directory)["printers"]})
    return out


def all_materials(directory: Path | None = None) -> dict[str, MaterialProfile]:
    out = {m.id: m for m in BUNDLED_MATERIALS}
    out.update({m.id: m for m in load_custom_profiles(directory)["materials"]})
    return out


def get_printer(printer_id: str, directory: Path | None = None) -> PrinterProfile:
    printers = all_printers(directory)
    if printer_id not in printers:
        raise KeyError(f"unknown printer {printer_id!r}; known: {', '.join(sorted(printers))}")
    return printers[printer_id]


def get_material(material_id: str, directory: Path | None = None) -> MaterialProfile:
    materials = all_materials(directory)
    key = (material_id or "").strip().lower()
    if key not in materials:
        raise KeyError(f"unknown material {material_id!r}; known: {', '.join(sorted(materials))}")
    return materials[key]


# --- fit + recommendation -------------------------------------------------------------


def bed_fit(extents_mm: Sequence[float], printer: PrinterProfile) -> dict[str, Any]:
    """Whether a part's XY footprint and height fit the usable bed, trying a
    90° turn, with the remaining margin per axis (negative = overflow)."""
    x, y, z = (float(v) for v in extents_mm[:3])
    ux, uy = printer.usable_bed_xy()
    straight = (ux - x, uy - y)
    turned = (ux - y, uy - x)
    use_turn = min(turned) > min(straight)
    mx, my = turned if use_turn else straight
    mz = printer.max_z_mm - z
    fits = mx >= 0 and my >= 0 and mz >= 0
    return {
        "fits": fits,
        "rotated_90": bool(use_turn and fits),
        "margin_mm": {"x": round(mx, 2), "y": round(my, 2), "z": round(mz, 2)},
        "usable_bed_mm": [round(ux, 2), round(uy, 2), round(printer.max_z_mm, 2)],
    }


def recommend_printers(
    part_extents_mm: Sequence[float],
    material_id: str,
    max_time_min: float | None = None,
    *,
    print_time_min: Mapping[str, float] | None = None,
    printers: Iterable[PrinterProfile] | None = None,
    materials: Mapping[str, MaterialProfile] | None = None,
) -> list[dict[str, Any]]:
    """Rank printers for a part: rejects (does not fit) last, then warnings,
    then passes; within a status, more bed margin first, then faster.

    ``print_time_min`` maps printer id -> estimated minutes (e.g. from
    ``slicer_backends.estimate``); without it a time cap can't be checked and
    says so. A material that needs an enclosure on an open printer is a
    warning, not a rejection: it can print, it is just likely to warp."""
    material_pool = materials if materials is not None else all_materials()
    key = material_id.strip().lower()
    if key not in material_pool:
        raise KeyError(f"unknown material {material_id!r}; known: {', '.join(sorted(material_pool))}")
    material = material_pool[key]
    pool = list(printers) if printers is not None else list(all_printers().values())
    ranked = []
    for printer in pool:
        fit = bed_fit(part_extents_mm, printer)
        reasons: list[str] = []
        status = "pass"
        if not fit["fits"]:
            status = "reject"
            over = [axis for axis, m in fit["margin_mm"].items() if m < 0]
            reasons.append(
                f"does not fit: {', '.join(over)} over by "
                + ", ".join(f"{-fit['margin_mm'][a]:g} mm" for a in over)
                + f" (usable {fit['usable_bed_mm'][0]:g} x {fit['usable_bed_mm'][1]:g} x {fit['usable_bed_mm'][2]:g} mm)"
            )
        else:
            reasons.append(
                f"fits{' turned 90°' if fit['rotated_90'] else ''} with {min(fit['margin_mm']['x'], fit['margin_mm']['y']):g} mm XY "
                f"and {fit['margin_mm']['z']:g} mm Z to spare"
            )
        if material.requires_enclosure and not printer.enclosed:
            if status == "pass":
                status = "warn"
            reasons.append(f"{material.display_name} warps on an open printer; an enclosure is recommended")
        minutes = (print_time_min or {}).get(printer.id)
        if max_time_min is not None:
            if minutes is None:
                if status == "pass":
                    status = "warn"
                reasons.append(f"time cap {max_time_min:g} min not checked: no estimate")
            elif minutes > max_time_min:
                if status != "reject":
                    status = "warn"
                reasons.append(f"~{minutes:.0f} min is over the {max_time_min:g} min cap; split across plates")
            else:
                reasons.append(f"~{minutes:.0f} min leaves {max_time_min - minutes:.0f} min under the {max_time_min:g} min cap")
        ranked.append({
            "printer_id": printer.id,
            "display_name": printer.display_name,
            "status": status,
            "reasons": reasons,
            "fit": fit,
            "print_time_min": None if minutes is None else round(minutes, 1),
        })
    order = {"pass": 0, "warn": 1, "reject": 2}
    ranked.sort(key=lambda r: (
        order[r["status"]],
        -min(r["fit"]["margin_mm"]["x"], r["fit"]["margin_mm"]["y"]) if r["status"] == "reject" else 0,
        r["print_time_min"] if r["print_time_min"] is not None else math.inf,
        -min(r["fit"]["margin_mm"]["x"], r["fit"]["margin_mm"]["y"]),
        r["printer_id"],
    ))
    return ranked
