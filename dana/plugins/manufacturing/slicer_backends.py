"""Pluggable print-time / filament estimators with an honest source label.

Three backends:

* ``PrusaSlicerBackend`` - the PrusaSlicer CLI, found the way
  ``dana.plugins.hardware.slicer`` finds it. The printer's
  ``slicer_hints["prusaslicer"]`` names vendor presets; their ``inherits``
  chains are flattened into one ``--load``-able .ini because the CLI's
  ``--printer-profile`` falls back to "- default FFF -" (a 200 mm bed) without
  saying so. A slice only counts as verified when the G-code header names the
  expected printer.
* ``OrcaSlicerBackend`` - the OrcaSlicer CLI (Bambu, Voron, Creality, Prusa
  system profiles) with ``slicer_hints["orcaslicer"]``; JSON profiles are
  flattened the same way. Only tested against a scripted subprocess here.
* ``AnalyticalBackend`` - no binary at all. Extruded volume = shell
  (surface area x wall thickness) + infill share of the interior; time =
  volume / effective flow + layers x per-layer overhead. The effective flow is
  half the printer's flow ceiling at 0.20 mm layers, scaled by layer height
  and the material's flow factor. On a Prusa MK4 (15 mm³/s, 7 s per layer) it
  matched real PrusaSlicer 2.9.7 slices of the four print-pack parts within
  about 5 % (see tests); for other printers it is an estimate, not a
  calibration.

Every result says ``estimate_source`` ("slicer_verified" or
"analytical_estimate") and ``backend_name``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from dana.plugins.manufacturing.profiles import MaterialProfile, PrinterProfile, PrintQualityPreset

SLICER_VERIFIED = "slicer_verified"
ANALYTICAL = "analytical_estimate"

ANALYTICAL_FLOW_EFFICIENCY = 0.5  # share of the flow ceiling held on average at 0.20 mm
ANALYTICAL_MAX_EFFICIENCY = 0.8
REFERENCE_LAYER_MM = 0.20
SLICE_TIMEOUT_S = 300.0
PRUSA_VENDOR_INI_ENV = "DANA_PRUSA_VENDOR_INI"
ORCA_PATH_ENV = "DANA_ORCA_PATH"
ORCA_PROFILES_ENV = "DANA_ORCA_PROFILES_DIR"


@dataclass
class SliceEstimate:
    estimate_source: str
    backend_name: str
    print_time_s: float
    filament_g: float
    filament_mm3: float
    filament_m: float
    material_cost_usd: float
    layer_height_mm: float
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def print_time_min(self) -> float:
        return self.print_time_s / 60.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["print_time_min"] = round(self.print_time_min, 1)
        out["print_time_label"] = time_label(self.print_time_s)
        return out


def time_label(seconds: float) -> str:
    minutes = int(round(seconds / 60.0))
    hours, mins = divmod(minutes, 60)
    return f"{hours}h {mins:02d}m" if hours else f"{mins} min"


def _filament_numbers(mm3: float, printer: PrinterProfile, material: MaterialProfile) -> dict[str, float]:
    grams = mm3 * material.density_g_cm3 / 1000.0
    cross_section = math.pi * (printer.filament_diameter_mm / 2) ** 2
    return {
        "filament_g": round(grams, 2),
        "filament_mm3": round(mm3, 1),
        "filament_m": round(mm3 / cross_section / 1000.0, 2),
        "material_cost_usd": round(grams / 1000.0 * material.cost_per_kg_usd, 2),
    }


class SlicerUnavailable(RuntimeError):
    """This backend can't serve this printer/material on this host."""


# --- analytical --------------------------------------------------------------------


def mesh_stats(mesh: Any) -> dict[str, float]:
    bounds = mesh.bounds
    return {
        "volume_mm3": float(abs(mesh.volume)),
        "area_mm2": float(mesh.area),
        "height_mm": float(bounds[1][2] - bounds[0][2]),
    }


class AnalyticalBackend:
    name = "analytical"

    def available_for(self, printer: PrinterProfile, material: MaterialProfile) -> bool:  # noqa: ARG002
        return True

    def estimate_stats(self, stats: dict[str, float], printer: PrinterProfile, material: MaterialProfile,
                       quality: PrintQualityPreset) -> SliceEstimate:
        h = quality.layer_height_mm
        shell_t = quality.perimeters * 1.125 * printer.nozzle_diameter_mm
        volume = stats["volume_mm3"]
        shell = min(volume, stats["area_mm2"] * shell_t)
        extruded = shell + (volume - shell) * quality.infill_fraction
        efficiency = min(ANALYTICAL_FLOW_EFFICIENCY * h / REFERENCE_LAYER_MM, ANALYTICAL_MAX_EFFICIENCY)
        flow = printer.max_volumetric_flow_mm3_s * material.flow_factor * efficiency
        layers = max(1, math.ceil(stats["height_mm"] / h - 1e-9))
        seconds = extruded / flow + layers * printer.layer_overhead_s
        notes = []
        if printer.id != "prusa_mk4s":
            notes.append("analytical model calibrated on a Prusa MK4; other printers are approximate")
        if not math.isclose(h, REFERENCE_LAYER_MM):
            notes.append(f"layer height {h:g} mm scales the calibrated 0.20 mm flow; approximate")
        return SliceEstimate(
            estimate_source=ANALYTICAL, backend_name=self.name, print_time_s=round(seconds, 1),
            layer_height_mm=h, notes=notes,
            details={"layers": layers, "effective_flow_mm3_s": round(flow, 2), "shell_mm3": round(shell, 1)},
            **_filament_numbers(extruded, printer, material),
        )

    def estimate(self, model_path: Path, printer: PrinterProfile, material: MaterialProfile,
                 quality: PrintQualityPreset, **_: Any) -> SliceEstimate:
        import trimesh

        mesh = trimesh.load(str(model_path), force="mesh")
        return self.estimate_stats(mesh_stats(mesh), printer, material, quality)


# --- shared slicer helpers ---------------------------------------------------------------

_SETTINGS_ID_RE = re.compile(r"^;\s*printer_settings_id\s*=\s*\"?([^\"\r\n]*)\"?\s*$", re.M)


def gcode_printer_id(gcode: str) -> str | None:
    m = _SETTINGS_ID_RE.search(gcode)
    return m.group(1).strip() if m else None


_BGCODE_MAGIC = b"GCDE"  # PrusaSlicer's binary G-code (.bgcode) file signature


def gcode_setting(gcode: str, key: str) -> str | None:
    """A ``; key = value`` line from the slicer's config block, unquoted."""
    # [ \t] not \s: an empty value ("; printer_model = ") must not read the next line.
    m = re.search(r"^;[ \t]*" + re.escape(key) + r"[ \t]*=[ \t]*(.*?)[ \t\r]*$", gcode, re.M)
    return m.group(1).strip().strip('"') if m else None


def _bed_max(bed_shape: str | None) -> tuple[float, float] | None:
    try:
        points = [tuple(float(c) for c in pt.split("x")) for pt in (bed_shape or "").split(",") if pt.strip()]
        return (max(x for x, _ in points), max(y for _, y in points)) if points else None
    except ValueError:
        return None


def check_prusa_gcode(raw: bytes, expected: dict[str, Any]) -> dict[str, Any]:
    """What a PrusaSlicer .gcode file says about itself, and every way it
    differs from ``expected`` (``printer_settings_id``, ``print_settings_id``,
    ``filament_settings_id``, ``printer_model``, ``nozzle_diameter_mm``,
    ``layer_height_mm``, ``bed_mm``). ``problems`` empty means the file is
    ASCII G-code for exactly that machine, with printed layers.

    v1.1: a ``.gcode`` holding binary ``.bgcode`` bytes, a config the CLI
    silently replaced with "- default FFF -" (a 200 mm bed), or an empty
    printer model (``M862.3 P ""``) is never reported as slicer-verified.
    Without ``text`` in the result the file was not G-code text at all."""
    if raw.startswith(_BGCODE_MAGIC):
        return {"problems": ["binary G-code (.bgcode) was written; ASCII G-code (binary_gcode = 0) is required"]}
    if b"\x00" in raw:
        return {"problems": ["the G-code contains NUL bytes; it is not ASCII text"]}
    problems: list[str] = []
    gcode = raw.decode("utf-8", errors="replace")
    first = gcode.split("\n", 1)[0].rstrip("\r")
    if not first.startswith("; generated by PrusaSlicer"):
        problems.append(f"no PrusaSlicer header (first line {first[:60]!r})")
    facts: dict[str, Any] = {key: gcode_setting(gcode, key) for key in (
        "printer_settings_id", "print_settings_id", "filament_settings_id", "printer_model", "binary_gcode",
        "support_material", "support_material_auto", "brim_width", "skirts")}
    facts["generated_by"] = first.removeprefix("; generated by ").split(" on ", 1)[0] or None
    facts["layers"] = gcode.count(";LAYER_CHANGE")
    facts["extrusion_moves"] = len(re.findall(r"^G1 [^;\n]*\bE\d*\.?\d+", gcode, re.M))
    m = re.search(r"^;\s*filament used \[mm\]\s*=\s*([\d.]+)", gcode, re.M)
    facts["filament_mm"] = float(m.group(1)) if m else None
    m = re.search(r'^M862\.3 P\s*"([^"]*)"', gcode, re.M)
    facts["model_check"] = m.group(1) if m else None
    # The firmware's nozzle check: M862.1 P<diameter> A<abrasive> F<high flow>.
    nozzle_m = re.search(r"^M862\.1 P([\d.]+)(?: A(\d))?(?: F(\d))?", gcode, re.M)
    facts["nozzle_check"] = nozzle_m.group(0) if nozzle_m else None
    facts["nozzle_high_flow"] = (gcode_setting(gcode, "nozzle_high_flow") or "").split(",")[0] or None
    for key in ("printer_settings_id", "print_settings_id", "filament_settings_id", "printer_model"):
        want = expected.get(key)
        if want and facts.get(key) != want:
            problems.append(f"{key} is {facts.get(key)!r}, expected {want!r}")
    if expected.get("printer_model") and facts["model_check"] not in (None, expected["printer_model"]):
        problems.append(f"the printer model check is M862.3 P {facts['model_check']!r}")
    want_hf = expected.get("nozzle_high_flow")
    if want_hf is not None:
        flag = "1" if want_hf else "0"
        if facts["nozzle_high_flow"] not in (None, flag):
            problems.append(f"nozzle_high_flow is {facts['nozzle_high_flow']}, expected {flag}")
        if nozzle_m and nozzle_m.group(3) is not None and nozzle_m.group(3) != flag:
            problems.append(f"the nozzle check is {facts['nozzle_check']!r}, expected F{flag}")
    if facts["binary_gcode"] not in (None, "0"):
        problems.append(f"binary_gcode = {facts['binary_gcode']}")
    for key, field in (("nozzle_diameter", "nozzle_diameter_mm"), ("layer_height", "layer_height_mm")):
        want, got = expected.get(field), gcode_setting(gcode, key)
        try:
            facts[field] = float(got.split(",")[0]) if got else None
        except ValueError:
            facts[field] = None
        if want is not None and (facts[field] is None or abs(facts[field] - float(want)) > 1e-6):
            problems.append(f"{key} is {got!r}, expected {float(want):g}")
    facts["bed_mm"] = _bed_max(gcode_setting(gcode, "bed_shape"))
    if expected.get("bed_mm") and facts["bed_mm"] != tuple(float(v) for v in expected["bed_mm"]):
        problems.append(f"bed is {facts['bed_mm']}, expected {tuple(expected['bed_mm'])} mm")
    if facts["layers"] < 1 or facts["extrusion_moves"] < 1:
        problems.append(f"no printed layers ({facts['layers']} layer changes, {facts['extrusion_moves']} extrusions)")
    return {"problems": problems, "facts": facts, "text": gcode}


def _run(command: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise SlicerUnavailable(f"slicer executable vanished: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SlicerUnavailable(f"slicer timed out after {timeout:g} s") from exc


def _tail(proc: subprocess.CompletedProcess) -> str:
    lines = [ln for ln in ((proc.stdout or "") + (proc.stderr or "")).splitlines() if ln.strip() and "=>" not in ln]
    return "\n".join(lines[-3:]) or f"exit code {proc.returncode}"


# --- PrusaSlicer -----------------------------------------------------------------------------


def find_prusaslicer() -> str | None:
    from dana.plugins.hardware.slicer import _SLICER_NAMES, windows_prusa_installs

    override = (os.environ.get("DANA_SLICER_PATH") or "").strip()
    if override and "prusa" in Path(override).name.lower():
        return override
    for name in _SLICER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    installs = windows_prusa_installs()
    return str(installs[0]) if installs else None


def _parse_ini_sections(text: str) -> dict[tuple[str, str], dict[str, str]]:
    sections: dict[tuple[str, str], dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            head = stripped[1:-1]
            current = sections.setdefault(tuple(head.split(":", 1)), {}) if ":" in head else None
        elif current is not None and "=" in line and not stripped.startswith(("#", ";")):
            key, _, value = line.partition("=")
            current[key.strip()] = value.strip()
    return sections


@lru_cache(maxsize=8)
def _vendor_sections(path: str, mtime: float) -> dict[tuple[str, str], dict[str, str]]:  # noqa: ARG001 - cache key
    return _parse_ini_sections(Path(path).read_text(encoding="utf-8", errors="replace"))


def _resolve_ini(sections: dict[tuple[str, str], dict[str, str]], kind: str, name: str,
                 seen: tuple[str, ...] = ()) -> dict[str, str]:
    if (kind, name) not in sections:
        raise SlicerUnavailable(f"vendor bundle has no [{kind}:{name}]")
    if name in seen:
        raise SlicerUnavailable(f"inherits cycle at [{kind}:{name}]")
    own = sections[(kind, name)]
    out: dict[str, str] = {}
    for parent in (p.strip() for p in own.get("inherits", "").split(";")):
        if parent:
            out.update(_resolve_ini(sections, kind, parent, (*seen, name)))
    out.update(own)
    return out


# printer_model and printer_variant are kept: the MK4S start G-code checks
# the model with M862.3 P "[printer_model]", which was empty before v1.1.
_NOT_SETTINGS = {"inherits", "compatible_printers", "compatible_printers_condition", "compatible_prints",
                 "compatible_prints_condition", "renamed_from", "alias",
                 "default_print_profile", "default_filament_profile", "printer_vendor"}


def flatten_prusa_config(vendor_ini: Path, printer: str, print_preset: str, filament: str,
                         layer_height_mm: float, *, supports: bool | None = None) -> tuple[str, list[str]]:
    """One .ini with the three presets' settings merged, plus notes on
    overrides. ``supports`` pins support generation on (automatic) or off;
    None keeps the presets' own setting."""
    sections = _vendor_sections(str(vendor_ini), vendor_ini.stat().st_mtime)
    cfg: dict[str, str] = {}
    for kind, name in (("printer", printer), ("print", print_preset), ("filament", filament)):
        cfg.update(_resolve_ini(sections, kind, name))
    for key in _NOT_SETTINGS:
        cfg.pop(key, None)
    cfg.update({"printer_settings_id": printer, "print_settings_id": print_preset,
                "filament_settings_id": f'"{filament}"', "binary_gcode": "0"})
    if supports is not None:
        flag = "1" if supports else "0"
        cfg.update({"support_material": flag, "support_material_auto": flag})
    notes = []
    preset_layer = float(cfg.get("layer_height", layer_height_mm) or layer_height_mm)
    if not math.isclose(preset_layer, layer_height_mm, abs_tol=1e-6):
        notes.append(f"print preset {print_preset!r} is {preset_layer:g} mm; layer_height overridden to {layer_height_mm:g} mm")
        cfg["layer_height"] = f"{layer_height_mm:g}"
    return "".join(f"{k} = {v}\n" for k, v in sorted(cfg.items())), notes


class PrusaSlicerBackend:
    name = "prusaslicer"

    def __init__(self, executable: str | None = None) -> None:
        self._exe = executable

    @property
    def executable(self) -> str | None:
        return self._exe or find_prusaslicer()

    def vendor_ini(self, hints: dict[str, Any]) -> Path | None:
        override = (os.environ.get(PRUSA_VENDOR_INI_ENV) or hints.get("vendor_ini") or "").strip()
        if override:
            return Path(override) if Path(override).is_file() else None
        exe = self.executable
        if not exe:
            return None
        candidate = Path(exe).resolve().parent / "resources" / "profiles" / f"{hints.get('vendor', 'PrusaResearch')}.ini"
        return candidate if candidate.is_file() else None

    def _presets(self, printer: PrinterProfile, material: MaterialProfile) -> tuple[dict[str, Any], str] | None:
        hints = dict(printer.slicer_hints.get("prusaslicer") or {})
        filament = (hints.get("filaments") or {}).get(material.id)
        if not hints.get("printer") or not hints.get("print") or not filament:
            return None
        return hints, filament

    def available_for(self, printer: PrinterProfile, material: MaterialProfile) -> bool:
        presets = self._presets(printer, material)
        return bool(presets and self.executable and self.vendor_ini(presets[0]))

    def config_text(self, printer: PrinterProfile, material: MaterialProfile,
                    quality: PrintQualityPreset, *, supports: bool | None = None) -> tuple[str, list[str], str]:
        presets = self._presets(printer, material)
        if presets is None:
            raise SlicerUnavailable(f"no PrusaSlicer presets for {printer.id} + {material.id}")
        hints, filament = presets
        vendor = self.vendor_ini(hints)
        if vendor is None:
            raise SlicerUnavailable("PrusaSlicer or its vendor profile bundle not found")
        text, notes = flatten_prusa_config(vendor, hints["printer"], hints["print"], filament, quality.layer_height_mm,
                                           supports=supports)
        return text, notes, hints["printer"]

    @staticmethod
    def expected_header(text: str, printer: PrinterProfile, quality: PrintQualityPreset) -> dict[str, Any]:
        """What G-code sliced from ``text`` (config_text's .ini) must name."""
        cfg = dict(line.split(" = ", 1) for line in text.splitlines() if " = " in line)
        return {"printer_settings_id": cfg.get("printer_settings_id"),
                "print_settings_id": cfg.get("print_settings_id"),
                "filament_settings_id": (cfg.get("filament_settings_id") or "").strip('"') or None,
                "printer_model": cfg.get("printer_model") or None,
                "nozzle_high_flow": (cfg["nozzle_high_flow"].split(",")[0].strip() == "1"
                                     if cfg.get("nozzle_high_flow") else None),
                "nozzle_diameter_mm": printer.nozzle_diameter_mm, "layer_height_mm": quality.layer_height_mm,
                "bed_mm": (printer.bed_x_mm, printer.bed_y_mm) if printer.bed_shape == "rect" else None}

    def slice_to(self, model_path: Path, out_path: Path, printer: PrinterProfile, material: MaterialProfile,
                 quality: PrintQualityPreset, *, supports: bool = False, keep_positions: bool = False,
                 timeout: float = SLICE_TIMEOUT_S) -> dict[str, Any]:
        """Slice into ``out_path``; returns parsed estimates and the header check."""
        from dana.plugins.manufacturing.dfm import parse_gcode_estimates, parse_stability_issues

        exe = self.executable
        if not exe:
            raise SlicerUnavailable("PrusaSlicer not found")
        text, notes, expected = self.config_text(printer, material, quality, supports=supports)
        header = self.expected_header(text, printer, quality)
        with tempfile.TemporaryDirectory(prefix="dana_prusa_cfg_") as tmp:
            ini = Path(tmp) / "flattened.ini"
            ini.write_text(text, encoding="utf-8")
            command = [exe, "--load", str(ini), "--export-gcode", "--output", str(out_path)]
            if keep_positions:
                command.append("--dont-arrange")
            command.append(str(model_path))
            out_path.unlink(missing_ok=True)
            proc = _run(command, timeout)
        if proc.returncode != 0 or not out_path.is_file():
            # PrusaSlicer exits 0 and writes nothing when the part is off the bed.
            raise SlicerUnavailable(f"PrusaSlicer did not write G-code: {_tail(proc)}")
        check = check_prusa_gcode(out_path.read_bytes(), header)
        if "text" not in check:  # binary, or not text at all
            raise SlicerUnavailable(f"PrusaSlicer output rejected: {check['problems'][0]}")
        gcode = check["text"]
        found = gcode_printer_id(gcode)
        estimates = parse_gcode_estimates(gcode)
        if estimates.get("print_time_s") is None:
            raise SlicerUnavailable("PrusaSlicer G-code has no time estimate")
        if not estimates.get("filament_g"):
            check["problems"].append("the G-code reports no filament use")
        if check["facts"].get("filament_mm"):
            estimates["filament_m"] = round(check["facts"]["filament_mm"] / 1000.0, 3)
        return {"estimates": estimates, "notes": notes, "expected_printer": expected, "header_printer": found,
                "verified": found == expected and not check["problems"], "problems": check["problems"],
                "facts": check["facts"], "supports_enabled": bool(supports),
                "stability_issues": parse_stability_issues((proc.stdout or "") + (proc.stderr or ""))}

    def estimate(self, model_path: Path, printer: PrinterProfile, material: MaterialProfile,
                 quality: PrintQualityPreset, *, supports: bool = False, timeout: float = SLICE_TIMEOUT_S) -> SliceEstimate:
        with tempfile.TemporaryDirectory(prefix="dana_prusa_est_") as tmp:
            result = self.slice_to(Path(model_path), Path(tmp) / "estimate.gcode", printer, material, quality,
                                   supports=supports, timeout=timeout)
        if not result["verified"]:
            problems = "; ".join(result.get("problems") or ())
            raise SlicerUnavailable(
                f"G-code names printer {result['header_printer']!r}, expected {result['expected_printer']!r}"
                + (f" ({problems})" if problems else ""))
        est = result["estimates"]
        grams = float(est.get("filament_g") or 0.0)
        mm3 = float(est.get("filament_cm3") or grams / material.density_g_cm3) * 1000.0
        return SliceEstimate(
            estimate_source=SLICER_VERIFIED, backend_name=self.name, print_time_s=float(est["print_time_s"]),
            layer_height_mm=quality.layer_height_mm, notes=result["notes"],
            details={"printer_settings_id": result["header_printer"],
                     "stability_issues": result["stability_issues"], "supports_enabled": supports},
            **_filament_numbers(mm3, printer, material),
        )


# --- OrcaSlicer ------------------------------------------------------------------------------


def find_orcaslicer() -> str | None:
    override = (os.environ.get(ORCA_PATH_ENV) or "").strip()
    if override:
        return override if Path(override).exists() else None
    for name in ("orca-slicer", "OrcaSlicer", "orcaslicer"):
        found = shutil.which(name)
        if found:
            return found
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "OrcaSlicer" / "orca-slicer.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "OrcaSlicer" / "orca-slicer.exe",
        Path("/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer"),
    ]
    for path in candidates:
        if str(path).strip() and path.is_file():
            return str(path)
    return None


def _orca_profiles_root(exe: str) -> Path | None:
    override = (os.environ.get(ORCA_PROFILES_ENV) or "").strip()
    if override:
        return Path(override) if Path(override).is_dir() else None
    base = Path(exe).resolve().parent
    for candidate in (base / "resources" / "profiles", base.parent / "Resources" / "profiles"):
        if candidate.is_dir():
            return candidate
    return None


def flatten_orca_profile(kind_dir: Path, name: str, seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """Merge an Orca system profile with its ``inherits`` chain (by ``name``)."""
    index: dict[str, Path] = {}
    for path in sorted(kind_dir.glob("*.json")):
        try:
            index[json.loads(path.read_text(encoding="utf-8")).get("name", path.stem)] = path
        except (OSError, ValueError):
            continue
    if name not in index:
        raise SlicerUnavailable(f"Orca profile {name!r} not in {kind_dir}")
    if name in seen:
        raise SlicerUnavailable(f"inherits cycle at {name!r}")
    own = json.loads(index[name].read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    if own.get("inherits"):
        out.update(flatten_orca_profile(kind_dir, own["inherits"], (*seen, name)))
    out.update(own)
    out.pop("inherits", None)
    out["name"] = name
    return out


class OrcaSlicerBackend:
    name = "orcaslicer"

    def __init__(self, executable: str | None = None) -> None:
        self._exe = executable

    @property
    def executable(self) -> str | None:
        return self._exe or find_orcaslicer()

    def _hints(self, printer: PrinterProfile) -> dict[str, Any] | None:
        hints = dict(printer.slicer_hints.get("orcaslicer") or {})
        return hints if all(hints.get(k) for k in ("vendor", "machine", "process", "filament")) else None

    def available_for(self, printer: PrinterProfile, material: MaterialProfile) -> bool:
        hints, exe = self._hints(printer), self.executable
        if not hints or not exe or material.id != "pla":  # hints name a PLA filament preset only
            return False
        root = _orca_profiles_root(exe)
        return bool(root and (root / hints["vendor"]).is_dir())

    def slice_to(self, model_path: Path, out_path: Path, printer: PrinterProfile, material: MaterialProfile,
                 quality: PrintQualityPreset, *, timeout: float = SLICE_TIMEOUT_S, **_: Any) -> dict[str, Any]:
        from dana.plugins.manufacturing.dfm import parse_gcode_estimates

        exe, hints = self.executable, self._hints(printer)
        if not exe or not hints or not self.available_for(printer, material):
            raise SlicerUnavailable(f"OrcaSlicer or its {printer.id} profiles not available")
        vendor = _orca_profiles_root(exe) / hints["vendor"]  # type: ignore[operator]
        machine = flatten_orca_profile(vendor / "machine", hints["machine"])
        process = flatten_orca_profile(vendor / "process", hints["process"])
        filament = flatten_orca_profile(vendor / "filament", hints["filament"])
        notes = []
        if not math.isclose(float(process.get("layer_height", quality.layer_height_mm)), quality.layer_height_mm):
            notes.append(f"process {hints['process']!r} layer_height overridden to {quality.layer_height_mm:g} mm")
            process["layer_height"] = f"{quality.layer_height_mm:g}"
        with tempfile.TemporaryDirectory(prefix="dana_orca_") as tmp:
            paths = []
            for label, data in (("machine", machine), ("process", process), ("filament", filament)):
                path = Path(tmp) / f"{label}.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                paths.append(path)
            outdir = Path(tmp) / "out"
            outdir.mkdir()
            proc = _run([exe, "--load-settings", f"{paths[0]};{paths[1]}", "--load-filaments", str(paths[2]),
                         "--slice", "0", "--outputdir", str(outdir), str(model_path)], timeout)
            written = sorted(outdir.glob("*.gcode"))
            if proc.returncode != 0 or not written:
                raise SlicerUnavailable(f"OrcaSlicer did not write G-code: {_tail(proc)}")
            out_path.unlink(missing_ok=True)
            shutil.move(str(written[0]), out_path)
        gcode = out_path.read_text(encoding="utf-8", errors="replace")
        found = gcode_printer_id(gcode)
        return {"estimates": parse_gcode_estimates(gcode), "notes": notes, "expected_printer": hints["machine"],
                "header_printer": found, "verified": found == hints["machine"], "stability_issues": []}

    def estimate(self, model_path: Path, printer: PrinterProfile, material: MaterialProfile,
                 quality: PrintQualityPreset, *, timeout: float = SLICE_TIMEOUT_S, **_: Any) -> SliceEstimate:
        with tempfile.TemporaryDirectory(prefix="dana_orca_est_") as tmp:
            result = self.slice_to(Path(model_path), Path(tmp) / "estimate.gcode", printer, material, quality,
                                   timeout=timeout)
        est = result["estimates"]
        if not result["verified"] or est.get("print_time_s") is None:
            raise SlicerUnavailable("OrcaSlicer output did not name the expected printer or had no time")
        grams = float(est.get("filament_g") or 0.0)
        mm3 = float(est.get("filament_cm3") or grams / material.density_g_cm3) * 1000.0
        return SliceEstimate(
            estimate_source=SLICER_VERIFIED, backend_name=self.name, print_time_s=float(est["print_time_s"]),
            layer_height_mm=quality.layer_height_mm, notes=result["notes"],
            details={"printer_settings_id": result["header_printer"]},
            **_filament_numbers(mm3, printer, material),
        )


# --- selection ----------------------------------------------------------------------------------


def slicer_backends() -> list[Any]:
    """Real slicers in preference order (PrusaSlicer, then OrcaSlicer)."""
    return [PrusaSlicerBackend(), OrcaSlicerBackend()]


def verified_backend_for(printer: PrinterProfile, material: MaterialProfile) -> Any | None:
    for backend in slicer_backends():
        if backend.available_for(printer, material):
            return backend
    return None


def estimate(model_path: str | Path, printer: PrinterProfile, material: MaterialProfile,
             quality: PrintQualityPreset, *, mode: str = "auto", stats: dict[str, float] | None = None,
             timeout: float = SLICE_TIMEOUT_S) -> SliceEstimate:
    """``mode``: "analytical" (never runs a binary), "slicer" (a verified
    slicer or SlicerUnavailable), or "auto" (a verified slicer when one serves
    this printer + material, else analytical with the reason in ``notes``)."""
    if mode not in {"auto", "slicer", "analytical"}:
        raise ValueError(f"mode must be auto, slicer or analytical, not {mode!r}")
    analytical = AnalyticalBackend()
    if mode == "analytical":
        return (analytical.estimate_stats(stats, printer, material, quality) if stats
                else analytical.estimate(Path(model_path), printer, material, quality))
    backend = verified_backend_for(printer, material)
    reason = f"no installed slicer has profiles for {printer.display_name} + {material.display_name}"
    if backend is not None:
        try:
            return backend.estimate(Path(model_path), printer, material, quality, timeout=timeout)
        except SlicerUnavailable as exc:
            reason = f"{backend.name}: {exc}"
            if mode == "slicer":
                raise
    elif mode == "slicer":
        raise SlicerUnavailable(reason)
    result = (analytical.estimate_stats(stats, printer, material, quality) if stats
              else analytical.estimate(Path(model_path), printer, material, quality))
    result.notes.insert(0, f"slicer not used ({reason})")
    return result
