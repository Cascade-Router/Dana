"""Deterministic print-readiness REST API: no LLM call, no tool schema.

* ``GET  /api/manufacturing/profiles`` - printer and material profiles.
* ``POST /api/manufacturing/readiness`` - a ``PrintReadinessReport`` for the
  session's newest mesh (or a named artifact) plus ranked printers.
* ``POST /api/manufacturing/pack-plate`` - pack the part (``quantity`` copies)
  or named artifacts onto plates and write one ``.3mf`` per plate into the
  session's exports folder, downloadable through ``/api/cad/artifacts``.
* ``POST /api/manufacturing/export-gcode`` - slice a plate or part, only with
  ``confirm_machine_match: true`` (else 400) and a real slicer that has presets
  for the printer (else 503).

Files are resolved and written only through ``dana.api.cad``'s session-scoped
helpers, so the routes add no new path handling.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from dana.api import cad
from dana.plugins.manufacturing import plate_packer as packer
from dana.plugins.manufacturing import profiles

router = APIRouter(prefix="/api/manufacturing", tags=["manufacturing"])

MESH_SUFFIXES = (".stl", ".glb", ".obj", ".3mf")
LAYER_HEIGHTS_MM = (0.12, 0.20, 0.28)
_GCODE_STATUS = {"unconfirmed": 400, "bad_request": 400, "no_slicer": 503,
                 "slicer_failed": 502, "machine_mismatch": 502}


class ReadinessRequest(BaseModel):
    session_id: str | None = None
    filename: str | None = None
    printer_id: str = "prusa_mk4s"
    material_id: str = "pla"
    layer_height_mm: float = Field(default=profiles.DEFAULT_LAYER_HEIGHT_MM, gt=0.04, le=0.6)
    estimate_mode: str = "analytical"
    max_time_min: float | None = Field(default=None, gt=0)


class PackItem(BaseModel):
    filename: str
    quantity: int = Field(default=1, ge=1, le=100)


class PackRequest(BaseModel):
    session_id: str | None = None
    items: list[PackItem] | None = None
    quantity: int = Field(default=1, ge=1, le=100)
    printer_id: str = "prusa_mk4s"
    material_id: str = "pla"
    layer_height_mm: float = Field(default=profiles.DEFAULT_LAYER_HEIGHT_MM, gt=0.04, le=0.6)
    part_spacing_mm: float = Field(default=packer.DEFAULT_SPACING_MM, ge=0, le=50)
    max_plate_time_min: float | None = Field(default=None, gt=0)


class GcodeRequest(BaseModel):
    session_id: str | None = None
    filename: str
    printer_id: str
    material_id: str
    layer_height_mm: float
    confirm_machine_match: bool = False


def _printer_material(printer_id: str, material_id: str) -> tuple[profiles.PrinterProfile, profiles.MaterialProfile]:
    try:
        return profiles.get_printer(printer_id), profiles.get_material(material_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc


def _session_mesh(session_id: str | None, filename: str | None) -> Path:
    """A named mesh artifact, or the session's newest STL/GLB."""
    if filename:
        if Path(filename).suffix.lower() not in MESH_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"{filename!r} is not a mesh ({', '.join(MESH_SUFFIXES)})")
        return cad._resolve_artifact(filename, session_id)
    for artifact in cad._list_artifacts(session_id):
        if artifact["format"] in {"stl", "glb"}:
            return cad._resolve_artifact(artifact["filename"], session_id)
    raise HTTPException(status_code=404, detail="no mesh in this session yet: build or export a part first")


def _download_url(path: Path, session_id: str | None) -> str:
    sid = cad.sanitize_session_id(session_id)
    return f"/api/cad/artifacts/{path.name}/download?session_id={sid}"


def _part_name(path: Path) -> str:
    stem = re.sub(r"^dana_mock_", "", path.stem)
    return re.sub(r"_[0-9a-f]{8,}$", "", stem) or "part"


@router.get("/profiles")
def list_profiles() -> dict[str, Any]:
    loaded = profiles.load_custom_profiles()
    return {
        "ok": True,
        "printers": [p.to_dict() for p in profiles.all_printers().values()],
        "materials": [m.to_dict() for m in profiles.all_materials().values()],
        "layer_heights_mm": list(LAYER_HEIGHTS_MM),
        "default_printer_id": "prusa_mk4s",
        "default_material_id": "pla",
        "custom_profile_errors": loaded["errors"],
    }


@router.post("/readiness")
def readiness(req: ReadinessRequest) -> dict[str, Any]:
    import trimesh

    from dana.plugins.manufacturing.readiness import evaluate_readiness
    from dana.plugins.manufacturing.slicer_backends import AnalyticalBackend, mesh_stats

    if req.estimate_mode not in {"analytical", "auto", "slicer"}:
        raise HTTPException(status_code=400, detail="estimate_mode must be analytical, auto or slicer")
    printer, material = _printer_material(req.printer_id, req.material_id)
    path = _session_mesh(req.session_id, req.filename)
    try:
        mesh = trimesh.load(str(path), force="mesh")
        report = evaluate_readiness(path, printer, material, req.layer_height_mm, estimate_mode=req.estimate_mode,
                                    name=_part_name(path))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - a slicer failure in "slicer" mode, a broken mesh
        raise HTTPException(status_code=500, detail=f"readiness failed: {exc}") from exc
    stats = mesh_stats(mesh)
    quality = profiles.quality_for_layer(req.layer_height_mm)
    times = {p.id: AnalyticalBackend().estimate_stats(stats, p, material, quality).print_time_min
             for p in profiles.all_printers().values()}
    times[printer.id] = report.print_time_min  # the slicer-verified figure when there is one
    ranked = profiles.recommend_printers(list(mesh.extents), material.id, req.max_time_min, print_time_min=times)
    return {"ok": True, "model": path.name, "report": report.to_dict(), "recommendations": ranked}


@router.post("/pack-plate")
def pack_plate(req: PackRequest) -> dict[str, Any]:
    printer, material = _printer_material(req.printer_id, req.material_id)
    if req.items:
        specs = []
        for item in req.items:
            path = _session_mesh(req.session_id, item.filename)
            specs.append(packer.PlatePartSpec(str(path), _part_name(path), item.quantity))
    else:
        path = _session_mesh(req.session_id, None)
        specs = [packer.PlatePartSpec(str(path), _part_name(path), req.quantity)]
    try:
        result = packer.pack_plates(specs, printer, material, part_spacing_mm=req.part_spacing_mm,
                                    max_plate_time_min=req.max_plate_time_min, layer_height_mm=req.layer_height_mm)
    except packer.PackingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    out_dir = cad._artifact_dirs(req.session_id)[1]
    stem = specs[0].name if len(specs) == 1 else "plates"
    for plate in result.plates:
        path = packer.export_plate_3mf(plate, out_dir / f"{stem}_{printer.id}_plate{plate.index}.3mf",
                                       printer=printer, material=material, layer_height_mm=req.layer_height_mm)
        plate.files = {"3mf": path.name, "download_url": _download_url(path, req.session_id)}
    return {"ok": True, **result.to_dict()}


@router.post("/export-gcode")
def export_gcode(req: GcodeRequest) -> dict[str, Any]:
    if req.confirm_machine_match is not True:
        raise HTTPException(status_code=400, detail=packer.CONFIRM_MESSAGE)
    source = _session_mesh(req.session_id, req.filename)
    out = cad._artifact_dirs(req.session_id)[1] / f"{Path(source.name).stem}_{req.printer_id}.gcode"
    result = packer.export_gcode(source, out, printer_profile_id=req.printer_id, material_id=req.material_id,
                                 layer_height_mm=req.layer_height_mm, confirm_machine_match=True)
    if not result["ok"]:
        raise HTTPException(status_code=_GCODE_STATUS.get(result["code"], 500), detail=result["error"])
    result["filename"] = out.name
    result["download_url"] = _download_url(out, req.session_id)
    result.pop("gcode_path", None)  # never hand a server path to the browser
    return result
