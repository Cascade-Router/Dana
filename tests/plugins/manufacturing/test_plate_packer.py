"""Plate packing, 3MF plate export and the G-code export gate."""

from __future__ import annotations

import itertools
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from dana.plugins.manufacturing import plate_packer as K
from dana.plugins.manufacturing import profiles as P
from dana.plugins.manufacturing import slicer_backends as S
from prusa_gcode_fixture import prusa_gcode

PRINT_PACK = Path(__file__).resolve().parents[3] / "reports" / "print_pack"
PACK_PARTS = ["t1_mounting_plate", "t2_cable_clamp", "t2_enclosure", "t3_hole_spacing_fillets"]
NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
needs_pack = pytest.mark.skipif(not (PRINT_PACK / "t2_enclosure.stl").is_file(), reason="print pack STLs are local-only")


def stl(tmp_path: Path, name: str, extents, at=(0, 0, 0)) -> K.PlatePartSpec:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(np.asarray(at, dtype=float) + np.asarray(extents) / 2)
    path = tmp_path / f"{name}.stl"
    mesh.export(path)
    return K.PlatePartSpec(str(path), name)


@pytest.fixture()
def pla(tmp_path: Path) -> P.MaterialProfile:
    return P.get_material("pla", tmp_path)


def printer(tmp_path: Path, pid: str) -> P.PrinterProfile:
    return P.get_printer(pid, tmp_path)


def assert_sound(result: K.PackResult, prn: P.PrinterProfile) -> None:
    ux, uy = prn.usable_bed_xy()
    m = prn.keepout_margin_mm
    for plate in result.plates:
        assert K.verify_plate(plate, prn, result.part_spacing_mm) == []
        boxes = [p.footprint() for p in plate.placements]
        for x0, y0, x1, y1 in boxes:
            assert m - 1e-6 <= x0 and x1 <= m + ux + 1e-6 and m - 1e-6 <= y0 and y1 <= m + uy + 1e-6
        for a, b in itertools.combinations(boxes, 2):
            gap = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
            assert gap >= result.part_spacing_mm - 1e-6, (a, b, gap)


@needs_pack
def test_print_pack_splits_into_two_plates_under_a_110_min_cap(tmp_path, pla) -> None:
    mk4s = printer(tmp_path, "prusa_mk4s")
    specs = [K.PlatePartSpec(str(PRINT_PACK / f"{n}.stl"), n) for n in PACK_PARTS]
    result = K.pack_plates(specs, mk4s, pla, max_plate_time_min=110)
    assert len(result.plates) == 2 and result.estimate_source == "analytical_estimate"
    assert all(p.print_time_min <= 110 for p in result.plates)
    assert sorted(n for p in result.plates for n in (q.name for q in p.placements)) == sorted(PACK_PARTS)
    assert_sound(result, mk4s)
    one = K.pack_plates(specs, mk4s, pla)  # no cap: everything fits one MK4S bed
    assert len(one.plates) == 1 and one.plates[0].print_time_min > 110
    assert_sound(one, mk4s)
    again = K.pack_plates(specs, mk4s, pla, max_plate_time_min=110)
    assert again.to_dict() == result.to_dict()  # deterministic


@needs_pack
def test_small_a1_mini_vs_large_voron(tmp_path, pla) -> None:
    specs = [K.PlatePartSpec(str(PRINT_PACK / f"{n}.stl"), n) for n in PACK_PARTS]
    mini, voron = printer(tmp_path, "bambu_a1_mini"), printer(tmp_path, "voron_2_4_300")
    tight = K.pack_plates(specs, mini, pla, max_plate_time_min=90)
    roomy = K.pack_plates(specs, voron, pla, max_plate_time_min=90)
    assert_sound(tight, mini)
    assert_sound(roomy, voron)
    assert len(tight.plates) >= len(roomy.plates)
    assert sum(p.print_time_min for p in roomy.plates) < sum(p.print_time_min for p in tight.plates)


def test_quantity_bed_limit_and_rotation(tmp_path, pla) -> None:
    mini = printer(tmp_path, "bambu_a1_mini")  # usable 174 x 174
    spec = stl(tmp_path, "bar", (160, 30, 5))
    spec = K.PlatePartSpec(spec.path, "bar", quantity=6)
    result = K.pack_plates([spec], mini, pla)
    names = [p.name for plate in result.plates for p in plate.placements]
    assert sorted(names) == [f"bar#{i}" for i in range(1, 7)]
    assert len(result.plates) == 2  # 5 fit: 5*30 + 4*6 = 174
    assert_sound(result, mini)
    tall = stl(tmp_path, "slab", (30, 170, 5))  # only fits turned? no: 170 <= 174 both ways
    turned = K.pack_plates([K.PlatePartSpec(tall.path, "slab")], printer(tmp_path, "prusa_mk4s"), pla)
    assert turned.plates[0].placements[0].size_mm[:2] in {(30.0, 170.0), (170.0, 30.0)}
    long = stl(tmp_path, "long", (230, 30, 5))  # 230 > 200 in Y: must stay along X on a 240 x 200 bed
    fixed = K.pack_plates([K.PlatePartSpec(long.path, "long", allow_rotate_90=False)],
                          printer(tmp_path, "prusa_mk4s"), pla)
    assert fixed.plates[0].placements[0].rot_z_deg == 0


def test_layout_is_centred_on_the_bed(tmp_path, pla) -> None:
    mk4s = printer(tmp_path, "prusa_mk4s")
    result = K.pack_plates([stl(tmp_path, "cube", (40, 40, 10))], mk4s, pla)
    p = result.plates[0].placements[0]
    assert (p.x_mm + 20, p.y_mm + 20) == pytest.approx((125, 105))


def test_brim_expands_the_footprint(tmp_path, pla) -> None:
    mk4s = printer(tmp_path, "prusa_mk4s")
    pins = K.PlatePartSpec(stl(tmp_path, "pin", (5, 5, 40)).path, "pin", quantity=3)  # tall + tiny: brim
    result = K.pack_plates([pins], mk4s, pla, part_spacing_mm=2)
    placements = result.plates[0].placements
    assert all(p.brim_mm == 5.0 for p in placements)
    assert result.plates[0].min_clearance_mm >= 2 - 1e-6  # measured brim to brim
    assert_sound(result, mk4s)


def test_oversized_part_names_bigger_printers(tmp_path, pla) -> None:
    big = stl(tmp_path, "big_panel", (230, 230, 10))
    with pytest.raises(K.PackingError) as err:
        K.pack_plates([big], printer(tmp_path, "prusa_mk4s"), pla)
    message = str(err.value)
    assert "big_panel is 230 x 230 x 10 mm" in message and "Prusa MK4S takes 240 x 200 x 220 mm" in message
    assert "Voron 2.4 (300 mm)" in message and "Bambu Lab P1S / X1C" in message and "A1 mini" not in message
    tower = stl(tmp_path, "tower", (20, 20, 400))
    with pytest.raises(K.PackingError, match="No bundled printer fits it"):
        K.pack_plates([tower], printer(tmp_path, "voron_2_4_300"), pla)


def test_part_over_the_time_cap_alone_is_refused(tmp_path, pla) -> None:
    block = stl(tmp_path, "block", (100, 100, 60))
    with pytest.raises(K.PackingError, match="over the 30 min cap"):
        K.pack_plates([block], printer(tmp_path, "prusa_mk4s"), pla, max_plate_time_min=30)


def test_time_cap_uses_fewest_plates(tmp_path, pla) -> None:
    mk4s = printer(tmp_path, "prusa_mk4s")
    specs = [stl(tmp_path, f"p{i}", (30, 30, h)) for i, h in enumerate([20, 20, 20, 10, 10])]
    times = [K.pack_plates([s], mk4s, pla).plates[0].print_time_min for s in specs]
    cap = max(times[0] + times[1], times[2] + times[3] + times[4]) + 0.5  # a 2-plate split exists
    assert sum(times) > cap  # and one plate can't hold everything
    result = K.pack_plates(specs, mk4s, pla, max_plate_time_min=cap)
    assert len(result.plates) == 2 and all(p.print_time_min <= cap for p in result.plates)
    tighter = K.pack_plates(specs, mk4s, pla, max_plate_time_min=times[0] + times[3] + 0.5)
    assert len(tighter.plates) == 3  # no two tall cubes fit one plate; each short rides with a tall one
    alone = K.pack_plates(specs, mk4s, pla, max_plate_time_min=times[0] + 0.5)
    assert len(alone.plates) == 5  # nothing can share


def test_3mf_is_a_valid_core_package_with_transforms(tmp_path, pla) -> None:
    mk4s = printer(tmp_path, "prusa_mk4s")
    specs = [stl(tmp_path, "wide", (120, 30, 5)), stl(tmp_path, "cube", (30, 30, 30), at=(7, -3, 2))]
    plate = K.pack_plates(specs, mk4s, pla).plates[0]
    out = K.export_plate_3mf(plate, tmp_path / "plate.3mf", printer=mk4s, material=pla)
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= names
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
        assert "3dmodel" in zf.read("_rels/.rels").decode()
    assert root.get("unit") == "millimeter"
    objects = root.findall("m:resources/m:object", NS)
    items = root.findall("m:build/m:item", NS)
    assert sorted(o.get("name") for o in objects) == ["cube", "wide"] and len(items) == 2
    boxes = []
    for obj, item in zip(objects, items, strict=True):
        verts = np.array([[float(v.get(a)) for a in "xyz"] for v in obj.findall("m:mesh/m:vertices/m:vertex", NS)])
        assert verts.min(axis=0) == pytest.approx([0, 0, 0])  # local frame: min corner at origin
        m = np.array([float(v) for v in item.get("transform").split()]).reshape(4, 3)
        world = np.hstack([verts, np.ones((len(verts), 1))]) @ m
        boxes.append((world.min(axis=0), world.max(axis=0)))
        placement = next(p for p in plate.placements if p.name == obj.get("name"))
        assert world.min(axis=0)[:2] == pytest.approx([placement.x_mm, placement.y_mm], abs=1e-4)
        assert world.min(axis=0)[2] == pytest.approx(0)
    (a0, a1), (b0, b1) = boxes
    assert max(b0[0] - a1[0], a0[0] - b1[0], b0[1] - a1[1], a0[1] - b1[1]) >= 6 - 1e-4
    scene = trimesh.load(out)  # an independent 3MF reader
    assert len(scene.geometry) == 2


def test_rotated_placement_transform_lands_on_its_footprint() -> None:
    p = K.Placement("x", "x.stl", 50, 20, 90, (30, 100, 5), 0.0, 1.0)
    m = np.array(K.placement_transform(p, (100, 30))).reshape(4, 3)
    corners = np.array([[0, 0, 0, 1], [100, 30, 0, 1]], dtype=float) @ m
    assert corners[:, 0].min() == pytest.approx(50) and corners[:, 0].max() == pytest.approx(80)
    assert corners[:, 1].min() == pytest.approx(20) and corners[:, 1].max() == pytest.approx(120)


def test_gcode_refused_without_confirmation(tmp_path) -> None:
    out = tmp_path / "x.gcode"
    result = K.export_gcode(tmp_path / "plate.3mf", out, printer_profile_id="prusa_mk4s", material_id="pla",
                            layer_height_mm=0.2, confirm_machine_match=False)
    assert result == {"ok": False, "code": "unconfirmed", "error": K.CONFIRM_MESSAGE}
    assert not out.exists()


def test_gcode_refused_when_no_slicer_is_installed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(S, "verified_backend_for", lambda printer, material: None)
    result = K.export_gcode(tmp_path / "plate.3mf", tmp_path / "x.gcode", printer_profile_id="prusa_mk4s",
                            material_id="pla", layer_height_mm=0.2, confirm_machine_match=True)
    assert result["code"] == "no_slicer" and "never writes G-code without a real slicer" in result["error"]
    bad = K.export_gcode(tmp_path / "p.stl", tmp_path / "x.gcode", printer_profile_id="nope", material_id="pla",
                         layer_height_mm=0.2, confirm_machine_match=True)
    assert bad["code"] == "bad_request"


def _scripted_prusa(tmp_path, monkeypatch, header: str) -> list[list[str]]:
    vendor = tmp_path / "PrusaResearch.ini"
    vendor.write_text(
        "[printer:Original Prusa MK4S 0.4 nozzle]\nnozzle_diameter = 0.4\n"
        "[print:0.20mm STRUCTURAL @MK4S 0.4]\nlayer_height = 0.2\n[filament:Generic PLA @PGIS]\nfilament_density = 1.24\n",
        encoding="utf-8")
    monkeypatch.setenv(S.PRUSA_VENDOR_INI_ENV, str(vendor))
    exe = tmp_path / "prusa-slicer-console.exe"
    exe.write_text("", encoding="utf-8")
    monkeypatch.setattr(S, "find_prusaslicer", lambda: str(exe))
    monkeypatch.setattr(S, "slicer_backends", lambda: [S.PrusaSlicerBackend()])
    calls: list[list[str]] = []

    def fake_run(command, capture_output, text, timeout, check):  # noqa: ARG001
        calls.append(command)
        Path(command[command.index("--output") + 1]).write_text(
            prusa_gcode(header, time="1h 37m 0s", grams=38.75), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(S.subprocess, "run", fake_run)
    return calls


def test_gcode_export_with_a_slicer_keeps_the_plate_layout(tmp_path, monkeypatch) -> None:
    calls = _scripted_prusa(tmp_path, monkeypatch, "Original Prusa MK4S 0.4 nozzle")
    out = tmp_path / "out" / "plate1.gcode"
    result = K.export_gcode(tmp_path / "plate1.3mf", out, printer_profile_id="prusa_mk4s", material_id="pla",
                            layer_height_mm=0.2, confirm_machine_match=True)
    assert result["ok"] and result["gcode_path"] == str(out) and out.is_file()
    assert result["print_time_s"] == 5820 and result["filament_g"] == 38.75
    assert result["machine"]["printer_settings_id"] == "Original Prusa MK4S 0.4 nozzle"
    assert "--dont-arrange" in calls[0] and result["estimate_source"] == "slicer_verified"
    assert result["layers"] == 3 and result["filament_m"] == 4.158 and result["supports_enabled"] is False
    assert result["machine"]["gcode_format"] == "ascii" and result["machine"]["generated_by"] == "PrusaSlicer 2.9.7"


def test_gcode_for_the_wrong_machine_is_deleted(tmp_path, monkeypatch) -> None:
    _scripted_prusa(tmp_path, monkeypatch, "- default FFF -")
    out = tmp_path / "plate1.gcode"
    result = K.export_gcode(tmp_path / "part.stl", out, printer_profile_id="prusa_mk4s", material_id="pla",
                            layer_height_mm=0.2, confirm_machine_match=True)
    assert result["code"] == "machine_mismatch" and not out.exists()


@pytest.mark.e2e
@pytest.mark.skipif(S.find_prusaslicer() is None, reason="real PrusaSlicer not installed")
def test_real_prusaslicer_writes_ascii_mk4s_gcode(tmp_path) -> None:
    """v1.1 on PrusaSlicer 2.9.7: ASCII G-code (never .bgcode bytes), the full
    MK4S 0.4 / 0.20 mm STRUCTURAL / Generic PLA presets, a non-empty
    printer model check (it was M862.3 P "" before), supports pinned off,
    and exact time and grams read back from the file."""
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=(40, 30, 10)).export(stl)
    out = tmp_path / "box.gcode"
    result = K.export_gcode(stl, out, printer_profile_id="prusa_mk4s", material_id="pla", layer_height_mm=0.2,
                            confirm_machine_match=True)
    assert result["ok"], result
    raw = out.read_bytes()
    assert not raw.startswith(b"GCDE") and b"\x00" not in raw
    text = raw.decode("ascii")
    assert text.startswith("; generated by PrusaSlicer")
    assert 'M862.3 P "MK4S"' in text and "\n; binary_gcode = 0" in text
    machine = result["machine"]
    assert machine["printer_model"] == "MK4S" and machine["print_settings_id"] == "0.20mm STRUCTURAL @MK4S 0.4"
    assert machine["filament_settings_id"] == "Generic PLA @PGIS" and machine["gcode_format"] == "ascii"
    assert "\n; bed_shape = 0x0,250x0,250x210,0x210" in text and "\n; support_material = 0" in text
    assert result["layers"] == 50 and result["supports_enabled"] is False
    assert 0 < result["print_time_s"] < 3600 and 0 < result["filament_g"] < 20 and result["filament_m"] > 0


@pytest.mark.e2e
@pytest.mark.skipif(S.find_prusaslicer() is None, reason="real PrusaSlicer not installed")
def test_real_prusaslicer_writes_mk4s_hf04_gcode(tmp_path) -> None:
    """The MK4S with the 0.4 mm high-flow nozzle: PrusaSlicer 2.9.7 bundles
    its presets, and the G-code declares that nozzle (M862.1 ... F1) so
    the firmware's nozzle check matches an HF-fitted printer."""
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=(40, 30, 10)).export(stl)
    out = tmp_path / "box_hf.gcode"
    result = K.export_gcode(stl, out, printer_profile_id="prusa_mk4s_hf", material_id="pla", layer_height_mm=0.2,
                            confirm_machine_match=True)
    assert result["ok"], result
    text = out.read_bytes().decode("ascii")
    assert 'M862.3 P "MK4S"' in text and "\nM862.1 P0.4 A0 F1" in text and "\n; nozzle_high_flow = 1" in text
    machine = result["machine"]
    assert machine["printer_settings_id"] == "Original Prusa MK4S HF0.4 nozzle"
    assert machine["print_settings_id"] == "0.20mm SPEED @MK4S HF0.4"
    assert machine["filament_settings_id"] == "Generic PLA @MK4S HF0.4" and machine["gcode_format"] == "ascii"
    assert result["layers"] == 50 and 0 < result["print_time_s"] < 3600
