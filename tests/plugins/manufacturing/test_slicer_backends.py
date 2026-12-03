"""Slicer adapters: analytical fallback, PrusaSlicer/Orca adapters (scripted), labels."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import trimesh

from dana.plugins.manufacturing import profiles as P
from dana.plugins.manufacturing import slicer_backends as S
from prusa_gcode_fixture import prusa_gcode

PRINT_PACK = Path(__file__).resolve().parents[3] / "reports" / "print_pack"
# Real PrusaSlicer 2.9.7 slices on 2026-12-02 (Original Prusa MK4S 0.4 nozzle,
# 0.20mm STRUCTURAL @MK4S 0.4, Generic PLA @PGIS): (seconds, grams).
SLICED_MK4S = {
    "t1_mounting_plate": (2184, 18.67),
    "t2_cable_clamp": (1290, 7.23),
    "t2_enclosure": (4548, 31.57),
    "t3_hole_spacing_fillets": (2664, 22.52),
}


@pytest.fixture()
def mk4s(tmp_path: Path) -> P.PrinterProfile:
    return P.get_printer("prusa_mk4s", tmp_path)


@pytest.fixture()
def pla(tmp_path: Path) -> P.MaterialProfile:
    return P.get_material("pla", tmp_path)


def _box_stl(tmp_path: Path, extents=(40, 30, 10)) -> Path:
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=extents).export(path)
    return path


def test_analytical_estimate_is_labelled_and_consistent(tmp_path, mk4s, pla) -> None:
    est = S.estimate(_box_stl(tmp_path), mk4s, pla, P.quality_for_layer(0.2), mode="analytical")
    assert est.estimate_source == S.ANALYTICAL and est.backend_name == "analytical"
    assert est.print_time_s > 0 and est.filament_g > 0
    assert est.filament_g == pytest.approx(est.filament_mm3 * 1.24 / 1000, rel=1e-3)
    assert est.filament_m == pytest.approx(est.filament_mm3 / (3.14159265 * 0.875 ** 2) / 1000, abs=0.01)
    assert est.material_cost_usd == pytest.approx(est.filament_g / 1000 * 20, abs=0.01)
    d = est.to_dict()
    assert d["print_time_label"] and d["print_time_min"] == round(est.print_time_s / 60, 1)


def test_analytical_layer_height_and_material_order(tmp_path, mk4s, pla) -> None:
    stl = _box_stl(tmp_path, (60, 60, 20))
    fine = S.estimate(stl, mk4s, pla, P.quality_for_layer(0.12), mode="analytical")
    std = S.estimate(stl, mk4s, pla, P.quality_for_layer(0.2), mode="analytical")
    draft = S.estimate(stl, mk4s, pla, P.quality_for_layer(0.28), mode="analytical")
    assert fine.print_time_s > std.print_time_s > draft.print_time_s
    assert any("approximate" in n for n in fine.notes) and not std.notes
    tpu = S.estimate(stl, mk4s, P.get_material("tpu", tmp_path), P.quality_for_layer(0.2), mode="analytical")
    assert tpu.print_time_s > std.print_time_s
    marlin = S.estimate(stl, P.get_printer("generic_marlin_220", tmp_path), pla, P.quality_for_layer(0.2),
                        mode="analytical")
    assert marlin.print_time_s > std.print_time_s and "calibrated on a Prusa MK4" in marlin.notes[0]
    um = S.estimate(stl, P.get_printer("ultimaker_s7", tmp_path), pla, P.quality_for_layer(0.2), mode="analytical")
    assert um.filament_m < std.filament_m  # 2.85 mm filament: fewer metres for the same volume


@pytest.mark.skipif(not (PRINT_PACK / "t2_enclosure.stl").is_file(), reason="print pack STLs are local-only")
@pytest.mark.parametrize("part", sorted(SLICED_MK4S))
def test_analytical_matches_real_mk4s_slices(part, mk4s, pla) -> None:
    est = S.estimate(PRINT_PACK / f"{part}.stl", mk4s, pla, P.quality_for_layer(0.2), mode="analytical")
    seconds, grams = SLICED_MK4S[part]
    assert est.print_time_s == pytest.approx(seconds, rel=0.05)
    assert est.filament_g == pytest.approx(grams, rel=0.06)


def test_auto_falls_back_to_analytical_with_reason(tmp_path, mk4s, pla, monkeypatch) -> None:
    monkeypatch.setattr(S, "verified_backend_for", lambda printer, material: None)
    est = S.estimate(_box_stl(tmp_path), mk4s, pla, P.quality_for_layer(0.2), mode="auto")
    assert est.estimate_source == S.ANALYTICAL
    assert est.notes[0].startswith("slicer not used (no installed slicer has profiles for Prusa MK4S")
    with pytest.raises(S.SlicerUnavailable):
        S.estimate(_box_stl(tmp_path), mk4s, pla, P.quality_for_layer(0.2), mode="slicer")
    with pytest.raises(ValueError):
        S.estimate(_box_stl(tmp_path), mk4s, pla, P.quality_for_layer(0.2), mode="guess")


VENDOR_INI = """\
[printer:*common*]
bed_shape = 0x0,250x0,250x210,0x210
gcode_flavor = marlin2

[printer:Original Prusa MK4S 0.4 nozzle]
inherits = *common*
nozzle_diameter = 0.4
printer_model = MK4S

[print:*base*]
perimeters = 2
layer_height = 0.15

[print:0.20mm STRUCTURAL @MK4S 0.4]
inherits = *base*
layer_height = 0.2
compatible_printers_condition = printer_model=="MK4S"

[filament:Generic PLA @PGIS]
filament_density = 1.24
"""


def test_flatten_prusa_config_resolves_inherits_and_overrides_layer(tmp_path) -> None:
    ini = tmp_path / "PrusaResearch.ini"
    ini.write_text(VENDOR_INI, encoding="utf-8")
    text, notes = S.flatten_prusa_config(ini, "Original Prusa MK4S 0.4 nozzle", "0.20mm STRUCTURAL @MK4S 0.4",
                                         "Generic PLA @PGIS", 0.28)
    cfg = dict(line.split(" = ", 1) for line in text.splitlines())
    assert cfg["bed_shape"] == "0x0,250x0,250x210,0x210" and cfg["perimeters"] == "2"
    assert cfg["layer_height"] == "0.28" and "overridden to 0.28" in notes[0]
    assert cfg["printer_settings_id"] == "Original Prusa MK4S 0.4 nozzle" and cfg["binary_gcode"] == "0"
    assert "inherits" not in cfg and "compatible_printers_condition" not in cfg
    # v1.1: kept, or the MK4S start G-code's model check is M862.3 P "".
    assert cfg["printer_model"] == "MK4S"
    assert "support_material" not in cfg  # None leaves the presets' own setting
    with pytest.raises(S.SlicerUnavailable, match="no \\[print:missing\\]"):
        S.flatten_prusa_config(ini, "Original Prusa MK4S 0.4 nozzle", "missing", "Generic PLA @PGIS", 0.2)


_EXPECTED = {"printer_settings_id": "Original Prusa MK4S 0.4 nozzle", "print_settings_id": "0.20mm STRUCTURAL @MK4S 0.4",
             "filament_settings_id": "Generic PLA @PGIS", "printer_model": "MK4S", "nozzle_diameter_mm": 0.4,
             "layer_height_mm": 0.2, "bed_mm": (250, 210)}


def test_check_prusa_gcode_accepts_ascii_for_the_exact_machine() -> None:
    check = S.check_prusa_gcode(prusa_gcode().encode("ascii"), _EXPECTED)
    assert check["problems"] == []
    facts = check["facts"]
    assert facts["layers"] == 3 and facts["printer_model"] == "MK4S" and facts["model_check"] == "MK4S"
    assert facts["generated_by"] == "PrusaSlicer 2.9.7" and facts["bed_mm"] == (250.0, 210.0)
    assert facts["filament_mm"] == 4158.0 and facts["support_material"] == "0"


def test_check_prusa_gcode_refuses_binary_bgcode_bytes() -> None:
    check = S.check_prusa_gcode(b"GCDE\x01\x00\x00\x00\x01\x00" + b"\x00" * 64, _EXPECTED)
    assert "text" not in check and "binary G-code (.bgcode)" in check["problems"][0]
    assert "NUL bytes" in S.check_prusa_gcode(b"; generated by PrusaSlicer\x00", _EXPECTED)["problems"][0]


@pytest.mark.parametrize("kwargs, problem", [
    ({"printer": "- default FFF -", "bed": "0x0,200x0,200x200,0x200"}, "bed is (200.0, 200.0), expected (250, 210)"),
    ({"model": ""}, "printer_model is '', expected 'MK4S'"),  # the real pre-v1.1 header
    ({"nozzle": 0.6}, "nozzle_diameter is '0.6', expected 0.4"),
    ({"layer": 0.28}, "layer_height is '0.28', expected 0.2"),
    ({"layers": 0}, "no printed layers (0 layer changes"),
])
def test_check_prusa_gcode_names_every_machine_mismatch(kwargs, problem) -> None:
    problems = S.check_prusa_gcode(prusa_gcode(**kwargs).encode("ascii"), _EXPECTED)["problems"]
    assert any(problem in p for p in problems), problems


def test_check_prusa_gcode_checks_the_high_flow_nozzle() -> None:
    """An HF-fitted MK4S needs G-code that declares the HF nozzle: the
    firmware's M862.1 check and nozzle_high_flow must both say so."""
    hf = {**_EXPECTED, "nozzle_high_flow": True}
    check = S.check_prusa_gcode(prusa_gcode(high_flow=1).encode("ascii"), hf)
    assert check["problems"] == []
    assert check["facts"]["nozzle_check"] == "M862.1 P0.4 A0 F1" and check["facts"]["nozzle_high_flow"] == "1"
    problems = S.check_prusa_gcode(prusa_gcode(high_flow=0).encode("ascii"), hf)["problems"]
    assert "nozzle_high_flow is 0, expected 1" in problems
    assert "the nozzle check is 'M862.1 P0.4 A0 F0', expected F1" in problems
    # The standard nozzle's expectation refuses HF G-code the same way.
    assert S.check_prusa_gcode(prusa_gcode(high_flow=1).encode("ascii"),
                               {**_EXPECTED, "nozzle_high_flow": False})["problems"]


def test_the_hf_profile_names_bundled_hf_presets(tmp_path) -> None:
    hf = P.get_printer("prusa_mk4s_hf", tmp_path)
    hints = hf.slicer_hints["prusaslicer"]
    assert hints["printer"] == "Original Prusa MK4S HF0.4 nozzle" and hints["print"] == "0.20mm SPEED @MK4S HF0.4"
    assert hints["filaments"]["pla"] == "Generic PLA @MK4S HF0.4" and "tpu" not in hints["filaments"]
    assert (hf.bed_x_mm, hf.bed_y_mm, hf.nozzle_diameter_mm) == (250, 210, 0.4)


def test_flatten_pins_supports_when_asked(tmp_path) -> None:
    ini = tmp_path / "PrusaResearch.ini"
    ini.write_text(VENDOR_INI, encoding="utf-8")
    args = (ini, "Original Prusa MK4S 0.4 nozzle", "0.20mm STRUCTURAL @MK4S 0.4", "Generic PLA @PGIS", 0.2)
    off = dict(line.split(" = ", 1) for line in S.flatten_prusa_config(*args, supports=False)[0].splitlines())
    on = dict(line.split(" = ", 1) for line in S.flatten_prusa_config(*args, supports=True)[0].splitlines())
    assert (off["support_material"], off["support_material_auto"]) == ("0", "0")
    assert (on["support_material"], on["support_material_auto"]) == ("1", "1")
    assert off["binary_gcode"] == on["binary_gcode"] == "0"


def _fake_prusa(tmp_path, monkeypatch, header_printer: str) -> list[list[str]]:
    exe = tmp_path / "prusa-slicer-console.exe"
    exe.write_text("", encoding="utf-8")
    profiles = tmp_path / "resources" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "PrusaResearch.ini").write_text(VENDOR_INI, encoding="utf-8")
    calls: list[list[str]] = []

    def fake_run(command, capture_output, text, timeout, check):  # noqa: ARG001
        calls.append(command)
        out = Path(command[command.index("--output") + 1])
        out.write_text(prusa_gcode(header_printer), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(S.subprocess, "run", fake_run)
    monkeypatch.setattr(S, "find_prusaslicer", lambda: str(exe))
    monkeypatch.delenv(S.PRUSA_VENDOR_INI_ENV, raising=False)
    return calls


def test_prusa_backend_reports_slicer_verified(tmp_path, mk4s, pla, monkeypatch) -> None:
    calls = _fake_prusa(tmp_path, monkeypatch, "Original Prusa MK4S 0.4 nozzle")
    monkeypatch.setattr(S, "slicer_backends", lambda: [S.PrusaSlicerBackend(), S.OrcaSlicerBackend("")])
    est = S.estimate(_box_stl(tmp_path), mk4s, pla, P.quality_for_layer(0.2), mode="auto")
    assert est.estimate_source == S.SLICER_VERIFIED and est.backend_name == "prusaslicer"
    assert est.print_time_s == 3723 and est.filament_g == 12.4 and est.filament_mm3 == 10000.0
    assert est.details["printer_settings_id"] == "Original Prusa MK4S 0.4 nozzle"
    assert calls[0][1] == "--load" and "--support-material" not in calls[0]


def test_prusa_backend_rejects_binary_output_under_a_gcode_name(tmp_path, mk4s, pla, monkeypatch) -> None:
    _fake_prusa(tmp_path, monkeypatch, "Original Prusa MK4S 0.4 nozzle")

    def binary_run(command, capture_output, text, timeout, check):  # noqa: ARG001
        Path(command[command.index("--output") + 1]).write_bytes(b"GCDE\x01\x00\x00\x00" + b"\x00" * 32)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(S.subprocess, "run", binary_run)
    with pytest.raises(S.SlicerUnavailable, match="binary G-code"):
        S.PrusaSlicerBackend().slice_to(_box_stl(tmp_path), tmp_path / "x.gcode", mk4s, pla, P.quality_for_layer(0.2))


def test_prusa_backend_sends_the_full_mk4s_config(tmp_path, mk4s, pla, monkeypatch) -> None:
    """The --load .ini names the MK4S 0.4, STRUCTURAL and Generic PLA presets,
    ASCII output, the printer model and supports pinned off."""
    _fake_prusa(tmp_path, monkeypatch, "Original Prusa MK4S 0.4 nozzle")
    seen: dict[str, str] = {}

    def capture_run(command, capture_output, text, timeout, check):  # noqa: ARG001
        ini = Path(command[command.index("--load") + 1]).read_text(encoding="utf-8")
        seen.update(line.split(" = ", 1) for line in ini.splitlines())
        Path(command[command.index("--output") + 1]).write_text(prusa_gcode(), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(S.subprocess, "run", capture_run)
    result = S.PrusaSlicerBackend().slice_to(_box_stl(tmp_path), tmp_path / "x.gcode", mk4s, pla,
                                             P.quality_for_layer(0.2))
    assert seen["printer_settings_id"] == "Original Prusa MK4S 0.4 nozzle"
    assert seen["print_settings_id"] == "0.20mm STRUCTURAL @MK4S 0.4"
    assert seen["filament_settings_id"] == '"Generic PLA @PGIS"' and seen["printer_model"] == "MK4S"
    assert seen["binary_gcode"] == "0" and seen["support_material"] == "0"
    assert seen["bed_shape"] == "0x0,250x0,250x210,0x210" and seen["nozzle_diameter"] == "0.4"
    assert result["verified"] and result["problems"] == [] and result["estimates"]["filament_m"] == 4.158


def test_prusa_header_mismatch_is_never_called_verified(tmp_path, mk4s, pla, monkeypatch) -> None:
    _fake_prusa(tmp_path, monkeypatch, "- default FFF -")
    monkeypatch.setattr(S, "slicer_backends", lambda: [S.PrusaSlicerBackend()])
    est = S.estimate(_box_stl(tmp_path), mk4s, pla, P.quality_for_layer(0.2), mode="auto")
    assert est.estimate_source == S.ANALYTICAL
    assert "'- default FFF -', expected 'Original Prusa MK4S 0.4 nozzle'" in est.notes[0]


def test_prusa_backend_needs_hints_for_the_printer(tmp_path, pla, monkeypatch) -> None:
    _fake_prusa(tmp_path, monkeypatch, "x")
    assert not S.PrusaSlicerBackend().available_for(P.get_printer("bambu_a1_mini", tmp_path), pla)
    assert S.PrusaSlicerBackend().available_for(P.get_printer("prusa_mk4s", tmp_path), pla)


def _orca_tree(tmp_path: Path) -> Path:
    root = tmp_path / "orca" / "resources" / "profiles" / "BBL"
    for kind, items in {
        "machine": [{"name": "fdm_bbl", "printable_area": ["0x0", "256x0", "256x256", "0x256"]},
                    {"name": "Bambu Lab P1S 0.4 nozzle", "inherits": "fdm_bbl", "nozzle_diameter": ["0.4"]}],
        "process": [{"name": "0.20mm Standard @BBL X1C", "layer_height": "0.2"}],
        "filament": [{"name": "Bambu PLA Basic @BBL X1C", "filament_density": ["1.26"]}],
    }.items():
        (root / kind).mkdir(parents=True)
        for i, item in enumerate(items):
            (root / kind / f"{i}.json").write_text(json.dumps(item), encoding="utf-8")
    exe = tmp_path / "orca" / "orca-slicer.exe"
    exe.write_text("", encoding="utf-8")
    return exe


def test_flatten_orca_profile_merges_inherits(tmp_path) -> None:
    exe = _orca_tree(tmp_path)
    flat = S.flatten_orca_profile(exe.parent / "resources" / "profiles" / "BBL" / "machine", "Bambu Lab P1S 0.4 nozzle")
    assert flat["printable_area"][1] == "256x0" and flat["nozzle_diameter"] == ["0.4"] and "inherits" not in flat


def test_orca_backend_slices_with_flattened_json(tmp_path, pla, monkeypatch) -> None:
    exe = _orca_tree(tmp_path)
    monkeypatch.setenv(S.ORCA_PATH_ENV, str(exe))
    monkeypatch.delenv(S.ORCA_PROFILES_ENV, raising=False)
    seen: dict[str, object] = {}

    def fake_run(command, capture_output, text, timeout, check):  # noqa: ARG001
        machine, process = command[command.index("--load-settings") + 1].split(";")
        seen["machine"] = json.loads(Path(machine).read_text(encoding="utf-8"))
        outdir = Path(command[command.index("--outputdir") + 1])
        (outdir / "plate_1.gcode").write_text(
            "; estimated printing time (normal mode) = 50m 0s\n; total filament weight [g] = 9.0\n"
            "; printer_settings_id = Bambu Lab P1S 0.4 nozzle\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(S.subprocess, "run", fake_run)
    p1s = P.get_printer("bambu_p1s_x1c", tmp_path)
    backend = S.OrcaSlicerBackend()
    assert backend.available_for(p1s, pla) and not backend.available_for(p1s, P.get_material("abs", tmp_path))
    est = backend.estimate(_box_stl(tmp_path), p1s, pla, P.quality_for_layer(0.2))
    assert est.estimate_source == S.SLICER_VERIFIED and est.backend_name == "orcaslicer"
    assert est.print_time_s == 3000 and est.filament_g == 9.0
    assert seen["machine"]["printable_area"][2] == "256x256"


def test_orca_absent_means_unavailable(tmp_path, pla, monkeypatch) -> None:
    monkeypatch.setenv(S.ORCA_PATH_ENV, str(tmp_path / "nope.exe"))
    assert S.find_orcaslicer() is None
    assert not S.OrcaSlicerBackend().available_for(P.get_printer("bambu_p1s_x1c", tmp_path), pla)


def test_gcode_printer_id_parsing() -> None:
    assert S.gcode_printer_id('; foo\n; printer_settings_id = "Voron 2.4"\n') == "Voron 2.4"
    assert S.gcode_printer_id("; nothing here") is None
    assert S.time_label(3600 + 17 * 60) == "1h 17m" and S.time_label(59 * 60) == "59 min"
