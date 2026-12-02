"""Vendor-neutral printer/material profiles and printer recommendation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dana.plugins.manufacturing import profiles as P

SPEC = {
    "prusa_mk4s": (250, 210, 220, False),
    "bambu_p1s_x1c": (256, 256, 256, True),
    "bambu_a1_mini": (180, 180, 180, False),
    "voron_2_4_300": (300, 300, 280, True),
    "ultimaker_s7": (330, 240, 300, True),
    "generic_marlin_220": (220, 220, 250, False),
}


def test_bundled_printers_match_the_spec(tmp_path: Path) -> None:
    printers = P.all_printers(tmp_path)
    assert set(SPEC) <= set(printers)
    for pid, (x, y, z, enclosed) in SPEC.items():
        p = printers[pid]
        assert (p.bed_x_mm, p.bed_y_mm, p.max_z_mm, p.enclosed) == (x, y, z, enclosed)
        ux, uy = p.usable_bed_xy()
        assert ux == x - 2 * p.keepout_margin_mm and uy == y - 2 * p.keepout_margin_mm
        d = p.to_dict()
        assert d["id"] == pid and d["usable_bed_xy_mm"] == [ux, uy]
        assert p.gcode_dialect and p.kinematics and p.max_volumetric_flow_mm3_s > 0


def test_bundled_materials(tmp_path: Path) -> None:
    mats = P.all_materials(tmp_path)
    assert {"pla", "petg", "abs", "asa", "tpu"} <= set(mats)
    assert mats["abs"].requires_enclosure and mats["asa"].requires_enclosure
    assert not mats["pla"].requires_enclosure and mats["pla"].warp_risk == "low"
    assert mats["pla"].density_g_cm3 == 1.24 and mats["tpu"].flow_factor < mats["pla"].flow_factor
    assert P.get_material(" PLA ", tmp_path).id == "pla"
    with pytest.raises(KeyError, match="unknown material"):
        P.get_material("unobtainium", tmp_path)


def test_quality_presets() -> None:
    assert P.quality_for_layer(0.2).id == "standard_0.20"
    assert P.quality_for_layer(0.12).id == "detail_0.12" and P.quality_for_layer(0.28).id == "draft_0.28"
    assert P.quality_for_layer(0.16).layer_height_mm == 0.16
    with pytest.raises(ValueError):
        P.quality_for_layer(1.5)


def test_round_bed_usable_area_is_the_inscribed_square() -> None:
    delta = P.PrinterProfile(
        id="delta", display_name="Delta", manufacturer="x", bed_shape="circle", bed_x_mm=200, bed_y_mm=200,
        max_z_mm=300, keepout_margin_mm=10, nozzle_diameter_mm=0.4, min_wall_mm=0.8,
        max_volumetric_flow_mm3_s=10, kinematics="delta", heated_bed=True, enclosed=False, gcode_dialect="marlin",
    )
    side = delta.usable_bed_xy()[0]
    assert side == pytest.approx(90 * 2 ** 0.5)
    assert P.bed_fit([120, 120, 10], delta)["fits"] and not P.bed_fit([130, 130, 10], delta)["fits"]


def test_custom_profiles_load_from_json_and_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    printer = dict(P.get_printer("generic_marlin_220", tmp_path).to_dict())
    printer.pop("usable_bed_xy_mm")
    printer.update(id="my_ender", display_name="My Ender", bed_x_mm=235, bed_y_mm=235)
    (tmp_path / "ender.json").write_text(json.dumps(printer), encoding="utf-8")
    (tmp_path / "shop.yaml").write_text(
        "materials:\n  - {id: pla, display_name: Shop PLA, density_g_cm3: 1.25, warp_risk: low,\n"
        "     requires_enclosure: false, cost_per_kg_usd: 15}\n"
        "printers:\n  - {id: broken, display_name: Broken}\n",
        encoding="utf-8",
    )
    (tmp_path / "junk.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    monkeypatch.setenv(P.PROFILE_DIR_ENV, str(tmp_path))

    loaded = P.load_custom_profiles()
    assert [p.id for p in loaded["printers"]] == ["my_ender"]
    assert [m.display_name for m in loaded["materials"]] == ["Shop PLA"]
    assert any(e.startswith("junk.json") for e in loaded["errors"])
    assert any(e.startswith("shop.yaml[0]") for e in loaded["errors"])  # the broken printer
    assert P.get_printer("my_ender").bed_x_mm == 235
    assert P.get_material("pla").cost_per_kg_usd == 15  # a file profile replaces the bundled id
    assert "prusa_mk4s" in P.all_printers()


def test_invalid_profile_values_are_rejected(tmp_path: Path) -> None:
    bad = dict(P.get_printer("prusa_mk4s", tmp_path).to_dict())
    bad.pop("usable_bed_xy_mm")
    bad.update(id="tiny", bed_x_mm=8, keepout_margin_mm=5)  # margin eats the bed
    (tmp_path / "tiny.json").write_text(json.dumps(bad), encoding="utf-8")
    (tmp_path / "shape.json").write_text(json.dumps({**bad, "id": "hex", "bed_x_mm": 200, "bed_shape": "hex"}),
                                         encoding="utf-8")
    result = P.load_custom_profiles(tmp_path)
    assert result["printers"] == []
    assert len(result["errors"]) == 2


def test_recommend_filters_by_bed_size(tmp_path: Path) -> None:
    ranked = P.recommend_printers([210, 190, 50], "pla", printers=P.all_printers(tmp_path).values(),
                                  materials=P.all_materials(tmp_path))
    by_id = {r["printer_id"]: r for r in ranked}
    assert by_id["bambu_a1_mini"]["status"] == "reject"
    assert "does not fit" in by_id["bambu_a1_mini"]["reasons"][0]
    assert by_id["prusa_mk4s"]["status"] == "pass"
    assert by_id["prusa_mk4s"]["fit"]["margin_mm"] == {"x": 30.0, "y": 10.0, "z": 170.0}
    assert ranked[-1]["status"] == "reject"
    statuses = [r["status"] for r in ranked]
    assert statuses == sorted(statuses, key=["pass", "warn", "reject"].index)


def test_recommend_turns_a_part_90_degrees_to_fit(tmp_path: Path) -> None:
    fit = P.bed_fit([190, 230, 10], P.get_printer("prusa_mk4s", tmp_path))
    assert fit["fits"] and fit["rotated_90"]


def test_abs_on_open_printers_is_a_warning(tmp_path: Path) -> None:
    ranked = P.recommend_printers([100, 100, 30], "abs", printers=P.all_printers(tmp_path).values(),
                                  materials=P.all_materials(tmp_path))
    by_id = {r["printer_id"]: r for r in ranked}
    assert by_id["prusa_mk4s"]["status"] == "warn"
    assert any("enclosure" in reason for reason in by_id["prusa_mk4s"]["reasons"])
    assert by_id["bambu_p1s_x1c"]["status"] == "pass" and by_id["voron_2_4_300"]["status"] == "pass"
    assert ranked[0]["printer_id"] in {"bambu_p1s_x1c", "voron_2_4_300", "ultimaker_s7"}


def test_recommend_checks_the_time_cap(tmp_path: Path) -> None:
    pool = [P.get_printer(i, tmp_path) for i in ("prusa_mk4s", "generic_marlin_220", "bambu_p1s_x1c")]
    ranked = P.recommend_printers([80, 60, 30], "pla", 110, printers=pool, materials=P.all_materials(tmp_path),
                                  print_time_min={"prusa_mk4s": 76, "generic_marlin_220": 175})
    by_id = {r["printer_id"]: r for r in ranked}
    assert by_id["prusa_mk4s"]["status"] == "pass" and "34 min under" in by_id["prusa_mk4s"]["reasons"][-1]
    assert by_id["generic_marlin_220"]["status"] == "warn" and "over the 110 min cap" in by_id["generic_marlin_220"]["reasons"][-1]
    assert by_id["bambu_p1s_x1c"]["status"] == "warn" and "not checked" in by_id["bambu_p1s_x1c"]["reasons"][-1]
    assert ranked[0]["printer_id"] == "prusa_mk4s"
