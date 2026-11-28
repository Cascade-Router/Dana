"""The starter Sketch-to-CAD eval and the DFM calibration script (Phase 18),
offline: the ground-truth graph stands in for the vision model, and the
mock engine for FreeCAD. The live read (``sketch_eval.py --live``) and the
real-FreeCAD calibration run by hand; neither blocks CI."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

import calibrate_dfm  # noqa: E402
import sketch_eval  # noqa: E402

EXPECTED = json.loads((sketch_eval.FIXTURES / "expected.json").read_text(encoding="utf-8"))


def test_the_fixtures_are_three_small_sketches_with_ground_truth() -> None:
    assert sorted(EXPECTED) == ["flange_pcd60", "l_bracket", "plate_m4"]
    for name in EXPECTED:
        png = sketch_eval.FIXTURES / f"{name}.png"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size < 60_000


def test_offline_every_sketch_builds_the_expected_part_and_passes_dfm() -> None:
    rows = sketch_eval.run(live=False, engine="mock")
    assert [r["sketch"] for r in rows] == list(EXPECTED)
    for row in rows:
        assert sketch_eval.passed(row), row
        assert row["score"]["score"] == 1.0 and row["dfm"] == "pass"
    assert "3/3 sketches built to the expected part." in sketch_eval.render(rows)


def test_the_read_score_counts_what_a_vlm_got_wrong() -> None:
    truth = EXPECTED["plate_m4"]["graph"]
    assert sketch_eval.score_graph(truth, truth)["score"] == 1.0
    misread = copy.deepcopy(truth)
    misread["callouts"][0]["text"] = "10"  # 100 read as 10
    misread["callouts"][3]["text"] = "4X M4"  # same value, other spelling: still right
    score = sketch_eval.score_graph(misread, truth)
    assert score["callouts"] == 4 and score["callouts_total"] == 5
    wrong_kind = {**truth, "base": {"kind": "flange", "name": "X"}}
    assert sketch_eval.score_graph(wrong_kind, truth)["base_kind"] is False
    assert sketch_eval.score_graph(None, truth)["score"] == 0.0


def test_the_calibration_tabulates_reference_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dana.plugins.manufacturing import dfm

    monkeypatch.delenv("DANA_SLICER_PATH", raising=False)
    monkeypatch.setattr(dfm.shutil, "which", lambda _name: None)  # the same table on a box with a slicer
    monkeypatch.setattr("dana.plugins.hardware.slicer.windows_prusa_installs", lambda: [])
    out = tmp_path / "cal.json"
    assert calibrate_dfm.main(["--engine", "mock", "--case", "t1_mounting_plate", "--case", "t2_cable_clamp",
                               "--json", str(out)]) == 0
    rows = {r["case"]: r for r in json.loads(out.read_text(encoding="utf-8"))["rows"]}
    assert rows["t1_mounting_plate"]["dfm_status"] == "pass" and rows["t1_mounting_plate"]["min_wall_mm"] == 5
    assert rows["t2_cable_clamp"]["dfm_status"] == "warn"  # the cross channel's ceiling overhangs
    table = calibrate_dfm.render(list(rows.values()))
    assert "| t1_mounting_plate | yes | - | 5 | 0.0 | fits | pass |" in table
    assert "Slicer: skipped_not_installed" in table and calibrate_dfm.RERUN in table
