"""The deterministic DFM / printability gate (Phase 17).

Every export carries a ``dfm`` report: integrity (fail), build volume, thin
walls and overhangs (warn), and a slicer dry run when one is installed.
Geometry cases run through the real dispatch path on the mock engine and,
when FreeCADCmd is installed, on real FreeCAD with its B-rep facts."""

from __future__ import annotations

import os
import stat
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

import trimesh  # noqa: E402

from dana.core import react_dispatch as rd  # noqa: E402
from dana.plugins.freecad import engine  # noqa: E402
from dana.plugins.freecad.call_log import CadCallLog  # noqa: E402
from dana.plugins.manufacturing import dfm  # noqa: E402
from dana.session_context import DEFAULT_SESSION_ID, set_session_id  # noqa: E402
from dana.tools.schema import ToolCall  # noqa: E402


@pytest.fixture(autouse=True)
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(rd, "_get_has_plan", lambda *_a, **_k: True)
    monkeypatch.setenv("DANA_HEADLESS", "true")
    monkeypatch.delenv("DANA_PRINTER_BED_MM", raising=False)
    monkeypatch.delenv("DANA_SLICER_PATH", raising=False)
    # No slicer unless a test installs one: the result must not depend on
    # what happens to be on this machine's PATH.
    monkeypatch.setattr(dfm.shutil, "which", lambda _name: None)
    monkeypatch.setattr("dana.plugins.hardware.slicer.windows_prusa_installs", lambda: [])
    set_session_id(f"dfm-{uuid.uuid4().hex[:8]}")
    yield
    set_session_id(DEFAULT_SESSION_ID)


def _engines() -> list[Any]:
    return [
        pytest.param("mock", id="mock"),
        pytest.param("freecad", id="freecad", marks=pytest.mark.skipif(
            engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")),
    ]


class _Session:
    def __init__(self, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
        if kind == "mock":
            from dana.platform.mock import MockFreeCADEngine

            self.cad: Any = MockFreeCADEngine()
        else:
            monkeypatch.delenv("DANA_OS_DRY_RUN", raising=False)
            from dana.platform.win32 import RealFreeCADEngine

            self.cad = RealFreeCADEngine()
        self.kind = kind
        self.log = CadCallLog()

    def run(self, tool: str, args: dict[str, Any]) -> Any:
        result = rd.dispatch_tool_call(ToolCall(tool, args), self.cad, None, call_log=self.log)
        assert result.ok, result.message
        return result.payload

    def box(self, name: str, size: tuple[float, float, float], at: tuple[float, float, float] = (0, 0, 0)) -> None:
        self.run("create_freecad_box", {"name": name, "length": size[0], "width": size[1], "height": size[2],
                                        "placement_x": at[0], "placement_y": at[1], "placement_z": at[2]})

    def export(self, names: list[str], fmt: str = "stl") -> dict[str, Any]:
        payload = self.run("export_freecad_model", {"format": fmt, "target_objects": names,
                                                    "filename": f"dfm_{uuid.uuid4().hex[:6]}"})
        return payload["dfm"]


@pytest.mark.parametrize("kind", _engines())
@pytest.mark.parametrize("fmt", ["stl", "step"])
def test_a_clean_plate_with_holes_passes_every_gate(kind: str, fmt: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.box("Plate", (80, 50, 5))
    s.run("create_freecad_cylinder", {"name": "Hole", "radius": 2.25, "height": 5, "placement_x": 10,
                                      "placement_y": 10})
    s.run("perform_freecad_boolean", {"operation": "cut", "base_object": "Plate", "tool_object": "Hole",
                                      "name": "Drilled"})
    report = s.export(["Drilled"], fmt)
    assert report["status"] == "pass", report
    assert report["failures"] == [] and report["warnings"] == []
    assert report["fit"] == "fits" and report["overhang_ratio"] == 0
    assert report["min_wall_mm"] == pytest.approx(5, abs=0.01)  # the plate's own thickness
    assert report["slicer_check"] == ("skipped_not_installed" if fmt == "stl" else "not_run")
    assert report["summary"].startswith("DFM pass: 1 solid, watertight, fits 220x220x250 mm")


@pytest.mark.parametrize("kind", _engines())
def test_two_separate_solids_in_one_export_fail(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.box("Left", (10, 10, 10))
    s.box("Right", (10, 10, 10), (30, 0, 0))
    report = s.export(["Left", "Right"])
    assert report["status"] == "fail"
    assert any("2 B-rep solids, not one" in f for f in report["failures"]), report


@pytest.mark.parametrize("kind", _engines())
def test_two_islands_inside_one_object_fail(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.box("A", (10, 10, 10))
    s.box("B", (10, 10, 10), (30, 0, 0))
    s.run("perform_freecad_boolean", {"operation": "union", "base_object": "A", "tool_object": "B", "name": "Pair"})
    report = s.export(["Pair"])
    assert report["status"] == "fail", report
    assert any("2 B-rep solids" in f for f in report["failures"])


@pytest.mark.parametrize("kind", _engines())
def test_an_oversized_part_warns_about_the_build_volume(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.box("Beam", (300, 20, 10))
    report = s.export(["Beam"])
    assert report["status"] == "warn" and report["fit"] == "too_large"
    assert any("exceeds the 220 x 220 x 250 mm build volume" in w for w in report["warnings"])
    # A configured printer changes the limit.
    monkeypatch.setenv("DANA_PRINTER_BED_MM", "350,350,350")
    assert s.export(["Beam"])["status"] == "pass"


@pytest.mark.parametrize("kind", _engines())
def test_a_steep_overhang_warns(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.box("Post", (10, 10, 20), (25, 0, 0))
    s.box("Shelf", (60, 10, 4), (0, 0, 20))  # 50 mm of flat ceiling 20 mm above the bed
    s.run("perform_freecad_boolean", {"operation": "union", "base_object": "Post", "tool_object": "Shelf",
                                      "name": "Tee"})
    report = s.export(["Tee"])
    assert report["status"] == "warn", report
    assert report["overhang_ratio"] > 0.1
    assert any("steeper than 45 degrees from vertical" in w for w in report["warnings"])


@pytest.mark.parametrize("kind", _engines())
def test_a_thin_wall_warns_with_its_place(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _Session(kind, monkeypatch)
    s.box("Fin", (40, 0.8, 15))
    report = s.export(["Fin"])
    assert report["status"] == "warn"
    assert report["min_wall_mm"] == pytest.approx(0.8, abs=0.01)
    assert any("0.8 mm thick" in w and "1.2 mm minimum" in w for w in report["warnings"])


# --- pure checks, no engine ------------------------------------------------------


def test_an_open_mesh_fails_as_not_watertight() -> None:
    box = trimesh.creation.box((10, 10, 10))
    box.update_faces(list(range(len(box.faces) - 1)))  # drop one triangle
    report = dfm.dfm_report(box, slicer=False)
    assert report["status"] == "fail" and report["geometry"]["watertight"] is False


def test_a_hole_too_close_to_the_edge_is_a_thin_wall() -> None:
    plate = trimesh.creation.box((40, 40, 5))
    hole = trimesh.creation.cylinder(radius=4, height=10, sections=64)
    hole.apply_translation((20 - 4 - 1.1, 0, 0))  # 1.1 mm of material left at the edge
    report = dfm.dfm_report(plate.difference(hole), slicer=False)
    assert report["status"] == "warn"
    assert report["thin_walls"]["min_mm"] == pytest.approx(1.1, abs=0.15)


def test_the_slicer_hook_skips_cleanly_when_none_is_installed() -> None:
    assert dfm.find_dfm_slicer() is None
    assert dfm.slicer_dry_run("anything.stl") == dfm.SLICER_SKIPPED


@pytest.mark.parametrize(
    ("gcode", "expected"),
    [
        ("; filament used [g] = 12.34\n; estimated printing time (normal mode) = 1h 2m 5s\n",
         {"print_time_s": 3725.0, "filament_g": 12.34, "filament_g_source": "slicer"}),
        ("; total filament weight [g] : 7.5\n; estimated printing time (normal mode) = 45m 30s\n",
         {"print_time_s": 2730.0, "filament_g": 7.5, "filament_g_source": "slicer"}),
        (";FLAVOR:Marlin\n;TIME:1800\n;Filament used: 1.2m\n", {"print_time_s": 1800.0, "filament_g": None}),
        ("G1 X0\n", {"print_time_s": None, "filament_g": None}),
    ],
    ids=["prusa", "orca", "cura", "none"],
)
def test_slicer_estimates_are_read_from_the_gcode(gcode: str, expected: dict[str, Any]) -> None:
    assert dfm.parse_gcode_estimates(gcode) == expected


def _fake_slicer(tmp_path: Path, *, fail: bool) -> Path:
    """A stand-in 'prusa-slicer' that writes G-code with estimates to its
    --output argument (or exits 1)."""
    body = tmp_path / "fake_slicer_body.py"
    body.write_text(
        "import sys\n"
        + ("sys.stderr.write('Objects could not fit on the bed'); sys.exit(1)\n" if fail else "")
        + "out = sys.argv[sys.argv.index('--output') + 1]\n"
        "open(out, 'w').write('; filament used [g] = 3.21\\n; estimated printing time (normal mode) = 12m 0s\\n')\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        exe = tmp_path / "fake-prusa-slicer.cmd"
        exe.write_text(f'@"{sys.executable}" "{body}" %*\n', encoding="utf-8")
    else:
        exe = tmp_path / "fake-prusa-slicer"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{body}" "$@"\n', encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


@pytest.mark.parametrize("fail", [False, True], ids=["slices", "refuses"])
def test_an_installed_slicer_dry_runs_the_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    monkeypatch.setenv("DANA_SLICER_PATH", str(_fake_slicer(tmp_path, fail=fail)))
    stl = tmp_path / "part.stl"
    trimesh.creation.box((20, 20, 10)).export(stl)
    report = dfm.dfm_report(stl)
    if fail:
        assert report["status"] == "fail" and report["slicer_check"]["status"] == "failed"
        assert "could not fit on the bed" in report["slicer_check"]["detail"]
    else:
        assert report["status"] == "pass"
        assert report["slicer_check"] == {"slicer": "prusa", "status": "ok", "print_time_s": 720.0, "filament_g": 3.21,
                                          "filament_g_source": "slicer"}
        assert report["summary"].endswith("sliced (12 min, 3.21 g)")
    monkeypatch.setenv("DANA_DFM_SLICER", "0")
    assert dfm.dfm_report(stl)["slicer_check"] == "not_run"


# --- bounded work (Phase 18) -----------------------------------------------------


def test_the_ray_count_shrinks_with_the_mesh_and_stops_at_the_budget() -> None:
    assert dfm.thickness_samples(500) == 500  # every facet
    assert dfm.thickness_samples(5_000) == dfm.MAX_THICKNESS_SAMPLES
    assert dfm.thickness_samples(80_000) == dfm.MAX_RAY_FACET_TESTS // 80_000
    assert dfm.thickness_samples(80_000) * 80_000 <= dfm.MAX_RAY_FACET_TESTS
    assert dfm.thickness_samples(dfm.MAX_RAY_FACET_TESTS // dfm.MIN_THICKNESS_SAMPLES + 1) == 0


def test_a_dense_mesh_is_bounded_in_time_and_a_denser_one_skipped() -> None:
    import time

    dense = trimesh.creation.icosphere(subdivisions=6, radius=20)  # 81,920 facets
    started = time.perf_counter()
    report = dfm.dfm_report(dense, slicer=False)
    assert time.perf_counter() - started < 15  # about 2 s here; 2,000 rays would take ~16 s
    assert report["thin_walls"]["samples"] <= dfm.MAX_RAY_FACET_TESTS // len(dense.faces)
    assert report["thin_walls"]["min_mm"] == pytest.approx(40, abs=0.05)  # the diameter
    denser = trimesh.creation.icosphere(subdivisions=7, radius=20)  # 327,680 facets
    started = time.perf_counter()
    skipped = dfm.dfm_report(denser, slicer=False)
    assert time.perf_counter() - started < 15
    assert skipped["thin_walls"]["skipped"] == "skipped_dense_mesh" and skipped["status"] == "warn"
    assert any("327,680 facets" in w for w in skipped["warnings"])


@pytest.mark.skipif(engine.detect_freecadcmd() is None, reason="real FreeCADCmd not found")
def test_a_filleted_freecad_part_exports_with_a_bounded_dfm_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    s = _Session("freecad", monkeypatch)
    s.box("Block", (60, 40, 20))
    s.run("create_freecad_cylinder", {"name": "Bore", "radius": 8, "height": 20, "placement_x": 30, "placement_y": 20})
    s.run("perform_freecad_boolean", {"operation": "cut", "base_object": "Block", "tool_object": "Bore",
                                      "name": "Bored"})
    s.run("perform_freecad_edge_operation", {"operation": "fillet", "target_object": "Bored", "value": 3})
    started = time.perf_counter()
    report = s.export(["Fillet"])
    assert time.perf_counter() - started < 60  # FreeCADCmd start-up included
    assert report["status"] in ("pass", "warn"), report
    assert report["min_wall_mm"] is not None and report["min_wall_mm"] > 1.2


# --- real PrusaSlicer output (RC1) ------------------------------------------------

# The summary block PrusaSlicer 2.9.7 wrote for a 40 x 30 x 10 box with its
# default config (no filament profile, so density 0 and grams 0.00).
_PRUSA_297_HEADER = """\
; filament used [mm] = 2209.96
; filament used [cm3] = 5.32
; total filament used [g] = 0.00
; total filament cost = 0.00
; total filament used for wipe tower [g] = 0.00
; estimated printing time (normal mode) = 22m 14s
"""


def test_real_prusaslicer_297_estimates_parse() -> None:
    parsed = dfm.parse_gcode_estimates(_PRUSA_297_HEADER)
    assert parsed["print_time_s"] == 22 * 60 + 14
    assert parsed["filament_cm3"] == 5.32
    # 0.00 g (no density in the default config) falls back to the volume at PLA's 1.24 g/cm3.
    assert parsed["filament_g"] == pytest.approx(6.6, abs=0.01)
    assert parsed["filament_g_source"] == "5.32 cm3 x 1.24 g/cm3"
    with_density = _PRUSA_297_HEADER.replace("total filament used [g] = 0.00", "total filament used [g] = 6.65")
    assert dfm.parse_gcode_estimates(with_density)["filament_g"] == 6.65


def test_prusaslicer_stability_warnings_are_read_from_its_console() -> None:
    console = ("90 => Exporting G-code to tee.gcode\nDetected print stability issues:\n\ntee.stl\n"
               "Floating bridge anchors, Loose extrusions, Long bridging extrusions\n\nConsider enabling supports.\n"
               "Slicing result exported to tee.gcode\n")
    assert dfm.parse_stability_issues(console) == ["Floating bridge anchors", "Loose extrusions",
                                                   "Long bridging extrusions"]
    assert dfm.parse_stability_issues("Slicing result exported to plate.gcode\n") == []

