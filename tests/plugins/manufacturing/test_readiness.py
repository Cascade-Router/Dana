"""Print-readiness: bed fit, support and brim thresholds, orientation hint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from dana.plugins.manufacturing import profiles as P
from dana.plugins.manufacturing import readiness as R

PRINT_PACK = Path(__file__).resolve().parents[3] / "reports" / "print_pack"


def box(x, y, z, at=(0, 0, 0)) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(x, y, z))
    mesh.apply_translation(np.asarray(at, dtype=float) + np.array([x, y, z]) / 2)
    return mesh


def union(*parts: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.boolean.union(list(parts), engine="manifold")


def bore(block: trimesh.Trimesh, diameter: float, z: float) -> trimesh.Trimesh:
    """A horizontal through-hole along Y."""
    cyl = trimesh.creation.cylinder(radius=diameter / 2, height=200, sections=64)
    cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    cyl.apply_translation([block.bounds[:, 0].mean(), 0, z])
    return trimesh.boolean.difference([block, cyl], engine="manifold")


@pytest.fixture()
def mk4s(tmp_path: Path) -> P.PrinterProfile:
    return P.get_printer("prusa_mk4s", tmp_path)


def report(mesh, printer, material="pla", tmp_path=None, **kw):
    mat = P.get_material(material, tmp_path) if tmp_path else P.BUNDLED_MATERIALS[0]
    return R.evaluate_readiness(mesh, printer, mat, estimate_mode="analytical", check_walls=False, **kw)


def test_plain_block_is_ready(mk4s) -> None:
    r = report(box(40, 40, 10), mk4s)
    assert r.status == "ready" and r.fits_bed and not r.rotated_90
    assert r.bed_margin_mm == {"x": 200.0, "y": 160.0, "z": 210.0}
    assert not r.supports["needed"] and r.supports["overhang_area_mm2"] == 0
    assert not r.brim["recommended"] and r.brim["width_mm"] == 0.0
    assert r.estimate_source == "analytical_estimate" and r.print_time_min > 0 and r.filament_meters > 0
    d = r.to_dict()
    assert d["part"]["extents_mm"] == [40.0, 40.0, 10.0] and d["orientation_hint"] is None
    assert d["estimate_details"]["layers"] == 50 and d["estimate_details"]["filament_mm3"] > 0


def test_oversized_part_is_not_printable(mk4s) -> None:
    r = report(box(300, 50, 10), mk4s)
    assert r.status == "not_printable" and not r.fits_bed and r.bed_margin_mm["x"] < 0
    assert any("does not fit" in w for w in r.warnings)


def test_short_bridge_passes_long_bridge_needs_support(mk4s) -> None:
    def portal(gap):
        return union(box(10, 10, 10), box(10, 10, 10, at=(10 + gap, 0, 0)), box(20 + gap, 10, 4, at=(0, 0, 10)))

    short = R.support_analysis(portal(8))
    assert not short["needed"] and short["regions"][0]["kind"] == "flat"
    assert short["regions"][0]["unsupported_reach_mm"] == pytest.approx(4, abs=0.5)  # half the span
    exact = R.support_analysis(portal(12))
    assert not exact["needed"]  # a 12 mm bridge is at the limit and passes
    long = R.support_analysis(portal(20))
    assert long["needed"] and "flat overhang reaches 10 mm" in long["reason"]


def test_cantilever_shelf_needs_support(mk4s) -> None:
    tee = union(box(10, 40, 20, at=(15, 0, 0)), box(40, 40, 5, at=(0, 0, 20)))
    found = R.support_analysis(tee)
    assert found["needed"] and found["overhang_area_mm2"] == pytest.approx(2 * 15 * 40, rel=0.01)
    assert found["regions"][0]["unsupported_reach_mm"] == pytest.approx(15, abs=0.5)  # full depth: one anchor


def test_round_holes_are_arches(mk4s) -> None:
    small = R.support_analysis(bore(box(40, 20, 30), 10, 15))
    assert not small["needed"] and small["regions"][0]["kind"] == "arch"
    assert small["regions"][0]["unsupported_reach_mm"] == pytest.approx(10 * 0.7071 / 2, abs=0.5)
    assert not R.support_analysis(bore(box(60, 20, 40), 16, 20))["needed"]
    large = R.support_analysis(bore(box(60, 20, 40), 24, 20))
    assert large["needed"] and "arched overhang reaches" in large["reason"]


def test_one_sided_sloped_ledge(mk4s) -> None:
    # XZ profile (0,0) (10,0) (25,5) (25,10) (0,10), 72° underside, 15 mm reach
    pts = [(x, y, z) for x, z in [(0, 0), (10, 0), (25, 5), (25, 10), (0, 10)] for y in (0, 20)]
    ledge = trimesh.convex.convex_hull(np.array(pts, dtype=float))
    found = R.support_analysis(ledge)
    assert found["needed"] and found["regions"][0]["kind"] == "ledge"
    assert found["regions"][0]["unsupported_reach_mm"] == pytest.approx(15, abs=0.5)  # end caps are not anchors
    gentle = [(x, y, z) for x, z in [(0, 0), (10, 0), (14, 5), (14, 10), (0, 10)] for y in (0, 20)]
    assert not R.support_analysis(trimesh.convex.convex_hull(np.array(gentle, dtype=float)))["needed"]


def test_floating_island(mk4s) -> None:
    two = trimesh.util.concatenate([box(10, 10, 10), box(10, 10, 10, at=(20, 0, 5))])
    found = R.support_analysis(two)
    assert found["needed"] and found["floating_islands"] == 1 and "floating island" in found["reason"]
    assert found["regions"][0]["unsupported_reach_mm"] is None  # nothing below it at all


def test_brim_for_tall_thin_pillar_and_warping_abs(mk4s, tmp_path) -> None:
    pillar = report(box(5, 5, 40), mk4s)
    assert pillar.brim["recommended"] and pillar.brim["width_mm"] == 5.0
    assert "small bed contact" in pillar.brim["reason"] and "tall for its base" in pillar.brim["reason"]
    assert pillar.status == "needs_attention"
    plate_pla = report(box(100, 100, 3), mk4s, "pla", tmp_path)
    plate_abs = report(box(100, 100, 3), mk4s, "abs", tmp_path)
    assert not plate_pla.brim["recommended"]
    assert plate_abs.brim["recommended"] and "warps" in plate_abs.brim["reason"]
    assert any("needs an enclosure" in w for w in plate_abs.warnings)


def test_pose_table_puts_the_named_face_on_the_bed() -> None:
    normals = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1]}
    for label, axis, degrees in R._POSES[1:]:
        m = trimesh.transformations.rotation_matrix(np.radians(degrees), {"x": [1, 0, 0], "y": [0, 1, 0]}[axis])
        assert np.allclose(m[:3, :3] @ normals[label], [0, 0, -1]), label


def test_orientation_hint_only_when_supports_are_needed(mk4s) -> None:
    # upside-down L: a 20 mm arm sticking out at the top needs support as modelled,
    # but lying on its side it is flat
    ell = union(box(10, 20, 30), box(30, 20, 5, at=(0, 0, 25)))
    r = report(ell, mk4s)
    assert r.supports["needed"]
    assert r.orientation_hint and "no supports needed that way" in r.orientation_hint
    assert ("-Y" in r.orientation_hint) or ("+Y" in r.orientation_hint)
    assert report(box(30, 30, 30), mk4s).orientation_hint is None


@pytest.mark.skipif(not (PRINT_PACK / "t2_cable_clamp.stl").is_file(), reason="print pack STLs are local-only")
@pytest.mark.parametrize("part", ["t1_mounting_plate", "t2_cable_clamp", "t2_enclosure", "t3_hole_spacing_fillets"])
def test_print_pack_parts_printed_without_supports_pass(part, mk4s) -> None:
    r = R.evaluate_readiness(PRINT_PACK / f"{part}.stl", mk4s, P.BUNDLED_MATERIALS[0], estimate_mode="analytical")
    assert r.status == "ready", r.warnings
    assert not r.supports["needed"] and not r.brim["recommended"] and r.orientation_hint is None
    assert r.walls["ok"] is True
