"""The mock engine's create_sketch_extrude registers its solid, like every
other create call: the live benchmark's L-bracket reference fused a
sketch-extruded gusset onto two boxes and the mock answered "no object
named 'Gusset'" where FreeCAD, whose document holds the solid, succeeds."""

from __future__ import annotations

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from dana.platform.mock import MockFreeCADEngine  # noqa: E402


def test_a_sketch_extrusion_can_be_fused_and_measured() -> None:
    engine = MockFreeCADEngine()
    triangle = [{"type": "line", "to": [25, 5]}, {"type": "line", "to": [5, 25]}, {"type": "line", "to": [5, 5]}]
    made = engine.create_sketch_extrude(triangle, 5, start=(5, 5), name="Gusset")
    assert made["ok"] is True, made
    assert engine.query_topology("Gusset")["volume"] == pytest.approx(0.5 * 20 * 20 * 5)
    engine.create_box(60, 5, 30, name="Leg")
    fused = engine.apply_boolean("union", "Leg", "Gusset", name="Bracket")
    assert fused["ok"] is True, fused
    assert engine.query_topology("Bracket")["volume"] == pytest.approx(60 * 5 * 30 + 1000, rel=1e-6)
