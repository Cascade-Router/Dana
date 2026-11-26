"""The live benchmark's reference solutions on REAL headless FreeCAD
(``live_check.py --engine freecad``, Phase 15): every check, plus what only
the OpenCASCADE B-rep can show (validity, closure, exact volume, fillet and
chamfer faces). Skipped where FreeCADCmd is not installed (Linux CI); each
case costs one FreeCADCmd subprocess per CAD call, so this is a slow test.

By default: the 3 smoke cases and 2 regression cases; ``DANA_LIVE_FREECAD_ALL=1``
runs all 12.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")

from eval_harness import Run, ScriptedModel, install_mock_cad  # noqa: E402
from live_cases import CASES  # noqa: E402
from live_harness import run_case, use_engine  # noqa: E402

from dana.plugins.freecad.engine import detect_freecadcmd  # noqa: E402

FREECADCMD = detect_freecadcmd()
SMOKE = ("t1_mounting_plate", "t2_sensor_bracket", "t3_hole_spacing_fillets")
# Regressions for what the first all-12 run on real FreeCAD found (Phase 15):
# a radial hole from a cylinder's side was refused; a 1 mm fillet met another
# exactly and OpenCASCADE refused it. (t2's all-edge chamfer is in SMOKE.)
REGRESSIONS = ("t1_shaft_collar", "t2_cable_clamp")
SELECTED = [c for c in CASES if os.environ.get("DANA_LIVE_FREECAD_ALL") == "1" or c.id in SMOKE + REGRESSIONS]

pytestmark = pytest.mark.skipif(not FREECADCMD, reason="FreeCADCmd is not installed")


@pytest.fixture
def run_ref(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    import dana.core.react_dispatch as rd

    ref: list[Run] = []
    install_mock_cad(monkeypatch.setattr, monkeypatch.setenv)
    use_engine(monkeypatch.setattr, "freecad")
    monkeypatch.setattr(rd, "ModelProvider", lambda **_k: ref[0].model)
    return ref


@pytest.mark.parametrize("case", SELECTED, ids=[c.id for c in SELECTED])
def test_reference_solution_passes_on_real_freecad(case: Any, run_ref: list[Run]) -> None:
    result = run_case(case, run_ref, ScriptedModel, freecadcmd=FREECADCMD, engine="freecad")
    report = "\n".join(
        f"turn {t.index} {'ok ' if c.passed else 'BAD'} {c.name}: {c.detail}" for t in result.turns for c in t.checks
    ) + "".join(f"\nturn {t.index} failed call {e['tool_id']}: {e.get('reason')}"
                for t in result.turns for e in t.tool_events if e.get("status") != "success")
    assert result.error is None, result.error
    assert result.passed, f"{case.title}\n{report}"
    for turn in result.turns:
        names = {c.name for c in turn.checks if c.passed}
        assert any(n.startswith("B-rep valid") for n in names), report
        assert "FreeCAD reads the STEP back as valid solid(s)" in names, report
