"""Draw the starter Sketch-to-CAD eval's three engineering sketches (Phase 18).

Writes ``tests/fixtures/sketches/<name>.png`` (small, deterministic,
matplotlib only) and ``expected.json``: for each sketch, the Sketch
Constraint Graph a perfect reader would extract (the same graphs as
tests/evals/test_sketch_to_cad_freecad.py) and the part it must become.

    python scripts/make_sketch_fixtures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "sketches"
PI = math.pi


def _c(target: str, text: str) -> dict[str, str]:
    return {"target": target, "text": text}


EXPECTED = {
    "plate_m4": {
        "title": "100 x 60 x 5 plate, 4x M4 clearance holes 8 mm from the edges",
        "graph": {
            "base": {"kind": "plate", "name": "MountPlate"},
            "features": [{"id": "holes", "kind": "hole", "pattern": "symmetric_4_corner"}],
            "callouts": [_c("base.length", "100"), _c("base.width", "60"), _c("base.thickness", "5"),
                         _c("holes.diameter", "4x M4"), _c("holes.edge_margin", "8")],
        },
        "extents": [5, 60, 100],
        "volume": 100 * 60 * 5 - 4 * PI * 2.25**2 * 5,
    },
    "l_bracket": {
        "title": "60 x 40 x 50 L-bracket, 2x M5 in the base, Ø10 in the upright",
        "graph": {
            "base": {"kind": "l_bracket", "name": "Bracket"},
            "features": [{"id": "base_holes", "kind": "hole", "pattern": "linear", "count": 2},
                         {"id": "wall_hole", "kind": "hole", "face": "upright"}],
            "callouts": [_c("base.length", "60"), _c("base.width", "40"), _c("base.height", "50"),
                         _c("base.thickness", "5"), _c("base_holes.diameter", "2x M5"),
                         _c("base_holes.spacing", "20"), _c("wall_hole.diameter", "Ø10")],
        },
        "extents": [40, 50, 60],
        "volume": 60 * 40 * 5 + 5 * 40 * 45 - 2 * PI * 2.75**2 * 5 - PI * 5**2 * 5,
    },
    "flange_pcd60": {
        "title": "Ø80 x 10 flange, Ø30 bore, 6x Ø8 on PCD 60",
        "graph": {
            "base": {"kind": "flange", "name": "Flange"},
            "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 6}],
            "callouts": [_c("base.diameter", "Ø80"), _c("base.thickness", "10"), _c("base.bore_diameter", "Ø30"),
                         _c("bolts.diameter", "6x Ø8 THRU"), _c("bolts.bolt_circle_diameter", "PCD 60")],
        },
        "extents": [10, 80, 80],
        "volume": PI * (1600 - 225 - 6 * 16) * 10,
    },
}


def _dim(ax, x0, y0, x1, y1, text, offset=(0, 0)):  # noqa: ANN001 — matplotlib axes
    ax.annotate("", xy=(x0, y0), xytext=(x1, y1), arrowprops={"arrowstyle": "<->", "lw": 0.8})
    ax.text((x0 + x1) / 2 + offset[0], (y0 + y1) / 2 + offset[1], text, ha="center", va="center", fontsize=9,
            bbox={"fc": "white", "ec": "none", "pad": 1})


def _new():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=100)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax, plt


def draw_plate(path: Path) -> None:
    from matplotlib.patches import Circle, Rectangle

    fig, ax, plt = _new()
    ax.add_patch(Rectangle((0, 0), 100, 60, fill=False, lw=1.5))
    for x, y in ((8, 8), (92, 8), (8, 52), (92, 52)):
        ax.add_patch(Circle((x, y), 2.25, fill=False, lw=1))
    _dim(ax, 0, -8, 100, -8, "100")
    _dim(ax, -9, 0, -9, 60, "60", offset=(-1, 0))
    _dim(ax, 0, 66, 8, 66, "8")
    ax.text(40, 30, "PLATE  t = 5", fontsize=9, ha="center")
    ax.annotate("4x M4", xy=(92, 52), xytext=(70, 44), fontsize=9, arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax.set_xlim(-20, 110)
    ax.set_ylim(-16, 72)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def draw_bracket(path: Path) -> None:
    from matplotlib.patches import Circle, Polygon, Rectangle

    fig, ax, plt = _new()
    # Side view: base leg 60 long, upright 50 tall, 5 thick.
    ax.add_patch(Polygon([(0, 0), (60, 0), (60, 5), (5, 5), (5, 50), (0, 50)], closed=True, fill=False, lw=1.5))
    _dim(ax, 0, -7, 60, -7, "60")
    _dim(ax, -8, 0, -8, 50, "50", offset=(-1, 0))
    ax.text(32, 9, "t = 5", fontsize=8, ha="center")
    # Top view of the base, width 40, two holes 20 apart.
    ax.add_patch(Rectangle((75, 0), 40, 60, fill=False, lw=1.2))
    for y in (20, 40):
        ax.add_patch(Circle((95, y), 2.75, fill=False, lw=1))
    _dim(ax, 75, -7, 115, -7, "40")
    _dim(ax, 120, 20, 120, 40, "20", offset=(4, 0))
    ax.annotate("2x M5", xy=(95, 40), xytext=(98, 52), fontsize=8, arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax.annotate("Ø10 upright", xy=(2.5, 30), xytext=(12, 38), fontsize=8, arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax.set_xlim(-18, 132)
    ax.set_ylim(-14, 66)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def draw_flange(path: Path) -> None:
    from matplotlib.patches import Circle

    fig, ax, plt = _new()
    ax.add_patch(Circle((0, 0), 40, fill=False, lw=1.5))
    ax.add_patch(Circle((0, 0), 15, fill=False, lw=1.2))
    ax.add_patch(Circle((0, 0), 30, fill=False, lw=0.6, ls="--"))
    for k in range(6):
        a = 2 * PI * k / 6
        ax.add_patch(Circle((30 * math.cos(a), 30 * math.sin(a)), 4, fill=False, lw=1))
    _dim(ax, -40, -47, 40, -47, "Ø80")
    ax.text(0, 2, "Ø30", fontsize=9, ha="center")
    ax.annotate("6x Ø8 THRU", xy=(30, 0), xytext=(44, 22), fontsize=8, arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax.text(44, -20, "PCD 60", fontsize=8)
    ax.text(-58, 36, "t = 10", fontsize=9)
    ax.set_xlim(-62, 66)
    ax.set_ylim(-54, 46)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    draw_plate(OUT / "plate_m4.png")
    draw_bracket(OUT / "l_bracket.png")
    draw_flange(OUT / "flange_pcd60.png")
    (OUT / "expected.json").write_text(json.dumps(EXPECTED, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for p in sorted(OUT.iterdir()):
        print(f"{p.name}: {p.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
