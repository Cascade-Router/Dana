"""Prepare the physical print photos in reports/print_pack/ for the website.

Each source photo is rotated upright from its EXIF orientation, then all metadata
(EXIF, GPS, camera tags, ICC, comments) is dropped. It is cropped to 4:3 around
the part, to match the 1600 x 1200 CAD renders it sits beside, and resized to at
most 1200 px wide, never upscaled. The result is written to
website/public/images/prints/<part>_print.jpg.

Every output is reopened and checked for zero EXIF tags, no GPS block and
non-zero size; the script exits non-zero if any check fails.

    .venv/Scripts/python scripts/prepare_print_photos.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PRINT_PACK = ROOT / "reports" / "print_pack"
OUT_DIR = ROOT / "website" / "public" / "images" / "prints"

MAX_WIDTH = 1200
ASPECT = 4 / 3
JPEG_QUALITY = 84

# source photo -> (part id, crop centre as fractions of the upright frame, zoom).
# The centres were read off the 960 x 1280 phone photos so each part stays
# whole inside the 4:3 window; zoom < 1 takes a tighter window (never upscaled)
# to keep desk clutter out of the frame.
PHOTOS: dict[str, tuple[str, float, float, float]] = {
    "1.jpg": ("t1_mounting_plate", 0.53, 0.48, 0.88),
    "2.jpg": ("t2_cable_clamp", 0.48, 0.47, 1.0),
    "3.jpg": ("t2_enclosure", 0.53, 0.50, 1.0),
    "4.jpg": ("t3_hole_spacing_fillets", 0.53, 0.47, 1.0),
}

GPS_IFD = 0x8825
EXIF_IFD = 0x8769


def _crop_box(width: int, height: int, cx: float, cy: float, zoom: float = 1.0) -> tuple[int, int, int, int]:
    """Largest ASPECT window (scaled by zoom) centred on (cx, cy), kept inside the frame."""
    crop_w = round(min(width, round(height * ASPECT)) * zoom)
    crop_h = min(height, round(crop_w / ASPECT))
    left = min(max(round(cx * width - crop_w / 2), 0), width - crop_w)
    top = min(max(round(cy * height - crop_h / 2), 0), height - crop_h)
    return left, top, left + crop_w, top + crop_h


def prepare(source: Path, dest: Path, cx: float, cy: float, zoom: float = 1.0) -> tuple[int, int]:
    with Image.open(source) as raw:
        upright = ImageOps.exif_transpose(raw)
        upright = upright.convert("RGB")  # also drops alpha and palette quirks
    cropped = upright.crop(_crop_box(upright.width, upright.height, cx, cy, zoom))
    if cropped.width > MAX_WIDTH:
        cropped = cropped.resize((MAX_WIDTH, round(MAX_WIDTH / ASPECT)), Image.LANCZOS)
    # A fresh image carries no info dict, so no EXIF, ICC or comment survives.
    clean = Image.new("RGB", cropped.size)
    clean.paste(cropped)
    dest.parent.mkdir(parents=True, exist_ok=True)
    clean.save(dest, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
    return clean.size


def verify(path: Path) -> list[str]:
    problems: list[str] = []
    with Image.open(path) as im:
        exif = im.getexif()
        if len(exif):
            problems.append(f"{len(exif)} EXIF tags")
        if GPS_IFD in exif or exif.get_ifd(GPS_IFD):
            problems.append("GPS block")
        if exif.get_ifd(EXIF_IFD):
            problems.append("camera EXIF block")
        if im.info.get("exif") or im.info.get("icc_profile") or im.info.get("comment"):
            problems.append("metadata segment in file")
        if im.width <= 0 or im.height <= 0:
            problems.append("zero size")
    return problems


def main() -> int:
    failures = 0
    for name, (part_id, cx, cy, zoom) in PHOTOS.items():
        source = PRINT_PACK / name
        if not source.is_file():
            print(f"MISSING {source}", file=sys.stderr)
            failures += 1
            continue
        dest = OUT_DIR / f"{part_id}_print.jpg"
        width, height = prepare(source, dest, cx, cy, zoom)
        problems = verify(dest)
        status = "ok" if not problems else "FAIL: " + ", ".join(problems)
        print(f"{name} -> {dest.relative_to(ROOT).as_posix()} {width}x{height} {dest.stat().st_size // 1024} KB {status}")
        failures += bool(problems)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
