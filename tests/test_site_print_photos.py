"""The physical print photos published on the website carry no metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

PRINTS = Path(__file__).resolve().parents[1] / "website" / "public" / "images" / "prints"
PARTS = ("t1_mounting_plate", "t2_cable_clamp", "t2_enclosure", "t3_hole_spacing_fillets")


@pytest.mark.parametrize("part", PARTS)
def test_print_photo_is_clean_4_by_3_jpeg(part: str) -> None:
    path = PRINTS / f"{part}_print.jpg"
    assert path.is_file(), f"missing {path}; run scripts/prepare_print_photos.py"
    with Image.open(path) as im:
        assert im.format == "JPEG"
        assert len(im.getexif()) == 0, "EXIF tags must be stripped"
        assert not im.info.get("exif") and not im.info.get("icc_profile") and not im.info.get("comment")
        assert 0 < im.width <= 1200 and im.height > 0
        assert abs(im.width / im.height - 4 / 3) < 0.01


def test_prepare_script_strips_gps_and_orients(tmp_path: Path) -> None:
    """A rotated photo with GPS + camera EXIF comes out upright with none of it."""
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_print_photos.py"
    spec = importlib.util.spec_from_file_location("prepare_print_photos", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    src = tmp_path / "raw.jpg"
    raw = Image.new("RGB", (1000, 800), (200, 200, 40))  # stored landscape
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 CW to display -> portrait 800 x 1000
    exif[0x010F] = "PhoneMaker"  # camera make
    exif.get_ifd(0x8825)[2] = (37.0, 46.0, 30.0)  # GPS latitude
    raw.save(src, exif=exif)
    with Image.open(src) as check:
        assert 0x8825 in check.getexif()

    out = tmp_path / "out.jpg"
    width, height = mod.prepare(src, out, 0.5, 0.5)
    assert (width, height) == (800, 600)  # upright 800 wide -> 4:3 crop; unrotated would give 1000 x 750
    assert mod.verify(out) == []
