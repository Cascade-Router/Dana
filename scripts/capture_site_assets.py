"""Generate deterministic TolerCAD website images from checked-in app tests and print-pack STLs."""

from __future__ import annotations

import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
PRINT_PACK = ROOT / "reports" / "print_pack"
IMAGE_DIR = ROOT / "website" / "public" / "images"
FRONTEND = ROOT / "frontend"
PLAYWRIGHT_CLI = FRONTEND / "node_modules" / "@playwright" / "test" / "cli.js"

PARTS = (
    ("t1_mounting_plate", "MOUNTING PLATE"),
    ("t2_cable_clamp", "CABLE CLAMP"),
    ("t2_enclosure", "ENCLOSURE"),
    ("t3_hole_spacing_fillets", "HOLE SPACING + FILLETS"),
)
SCREENSHOTS = (
    "toler-cad-workspace-parameters.png",
    "toler-cad-dfm-breakdown.png",
)


def _render_part(part_id: str, label: str) -> Path:
    source = PRINT_PACK / f"{part_id}.stl"
    if not source.is_file():
        raise FileNotFoundError(f"Verified print-pack STL is missing: {source}")

    loaded = trimesh.load(source, force="mesh")
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"Expected a non-empty triangular mesh in {source}")

    mesh = loaded.copy()
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    output = IMAGE_DIR / f"{part_id}.png"
    width, height, supersample = 1600, 1200, 2
    canvas_width, canvas_height = width * supersample, height * supersample
    background = np.empty((canvas_height, canvas_width, 3), dtype=np.uint8)
    top = np.array([247, 249, 246], dtype=float)
    bottom = np.array([231, 238, 235], dtype=float)
    for row in range(canvas_height):
        blend = row / max(canvas_height - 1, 1)
        background[row] = np.round(top * (1 - blend) + bottom * blend).astype(np.uint8)

    center = mesh.bounds.mean(axis=0)
    camera = np.array([1.45, -1.7, 1.35], dtype=float)
    camera /= np.linalg.norm(camera)
    forward = -camera
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    vertices = mesh.vertices - center
    view_x = vertices @ right
    view_y = vertices @ up
    depth = vertices @ camera
    scale = min(
        canvas_width * 0.76 / max(float(np.ptp(view_x)), 1e-9),
        canvas_height * 0.66 / max(float(np.ptp(view_y)), 1e-9),
    )
    screen = np.column_stack(
        (
            canvas_width * 0.5 + view_x * scale,
            canvas_height * 0.56 - view_y * scale,
        )
    )
    face_vertices = mesh.faces
    projected = screen[face_vertices]
    projected_depth = depth[face_vertices]

    key_light = np.array([-0.45, -0.65, 0.9], dtype=float)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.75, -0.2, 0.5], dtype=float)
    fill_light /= np.linalg.norm(fill_light)
    illumination = (
        0.38
        + 0.58 * np.clip(mesh.face_normals @ key_light, 0, 1)
        + 0.18 * np.clip(mesh.face_normals @ fill_light, 0, 1)
    )
    base_color = np.array([0.16, 0.43, 0.45], dtype=float)
    face_colors = np.clip(base_color[None, :] * illumination[:, None], 0, 1)

    z_buffer = np.full((canvas_height, canvas_width), -np.inf, dtype=np.float32)
    for triangle, triangle_depth, color in zip(projected, projected_depth, face_colors, strict=True):
        min_x = max(0, int(np.floor(triangle[:, 0].min())))
        max_x = min(canvas_width - 1, int(np.ceil(triangle[:, 0].max())))
        min_y = max(0, int(np.floor(triangle[:, 1].min())))
        max_y = min(canvas_height - 1, int(np.ceil(triangle[:, 1].max())))
        if min_x > max_x or min_y > max_y:
            continue

        x0, y0 = triangle[0]
        x1, y1 = triangle[1]
        x2, y2 = triangle[2]
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-8:
            continue

        x_grid, y_grid = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=float) + 0.5,
            np.arange(min_y, max_y + 1, dtype=float) + 0.5,
        )
        weight0 = ((y1 - y2) * (x_grid - x2) + (x2 - x1) * (y_grid - y2)) / denominator
        weight1 = ((y2 - y0) * (x_grid - x2) + (x0 - x2) * (y_grid - y2)) / denominator
        weight2 = 1 - weight0 - weight1
        inside = (weight0 >= 0) & (weight1 >= 0) & (weight2 >= 0)
        triangle_z = weight0 * triangle_depth[0] + weight1 * triangle_depth[1] + weight2 * triangle_depth[2]
        region = z_buffer[min_y : max_y + 1, min_x : max_x + 1]
        visible = inside & (triangle_z > region)
        region[visible] = triangle_z[visible]
        pixels = background[min_y : max_y + 1, min_x : max_x + 1]
        pixels[visible] = np.round(color * 255).astype(np.uint8)

    image = Image.fromarray(background, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("arialbd.ttf", 30)
        subtitle_font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
    draw.text((64, 56), label, fill="#17363a", font=title_font)
    draw.text((64, 102), "VERIFIED PRINT-PACK STL", fill="#647b7b", font=subtitle_font)
    image.save(output, optimize=True)
    return output


def _capture_ui() -> None:
    if not PLAYWRIGHT_CLI.is_file():
        raise FileNotFoundError(f"Playwright CLI is missing: {PLAYWRIGHT_CLI}")

    env = os.environ.copy()
    env["DANA_HEADLESS"] = "true"
    env["DANA_OS_DRY_RUN"] = "1"
    env["TOLERCAD_CAPTURE_ASSETS"] = "1"
    subprocess.run(
        [
            "node",
            str(PLAYWRIGHT_CLI),
            "test",
            "--grep",
            "a plate session streams its reply",
        ],
        cwd=FRONTEND,
        env=env,
        check=True,
    )


def _verify_images(paths: list[Path], expected_size: tuple[int, int] | None = None) -> None:
    for path in paths:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.width <= 0 or image.height <= 0:
                raise ValueError(f"Image has invalid dimensions: {path}")
            if expected_size is not None and image.size != expected_size:
                raise ValueError(f"Expected {expected_size} pixels for {path.name}, got {image.size}")
            if min(ImageStat.Stat(image.convert("RGB")).stddev) < 1:
                raise ValueError(f"Image appears blank or lacks visual detail: {path}")
            print(f"{path.name}: {image.width}x{image.height}, {path.stat().st_size:,} bytes")


HEADLINE = ("Deterministic AI", "for Mechanical CAD", "& Manufacturing")
SUBTITLE = "Python owns dimensions, geometry\nchecks, print readiness and\nzero-LLM parameter rebuilds."
# The screenshot panel starts at x=480; text must end left of it.
OG_TEXT_MAX_RIGHT_PX = 470


def _generate_og_card() -> Path:
    source = IMAGE_DIR / SCREENSHOTS[0]
    if not source.is_file():
        raise FileNotFoundError(f"Product UI screenshot is missing: {source}")

    image = Image.new("RGB", (1200, 630), "#f1f3ef")
    draw = ImageDraw.Draw(image)
    try:
        bold = ImageFont.truetype("arialbd.ttf", 38)
        medium = ImageFont.truetype("arialbd.ttf", 17)
        regular = ImageFont.truetype("arial.ttf", 21)
        small = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        bold = medium = regular = small = ImageFont.load_default()

    draw.rounded_rectangle((62, 58, 102, 98), radius=8, fill="#147d78")
    draw.text((74, 62), "T", fill="#ffffff", font=medium)
    draw.text((116, 61), "TOLERIUM  /  ENGINEERING LAB", fill="#53676b", font=medium)
    draw.text((62, 148), "Deterministic AI", fill="#142a30", font=bold)
    draw.text((62, 196), "for Mechanical CAD", fill="#142a30", font=bold)
    draw.text((62, 244), "& Manufacturing", fill="#142a30", font=bold)
    draw.text((64, 330), "TolerCAD v1.1", fill="#147d78", font=medium)
    draw.multiline_text(
        (64, 362),
        SUBTITLE,
        fill="#53676b",
        font=regular,
        spacing=7,
    )
    draw.text((64, 500), "MOCK UI CAPTURE  ·  4 PARTS PRINTED IN PLA", fill="#53676b", font=small)
    draw.line((64, 544, 420, 544), fill="#147d78", width=3)

    with Image.open(source) as screenshot:
        preview = ImageOps.fit(
            screenshot.convert("RGB"),
            (690, 432),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.48),
        )
    draw.rounded_rectangle((487, 98, 1190, 543), radius=13, fill="#c6d1cd")
    mask = Image.new("L", preview.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *preview.size), radius=12, fill=255)
    image.paste(preview, (480, 90), mask)

    widest = max(
        *(draw.textbbox((62, 0), line, font=bold)[2] for line in HEADLINE),
        draw.multiline_textbbox((64, 0), SUBTITLE, font=regular, spacing=7)[2],
    )
    if widest > OG_TEXT_MAX_RIGHT_PX:
        raise ValueError(f"og-card text runs under the screenshot (right edge {widest} px)")
    output = IMAGE_DIR / "og-card.png"
    image.save(output, optimize=True)
    return output


def _verify_architecture() -> None:
    path = IMAGE_DIR / "architecture.svg"
    root = ET.parse(path).getroot()
    view_box = root.attrib.get("viewBox", "").split()
    if len(view_box) != 4 or float(view_box[2]) <= 0 or float(view_box[3]) <= 0:
        raise ValueError(f"Architecture SVG has an invalid viewBox: {path}")
    text = " ".join(root.itertext())
    for stage in (
        "Chat / Sketch",
        "Typed Constraint Graph",
        "Deterministic Python Solver",
        "Headless FreeCAD B-Rep",
        "PrusaSlicer DFM Gate",
        "STEP / STL + Zero-LLM UI Edits",
    ):
        if stage not in text:
            raise ValueError(f"Architecture SVG is missing pipeline stage: {stage}")
    print(f"architecture.svg: valid SVG viewBox {', '.join(view_box)}; all 6 pipeline stages present")


def main() -> int:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    _capture_ui()

    part_images = [_render_part(part_id, label) for part_id, label in PARTS]
    screenshot_images = [IMAGE_DIR / filename for filename in SCREENSHOTS]
    og_card = _generate_og_card()
    _verify_images(part_images, expected_size=(1600, 1200))
    _verify_images(screenshot_images, expected_size=(2880, 1800))
    _verify_images([og_card], expected_size=(1200, 630))
    _verify_architecture()
    print("Generated 6 PNG assets and verified the architecture SVG.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
