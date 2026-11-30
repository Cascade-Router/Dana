"""Workspace image vision — lets the agent "see" its own sandboxed image
artifacts (e.g. a matplotlib chart written by run_python_script's os_tools
capability) via the existing ModelProvider vision bridge, dispatched
directly from the normal ReAct tool-calling path. Unlike
take_canvas_screenshot's suspend/resume round-trip (which needs the LIVE
R3F canvas in the Tauri frontend), there's nothing to wait for here — the
image is already a file on disk, so this dispatches synchronously like any
other tool.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from dana.core.model_provider import (
    ModelProvider,
    cloud_fallback_enabled,
    cloud_provider_name,
    ensure_dotenv_loaded,
)
from dana.plugins.os.file_system import PathEscapeError, resolve_sandboxed_path
from dana.plugins.vision.ocr_grounding import extract_blueprint_dimensions
from dana.plugins.vision.sketch_constraints import (
    BASE_FIELDS,
    FEATURE_FIELDS,
    FEATURE_OPTIONAL_FIELDS,
    PATTERN_FIELDS,
    PATTERN_MEANINGS,
    PROBLEM_SEPARATOR,
    SketchGraph,
    parse_callout,
)
from dana.plugins.vision.sketch_resolver import Resolution, resolve_sketch

logger = logging.getLogger(__name__)

# suffix -> MIME type; also doubles as the allowlist of supported image types.
_ALLOWED_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

# Sketch to CAD reads a drawing into a Sketch Constraint Graph
# (sketch_constraints.py): the base body, the features, their qualitative
# placement, and each printed dimension's TEXT. It used to ask the VLM for
# primitive sizes and relationship offsets (two passes, CSG JSON), and the
# chat model then retyped those numbers into tool calls: a misread or a
# mis-added offset went straight to the kernel. Now the VLM transcribes and
# sketch_resolver.resolve_sketch computes every number; the chat model only
# calls build_part_from_sketch.
def _field_guide() -> str:
    bases = "; ".join(f"{kind} {', '.join((*req, *opt))}" for kind, (req, opt) in BASE_FIELDS.items())
    features = "; ".join(
        f"{kind} {', '.join((*FEATURE_FIELDS[kind], *FEATURE_OPTIONAL_FIELDS.get(kind, ())))}" for kind in FEATURE_FIELDS
    )
    patterns = "; ".join(f"{p} = {PATTERN_MEANINGS[p]}" for p in PATTERN_FIELDS)
    return f"Base fields: {bases}.\nFeature fields: {features}.\nPatterns: {patterns}."


# RC2: one compact, valid graph of a part none of the fixtures is (a
# slotted plate with a linear hole row), so a small local VLM sees where
# numbers go without being handed an answer. A test validates it.
_GRAPH_EXAMPLE = (
    '{"base": {"kind": "plate", "name": "Bar"}, "features": [{"id": "slot", "kind": "slot", "pattern": "single", '
    '"face": "top", "centered": true}, {"id": "holes", "kind": "hole", "pattern": "linear", "count": 3, '
    '"face": "top", "centered": true}], "callouts": [{"target": "base.length", "text": "140", "confidence": "high"}, '
    '{"target": "base.width", "text": "70", "confidence": "high"}, {"target": "base.thickness", "text": "t = 6", '
    '"confidence": "high"}, {"target": "slot.length", "text": "30", "confidence": "high"}, {"target": "slot.width", '
    '"text": "8", "confidence": "high"}, {"target": "holes.diameter", "text": "3x Ø6", "confidence": "high"}, '
    '{"target": "holes.spacing", "text": "40", "confidence": "medium"}]}'
)

_SKETCH_GRAPH_PROMPT = (
    "You are reading a mechanical sketch or drawing of ONE part (a single view, or a grid of "
    "orthographic views of the same part on a white background).\n\n"
    "Report only what is drawn and written. Never compute, convert, add or estimate a number: "
    "each dimension is reported as the text printed on the drawing.\n"
    "{ocr_context}\n\n"
    "Output ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "base": {"kind": "plate|l_bracket|flange|enclosure|spacer", "name": str},\n'
    '  "features": [{"id": str, "kind": "hole|slot|cutout|fillet|chamfer|standoff", '
    '"pattern": "single|symmetric_4_corner|bolt_circle|linear", "count": int or null, '
    '"face": "top|bottom|front|back|left|right|upright", "centered": bool}],\n'
    '  "callouts": [{"target": "base.<field> or <feature id>.<field>", '
    '"text": "the dimension exactly as printed, e.g. 60, Ø8, 4x M4, R3, PCD 60, t = 5", '
    '"confidence": "high|medium|low"}]\n'
    "}\n"
    "{field_guide}\n"
    "Example of the shape only (a different part; its numbers are not yours): "
    + _GRAPH_EXAMPLE + "\n"
    "Numbers go only in callouts; base holds only kind and name. A callout's target is base.<field> "
    "or <one of your feature ids>.<field>.\n"
    "Use one callout per printed dimension. Mark anything hard to read as low confidence. Leave "
    "out a dimension the drawing does not show; never invent one.\n"
    "Stop generation immediately after closing the JSON object."
)

_REPAIR_SUFFIX = (
    "\n\nYour previous answer was rejected by the schema:\n{errors}\n"
    "Output the corrected JSON only."
)

def _stitch_images(image_paths: list[Path]) -> str:
    """Composites 2+ orthographic views into one grid image (white
    background, one source image per cell) and returns it as a single
    base64-encoded PNG.

    Passing every view as its own ``image_url`` block to complete_vision
    (dana.core.model_provider's OpenAI-vision bridge, built on
    dana.core.openai_tool_bridge.build_multimodal_messages) is what
    produced a degenerate all-dashes repetition loop confirmed live
    against ``llava:7b`` — a single image already works reliably (see the
    single-file branch in analyze_reference_design below); multiple
    stacked image blocks in one message do not. Stitching first means
    complete_vision always receives exactly one image, the same code path
    that already works, regardless of how many views the caller supplied.

    A 1x2 grid for 2 images, otherwise a 2x2 grid (matching the multi-view
    sets this pipeline actually sees — front/top/side, at most
    MAX_ATTACHMENTS=4 in the chat UI) with any leftover cell left blank.
    Cell size is the max width/height across the input images rather than a
    forced resize, so no view gets stretched or squashed to fit; a source
    image with an alpha channel is composited onto the white cell
    background via its own alpha mask (not just have the channel dropped),
    so a transparent PNG doesn't turn into an unpredictable dark patch on
    the grid.
    """
    images = [Image.open(p) for p in image_paths]
    try:
        cell_w = max(img.width for img in images)
        cell_h = max(img.height for img in images)
        count = len(images)
        cols = min(count, 2)
        rows = -(-count // cols)  # ceil division

        canvas = Image.new("RGB", (cell_w * cols, cell_h * rows), "white")
        for index, img in enumerate(images):
            col, row = index % cols, index // cols
            x = col * cell_w + (cell_w - img.width) // 2
            y = row * cell_h + (cell_h - img.height) // 2
            if img.mode in ("RGBA", "LA", "P"):
                rgba = img.convert("RGBA")
                canvas.paste(rgba, (x, y), rgba)
            else:
                canvas.paste(img.convert("RGB"), (x, y))

        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    finally:
        for img in images:
            img.close()


def _candidate_providers() -> list[str]:
    """Local-first order — the same policy dana.tools.cad_vision.
    analyze_cad_blueprint already applies to its own VLM calls. This is a
    deliberately small (~5-line), independent copy of that policy, not a
    reimplementation of the actual VLM call itself — ModelProvider.
    complete_vision below is the one and only thing that talks to a model;
    cad_vision.py's own candidate-list helper is private to its blueprint-
    reading flow, so it's not imported from here.
    """
    ensure_dotenv_loaded()
    providers = ["ollama"]
    if cloud_fallback_enabled():
        # DANA_CLOUD_VISION_PROVIDER lets this tool's cloud fallback target
        # a DIFFERENT provider than the main ReAct loop's own
        # DANA_CLOUD_PROVIDER -- reusing that global setting unconditionally
        # would mean pointing analyze_reference_design at e.g. OpenRouter
        # also silently repoints the whole text-completion cloud fallback
        # there too, a much bigger blast radius than intended. Falls back
        # to cloud_provider_name() (unchanged prior behavior) when unset.
        cloud = (os.environ.get("DANA_CLOUD_VISION_PROVIDER") or "").strip().lower() or cloud_provider_name()
        providers.append("openai" if cloud in {"gemini", "google", "anthropic"} else cloud)
    return providers


def _clean_json_output(text: str) -> str:
    """Strips an Ollama/llava-style ```json fenced code block (or a bare ```
    fence) around a JSON object. llava:7b routinely ignores "Output ONLY
    valid JSON" and wraps the answer in a code fence anyway, so a raw
    ``json.loads`` fails even when the JSON itself is well-formed. Also
    slices to the outermost ``{``/``}`` as a second line of defense against
    any stray prose the model still prepends/appends outside the fence.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        closing = cleaned.rfind("```")
        if closing != -1:
            cleaned = cleaned[:closing]
        cleaned = cleaned.strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return cleaned.strip()


def _extract_json_pass(
    provider_client: ModelProvider, prompt: str, image_b64: str, mime_type: str
) -> tuple[dict[str, Any] | None, list[str]]:
    """Runs one VLM pass across every candidate provider (same local-first/
    cloud-fallback order as analyze_workspace_image's own loop), parsing
    each response as JSON via _clean_json_output.

    Retries the next candidate not just on a transport exception or empty
    response but also on a JSON decode failure — llava:7b is exactly the
    model this two-pass split exists to route around, so a malformed
    response from it is this loop's expected failure mode, not a fatal one,
    as long as a cloud fallback (or another local vision model) is
    configured.
    """
    attempts: list[str] = []
    for candidate in _candidate_providers():
        try:
            raw = provider_client.complete_vision(prompt, image_b64, mime_type=mime_type, provider=candidate)
        except Exception as exc:  # noqa: BLE001 — try the next candidate provider
            attempts.append(f"{candidate}: {exc}")
            continue
        if not raw.strip():
            attempts.append(f"{candidate}: empty response")
            continue
        try:
            return json.loads(_clean_json_output(raw)), attempts
        except json.JSONDecodeError as exc:
            logger.warning("analyze_reference_design: VLM JSON parse failure (candidate=%s): %s", candidate, exc)
            attempts.append(f"{candidate}: JSON decode failed: {exc} (raw: {raw[:200]!r})")
            continue
    return None, attempts


def _build_ocr_context(dimensions_by_view: dict[str, list[str]]) -> str:
    """Formats extract_blueprint_dimensions's per-view OCR output into the
    extraction prompt's {ocr_context} slot. With real detections, tells the VLM
    to treat them as a hard numeric floor rather than estimating, grouped
    by view name so it has a shot at mapping numbers onto the right axis —
    a flat, ungrouped list was confirmed live to make the model smear loose
    numbers into unrelated/fabricated primitives instead. With none (e.g.
    easyocr unavailable, or the drawing genuinely has no printed dimension
    text, or every view's own list ended up empty — all real, confirmed-live
    cases, not just hypotheticals), falls back to the original guidance not
    to guess exact millimeter tolerances rather than silently omitting the
    instruction.
    """
    ocr_lines = [f"- {view} VIEW dimensions: {', '.join(dims)}" for view, dims in dimensions_by_view.items() if dims]
    if not ocr_lines:
        return "Do not attempt to guess exact millimeter tolerances."
    return (
        "### HARD DIMENSIONAL CONSTRAINTS ###\n"
        "The following dimensions were deterministically extracted via OCR, "
        "grouped by projection view (the FRONT view gives width/height, the "
        "TOP view width/depth). Copy these exact texts into the callouts of "
        "the dimensions they label:\n" + "\n".join(ocr_lines)
    )


def analyze_workspace_image(
    file_path: str, query: str, *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    """Reads a sandboxed image, base64-encodes it, and asks the VLM
    ``query`` about it via ``ModelProvider.complete_vision`` — reusing that
    existing vision bridge exactly (same HTTP/schema logic
    analyze_cad_blueprint's own VLM calls go through), not a
    reimplementation. Read-only; never mutates anything, never raises —
    every failure mode comes back as ``{"ok": False, "error": ...}``.

    ``api_keys`` is the calling session's BYOK dict (dana.api.server's
    session["api_keys"]) — threaded down via dana.core.react_dispatch's
    dispatch_tool_call (extended just for this tool), since this runs on
    the ordinary ReAct dispatch path, which doesn't otherwise carry session
    state to a tool handler the way the take_canvas_screenshot suspend
    path already does for build_visual_inspection_result.
    """
    try:
        target = resolve_sandboxed_path(file_path)
    except PathEscapeError as exc:
        return {"ok": False, "error": str(exc)}

    suffix = target.suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        return {
            "ok": False,
            "error": f"only {sorted(_ALLOWED_SUFFIXES)} images are supported, got: {file_path!r}",
        }
    if not target.exists():
        return {"ok": False, "error": f"image does not exist: {file_path!r}"}
    if not target.is_file():
        return {"ok": False, "error": f"path is not a file: {file_path!r}"}

    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        return {"ok": False, "error": f"could not read image: {exc}"}

    image_b64 = base64.b64encode(raw_bytes).decode("ascii")
    mime_type = _ALLOWED_SUFFIXES[suffix]
    q = (query or "").strip() or "Describe what is shown in this image."

    provider_client = ModelProvider(api_keys=api_keys)
    attempts: list[str] = []
    for candidate in _candidate_providers():
        try:
            description = provider_client.complete_vision(q, image_b64, mime_type=mime_type, provider=candidate)
        except Exception as exc:  # noqa: BLE001 — try the next candidate provider
            attempts.append(f"{candidate}: {exc}")
            continue
        if description.strip():
            return {"ok": True, "path": file_path, "query": q, "description": description.strip()}
        attempts.append(f"{candidate}: empty response")

    return {"ok": False, "error": "all VLM providers failed", "attempts": attempts}


def _compute_deterministic_bbox(dimensions_by_view: dict[str, list[str]]) -> dict[str, float]:
    """Computes the overall bounding box from OCR's own per-view numbers
    directly, in Python. Since Phase 16 it cross-checks the resolved part's
    extents (``_ocr_cross_check``): llava:7b once reported every bounding
    box as {0,0,0}, so the VLM is never asked for one.

    Best case — all three of FRONT/TOP/RIGHT present (the standard 3-view
    orthographic set this pipeline's own synthetic test generator produces):
    exploits that each pair of adjacent views shares exactly one axis's
    measurement under standard projection convention —
        width  (X) is shown by both FRONT and TOP  -> shared_x = FRONT ∩ TOP
        height (Z) is shown by both FRONT and RIGHT -> shared_z = FRONT ∩ RIGHT
        depth  (Y) is shown by both TOP and RIGHT   -> shared_y = TOP ∩ RIGHT
    Verified live against the real 3-view L-bracket OCR output
    (FRONT=[50.0,60.0], TOP=[40.0,60.0], RIGHT=[40.0,50.0]) — this reproduces
    the part's true 60x40x50mm bounding box exactly.

    A part whose width happens to numerically equal an unrelated depth/height
    (a real but rare case) could make an intersection pick the wrong shared
    value; this is a best-effort deterministic estimate, not a proof, which
    is exactly why _validate_numerical_integrity still runs after it rather
    than trusting bounding-box computation unconditionally.

    Fallback (view names don't include the full FRONT/TOP/RIGHT triple —
    e.g. a 2-view part, or real user-uploaded files that _infer_view_label
    couldn't recognize a keyword in): the 3 largest distinct numbers seen
    across every view, descending — weaker (no real axis correspondence,
    just magnitude order), but still real, non-zero OCR data rather than a
    guess.
    """
    all_dims: list[float] = []
    for dims in dimensions_by_view.values():
        for d in dims:
            try:
                all_dims.append(float(d))
            except (TypeError, ValueError):
                continue

    if not all_dims:
        return {"x": 0.0, "y": 0.0, "z": 0.0}

    unique_dims = sorted(set(all_dims), reverse=True)
    x = unique_dims[0]
    y = unique_dims[1] if len(unique_dims) > 1 else x
    z = unique_dims[2] if len(unique_dims) > 2 else y

    front = {float(v) for v in dimensions_by_view.get("FRONT", [])}
    top = {float(v) for v in dimensions_by_view.get("TOP", [])}
    right = {float(v) for v in dimensions_by_view.get("RIGHT", [])}

    if front and top and right:
        shared_x = front & top
        shared_z = front & right
        shared_y = top & right
        if shared_x and shared_y and shared_z:
            x, y, z = max(shared_x), max(shared_y), max(shared_z)

    return {"x": x, "y": y, "z": z}


def _allowed_targets(data: Any) -> list[str]:
    """Every callout target the graph ``data`` could legally use: its base
    kind's fields and each of its own features' fields."""
    if not isinstance(data, dict):
        return []
    base = data.get("base") if isinstance(data.get("base"), dict) else {}
    out: list[str] = []
    kind = base.get("kind")
    if kind in BASE_FIELDS:
        required, optional = BASE_FIELDS[kind]
        out += [f"base.{f}" for f in (*required, *optional)]
    for feature in data.get("features") or []:
        if not isinstance(feature, dict) or not isinstance(feature.get("id"), str):
            continue
        fields = (*FEATURE_FIELDS.get(feature.get("kind"), ()), *FEATURE_OPTIONAL_FIELDS.get(feature.get("kind"), ()),
                  *PATTERN_FIELDS.get(feature.get("pattern") or "single", ()))
        out += [f"{feature['id']}.{f}" for f in fields]
    return out


_COUNT_ONLY = re.compile(r"^\s*\d+\s*[x×X]\s*$")
_TARGET_PROBLEM = re.compile(r"callout (?P<text>'[^']*'|\"[^\"]*\") targets '(?P<target>[^']+)'")
_BOLT_CIRCLE_TEXT = re.compile(r"\b(?:P\.?C\.?D|B\.?C\.?D?)\b", re.IGNORECASE)
# The field a callout's own symbol names (parse_callout's symbol).
_SYMBOL_FIELD = {"Ø": "diameter", "M": "diameter", "R": "radius", "T": "thickness"}


def _features_by_id(data: Any) -> dict[str, dict[str, Any]]:
    features = data.get("features") if isinstance(data, dict) else None
    return {f["id"]: f for f in features or [] if isinstance(f, dict) and isinstance(f.get("id"), str)}


def _owner_fields(data: Any, owner: str) -> tuple[str, ...]:
    if owner == "base":
        base = data.get("base") if isinstance(data, dict) and isinstance(data.get("base"), dict) else {}
        required, optional = BASE_FIELDS.get(base.get("kind"), ((), ()))
        return (*required, *optional)
    feature = _features_by_id(data).get(owner)
    if feature is None:
        return ()
    kind, pattern = feature.get("kind"), feature.get("pattern") or "single"
    return (*FEATURE_FIELDS.get(kind, ()), *FEATURE_OPTIONAL_FIELDS.get(kind, ()), *PATTERN_FIELDS.get(pattern, ()))


def _target_hint(problem: str, data: Any) -> str:
    """The fix for one wrong callout target (RC3), as specific as the
    graph allows: the field the callout's notation names (PCD is a bolt
    circle, Ø a diameter), or the pattern that has the field it aimed at."""
    match = _TARGET_PROBLEM.search(problem)
    if not match:
        return ""
    text, target = match.group("text")[1:-1], match.group("target")
    owner, _, field = target.partition(".")
    features = _features_by_id(data)
    if _BOLT_CIRCLE_TEXT.search(text):
        hole = owner if (features.get(owner) or {}).get("kind") == "hole" else next(
            (fid for fid, f in features.items() if f.get("kind") == "hole"), None)
        if hole:
            return (f'"{text}" is a bolt-circle diameter: {{"target": "{hole}.bolt_circle_diameter", "text": "{text}"}}, '
                    f'with {hole}\'s "pattern": "bolt_circle" and its "count"')
    if field == "count":
        return f"a count is the feature's own \"count\" ({owner}'s \"count\"), not a callout; leave this callout out"
    parsed = parse_callout(text) or {}
    implied = _SYMBOL_FIELD.get(str(parsed.get("symbol") or ""))
    if implied and implied != field and implied in _owner_fields(data, owner):
        return f'"{text}" is a {implied}: {{"target": "{owner}.{implied}", "text": "{text}"}}'
    if implied == "diameter" and owner == "base":
        round_kinds = [k for k, (req, opt) in BASE_FIELDS.items() if "diameter" in (*req, *opt)]
        return (f'"{text}" is a diameter, which this base kind has no field for; a round base is kind '
                + " or ".join(f'"{k}"' for k in round_kinds) + " (base.diameter)")
    if owner in features:
        having = [p for p, fields in PATTERN_FIELDS.items() if field in fields]
        if having and having[0] != (features[owner].get("pattern") or "single"):
            count = ' and its "count"' if having[0] in ("linear", "bolt_circle") else ""
            return f'{field} belongs to pattern "{having[0]}": set {owner}\'s "pattern": "{having[0]}"{count}'
    allowed = [f"{owner}.{f}" for f in _owner_fields(data, owner)]
    return f"{owner}'s targets: {', '.join(allowed)}" if allowed else ""


def _repair_hint(err: dict[str, Any], data: Any) -> str:
    """What to do about one schema error, in the terms a small VLM can act
    on (RC2): where a number belongs, which targets exist, what a name or a
    callout's text may be. Only advice; the graph is validated again."""
    loc = tuple(err.get("loc") or ())
    kind, msg, got = err.get("type"), str(err.get("msg") or ""), err.get("input")
    if loc[:1] == ("base",) and kind == "extra_forbidden":
        return (f'base holds only kind and name: move it into a callout {{"target": "base.{loc[-1]}", '
                f'"text": "{got}"}}')
    if loc == ("base", "name"):
        return 'use a short identifier such as "Plate" (a letter, then letters, digits or _; no spaces)'
    if (loc[-1:] == ("target",) and loc[:1] == ("callouts",)) or "targets" in msg:
        allowed = _allowed_targets(data)
        return f"allowed targets: {', '.join(allowed[:24])}" if allowed else "a target is base.<field> or <feature id>.<field>"
    if loc[-1:] == ("text",) and isinstance(got, str) and _COUNT_ONLY.match(got):
        return (f"\"{got}\" is a count, not a dimension: put it in the feature's \"count\" and leave this callout "
                f"out (or keep the dimension it prefixes, e.g. \"{got.strip()} Ø<diameter>\")")
    if loc[-1:] == ("text",) and "not a dimension" in msg:
        return 'text is only the printed dimension, e.g. "60", "Ø8", "4x M4", "R3", "PCD 60", "t = 5"'
    return ""


def _schema_errors(exc: ValidationError, data: Any = None) -> str:
    lines = []
    for err in exc.errors()[:8]:
        path = ".".join(str(p) for p in err["loc"]) or "graph"
        msg = str(err["msg"])
        if "targets" in msg and not err["loc"]:
            # One line per wrong callout target, each with its own fix (RC3).
            for problem in msg.removeprefix("Value error, ").split(PROBLEM_SEPARATOR):
                hint = _target_hint(problem, data)
                lines.append(f"- {problem}" + (f"; {hint}" if hint else ""))
            continue
        got = err.get("input")
        shown = f" (got {json.dumps(got, ensure_ascii=False)[:60]})" if isinstance(got, (str, int, float)) else ""
        hint = _repair_hint(err, data)
        lines.append(f"- {path}: {msg}{shown}" + (f"; {hint}" if hint else ""))
    return "\n".join(lines)


def _read_sketch_graph(
    provider_client: ModelProvider, prompt: str, image_b64: str, mime_type: str
) -> tuple[SketchGraph | None, list[str], str]:
    """The VLM's Sketch Constraint Graph, validated. One repair pass with
    the schema's errors when the first answer is rejected. ``(graph,
    attempts, error)``."""
    data, attempts = _extract_json_pass(provider_client, prompt, image_b64, mime_type)
    if data is None:
        return None, attempts, "the vision model returned no JSON"
    try:
        return SketchGraph.model_validate(data), attempts, ""
    except ValidationError as exc:
        errors = _schema_errors(exc, data)
    repair = prompt + _REPAIR_SUFFIX.replace("{errors}", errors)
    data, more = _extract_json_pass(provider_client, repair, image_b64, mime_type)
    attempts += more
    if data is None:
        return None, attempts, f"the sketch graph was rejected and the repair returned no JSON:\n{errors}"
    try:
        return SketchGraph.model_validate(data), attempts, ""
    except ValidationError as exc:
        return None, attempts, f"the sketch graph was rejected twice:\n{_schema_errors(exc, data)}"


def resolution_summary(resolution: Resolution) -> dict[str, Any]:
    """What the chat model sees of a resolution: the numbers code computed,
    the questions to ask, never the tool calls (it must not retype them)."""
    out = resolution.to_dict()
    out.pop("steps", None)
    return out


def resolve_sketch_graph(
    sketch: dict[str, Any], answers: dict[str, Any] | None = None
) -> tuple[Resolution | None, str]:
    """``sketch`` (a stored graph) with the user's ``answers``
    (``{"<target>": "<dimension text>"}``) as high-confidence callouts that
    replace every earlier reading of that target, resolved. ``(resolution,
    error)``."""
    data = json.loads(json.dumps(sketch))
    if answers:
        if not isinstance(answers, dict):
            return None, 'answers must be {"<target>": "<dimension text>"}'
        targets = {str(t) for t in answers}
        data["callouts"] = [c for c in data.get("callouts") or [] if c.get("target") not in targets]
        data["callouts"] += [{"target": str(t), "text": str(v), "confidence": "high"} for t, v in answers.items()]
    try:
        graph = SketchGraph.model_validate(data)
    except ValidationError as exc:
        return None, "the answers do not fit the sketch:\n" + _schema_errors(exc)
    return resolve_sketch(graph), ""


def _ocr_cross_check(resolution: Resolution, dimensions_by_view: dict[str, list[str]]) -> None:
    """A note when the three standard views' OCR numbers imply a different
    overall size than the resolved part."""
    if not resolution.ok or not resolution.extents:
        return
    if not all(dimensions_by_view.get(view) for view in ("FRONT", "TOP", "RIGHT")):
        return
    bbox = _compute_deterministic_bbox(dimensions_by_view)
    ocr = sorted(round(v, 3) for v in bbox.values())
    resolved = sorted(round(v, 3) for v in resolution.extents)
    if ocr != resolved:
        resolution.notes.append(
            f"OCR of the three views suggests {' × '.join(f'{v:g}' for v in ocr)} mm overall; the resolved part is "
            f"{' × '.join(f'{v:g}' for v in resolved)} mm. Check the sketch's reading."
        )


def analyze_reference_design(
    file_paths: list[str], *, api_keys: dict[str, str] | None = None
) -> dict[str, Any]:
    """Reads one or more sandboxed reference images into a Sketch
    Constraint Graph (sketch_constraints.py) and resolves it with code
    (sketch_resolver.resolve_sketch). Read-only; never raises.

    The VLM reports topology (base body kind, features, qualitative
    placement) and each printed dimension's text; it never reports a
    coordinate or a derived size, and the schema refuses one. Every number
    is computed by the resolver, which also asks structured clarification
    questions instead of guessing (a missing, conflicting or low-confidence
    dimension, a hole too close to an edge). The result carries the graph
    (``sketch``, stored by the dispatcher for ``build_part_from_sketch``)
    and the resolution without its tool calls, so the chat model never
    retypes a number.

    One extraction pass plus, when the schema rejects the answer, one
    repair pass given the validation errors (``_read_sketch_graph``); each
    pass tries every candidate provider (``_extract_json_pass``).

    ``file_paths`` takes more than one path when the user supplied multiple
    orthographic views of the same part (a single 2D image is
    depth-ambiguous). Multiple views are composited into one grid image
    (``_stitch_images``) rather than separate ``image_url`` blocks: llava:7b
    fell into a repetition loop on stacked images. Shares the sandboxed path
    resolution, suffix allowlist, local-first VLM fallback and BYOK
    ``api_keys`` threading with ``analyze_workspace_image``.

    The prompt gets a deterministic OCR floor
    (``ocr_grounding.extract_blueprint_dimensions`` on the original per-view
    files): legible printed dimensions are listed so the VLM copies them as
    callout text instead of estimating. With all three standard views, the
    same OCR numbers cross-check the resolved extents.
    """
    if not file_paths:
        return {"ok": False, "error": "at least one file_path is required"}

    targets: list[Path] = []
    for file_path in file_paths:
        try:
            target = resolve_sandboxed_path(file_path)
        except PathEscapeError as exc:
            return {"ok": False, "error": str(exc)}

        suffix = target.suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            return {
                "ok": False,
                "error": f"only {sorted(_ALLOWED_SUFFIXES)} images are supported, got: {file_path!r}",
            }
        if not target.exists():
            return {"ok": False, "error": f"image does not exist: {file_path!r}"}
        if not target.is_file():
            return {"ok": False, "error": f"path is not a file: {file_path!r}"}

        targets.append(target)

    # Single view: send it as-is, exactly like analyze_workspace_image above
    # (this is the code path already confirmed to return coherent output).
    # Multiple views: stitch into one composite grid rather than passing
    # each as its own image_url block — see _stitch_images for why (a
    # confirmed-live llava:7b degenerate repetition loop on stacked images).
    if len(targets) == 1:
        try:
            raw_bytes = targets[0].read_bytes()
        except OSError as exc:
            return {"ok": False, "error": f"could not read image: {exc}"}
        image_b64 = base64.b64encode(raw_bytes).decode("ascii")
        mime_type = _ALLOWED_SUFFIXES[targets[0].suffix.lower()]
    else:
        try:
            image_b64 = _stitch_images(targets)
        except Exception as exc:  # noqa: BLE001 — a malformed/corrupt source image
            return {"ok": False, "error": f"could not composite views: {exc}"}
        mime_type = "image/png"

    # Deterministic OCR floor under the extraction pass -- reads the ORIGINAL per-view
    # files (not the composite built above), since full-resolution
    # originals give EasyOCR the best chance at legible text. Best-effort
    # per file (returns {} if easyocr isn't installed or a drawing has no
    # printed text at all) but raises ValueError on a cross-file view-label
    # collision (see ocr_grounding.py's own docstring) -- caught here rather
    # than left to propagate, since this whole function is documented
    # read-only/never-raises just like analyze_workspace_image. Computed
    # once and reused for the prompt context AND the extents cross-check.
    try:
        dimensions_by_view = extract_blueprint_dimensions(file_paths)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    prompt = (
        _SKETCH_GRAPH_PROMPT.replace("{ocr_context}", _build_ocr_context(dimensions_by_view))
        .replace("{field_guide}", _field_guide())
    )
    provider_client = ModelProvider(api_keys=api_keys)
    graph, attempts, error = _read_sketch_graph(provider_client, prompt, image_b64, mime_type)
    if graph is None:
        logger.warning("analyze_reference_design: %s", error)
        return {"ok": False, "error": error, "attempts": attempts}

    resolution = resolve_sketch(graph)
    _ocr_cross_check(resolution, dimensions_by_view)
    if resolution.ok:
        next_step = (
            "Call build_part_from_sketch to build it; code computed every number above. "
            "Do not retype these numbers into other tools."
        )
    else:
        next_step = (
            "Ask the user the clarification questions, then call build_part_from_sketch with "
            'answers={"<target>": "<their dimension>"}. Do not guess.'
        )
    return {
        "ok": True,
        "paths": file_paths,
        "sketch": graph.model_dump(mode="json"),
        "resolution": resolution_summary(resolution),
        "ocr_dimensions": dimensions_by_view,
        "next": next_step,
    }


__all__ = ("analyze_reference_design", "analyze_workspace_image", "resolution_summary", "resolve_sketch_graph")
