"""REST API for the frontend CAD tab's toolbar — artifact listing/download
and an on-demand "open in the real FreeCAD GUI" action.

Every generated file lives under one of exactly two directories (see
``dana.plugins.freecad.engine``): ``freecad_output/`` (native per-object
``.FCStd``/``.stl`` from create_freecad_*/perform_freecad_boolean/...) and
``exports/`` (explicit ``export_freecad_model`` STEP/STL output). Both are
re-declared here as plain ``Path`` literals (same precedent as
``dana.plugins.freecad.py_export``/``techdraw_export``, which each declare
their own copy rather than importing engine.py's underscore-prefixed
module attribute across modules) rather than reaching into engine.py's
private globals.

Scoped Mini-Explorer: every route below takes an explicit ``session_id``
query param (never the ambient ``dana.session_context`` contextvar — a
plain REST GET/POST isn't part of the WebSocket turn's async call chain
that contextvar propagates through) and only ever lists/resolves/opens
files under that session's OWN ``sessions/<session_id>/`` subdirectory —
never the flat top-level ``freecad_output/``/``exports/`` another chat
session's files might still live directly inside from before this change.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from dana.api import artifacts_registry
from dana.paths import AGENT_WORKSPACE_DIR, DANA_WORKSPACE
from dana.session_context import sanitize_session_id, session_scoped_dir

router = APIRouter(prefix="/api/cad", tags=["cad"])

_FREECAD_OUTPUT_DIR = DANA_WORKSPACE / "freecad_output"
_FREECAD_EXPORT_DIR = DANA_WORKSPACE / "exports"
# dana.plugins.manufacturing.bom_exporter writes BOM CSVs inside the agent's
# sandbox (so the agent can read them back), session-scoped the same way.
_AGENT_EXPORT_DIR = AGENT_WORKSPACE_DIR / "exports"

# Lowercase (matched against suffix.lower()). .pdf/.svg/.dxf: 2D blueprints;
# .csv: BOM; .py/.fcmacro: the session's replayable FreeCAD macro; .3mf/.gcode:
# dana.api.manufacturing's packed plates and confirmed G-code.
_ARTIFACT_EXTENSIONS = frozenset(
    {".step", ".stp", ".stl", ".fcstd", ".urdf", ".glb", ".obj", ".svg", ".pdf", ".dxf", ".csv", ".py", ".fcmacro",
     ".3mf", ".gcode"}
)

# Throwaway-intermediate marker: dana.plugins.freecad.engine.export_mesh_stl
# writes its per-call temp files (``{name}__tmp_{unique}.glb/.stl``,
# ``{name}__glbtmp_{unique}.glb``) into this SAME session directory, briefly,
# before one atomic ``Path.replace()`` produces the real ``{name}.glb`` (see
# that function's own Torn-Write comment). A directory scan that runs while
# one of these is transiently present would otherwise list it as a
# clickable artifact — MeshHistoryPicker Race: by the time a user actually
# clicks it, the temp file has already been renamed away or deleted, so the
# download 404s (a real, valid HTTPException — but the frontend's GLTFLoader
# fed that JSON body as if it were binary GLB, producing the exact
# "Invalid typed array length" crash this was chasing). Never a real,
# user-facing object name — ``_safe_name`` sanitizes every LLM/user-supplied
# name, and "__tmp_"/"__glbtmp_" is a deliberately distinctive marker no
# genuine object name would produce — so this filter can never hide a real
# artifact, only these throwaway ones.
_TEMP_FILE_MARKERS = ("__tmp_", "__glbtmp_")


def _is_throwaway_temp_file(filename: str) -> bool:
    return any(marker in filename for marker in _TEMP_FILE_MARKERS)


def _artifact_dirs(session_id: str | None) -> tuple[Path, Path, Path]:
    """This session's own ``(freecad_output, exports, agent exports)``
    subdirectories — only these dirs, only ``_ARTIFACT_EXTENSIONS``, is what
    makes an artifact "download by filename" route (built from
    user-controlled input) structurally safe from path traversal, same
    guarantee the old flat ``_ARTIFACT_DIRS`` tuple gave, just session-scoped
    now. The first is the "generated" source, the others "exported"."""
    sid = sanitize_session_id(session_id)
    return (
        session_scoped_dir(_FREECAD_OUTPUT_DIR, sid),
        session_scoped_dir(_FREECAD_EXPORT_DIR, sid),
        # Not created here: only bom_exporter writes into it.
        _AGENT_EXPORT_DIR / "sessions" / sid,
    )


_MEDIA_TYPES = {
    ".step": "model/step",
    ".stp": "model/step",
    ".stl": "model/stl",
    ".fcstd": "application/octet-stream",
    ".urdf": "application/xml",
    # generate_3d_from_image's own output formats (dana.tools.image_to_3d).
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    # dana.plugins.freecad.techdraw_export.generate_2d_blueprint's output.
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".csv": "text/csv",
    ".py": "text/x-python",
    ".fcmacro": "text/x-python",
    # dana.api.manufacturing: packed build plates and opt-in sliced G-code.
    ".3mf": "model/3mf",
    ".gcode": "text/x-gcode",
}


def _list_artifacts(session_id: str | None) -> list[dict[str, Any]]:
    sid = sanitize_session_id(session_id)
    dirs = _artifact_dirs(sid)
    output_dir = dirs[0]
    out: list[dict[str, Any]] = []
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file() or path.suffix.lower() not in _ARTIFACT_EXTENSIONS:
                continue
            if _is_throwaway_temp_file(path.name):
                continue
            stat = path.stat()
            out.append(
                {
                    "filename": path.name,
                    "format": path.suffix.lstrip(".").lower(),
                    "size_bytes": stat.st_size,
                    "modified_at": stat.st_mtime,
                    "source": "generated" if directory == output_dir else "exported",
                }
            )
    seen_filenames = {a["filename"] for a in out}
    # dana.api.artifacts_registry covers what this directory scan structurally
    # can't: MockFreeCADEngine (dana.platform.mock, used whenever
    # dana.platform.factory.IS_HF_SPACE) writes every generated mesh to a
    # uniquely named file in the session's mock/ subfolder, which the
    # top-level scan above skips. Registry entries win no priority over a same-named
    # on-disk file — just fill in whatever the scan didn't already find.
    # Filtered to THIS session_id — see artifacts_registry.list_artifacts's
    # own docstring.
    for entry in artifacts_registry.list_artifacts(session_id=sid):
        if entry["filename"] in seen_filenames or _is_throwaway_temp_file(entry["filename"]):
            continue
        seen_filenames.add(entry["filename"])
        out.append({k: v for k, v in entry.items() if k not in ("path", "session_id")})
    out.sort(key=lambda a: a["modified_at"], reverse=True)
    return out


def _resolve_artifact(filename: str, session_id: str | None) -> Path:
    """Only a bare filename (no path separators) matching either a file that
    ACTUALLY exists directly inside one of THIS session's own artifact
    directories, or one already recorded in ``artifacts_registry`` under
    THIS session_id (the mock engine's mock/ subfolder outputs — see
    ``_list_artifacts``), is ever returned — never resolved relative to an
    arbitrary/absolute caller path, so ``../../whatever`` or an absolute
    path never matches anything; the registry lookup is likewise a match
    against paths THIS session itself already generated, never the
    caller-supplied string used as a path directly, and never another
    session's own same-named file.
    """
    sid = sanitize_session_id(session_id)
    name = Path(filename).name
    if name != filename or Path(name).suffix.lower() not in _ARTIFACT_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"invalid artifact filename: {filename!r}")
    if _is_throwaway_temp_file(name):
        # Never served even if it happens to exist RIGHT NOW: a throwaway
        # export_mesh_stl temp file can still be mid-write in the narrow
        # window before its own atomic Path.replace() — serving it directly
        # would hand back a partial/torn file, the exact corruption class
        # this whole naming convention exists to prevent on the live
        # mesh_url path (see _EXPORT_MESH_PREVIEW_SCRIPT's Torn-Write
        # comment). Rejected outright, not just excluded from the listing.
        raise HTTPException(status_code=404, detail=f"artifact not found: {filename!r}")
    for directory in _artifact_dirs(sid):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    for entry in artifacts_registry.list_artifacts(session_id=sid):
        if entry["filename"] == name:
            return Path(entry["path"])
    raise HTTPException(status_code=404, detail=f"artifact not found: {filename!r}")


@router.get("/artifacts")
def list_artifacts(session_id: str | None = None) -> dict[str, Any]:
    return {"ok": True, "artifacts": _list_artifacts(session_id)}


@router.get("/artifacts/{filename}/download")
def download_artifact(filename: str, session_id: str | None = None) -> FileResponse:
    path = _resolve_artifact(filename, session_id)
    media_type = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type, filename=path.name)


_PRINTABLE_EXTENSIONS = frozenset({".step", ".stp"})


def _open_with_default_app(path: Path) -> None:
    """Hands `path` off to the OS's own default-application association for
    its extension — e.g. a .step file opens in whatever CAD viewer/slicer
    the user has associated with STEP files, no Dana-side app allowlist.
    Same "let the OS decide" delegation `open_desktop` already gives the
    FreeCAD GUI specifically, just generalized to whatever app owns this
    extension instead of a hardcoded launch."""
    if sys.platform == "win32":
        import os

        os.startfile(str(path))  # noqa: S606 -- opens via the OS's own file association, not arbitrary exec
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=True)
    else:
        subprocess.run(["xdg-open", str(path)], check=True)


@router.post("/artifacts/{filename}/print")
def print_artifact(filename: str, session_id: str | None = None) -> dict[str, Any]:
    """3D-print handoff: opens a generated STEP file in the OS's own default
    slicer/viewer (Cura, PrusaSlicer, whatever's associated with .step on
    this machine) — reuses `_resolve_artifact`'s existing session-scoped,
    path-traversal-safe lookup, restricted to STEP files specifically since
    that's what a slicer handoff means.
    """
    path = _resolve_artifact(filename, session_id)
    if path.suffix.lower() not in _PRINTABLE_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail=f"artifact is a {path.suffix} file, not a STEP file: {filename!r}"
        )
    try:
        _open_with_default_app(path)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"failed to open {filename!r}: {exc}") from exc
    return {"ok": True, "filename": path.name}


def _newest_fcstd(session_id: str | None) -> Path | None:
    output_dir = _artifact_dirs(session_id)[0]
    candidates = [p for p in output_dir.glob("*.FCStd") if p.is_file()] if output_dir.is_dir() else []
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


@router.post("/open-desktop")
def open_desktop(session_id: str | None = None) -> dict[str, Any]:
    """Opens THIS session's own most recently modified ``.FCStd`` document
    (i.e. the active/last-touched model FOR THIS CHAT) in the real FreeCAD
    GUI, reusing ``dana.plugins.freecad.engine.show_in_freecad_gui`` — the
    exact same "never steal focus, always relaunch fresh against current
    disk state, push to the secondary monitor" logic already used
    automatically after every create_freecad_*/perform_freecad_boolean
    tool call. This is just an on-demand trigger for the SAME mechanism,
    not a new one. Previously scanned the whole flat ``freecad_output/``
    globally, so "open desktop" could open a DIFFERENT chat session's last-
    touched document — session_id closes that.
    """
    path = _newest_fcstd(session_id)
    if path is None:
        raise HTTPException(status_code=404, detail="no FreeCAD document has been generated yet")
    from dana.plugins.freecad.engine import show_in_freecad_gui

    result = json.loads(show_in_freecad_gui(str(path)))
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result.get("error") or "failed to open FreeCAD GUI")
    return result
