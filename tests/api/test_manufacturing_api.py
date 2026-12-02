"""Print-readiness REST API: profiles, readiness, plate packing, gated G-code."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient

from dana.api import artifacts_registry
from dana.api import cad as cad_module
from dana.api import server as server_module
from dana.plugins.manufacturing import slicer_backends

SID = "print-ready-1"


@pytest.fixture(autouse=True)
def _dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cad_module, "_FREECAD_OUTPUT_DIR", tmp_path / "freecad_output")
    monkeypatch.setattr(cad_module, "_FREECAD_EXPORT_DIR", tmp_path / "exports")
    monkeypatch.setattr(cad_module, "_AGENT_EXPORT_DIR", tmp_path / "agent_exports")
    monkeypatch.setattr(artifacts_registry, "_artifacts", [])
    monkeypatch.setenv("DANA_PRINTER_PROFILE_DIR", str(tmp_path / "printer_profiles"))


@pytest.fixture
def client() -> TestClient:
    return TestClient(server_module.app)


def _mesh(tmp_path: Path, name: str, extents=(40, 30, 10), *, where="freecad_output", sid=SID) -> Path:
    folder = tmp_path / where / "sessions" / sid
    folder.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation([e / 2 for e in extents])
    path = folder / name
    mesh.export(path)
    return path


def test_profiles_lists_printers_materials_and_layers(client) -> None:
    body = client.get("/api/manufacturing/profiles").json()
    ids = {p["id"] for p in body["printers"]}
    assert {"prusa_mk4s", "bambu_p1s_x1c", "bambu_a1_mini", "voron_2_4_300", "ultimaker_s7",
            "generic_marlin_220"} <= ids
    assert [m["id"] for m in body["materials"]][:5] == ["pla", "petg", "abs", "asa", "tpu"]
    assert body["layer_heights_mm"] == [0.12, 0.2, 0.28] and body["custom_profile_errors"] == []


def test_readiness_uses_the_newest_session_mesh(client, tmp_path) -> None:
    _mesh(tmp_path, "old.stl", (10, 10, 10))
    time.sleep(0.02)
    _mesh(tmp_path, "Plate.glb", (60, 40, 5))
    body = client.post("/api/manufacturing/readiness",
                       json={"session_id": SID, "printer_id": "prusa_mk4s", "material_id": "pla"}).json()
    assert body["ok"] and body["model"] == "Plate.glb"
    report = body["report"]
    assert report["part"]["extents_mm"] == [60.0, 40.0, 5.0] and report["fits_bed"]
    assert report["estimate_source"] == "analytical_estimate" and report["print_time_min"] > 0
    assert report["supports"]["needed"] is False and report["brim"]["recommended"] is False
    assert {r["printer_id"] for r in body["recommendations"]} >= {"prusa_mk4s", "bambu_a1_mini"}
    assert all(r["print_time_min"] for r in body["recommendations"])


def test_readiness_switches_printer_material_and_layer(client, tmp_path) -> None:
    _mesh(tmp_path, "Block.stl", (200, 190, 20))
    mk4s = client.post("/api/manufacturing/readiness", json={"session_id": SID, "filename": "Block.stl"}).json()
    mini = client.post("/api/manufacturing/readiness", json={
        "session_id": SID, "filename": "Block.stl", "printer_id": "bambu_a1_mini", "material_id": "abs",
        "layer_height_mm": 0.28}).json()
    assert mk4s["report"]["fits_bed"] and not mini["report"]["fits_bed"]
    assert mini["report"]["status"] == "not_printable" and mini["report"]["layer_height_mm"] == 0.28
    assert any("needs an enclosure" in w for w in mini["report"]["warnings"])


def test_readiness_errors(client, tmp_path) -> None:
    assert client.post("/api/manufacturing/readiness", json={"session_id": SID}).status_code == 404
    _mesh(tmp_path, "a.stl")
    bad_printer = client.post("/api/manufacturing/readiness", json={"session_id": SID, "printer_id": "nope"})
    assert bad_printer.status_code == 400 and "unknown printer" in bad_printer.json()["detail"]
    assert client.post("/api/manufacturing/readiness",
                       json={"session_id": SID, "filename": "../../etc/passwd.stl"}).status_code == 400
    assert client.post("/api/manufacturing/readiness",
                       json={"session_id": SID, "filename": "notes.csv"}).status_code == 400
    _mesh(tmp_path, "theirs.stl", sid="someone-else")
    assert client.post("/api/manufacturing/readiness",
                       json={"session_id": SID, "filename": "theirs.stl"}).status_code == 404


def test_pack_plate_writes_downloadable_3mf_per_plate(client, tmp_path) -> None:
    _mesh(tmp_path, "Bracket.stl", (100, 90, 30))
    body = client.post("/api/manufacturing/pack-plate", json={
        "session_id": SID, "quantity": 3, "printer_id": "bambu_a1_mini", "max_plate_time_min": 600}).json()
    assert body["ok"] and body["printer_id"] == "bambu_a1_mini"
    names = [p["name"] for plate in body["plates"] for p in plate["placements"]]
    assert sorted(names) == ["Bracket#1", "Bracket#2", "Bracket#3"]
    assert len(body["plates"]) == 3  # 100 + 6 + 90 > 174 either way: one per A1 mini plate
    for plate in body["plates"]:
        url = plate["files"]["download_url"]
        assert plate["files"]["3mf"] in url and plate["min_clearance_mm"] in (None, 6.0)
        got = client.get(url)
        assert got.status_code == 200 and got.headers["content-type"] == "model/3mf"
        assert zipfile.ZipFile(__import__("io").BytesIO(got.content)).read("3D/3dmodel.model")
    listed = {a["filename"] for a in client.get("/api/cad/artifacts", params={"session_id": SID}).json()["artifacts"]}
    assert {p["files"]["3mf"] for p in body["plates"]} <= listed


def test_pack_plate_respects_the_time_cap_and_refuses_oversize(client, tmp_path) -> None:
    _mesh(tmp_path, "a.stl", (40, 40, 20))
    _mesh(tmp_path, "b.stl", (40, 40, 20))
    one = client.post("/api/manufacturing/pack-plate", json={
        "session_id": SID, "items": [{"filename": "a.stl"}, {"filename": "b.stl"}]}).json()
    single = one["plates"][0]["print_time_min"] / 2
    split = client.post("/api/manufacturing/pack-plate", json={
        "session_id": SID, "items": [{"filename": "a.stl"}, {"filename": "b.stl"}],
        "max_plate_time_min": single + 1}).json()
    assert len(one["plates"]) == 1 and len(split["plates"]) == 2
    assert all(p["print_time_min"] <= single + 1 for p in split["plates"])
    _mesh(tmp_path, "huge.stl", (230, 230, 10))
    refused = client.post("/api/manufacturing/pack-plate", json={
        "session_id": SID, "items": [{"filename": "huge.stl"}], "printer_id": "prusa_mk4s"})
    assert refused.status_code == 422 and "Voron 2.4 (300 mm)" in refused.json()["detail"]


def test_export_gcode_requires_confirmation(client, tmp_path) -> None:
    _mesh(tmp_path, "a.stl")
    r = client.post("/api/manufacturing/export-gcode", json={
        "session_id": SID, "filename": "a.stl", "printer_id": "prusa_mk4s", "material_id": "pla",
        "layer_height_mm": 0.2})
    assert r.status_code == 400 and "confirm_machine_match" in r.json()["detail"]


def test_export_gcode_without_a_slicer_is_503(client, tmp_path, monkeypatch) -> None:
    _mesh(tmp_path, "a.stl")
    monkeypatch.setattr(slicer_backends, "verified_backend_for", lambda printer, material: None)
    r = client.post("/api/manufacturing/export-gcode", json={
        "session_id": SID, "filename": "a.stl", "printer_id": "prusa_mk4s", "material_id": "pla",
        "layer_height_mm": 0.2, "confirm_machine_match": True})
    assert r.status_code == 503 and "never writes G-code without a real slicer" in r.json()["detail"]
    assert not list((tmp_path / "exports").rglob("*.gcode"))


def test_export_gcode_with_a_slicer_is_downloadable(client, tmp_path, monkeypatch) -> None:
    _mesh(tmp_path, "a.stl")

    class FakeBackend:
        name = "prusaslicer"

        def slice_to(self, model, out, printer, material, quality, *, keep_positions, timeout):  # noqa: ARG002
            out.write_text("; G-code\nG28\n", encoding="utf-8")
            return {"estimates": {"print_time_s": 600.0, "filament_g": 5.0}, "notes": [], "stability_issues": [],
                    "expected_printer": "Original Prusa MK4S 0.4 nozzle",
                    "header_printer": "Original Prusa MK4S 0.4 nozzle", "verified": True}

    monkeypatch.setattr(slicer_backends, "verified_backend_for", lambda printer, material: FakeBackend())
    body = client.post("/api/manufacturing/export-gcode", json={
        "session_id": SID, "filename": "a.stl", "printer_id": "prusa_mk4s", "material_id": "pla",
        "layer_height_mm": 0.2, "confirm_machine_match": True}).json()
    assert body["ok"] and body["filename"] == "a_prusa_mk4s.gcode" and "gcode_path" not in body
    assert body["machine"]["printer_settings_id"] == "Original Prusa MK4S 0.4 nozzle"
    got = client.get(body["download_url"])
    assert got.status_code == 200 and got.text.startswith("; G-code")
