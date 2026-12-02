import { useEffect, useState } from "react";
import { apiFetch, IS_GRADIO_MODE, resolveApiUrl } from "../lib/apiBase";
import type { CadArtifact } from "../lib/useCadArtifacts";
import "./PrintReadinessCard.css";

// Print readiness for the session's newest mesh, with zero LLM calls: every
// number comes from dana/api/manufacturing.py (deterministic geometry, an
// analytical estimate or a verified slicer run). It refetches when the mesh
// artifact changes, so a zero-LLM parameter rebuild refreshes it too.

type Printer = { id: string; display_name: string };
type Material = { id: string; display_name: string };
type Profiles = {
  printers: Printer[];
  materials: Material[];
  layer_heights_mm: number[];
  default_printer_id: string;
  default_material_id: string;
};

type Report = {
  fits_bed: boolean;
  bed_margin_mm: { x: number; y: number; z: number };
  print_time_label: string;
  filament_grams: number;
  filament_meters: number;
  estimated_material_cost_usd: number;
  estimate_source: "slicer_verified" | "analytical_estimate";
  backend_name: string;
  supports: { needed: boolean; reason: string };
  brim: { recommended: boolean; width_mm: number; reason: string };
  orientation_hint: string | null;
  status: "ready" | "needs_attention" | "not_printable";
  warnings: string[];
};

type PlateFiles = { "3mf": string; download_url: string };
type Plate = { index: number; print_time_min: number; filament_g: number; placements: unknown[]; files: PlateFiles };

const STATUS_LABEL: Record<Report["status"], string> = {
  ready: "Ready",
  needs_attention: "Needs attention",
  not_printable: "Not printable",
};

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await apiFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${res.status}`);
  return data as T;
}

type Props = { sessionId: string | null; mesh: CadArtifact | undefined };

export function PrintReadinessCard({ sessionId, mesh }: Props) {
  const [profiles, setProfiles] = useState<Profiles | null>(null);
  const [printerId, setPrinterId] = useState("prusa_mk4s");
  const [materialId, setMaterialId] = useState("pla");
  const [layer, setLayer] = useState(0.2);
  const [report, setReport] = useState<Report | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [quantity, setQuantity] = useState(1);
  const [maxTime, setMaxTime] = useState("");
  const [plates, setPlates] = useState<Plate[] | null>(null);
  const [packing, setPacking] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [gcodeState, setGcodeState] = useState<string | null>(null);

  useEffect(() => {
    if (IS_GRADIO_MODE) return;
    apiFetch("/api/manufacturing/profiles")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data: Profiles) => {
        setProfiles(data);
        setPrinterId(data.default_printer_id);
        setMaterialId(data.default_material_id);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  const meshKey = mesh ? `${mesh.filename}|${mesh.modified_at}` : "";
  useEffect(() => {
    if (IS_GRADIO_MODE || !profiles || !mesh) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setPlates(null);
    setGcodeState(null);
    postJson<{ report: Report }>("/api/manufacturing/readiness", {
      session_id: sessionId,
      filename: mesh.filename,
      printer_id: printerId,
      material_id: materialId,
      layer_height_mm: layer,
    })
      .then((data) => !cancelled && setReport(data.report))
      .catch((err: Error) => !cancelled && setError(err.message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
    // meshKey stands in for mesh: a rebuild gives the same object a new mtime.
  }, [profiles, meshKey, printerId, materialId, layer, sessionId]);

  if (IS_GRADIO_MODE) return null;

  const pack = () => {
    setPacking(true);
    setError(null);
    const cap = Number.parseFloat(maxTime);
    postJson<{ plates: Plate[] }>("/api/manufacturing/pack-plate", {
      session_id: sessionId,
      items: mesh ? [{ filename: mesh.filename, quantity }] : undefined,
      printer_id: printerId,
      material_id: materialId,
      layer_height_mm: layer,
      max_plate_time_min: Number.isFinite(cap) && cap > 0 ? cap : null,
    })
      .then((data) => {
        setPlates(data.plates);
        if (data.plates.length === 1) window.open(resolveApiUrl(data.plates[0].files.download_url), "_blank");
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setPacking(false));
  };

  const exportGcode = () => {
    const source = plates?.[0]?.files["3mf"] ?? mesh?.filename;
    if (!source) return;
    setGcodeState("Slicing…");
    postJson<{ download_url: string; print_time_s: number; filament_g: number }>("/api/manufacturing/export-gcode", {
      session_id: sessionId,
      filename: source,
      printer_id: printerId,
      material_id: materialId,
      layer_height_mm: layer,
      confirm_machine_match: confirmed,
    })
      .then((data) => {
        setGcodeState(`G-code ready: ${Math.round(data.print_time_s / 60)} min, ${data.filament_g} g`);
        window.open(resolveApiUrl(data.download_url), "_blank");
      })
      .catch((err: Error) => setGcodeState(err.message));
  };

  const verified = report?.estimate_source === "slicer_verified";
  return (
    <section className="print-ready" aria-label="Print readiness">
      <div className="print-ready__head">
        <span className="print-ready__title">Print Readiness</span>
        {report && (
          <span
            className={`print-ready__badge ${verified ? "print-ready__badge--verified" : ""}`}
            title={verified ? `Sliced by ${report.backend_name}` : "Volume and flow model; no slicer run"}
          >
            {verified ? "Slicer verified" : "Analytical estimate"}
          </span>
        )}
      </div>
      {!mesh ? (
        <p className="print-ready__muted">Build or export a part to check it for printing.</p>
      ) : (
        <>
          <div className="print-ready__controls">
            <label>
              Printer
              <select aria-label="Printer" value={printerId} onChange={(e) => setPrinterId(e.target.value)} disabled={!profiles}>
                {(profiles?.printers ?? []).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.display_name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Material
              <select aria-label="Material" value={materialId} onChange={(e) => setMaterialId(e.target.value)} disabled={!profiles}>
                {(profiles?.materials ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Layer (mm)
              <select aria-label="Layer height" value={layer} onChange={(e) => setLayer(Number(e.target.value))} disabled={!profiles}>
                {(profiles?.layer_heights_mm ?? [0.12, 0.2, 0.28]).map((h) => (
                  <option key={h} value={h}>
                    {h.toFixed(2)}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {loading && <p className="print-ready__muted">Checking…</p>}
          {report && !loading && (
            <>
              <p className={`print-ready__status print-ready__status--${report.status}`}>
                {STATUS_LABEL[report.status]}
                {!report.fits_bed && " — does not fit this printer"}
              </p>
              <ul className="print-ready__pills">
                <li className="print-ready__pill" title="Estimated print time">
                  <span>Time</span>
                  <strong>{report.print_time_label}</strong>
                </li>
                <li
                  className="print-ready__pill"
                  title={`${report.filament_meters} m, about $${report.estimated_material_cost_usd.toFixed(2)}`}
                >
                  <span>Filament</span>
                  <strong>{report.filament_grams.toFixed(1)} g</strong>
                </li>
                <li
                  className={`print-ready__pill ${report.supports.needed ? "print-ready__pill--warn" : ""}`}
                  title={report.supports.reason}
                >
                  <span>Supports</span>
                  <strong>{report.supports.needed ? "Recommended" : "None"}</strong>
                </li>
                <li
                  className={`print-ready__pill ${report.brim.recommended ? "print-ready__pill--warn" : ""}`}
                  title={report.brim.reason}
                >
                  <span>Brim</span>
                  <strong>{report.brim.recommended ? `${report.brim.width_mm} mm` : "None"}</strong>
                </li>
              </ul>
              {report.supports.needed && <p className="print-ready__note">Supports: {report.supports.reason}</p>}
              {report.brim.recommended && <p className="print-ready__note">Brim: {report.brim.reason}</p>}
              {report.orientation_hint && <p className="print-ready__note">{report.orientation_hint}</p>}
              {report.warnings
                .filter((w) => !w.startsWith("supports needed"))
                .map((w) => (
                  <p key={w} className="print-ready__note print-ready__note--warn">
                    {w}
                  </p>
                ))}
            </>
          )}
          <div className="print-ready__export">
            <label>
              Qty
              <input
                aria-label="Quantity"
                type="number"
                min={1}
                max={100}
                value={quantity}
                onChange={(e) => setQuantity(Math.max(1, Math.min(100, Number(e.target.value) || 1)))}
              />
            </label>
            <label title="Split into plates that each print within this many minutes">
              Max min/plate
              <input
                aria-label="Max minutes per plate"
                type="number"
                min={1}
                placeholder="none"
                value={maxTime}
                onChange={(e) => setMaxTime(e.target.value)}
              />
            </label>
            <button type="button" className="print-ready__primary" disabled={packing || !profiles} onClick={pack}>
              {packing ? "Packing…" : "Export .3MF Plate"}
            </button>
          </div>
          {plates && plates.length > 0 && (
            <ul className="print-ready__plates" aria-label="Packed plates">
              {plates.map((plate) => (
                <li key={plate.files["3mf"]}>
                  <button type="button" onClick={() => window.open(resolveApiUrl(plate.files.download_url), "_blank")}>
                    Plate {plate.index}: {plate.placements.length} part{plate.placements.length === 1 ? "" : "s"}, ~
                    {Math.round(plate.print_time_min)} min
                  </button>
                </li>
              ))}
            </ul>
          )}
          <label className="print-ready__confirm">
            <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
            I confirm this matches my exact printer, nozzle, and material
          </label>
          <button type="button" className="print-ready__secondary" disabled={!confirmed} onClick={exportGcode}>
            Export .gcode (for selected printer)
          </button>
          {gcodeState && <p className="print-ready__note" role="status">{gcodeState}</p>}
        </>
      )}
      {error && <p className="print-ready__note print-ready__note--warn">{error}</p>}
    </section>
  );
}
