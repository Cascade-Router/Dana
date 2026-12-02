# TolerCAD v1.1.0 — brand-agnostic print readiness and `.3MF` plate packing

**By Tolerium** · AGPL-3.0 · [`tolerium/tolercad`](https://github.com/tolerium/tolercad) · since [v1.0.0](RELEASE_v1.0.0.md)

v1.0 stopped at a verified part and a slicer dry run. Taking the four benchmark parts to a public-library Prusa MK4S showed what was missing between "verified STL" and "printing": the right printer settings, several parts that have to share a plate, and a hard 2-hour limit per job. v1.1 turns that into deterministic code. It adds no LLM call and no tool-schema token.

## Highlights

- **Physical print proof.** All four benchmark parts (mounting plate, cable clamp, enclosure, filleted hole-spacing plate) were printed on a Prusa MK4S in 0.20 mm PLA. Each photo is shown beside its CAD render on the [product page](https://tolerium.github.io/tolercad/product). `scripts/prepare_print_photos.py` rotates the photos upright, strips every metadata block, crops them to 4:3 and verifies the result.
- **Vendor-neutral printer and material profiles** (`dana/plugins/manufacturing/profiles.py`).
  - Six bundled printers: Prusa MK4S, Bambu Lab P1S/X1C, Bambu Lab A1 mini, Voron 2.4 (300 mm), UltiMaker S7 and a generic Marlin bed slinger.
  - Five materials: PLA, PETG, ABS, ASA and TPU.
  - Your own printers and materials load as JSON/YAML from `DANA_PRINTER_PROFILE_DIR`.
  - `recommend_printers` ranks printers for a part as pass, warn or reject, with reasons: bed fit (a 90° turn is tried), whether the material needs an enclosure, and margin under a time cap.
- **Print readiness** (`readiness.py`, `slicer_backends.py`). For one part on one printer it reports:
  - bed fit and margins
  - time, filament (grams and metres) and material cost
  - supports
  - brim
  - an orientation hint
  - a wall check
  - **Supports:** an overhang needs support when it reaches more than 6 mm from the wall or bed it builds from. That allows a 12 mm bridge, a hole roof up to about Ø17 mm and a 6 mm cantilever. Floating islands always need support.
  - **Brim:** from bed contact, the height-to-base ratio, the tip-over margin and the material's warp risk.
  - **Estimates:** every one is labelled **slicer-verified** or **analytical**. A slice counts as verified only when the G-code header names the expected printer. The analytical model needs no binary.
- **Deterministic `.3MF` plate packing** (`plate_packer.py`).
  - MaxRects packing with 0/90° turns inside the bed's keep-out margin.
  - Footprints grow by the brim where one is recommended.
  - With a per-plate time cap (for example 110 minutes under a 2-hour makerspace limit), parts go onto the fewest plates that fit both the bed and the budget.
  - Each plate is written as a standard `.3MF` in pure Python and is re-verified for clearance.
  - An oversized part is refused by name, with the printers that would take it.
- **Gated G-code export.** G-code needs an explicit "this matches my exact printer, nozzle and material" confirmation and a real slicer with presets for that machine.
  - Without the confirmation the API returns 400; without a suitable slicer, 503.
  - G-code whose header names another machine is deleted.
  - TolerCAD never writes G-code itself.
- **Zero-LLM Print Readiness card** in the DFM drawer, backed by `GET /api/manufacturing/profiles` and `POST /api/manufacturing/{readiness,pack-plate,export-gcode}`.
  - Printer, material and layer selects, plus Time / Filament / Supports / Brim pills with reasons.
  - An honest *Slicer verified* / *Analytical estimate* badge.
  - **Export .3MF Plate**, with quantity and a per-plate time cap.
  - A confirmation-gated **Export .gcode** button.
  - Switching printer, material or layer sends no WebSocket frame. A zero-LLM parameter rebuild refreshes the card.
- **Command line:** `python scripts/print_readiness.py profiles | check | recommend | pack`.

## Verified results

| Check | Result | Scope |
|---|---:|---|
| pytest | 2,052 passed · 3 skipped · 0 failed | 2,055 collected; JUnit XML of the release-candidate run |
| Offline agent evals | 7 / 7 tasks · 0 / 68 turns over 2,000 tool-schema tokens | Peak 1,850; every phase at or under its ceiling |
| Tool-schema growth from v1.1 | 0 tokens | No manifest or `dana/core` change since v1.0 |
| Minimal local profile | 977 / 1,000 tokens | `test_rc3_tool_profile.py` |
| Air gap (RC4, unchanged routing) | 0 of 71 local-model calls left the machine | 48 calls (7B) + 23 (14B), real FreeCAD |
| Kobayashi Maru | 5 / 5 mock | Scripted adversarial gauntlet |
| App end-to-end (Playwright) | 8 / 8, twice in a row | Session tests now run serially against the shared mock backend |
| Analytical vs real slices | ≤ 2.0 % time · ≤ 4.8 % grams | The 4 print-pack parts, PrusaSlicer 2.9.7 with Prusa MK4S presets |
| Plate packing, 4 parts, MK4S, 110 min cap | 2 plates | Sliced in place by PrusaSlicer at 97.5 and 80.7 min; extrusion extents equal the planned layout |
| Website | Smoke test at 1440 and 390 px on `/`, `/product`, `/benchmarks` | Production build under `/tolercad/` has 0 unprefixed URLs |

## Known limitations

- **Printed, not yet measured.** The four parts are printed, but `CALIPER_CHECKLIST.md` is still blank, so the DFM wall and overhang thresholds are not yet calibrated against measured parts.
- **Third-party slicers.**
  - PrusaSlicer is exercised for real.
  - The OrcaSlicer backend is tested against a scripted CLI only, because Orca was not installed.
  - Opening the `.3MF` plates in Bambu Studio, OrcaSlicer or Cura relies on the 3MF core spec, checked by an independent reader (trimesh) and by real PrusaSlicer. It has not been tried in those applications.
- **G-code out of the box covers the Prusa MK4S only:** it is the one bundled printer with PrusaSlicer presets. Bambu and Voron have OrcaSlicer preset names that are untested. Other printers export `.3MF` for their own slicer.
- **Analytical estimates** are calibrated on a Prusa MK4 and labelled approximate for other printers and for 0.12 / 0.28 mm layers. At those layer heights the PrusaSlicer backend uses the 0.20 mm preset with the layer height overridden, and says so.
- **Two different time estimates in the drawer.** The DFM gate's own slicer dry run still uses PrusaSlicer's default profile (33 min for the demo plate). The Print Readiness card estimates for the selected printer (17 min on the MK4S). Each is labelled.
- **Round beds** pack into the inscribed square, which is conservative. Printer dispatch has still only met stand-ins.

## Compatibility note

The internal Python package remains `dana`, and every existing tool, schema and `DANA_*` variable is unchanged. New optional variables: `DANA_PRINTER_PROFILE_DIR`, `DANA_PRUSA_VENDOR_INI`, `DANA_ORCA_PATH`, `DANA_ORCA_PROFILES_DIR`. `.3mf` and `.gcode` are now downloadable session artifacts.
