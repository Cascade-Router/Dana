# TolerCAD v1.0.0

**By Tolerium** · AGPL-3.0 · Target repository: [`tolerium/tolercad`](https://github.com/tolerium/tolercad)

TolerCAD turns a part description or drawing into an editable, verified CAD model and manufacturing deliverables. The model proposes operations; deterministic Python parses dimensions, builds and measures geometry, and checks exported parts.

## Highlights

- **A bounded CAD tool loop.** Phase-gated tool selection stays within a 2,000-token schema budget. The seven offline tasks passed with 0 of 68 turns over budget and a measured peak of 1,850.
- **FreeCAD verification.** The real-kernel path checks FreeCAD/OpenCASCADE B-rep validity, topology, measurements, and STEP round trips. Model-written FreeCAD scripts are not part of unattended operation.
- **Editable without another model call.** The Parameters workflow replays recorded CAD operations and re-runs export and DFM checks with zero LLM calls.
- **Sketch-to-CAD with explicit constraints.** A typed Sketch Constraint Graph carries callout text into a deterministic resolver; missing or contradictory dimensions are surfaced instead of guessed.
- **Manufacturing checks on exports.** The deterministic DFM report covers solid and mesh integrity, build volume, wall thickness, overhangs, and an installed slicer's dry run.
- **Print-pack calibration.** PrusaSlicer 2.9.7 sliced all 12 reference parts. The gate classified 9 as pass, 3 as warn, and 0 as fail; the slicer reported no stability issues on those parts.

## Verified results

| Check | Result | Scope |
|---|---:|---|
| pytest | 1,983 passed · 3 skipped · 0 failed | 1,986 collected, RC4 |
| Offline agent evals | 7 / 7 tasks | 0 / 68 turns over 2,000 tool-schema tokens; peak 1,850 |
| Scripted live-harness references | 12 / 12 | All reference solutions pass on real FreeCAD |
| Live-model benchmark, Phase 17 | 11 / 24 case-runs | Two runs per each of 12 cases; 5 cases changed pass/fail between runs |
| Local RC4 smoke, Qwen 7B / 14B | 1 / 3 each | Real FreeCAD; minimal profile 977 schema tokens; 0 / 71 local calls sent off-machine |
| Kobayashi Maru | 5 / 5 mock · 5 / 5 real FreeCAD | Scripted adversarial tool-call gauntlet |
| PrusaSlicer 2.9.7 calibration | 12 / 12 sliced | 9 DFM pass · 3 warn · 0 fail; no reported slicer stability issues |

Live-model results are not a deterministic pass rate. In Phase 17, five cases changed outcome between their two runs; see the [White Paper](../WHITE_PAPER.md) for phase-by-phase results, model identity, and caveats.

The figures above are fact-checked against the RC4 baseline evidence at `d1bba36`; they are not claims about runs performed after that baseline.

## Known limitations

- Live-model success varies by model and run. The RC4 local Qwen measurements are one three-case smoke run per model, not a broad reliability estimate.
- DFM wall and overhang thresholds are heuristics. The reference parts have slicer estimates, but **no part has been physically printed**; the supplied print pack and caliper checklist are intended for that next validation.
- The mock engine is useful for CI and hosted demos, but it does not replace exact FreeCAD geometry. It approximates topology from meshes, exports faceted STEP, and does not geometrically model fillets or chamfers.
- Sketch reading can misidentify or misassign a callout. The deterministic resolver asks for missing or inconsistent values; it does not make the vision model's reading infallible.
- FreeCAD 0.20 compatibility remains open. Printer dispatch has only been exercised with stand-ins.
- Free-model names, quotas, and availability can change; cloud operation is not air-gapped.

## Compatibility note

For v1.0 stability, the internal Python package remains `dana`. Its imports, CLI entrypoints, and `DANA_*` environment variables are unchanged; the public product and company brand are TolerCAD and Tolerium.
