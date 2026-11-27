# Dānā — handoff for a research & development agent

**As of:** 2026-11-27 · **HEAD:** the Phase 17 docs commit on `main`; Phases 12-17 are local, not pushed (`630e371` = `origin/main`) · **CI:** Build, Hugging Face sync and website deploy all green on `630e371`.

This brief covers what the repository is, what has been built and verified, the rules that keep it working, and the open problems worth researching. Read `README.md` and `ARCHITECTURE.md` next: `ARCHITECTURE.md` is also read by the agent at runtime, so keep it accurate.

---

## 1. What Dānā is

An open-source, multi-step LLM agent that designs mechanical parts. A user describes a part in chat, or uploads a sketch. Dānā plans the build, drives a headless FreeCAD kernel through about 90 typed tools, checks its own geometry deterministically, and produces manufacturing deliverables: a standalone FreeCAD macro, STEP/STL/GLB, a dimensioned 2D blueprint (PDF/SVG/DXF), a costed BOM with a tip-over check, URDF, a printability report and G-code. The model chooses the next operation; deterministic code owns every number: geometry, measurement, collisions, rebuilds.

It is published as an engineering portfolio piece (AGPL-3.0).

| | |
|---|---|
| Repo | `github.com/Cascade-Router/Dana` |
| Hosted demo | Hugging Face Space `AMIXXM/Dana` (Gradio `app.py`, mock CAD engine, no FreeCAD) |
| Website | `cascade-router.github.io/Dana/` (Astro, `website/`) |
| Stack | Python 3.11/3.12 · FastAPI + WebSockets · React/TypeScript + Tauri (`frontend/`) · FreeCAD 1.1 headless (`FreeCADCmd`) · Ollama · trimesh + manifold3d · ezdxf + matplotlib · Jinja2 |
| Models | Router-selected (`routing_config.yaml`): DeepSeek (paid, priority 1), Gemini, OpenRouter free tier (`nemotron-3-ultra-550b-a55b:free` since Phase 16; it scored 6/6 on the smoke cases where `nemotron-3.5-lightning:free` scored 2/9), Groq, local `qwen2.5-coder:14b` as terminal fallback |
| Design target | One 8 GB GPU (RTX 2080, 8,192-token context) or free/cheap cloud models |

---

## 2. Verified state (numbers come from runs, not estimates)

| Check | Result | Command |
|---|---|---|
| pytest | **1,859 passed, 3 skipped, 0 failed** (1,862 collected, Phase 17, Windows with FreeCAD installed, so the real-FreeCAD tests ran; CI on `630e371`: Python 3.12 on Linux, coverage ≈68%) | `.venv/Scripts/python -m pytest -q` (~6–12 min) |
| Live benchmark, offline | **12/12 reference solutions pass every check** (scripted model, real loop, mock engine, no network) | `pytest tests/evals/test_live_harness.py` |
| Live benchmark references on real FreeCAD | **12/12** (Phase 15; 10/12 before three mock-leniency fixes; re-run in Phase 16 after the boolean validity gate, inside 282/282 real-FreeCAD tests). pytest runs 5 by default (3 smoke + 2 regressions), skipped without FreeCADCmd | `DANA_LIVE_FREECAD_ALL=1 pytest tests/evals/test_live_harness_freecad.py` |
| Offline agent evals | **7/7 tasks; 0 of 68 turns over 2,000 tool-schema tokens; peak 1,850** (optional tools fill to `_TOOL_FILL_TARGET`, Phase 14) | `python scripts/run_offline_evals.py` |
| Kobayashi Maru gauntlet | **5/5** on the mock engine and on real FreeCAD (re-run in Phase 17) | `python scripts/run_kobayashi_maru.py --mock` |
| Playwright E2E | **7/7** (real UI + real server + mock engine + scripted model) | `cd frontend && npx playwright test` |
| Builds | frontend and website build cleanly | `npm run build` in `frontend/` and `website/` |
| Architecture gates | no new core→plugin imports; no new dead code | `python scripts/ci/check_boundaries.py`, `python scripts/ci/check_dead_code_incremental.py --base <ref>` |
| Live check (paid) | DeepSeek built a 40×30×10 plate with a centred hole: 6 LLM calls, ~27k prompt tokens, 15 s, exact volume | — |
| Live check (free, two turns) | `nemotron-3.5-lightning:free`, **$0.00**. Turn 1 builds the plate, the user lengthens it to 60 mm in the Parameters tab, and turn 2 ("change the hole radius to 6 mm") is one `update_cad_parameters` call. 3 consecutive correct runs, 16,876.28 mm³ exact, ≤1,999 tool tokens per turn | before `live_check.py`; harness not kept |
| Live benchmark baseline (free) | `nemotron-3.5-lightning:free`, **$0.00**, one case per tier: **0/3 cases, 1/4 turns** (Tier 3 turn 1 exact); **0 of 88 calls over 2,000** (max 1,999); 591k prompt + 61k completion tokens, 409 s. Failure patterns in §6.1 | `python scripts/live_check.py --case t1_mounting_plate --case t2_sensor_bracket --case t3_hole_spacing_fillets` |
| Live benchmark after Phase 13 (free) | Same 3 cases, two runs, **$0.00**: **0/3 cases, 0/4 turns** both times; 0 of 215 calls over 2,000 (max 1,999). Run A: 125 calls, 901k + 130k tokens, 892 s. Run B: 90 calls, 599k + 48k tokens, 369 s. The targeted behaviour changed: 0 `modify_freecad_parameter(Placement)` calls (9 before), run B's re-spacing turn was 2 calls with one `update_cad_parameters` (18 before), and pockets on a Part box went 6 → 4 → 0. The failures moved downstream (§6.1). `--all` was not run (the brief's gate is ≥2/3). The local model was not run: Ollama is installed, but its server was not running | same command |
| Live benchmark after Phase 14 (free) | Same 3 cases, **$0.00**, four runs: **5/12 cases, 9/16 turns** (the benchmark's first passes; every smoke case passed at least once). Final code (`4a1fd2a`), two runs: 1/3 and 1/3 (2/6 cases, 4/8 turns), 18.9 LLM calls per turn, 1.11M tokens, 916 s. The two earlier runs (`66b75b7`) scored 1/3 and 2/3 and found three gaps fixed in `4a1fd2a`. 0 of 296 calls over 2,000 (max 1,850). `--all` not run: the brief's gate is a 2/3 smoke average. Remaining failures in §6.1 | same command |
| **Real-FreeCAD matrix (Phase 15)** | All on `--engine freecad`, **$0.00**, 604 calls, 0 over 2,000 (max 1,850), 1 transient retry, 0 lost. `nemotron-3.5-lightning:free` smoke ×3: **2/9 cases** (T3 2/3), 5/12 turns, 20.4 calls/turn, 178 s/case. `nemotron-3-ultra-550b-a55b:free` smoke ×2: **6/6**, 8/8 turns, 13.4 calls/turn. Same ultra model, **`--all` once: 9/12** (T1 3/4, T2 3/4, T3 3/4), 16/19 turns, 13.3 calls/turn, 1.52M tokens, 2,645 s. Local Ollama lane not run (server not running). Failures in §6.1 | `python scripts/live_check.py --all --engine freecad --model nvidia/nemotron-3-ultra-550b-a55b:free` |
| **Real-FreeCAD `--all` (Phase 16)** | `1bd211e`, `nemotron-3-ultra-550b-a55b:free`, `--engine freecad`, **$0.00**. One run in two parts: the OpenRouter free tier's daily request cap returned 429 on 6 cases, which were re-run on the same SHA after the 00:00 UTC reset. **7/12** (T1 3/4, T2 2/4, T3 2/4), 13/19 turns, 296 calls, 15.6 calls/turn, 0 over 2,000 (max 1,849), 2,897 s (241 s/case). `mark_task_completed` was 25 of 296 calls (8.4 %; Phase 15: 45 of 252, 17.9 %). Local Ollama lane not run (server not running). Failures in §6.1 | `python scripts/live_check.py --all --engine freecad` (the default model is now this one) |
| Sketch to CAD, deterministic (Phase 16) | 46 resolver tests (callout parser, schema refusals, ISO 273 clearances, layout, fit and ligament checks, clarifications); 35 image-analysis tests (graph read and repair, OCR cross-check); 8 build-tool tests (recorded calls, the plan advances once, answers resume the build); **4/4 real-FreeCAD end-to-end** (M4 plate, L-bracket, PCD 60 flange, an under-constrained sketch that asks before building), each with a turn-2 edit; offline eval t7 | `pytest tests/plugins/vision tests/core/test_build_part_from_sketch.py tests/evals/test_sketch_to_cad_freecad.py` |
| **Real-FreeCAD `--all --repeat 2` (Phase 17)** | `76ce22e`, `nemotron-3-ultra-550b-a55b:free`, **$0.00**, no 429. **11/24 (45.8 %)**: Run 1 5/12 (T1 2, T2 1, T3 2), Run 2 6/12 (T1 2, T2 2, T3 2); 5 of 12 cases flipped between runs. 22/38 turns, 450 calls, 11.8 calls/turn, 0 over 2,000 (max 1,849), 4,350 s (181 s per case run), `mark_task_completed` 3.1 % of calls. DFM on each case's last export: 17 pass, 4 warn, 3 fail; the 11 passing parts 8 pass, 3 warn. Failures in §6.1 | `python scripts/live_check.py --all --repeat 2 --engine freecad` (`--resume REPORT` continues a stopped run) |
| DFM gate (Phase 17) | 23 tests on the mock and real FreeCAD: a clean part passes (STL and STEP); two solids, two islands in one object, an oversized part, a steep overhang and a 0.8 mm fin are caught; missing slicer skips cleanly; G-code estimates parse for PrusaSlicer, Orca and Cura | `pytest tests/plugins/manufacturing/test_dfm.py` |

Per-phase maximum tool-schema tokens in the evals: planning 1,521 · executing 1,850 · validating 1,825 · wrap-up 1,795 (budget 2,000; optional tools fill only to 1,850 since Phase 14, so a schema change no longer lands every capped turn at 1,990-1,999).

---

## 3. Architecture map

| Concern | Where | Notes |
|---|---|---|
| WebSocket turn loop | `dana/api/server.py` (`_process_user_text`, `_run_react_loop`, `_execute_and_continue`) | Each turn sends only `[system, user]` plus a distilled working-memory summary and a ≤200-token **"## Current CAD model"** block (`_cad_state_block`): alike calls share one line (`[3,5,7] BoltHole1..3: ...`, one id `3,5,7.height` edits the group) and the oldest are trimmed first. No raw history replay. |
| Phase-gated FSM, tool offering, dispatch | `dana/core/react_dispatch.py` (~10k lines) | `planning → executing ⇄ validating → done`. Hard allow-lists or capped sets per phase (`_capped_tools_schema`, `_fit_task_tools_to_budget`). `dispatch_tool_call` is the single choke point; it records every call in the session's `CadCallLog`. |
| Schema compaction | `dana/tools/schema_minify.py`, `dana/tools/tools.json` | Only the **first sentence** of a description reaches the wire (capped at 140 chars); `compact_tool_schema` levels 1–3 for heavy tasks. Put load-bearing conventions in that first sentence. |
| LLM routing | `routing_config.yaml`, `dana/core/llm_router.py`, `dana/core/model_provider.py` | Fit-based fleet chain. An explicit `DANA_CLOUD_PROVIDER` goes first, `DANA_OPENROUTER_MODEL` supplies the model and its fallbacks, and `DANA_FREE_ONLY=true` drops priced entries. |
| CAD engine | `dana/plugins/freecad/engine.py` | One `FreeCADCmd` subprocess per call, a per-session `Session_Active.FCStd`, backup and restore on failure. |
| Universal CAD IR | `dana/plugins/freecad/ir.py` + `templates/*.jinja2` | One step schema shared by live execution, macro export (`py_export.py`), skill compilation (`skill_compiler.py`) and rebuilds (`rebuild.py`). |
| Zero-token rebuilds | `dana/plugins/freecad/rebuild.py`; server `_perform_rebuild` | The Parameters tab and the agent's `update_cad_parameters` share it. Each parameter remembers a baseline so it can be reset. |
| Mock engine | `dana/platform/mock.py` | trimesh + manifold3d. Used by the HF Space, Linux CI and every test. Placement follows FreeCAD (a box by its minimum corner, a cylinder by its base centre). Covers topology, printability, collisions, URDF, sweeps, **STEP (AP214 faceted B-rep)** and **2D blueprints** (silhouettes, dashed hidden lines). |
| Drawings | `dana/plugins/freecad/techdraw_export.py` | FreeCAD TechDraw → DXF → ezdxf/matplotlib → PDF/SVG/DXF. On the mock, an in-process mesh projection writes the same DXF layers. |
| Manufacturing | `dana/plugins/manufacturing/` (BOM, pipeline, `dfm.py`: the DFM gate on every export), `dana/plugins/freecad/printability.py`, `dana/plugins/hardware/slicer.py` | The pipeline stops at G-code; sending a job to a printer always asks the user. |
| Vision / sketch to CAD | `dana/plugins/vision/` (`sketch_constraints.py`, `sketch_resolver.py`, `image_analysis.py`) | The VLM reads a sketch into a typed **Sketch Constraint Graph**: a base kind, features, and each callout's *text* per target (no coordinates; unknown fields refused). Code parses the callouts, applies ISO 273 clearances, places features, checks fit and asks for what is missing; `build_part_from_sketch` runs the result as ordinary recorded calls (editable, rebuildable, in the macro). EasyOCR cross-checks the numbers. |
| Planning | `dana/plugins/planning/task_board.py` | Per-session plan; a final reply with no question closes an unfinished plan. |
| Session persistence | `dana/api/session_state.py` | Plan, registries, call log and costs saved per session. **Approvals, auto-approve and API keys are never persisted.** |
| Frontend | `frontend/src` (`components/DeliverablesBar.tsx`, `ParametersTab.tsx`, `lib/useChatSocket.ts`) | Tauri desktop shell; the same UI runs on Vercel against the HF Space's Gradio API (`lib/gradioChatClient.ts`). |
| Packaging | `build_dana.py` (source of truth), `Dana.spec` (mirror) | PyInstaller onedir; only git-tracked data files ship (`tests/test_packaging_manifest.py`). |
| Test harnesses | `tests/conftest.py`, `tests/workspace_isolation.py`, `tests/evals/`, `tests/e2e/mock_backend.py`, `scripts/scratch_workspace.py` | Every workspace path is redirected to a temp dir; a tripwire fails the run if the real workspace changes. |
| Live benchmark | `scripts/live_check.py` (CLI, routing, report, `--engine {mock,freecad}`), `tests/evals/live_harness.py` (driver, scoring, B-rep probe `freecad_brep_measure`/`brep_checks`, `use_engine`, transient retry in `RecordingModel`), `tests/evals/live_cases.py` (12 cases + reference solutions) | Shares `eval_harness.install_mock_cad`, `standalone_environment`, `Run` and the token count with the offline evals. Final solids come from the `CadCallLog` (`final_solids`: consumed operands drop out, lineage kept for fillet/chamfer checks). |

---

## 4. Hard rules (each one cost a real incident)

1. **Never read or print `.env` values.** Read `.env.example`, or list variable *names* only. (A sed "redaction" once printed real keys.)
2. **`DANA_HEADLESS=true` must never be unset in tests.** To exercise the interactive capture path, patch `react_dispatch.is_headless` only (see conftest's `interactive_tool_schema`).
3. **Approvals, auto-approve and API keys are never persisted.**
4. **Every tool-schema payload stays ≤2,000 cl100k tokens per turn, in every phase.** The evals fail any turn over budget. Ceilings in `tests/evals/eval_harness.py` only ratchet down, except for a deliberate, documented feature.
5. **One FreeCADCmd subprocess per call**; failing documents are restored from backup.
6. **`dana/core` must not import new `dana.plugins` modules** (boundary gate). Plugin-dependent logic belongs in `dana/api/server.py` or the plugin itself.
7. **Commit with pathspecs:** `git commit -- <files>`. The index sometimes holds unrelated pre-staged files.
8. **Read test counts from junit XML**, not from the console summary.
9. **Scripts and live checks run in a scratch workspace** (`scripts/scratch_workspace.py`); never touch `freecad_output/sessions/default/`.
10. **Commit messages** explain why, with measured numbers, and end with the co-author line the operator's tooling specifies. Push only when asked.

---

## 5. What was built in this thread (Phases 5–11, 2026-10-30 → 11-02)

| Phase | Achievement | Key commits |
|---|---|---|
| 5 | Gradio 5/6 compatibility; mock topology, printability, collisions and real sweeps; session DELETE cleans disk and memory; offline eval suite (5 tasks) | — |
| 6 | Removed a 10,336-token wrap-up spike; trimmed core schemas; mock URDF; docs aligned | `054e711` |
| 7 | Every CAD FSM state capped; first live-model run; mock placement fixed to FreeCAD's convention; skill/macro parity for feature-on-face, pipe and helix; parameter reset to the agent's design; white paper rewrite | `6934b2d` `8af6333` `6ae2c96` `281d158` |
| 8 | Router honours `DANA_CLOUD_PROVIDER`/`DANA_FREE_ONLY`; executing turns brought under 2,000; manual scripts isolated; four free-tier failure modes fixed (placement wording, `load_specific_tool` honesty, sketch error text, stringified arrays); website rewritten | `6b3c40e` `98eb20e` `7afd74c` `bc45c20` `182f593` |
| 9 | Kobayashi Maru back to 5/5 (mock and FreeCAD); adaptive schema compaction for heavy tasks; working Gymnasium reward and termination in the sim wrappers; packaging ships `routing_config.yaml` and `ARCHITECTURE.md` and never a developer's `settings.json` | `4e16eca` `9aa6a8d` `c913545` `bd3f1b3` |
| 10 | Turn-2 continuity (CAD state block) and `update_cad_parameters`; sketch-to-CAD eval with a 0-token OCR fix; mock 2D blueprints and DXF | `6f47180` `96916b4` `6fc6e9e` |
| 11 | CI fixed (matplotlib `fc-list` under the subprocess guard); catalog sync merged and its workflow made policy-proof; silhouettes and dashed hidden lines in mock drawings plus a DXF button; mock STEP export (FreeCAD reads it back as the identical solid); live two-turn check at $0.00 with four fixes | `a11e278` `5297da6` `8b13333` `92a13d5` `1dfd886` `c346b5e` `de3769e` |
| 12 | Live-model benchmark: `scripts/live_check.py`, 12 tiered cases with deterministic checks and offline-verified reference solutions, a $0 baseline; mock `create_sketch_extrude` now registers its solid | `a43f59d` |
| 13 | The three baseline patterns: a loose-solid wrap-up guard and a lossy-reference guard on booleans; a pocket on a Part solid fails fast toward `create_freecad_feature_on_face`, which gains `countersink_diameter`; box/cylinder `placement_x/y/z` are rebuild parameters, and the state block lists every parameter grouped per call. Live reports now keep each failed call's error text | `b9ff867` `d0e0755` `db9f65e` `7deaddf` |
| 14 | `delete_freecad_object` (a solid plus the history only it used; refuses one with dependents); optional tools fill to 1,850; FreeCAD-style unique default names on the mock; `positions` on face features (a whole bolt pattern, one call, one solid) and `active_body`; superseded names refused naming the living descendant; a cut that removes nothing refused by the engine, edge notches warned, off-face centres refused with the valid range; plan order advisory (a later task's tool runs and is credited to it). Fixed a FreeCAD flat-face check that refused every corner bolt pattern | `7c2c75b` `e51acb0` `6dbd55e` `66b75b7` `4a1fd2a` |
| 15 | `DANA_UNATTENDED`: always-prompt tools not offered and refused unrun; deterministic unknown-argument errors plus a breaker on the 2nd repeat; transient provider retry in the live harness; `--engine freecad` scores real B-rep (validity, exact volume, fillet/chamfer/countersink faces); three mock-leniency bugs fixed (t2 all-edge chamfer, radial cut on a cylinder's side, tangent fillets in t2_cable_clamp); mesher-progress parse bug; first real-FreeCAD multi-model matrix | `eebf357` `66b7c63` `85bc8a0` |
| 16 | `mark_task_completed` not offered while the plan auto-advances; the state block groups alike calls and trims oldest first; live reports record the SHA at the start of a run; default free model `nemotron-3-ultra-550b-a55b:free`; Sketch Constraint Graph, deterministic resolver and `build_part_from_sketch` (sketch numbers no longer pass through the model); a boolean whose result OpenCASCADE calls invalid is refused | `5886906` `55f1cf2` `445808e` `1bd211e` |
| 17 | A cut that splits a part into pieces is refused (FreeCAD and mock), every result reports its solid count, and the loose-solid guard counts pieces inside objects; `batch_pattern_array`'s `radius` says the circle is centred on the source (the mock turned copies about the origin; fixed); `mark_task_completed` no longer returns after a task's own first tool; deterministic DFM gate on every export, shown in the UI; `live_check.py` checkpoints, `--resume` and a clean quota stop | `cdb06b1` `b73c664` `76ce22e` |

Recurring lesson: **every live-model run found Dana-side defects that scripted tests could not.** Each run so far led to fixes in descriptions, error text, phase offering or prompt wording, each locked in afterwards by a deterministic test.

---

## 6. Open problems and research directions

Ordered roughly by expected value. Each item states what is known, not what is assumed.

1. **Live-model evaluation at scale.** Single full runs on `nemotron-3-ultra-550b-a55b:free` scored 9/12 (Phase 15) and 7/12 (Phase 16). Phase 17 fixed the levers Phase 16 found and ran `--all --repeat 2`: **11/24 (45.8 %)**, Run 1 5/12, Run 2 6/12. Five of the 12 cases flipped between the two runs, so one case run is close to a coin toss for the middle cases. The binomial standard error on 11/24 is about ±10 points, and the three phases' 27/48 (56 %) pooled is the best estimate so far. The bookkeeping fixes held: `mark_task_completed` was 3.1 % of calls (8.4 % in Phase 16, 17.9 % in Phase 15), 11.8 calls per turn. Phase 17's failures (Run 1 / Run 2):
   - *Always passed:* mounting plate, motor mount, hole spacing + fillets.
   - *Always failed, model:* L-bracket (legs laid flat, as in every phase); enclosure (the lip leaves a valid, closed B-rep whose tessellation is not watertight; the DFM gate failed it both times); sensor bracket (countersinks built as plain cylinders, then holes never cut).
   - *Always failed, Dana lever open:* t3 face cutout turn 2. Both runs put the pocket at u, v = (25, 10), the face's corner, and the engine accepted it because the centre lies exactly on the face edge, cutting a quarter pocket. t3 wall thickness Run 2 failed the same way (and in Phase 16). *Lever, highest value:* refuse a face feature whose centre lies on the face boundary, saying u, v are from the face centre and naming (0, 0); 3 of this run's 13 failures.
   - *Flipped:* flanged spacer, shaft collar, cable clamp (model errors in the failing run); flange bolt count, whose Run 1 again seeded the circular pattern on the bolt circle despite the new `radius` description. *Lever:* an explicit pattern centre, or a result that names the circle's centre.
   Lightning's failures are loose solids and invented arguments until the 30-step cap, now met by the deterministic unknown-argument errors. *Quota:* the OpenRouter free tier allows about 1,000 requests per day per account; `--all --repeat 2` used 450 calls. `live_check.py` now flushes the report after every case run, stops on a quota 429 (that case marked unmeasured) and continues with `--resume REPORT`; this has only been exercised by unit tests so far. *Research:* `--repeat 3+` for per-case rates, the paid lane only if a free model stops being enough, and the local model (item 3).
2. **Sketch to CAD: what is still the model's.** Since Phase 16 no number from a sketch reaches a tool argument through the LLM. The VLM fills a typed Sketch Constraint Graph with callout text per target; code parses, places, checks and builds it (`build_part_from_sketch`), and missing values become questions rather than guesses. What remains: (a) the reading itself, since a misread callout, or one attached to the wrong target, is still possible, and EasyOCR only cross-checks the numbers it finds; (b) coverage: five base kinds (plate, L-bracket, flange, spacer, enclosure), six feature kinds and four patterns, and anything else is refused or asked about; (c) every test uses a scripted VLM reply, so there is no live benchmark of sketch reading yet. *Research:* a sketch-reading benchmark with ground-truth graphs; more base kinds.
3. **Small/local model reliability.** The design target is `qwen2.5-coder:14b` at 8k context, but recent live checks used cloud models. *Research:* measure the local model with `ollama serve`, `ollama pull qwen2.5-coder:14b`, then `scripts/live_check.py --case t1_mounting_plate --case t2_sensor_bracket --case t3_hole_spacing_fillets --engine freecad --provider local --model qwen2.5-coder:14b --num-ctx 8192` (not yet run: on 2026-11-26 Ollama was installed but its server was not running); study whether compaction levels hurt tool-call accuracy.
4. **Tool-description engineering as a measurable variable.** Several fixes were one-sentence wording changes (placement origin, "not a bounding-box corner"). *Research:* A/B description variants against live models, given that only the first sentence survives minification.
5. **Mock-engine fidelity.** Phase 15's real-FreeCAD run found the mock more lenient than the kernel three times. It leaves fillets and chamfers sharp, so a chamfer on every edge or tangent fillets pass on the mock. A mock run is a fast screen; score on `--engine freecad` before trusting a number. Topology is approximated by smooth mesh regions; STEP is faceted (no analytic surfaces); hidden-line classification uses each edge's midpoint (partially hidden edges are all-or-nothing); per-part drawing sheets need FreeCAD.
6. **Manufacturing on real hardware.** Every export now carries a deterministic DFM report (integrity, build volume, wall thickness by inward rays, overhang share, and a slicer dry run when one is installed). No slicer is installed on the dev box: the dry run, `slice_stl_to_gcode` and printer dispatch have only met stand-ins, and no part has been printed. The thresholds (1.2 mm wall, 2 % overhang) are heuristics, not calibrated against prints. *Next:* install PrusaSlicer, slice the 12 reference parts, print a few and compare.
7. **Known loose ends:**
   - Whisper hallucination filter not wired (silence → "you know.");
   - FreeCAD 0.20 compatibility open;
   - `load_specific_tool` returns no schema;
   - one-off `WinError 10055` socket exhaustion in a full local Windows run (it passed on rerun);
   - the monthly catalog workflow's new path is unexercised until its next scheduled run (Dec 1).

---

## 7. How to work here

- **Environment:** Windows 11 dev box, `.venv` (use `.venv/Scripts/python`), FreeCAD 1.1 at `C:\Program Files\FreeCAD 1.1\bin\FreeCADCmd.exe`, Node for `frontend/` and `website/`. Bash heredocs can mangle backslashes, so put edit scripts in files.
- **Before a change:** read the code a directive assumes is broken. Several briefs in this thread had false premises (e.g. `.env` provider, "every triangle drawn", a sketch→IR executor that doesn't exist).
- **Verify:** pytest → offline evals → Kobayashi `--mock` → Playwright → both builds → both CI gates. Then check GitHub Actions for the pushed SHA (`api.github.com/repos/Cascade-Router/Dana/actions/runs?head_sha=…`, public, no auth needed).
- **Live checks:** `python scripts/live_check.py` (`--list`, `--case ID`, `--tier N`, `--all`, `--repeat N`, `--engine freecad` for real B-rep scoring; needs FreeCADCmd). By default it uses `routing_config.yaml`'s free OpenRouter model and needs `OPENROUTER_API_KEY` in `.env`. Free slugs rotate; check `openrouter.ai/api/v1/models` and pass `--model`. A non-`:free` model needs `--allow-paid`. For local: `--provider local --model qwen2.5-coder:14b --base-url http://127.0.0.1:11434 --num-ctx 8192` (any OpenAI-compatible server; the URL is the root, without `/v1`).
  - *How it's wired:* it writes a one-entry routing config into the scratch workspace and points `routing_config.ROUTING_CONFIG_PATH` at it. Local mode sets `allow_cloud: false`, the only way the planning turn and geometry turns stay off the cloud. It loads `.env` once, applies the overrides, then stubs `ensure_dotenv_loaded`. It drives the real `/ws/chat` on the mock engine in a scratch workspace.
  - *Approvals:* auto-approve covers geometry. `DANA_UNATTENDED=true` (set by the eval `_ENV`) leaves always-prompt tools (`execute_freecad_script`, `modify_existing_freecad_document`, `dispatch_to_printer`) out of `tools=`, and dispatch refuses them without running anything.
  - *Engines:* `--engine freecad` keeps `DANA_OS_DRY_RUN=1` for OS actuators and lifts dry-run only inside `dana.plugins.freecad.*`. The B-rep probe is one extra FreeCADCmd per turn; results are found by marker anywhere in stdout, because the mesher prints progress without newlines.
  - *Output:* the table on stdout and the JSON in `reports/live_eval/` (gitignored), with per-call phase, tool tokens, provider, usage, cost, the chosen tools and their arguments, and every check.
  - *When:* it costs nothing on the free tier but needs network and a key, so it isn't in CI or in the verify list above. Run it after changing tool descriptions, prompts or phase offering.
  - *Diagnosing:* each failed call in the report carries the error the model was told (`tool_events[].reason`), and each LLM call its tool arguments (`calls[].tool_args`).
  - *Changing a case:* edit `tests/evals/live_cases.py` and keep its reference solution passing (`pytest tests/evals/test_live_harness.py`).
- **Docs to keep true:** `README.md` (claims and test count), `ARCHITECTURE.md` (model-facing), `docs/WHITE_PAPER.md` (evaluation numbers), `website/src` (copy and test count).
