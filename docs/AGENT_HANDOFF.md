# Dānā — handoff for a research & development agent

**As of:** 2026-11-24 · **HEAD:** the live-benchmark commit on top of `630e371` (`630e371` = `origin/main`; the new commit is local, not pushed) · **CI:** Build, Hugging Face sync and website deploy all green on `630e371`.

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
| Models | Router-selected (`routing_config.yaml`): DeepSeek (paid, priority 1), Gemini, OpenRouter free tier (`nemotron-3.5-lightning:free`), Groq, local `qwen2.5-coder:14b` as terminal fallback |
| Design target | One 8 GB GPU (RTX 2080, 8,192-token context) or free/cheap cloud models |

---

## 2. Verified state (numbers come from runs, not estimates)

| Check | Result | Command |
|---|---|---|
| pytest | **1,669 passed, 3 skipped, 0 failed** (1,672 collected; CI on `630e371`: Python 3.12 on Linux, coverage ≈68%) | `.venv/Scripts/python -m pytest -q` (~12 min) |
| Live benchmark, offline | **12/12 reference solutions pass every check** (scripted model, real loop, mock engine, no network) | `pytest tests/evals/test_live_harness.py` |
| Offline agent evals | **7/7 tasks; 0 of 70 turns over 2,000 tool-schema tokens** | `python scripts/run_offline_evals.py` |
| Kobayashi Maru gauntlet | **5/5** on the mock engine and on real FreeCAD | `python scripts/run_kobayashi_maru.py --mock` |
| Playwright E2E | **7/7** (real UI + real server + mock engine + scripted model) | `cd frontend && npx playwright test` |
| Builds | frontend and website build cleanly | `npm run build` in `frontend/` and `website/` |
| Architecture gates | no new core→plugin imports; no new dead code | `python scripts/ci/check_boundaries.py`, `python scripts/ci/check_dead_code_incremental.py --base <ref>` |
| Live check (paid) | DeepSeek built a 40×30×10 plate with a centred hole: 6 LLM calls, ~27k prompt tokens, 15 s, exact volume | — |
| Live check (free, two turns) | `nemotron-3.5-lightning:free`, **$0.00**. Turn 1 builds the plate, the user lengthens it to 60 mm in the Parameters tab, and turn 2 ("change the hole radius to 6 mm") is one `update_cad_parameters` call. 3 consecutive correct runs, 16,876.28 mm³ exact, ≤1,999 tool tokens per turn | before `live_check.py`; harness not kept |
| Live benchmark baseline (free) | `nemotron-3.5-lightning:free`, **$0.00**, one case per tier: **0/3 cases, 1/4 turns** (Tier 3 turn 1 exact); **0 of 88 calls over 2,000** (max 1,999); 591k prompt + 61k completion tokens, 409 s. Failure patterns in §6.1 | `python scripts/live_check.py --case t1_mounting_plate --case t2_sensor_bracket --case t3_hole_spacing_fillets` |

Per-phase maximum tool-schema tokens in the evals: planning 1,521 · executing 1,993 · validating 1,989 · wrap-up 1,991 (budget 2,000; planning is 1,637 once a session has geometry and the edit tool is offered).

---

## 3. Architecture map

| Concern | Where | Notes |
|---|---|---|
| WebSocket turn loop | `dana/api/server.py` (`_process_user_text`, `_run_react_loop`, `_execute_and_continue`) | Each turn sends only `[system, user]` plus a distilled working-memory summary and a ≤200-token **"## Current CAD model"** block (`_cad_state_block`). No raw history replay. |
| Phase-gated FSM, tool offering, dispatch | `dana/core/react_dispatch.py` (~10k lines) | `planning → executing ⇄ validating → done`. Hard allow-lists or capped sets per phase (`_capped_tools_schema`, `_fit_task_tools_to_budget`). `dispatch_tool_call` is the single choke point; it records every call in the session's `CadCallLog`. |
| Schema compaction | `dana/tools/schema_minify.py`, `dana/tools/tools.json` | Only the **first sentence** of a description reaches the wire (capped at 140 chars); `compact_tool_schema` levels 1–3 for heavy tasks. Put load-bearing conventions in that first sentence. |
| LLM routing | `routing_config.yaml`, `dana/core/llm_router.py`, `dana/core/model_provider.py` | Fit-based fleet chain. An explicit `DANA_CLOUD_PROVIDER` goes first, `DANA_OPENROUTER_MODEL` supplies the model and its fallbacks, and `DANA_FREE_ONLY=true` drops priced entries. |
| CAD engine | `dana/plugins/freecad/engine.py` | One `FreeCADCmd` subprocess per call, a per-session `Session_Active.FCStd`, backup and restore on failure. |
| Universal CAD IR | `dana/plugins/freecad/ir.py` + `templates/*.jinja2` | One step schema shared by live execution, macro export (`py_export.py`), skill compilation (`skill_compiler.py`) and rebuilds (`rebuild.py`). |
| Zero-token rebuilds | `dana/plugins/freecad/rebuild.py`; server `_perform_rebuild` | The Parameters tab and the agent's `update_cad_parameters` share it. Each parameter remembers a baseline so it can be reset. |
| Mock engine | `dana/platform/mock.py` | trimesh + manifold3d. Used by the HF Space, Linux CI and every test. Placement follows FreeCAD (a box by its minimum corner, a cylinder by its base centre). Covers topology, printability, collisions, URDF, sweeps, **STEP (AP214 faceted B-rep)** and **2D blueprints** (silhouettes, dashed hidden lines). |
| Drawings | `dana/plugins/freecad/techdraw_export.py` | FreeCAD TechDraw → DXF → ezdxf/matplotlib → PDF/SVG/DXF. On the mock, an in-process mesh projection writes the same DXF layers. |
| Manufacturing | `dana/plugins/manufacturing/` (BOM, pipeline), `dana/plugins/freecad/printability.py`, `dana/plugins/hardware/slicer.py` | The pipeline stops at G-code; sending a job to a printer always asks the user. |
| Vision / sketch to CAD | `dana/plugins/vision/` | EasyOCR dimension floor + two VLM passes produce a JSON blueprint. **There is no blueprint→IR executor:** the model builds with ordinary tool calls (which are call-logged and editable). |
| Planning | `dana/plugins/planning/task_board.py` | Per-session plan; a final reply with no question closes an unfinished plan. |
| Session persistence | `dana/api/session_state.py` | Plan, registries, call log and costs saved per session. **Approvals, auto-approve and API keys are never persisted.** |
| Frontend | `frontend/src` (`components/DeliverablesBar.tsx`, `ParametersTab.tsx`, `lib/useChatSocket.ts`) | Tauri desktop shell; the same UI runs on Vercel against the HF Space's Gradio API (`lib/gradioChatClient.ts`). |
| Packaging | `build_dana.py` (source of truth), `Dana.spec` (mirror) | PyInstaller onedir; only git-tracked data files ship (`tests/test_packaging_manifest.py`). |
| Test harnesses | `tests/conftest.py`, `tests/workspace_isolation.py`, `tests/evals/`, `tests/e2e/mock_backend.py`, `scripts/scratch_workspace.py` | Every workspace path is redirected to a temp dir; a tripwire fails the run if the real workspace changes. |
| Live benchmark | `scripts/live_check.py` (CLI, routing, report), `tests/evals/live_harness.py` (driver, scoring), `tests/evals/live_cases.py` (12 cases + reference solutions) | Shares `eval_harness.install_mock_cad`, `standalone_environment`, `Run` and the token count with the offline evals. Final solids come from the `CadCallLog` (`final_solids`: consumed operands drop out, lineage kept for fillet/chamfer checks). |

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
| 12 | Live-model benchmark: `scripts/live_check.py`, 12 tiered cases with deterministic checks and offline-verified reference solutions, a $0 baseline; mock `create_sketch_extrude` now registers its solid | the commit after `630e371` |

Recurring lesson: **every live-model run found Dana-side defects that scripted tests could not.** Each run so far led to fixes in descriptions, error text, phase offering or prompt wording, each locked in afterwards by a deterministic test.

---

## 6. Open problems and research directions

Ordered roughly by expected value. Each item states what is known, not what is assumed.

1. **Live-model evaluation at scale.** `scripts/live_check.py` now runs 12 tiered cases with code-checked results (§7). The baseline is one free model, one case per tier, one run each: 0/3 cases and 1/4 turns, with the token budget held on every call. Three Dana-side patterns showed up, each a candidate fix to lock in with a test:
   - *Loose solids:* every failing turn left 2–4 separate solids (uncut tool bodies, a padded second plate, a cut taken from a consumed original), and the final reply didn't say so. A deterministic "how many solids does the session hold" note in the wrap-up turn, or in the CAD state block, might catch it.
   - *Hole route:* the model reached for sketch→pocket on a Part box (a pocket needs a Body) instead of `create_freecad_feature_on_face`, and ran out of its 30 iterations. Look at what the pocket error and `search_tool_catalog` tell it.
   - *Placement isn't a parameter:* `update_cad_parameters` exposes sizes and face-feature `u`/`v`, not a primitive's `placement_*`, so "change the hole spacing" on cylinder-cut holes has no zero-token route. The model looped on `modify_freecad_parameter(Placement)`. Separately, the ≤200-token state block truncates parameters ("+7 more"); an unknown key's error lists them all.
   *Research:* `--repeat` runs for success rates, more free models, the paid lane, and the local model (item 3).
2. **Deterministic sketch→CAD.** OCR-grounded blueprint numbers pass through the LLM before becoming tool arguments, a transcription risk. *Research:* a blueprint→IR executor (primitives + relationship offsets → placed geometry), and how it should interact with the plan gate.
3. **Small/local model reliability.** The design target is `qwen2.5-coder:14b` at 8k context, but recent live checks used cloud models. *Research:* measure the local model with `scripts/live_check.py --provider local --model qwen2.5-coder:14b --num-ctx 8192` (not yet run); study whether compaction levels hurt tool-call accuracy.
4. **Tool-description engineering as a measurable variable.** Several fixes were one-sentence wording changes (placement origin, "not a bounding-box corner"). *Research:* A/B description variants against live models, given that only the first sentence survives minification.
5. **Mock-engine fidelity.** Topology is approximated by smooth mesh regions; STEP is faceted (no analytic surfaces); hidden-line classification uses each edge's midpoint (partially hidden edges are all-or-nothing); per-part drawing sheets need FreeCAD.
6. **Manufacturing on real hardware.** Slicing and printer dispatch have only been tested against mocks.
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
- **Live checks:** `python scripts/live_check.py` (`--list`, `--case ID`, `--tier N`, `--all`, `--repeat N`). By default it uses `routing_config.yaml`'s free OpenRouter model and needs `OPENROUTER_API_KEY` in `.env`. Free slugs rotate; check `openrouter.ai/api/v1/models` and pass `--model`. A non-`:free` model needs `--allow-paid`. For local: `--provider local --model qwen2.5-coder:14b --base-url http://127.0.0.1:11434 --num-ctx 8192` (any OpenAI-compatible server; the URL is the root, without `/v1`).
  - *How it's wired:* it writes a one-entry routing config into the scratch workspace and points `routing_config.ROUTING_CONFIG_PATH` at it. Local mode sets `allow_cloud: false`, the only way the planning turn and geometry turns stay off the cloud. It loads `.env` once, applies the overrides, then stubs `ensure_dotenv_loaded`. It drives the real `/ws/chat` on the mock engine in a scratch workspace.
  - *Approvals:* auto-approve covers geometry; always-prompt tools (`execute_freecad_script`) are denied and recorded.
  - *Output:* the table on stdout and the JSON in `reports/live_eval/` (gitignored), with per-call phase, tool tokens, provider, usage, cost, the chosen tools and their arguments, and every check.
  - *When:* it costs nothing on the free tier but needs network and a key, so it isn't in CI or in the verify list above. Run it after changing tool descriptions, prompts or phase offering.
  - *Changing a case:* edit `tests/evals/live_cases.py` and keep its reference solution passing (`pytest tests/evals/test_live_harness.py`).
- **Docs to keep true:** `README.md` (claims and test count), `ARCHITECTURE.md` (model-facing), `docs/WHITE_PAPER.md` (evaluation numbers), `website/src` (copy and test count).
