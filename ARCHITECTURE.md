# Dānā Architecture

Dānā is an agentic CAD and manufacturing engineer. A user describes a part or
an assembly in chat; an LLM-driven ReAct loop plans it and builds it in real
FreeCAD (or a headless trimesh stand-in), then verifies, documents and
prepares it for manufacture: STEP/STL/GLB, 2D blueprints, a costed BOM with
tip-over stability, printability checks, slicing to G-code, and a replayable
FreeCAD macro.

This file is also what the agent's `read_system_architecture` tool returns
(capped at 24,000 characters), so it is kept short and current.

## Runtime shape

| Piece | What it is | Entry point |
|---|---|---|
| API server | FastAPI + one WebSocket per chat (`/ws/chat`) | `scripts/launchers/launch_api_server.py` → `dana/api/server.py` |
| Desktop UI | Tauri 2 + React; CAD viewport, Inspector dock, Deliverables bar | `frontend/` |
| Hosted demo | Gradio app on a Hugging Face Space, mock CAD engine; API endpoints `chat`, `artifacts`, `parameters`, `rebuild`, `export_macro` for the Vercel UI | `app.py`, `deploy/` |
| ReAct core | Prompt + tool selection + one LLM step per call | `dana/core/react_dispatch.py` |
| LLM access | Cloud (OpenRouter by default) or local Ollama, OpenAI tool schema | `dana/core/model_provider.py`, `openai_tool_bridge.py`, `llm_router.py` |
| CAD | FreeCAD plugin + Universal CAD IR | `dana/plugins/freecad/` |
| Manufacturing | BOM, stability, printability, slicing, printer dispatch | `dana/plugins/manufacturing/`, `dana/plugins/hardware/` |
| Drivers | Real FreeCAD on Windows, trimesh mock elsewhere | `dana/platform/` (`get_cad_engine`) |

## A chat turn

1. **Turn queue.** Every turn (typed, voice, or a HITL/visual-capture reply)
   runs as a tracked `asyncio.Task` chained per session (`_spawn_turn`), so
   turns never overlap and the socket keeps reading while one runs. Closing
   the socket cancels queued and running turns.
2. **Prompt.** Only `[system_prompt, user_msg]` plus the distilled
   `working_memory.summary` (≤ 1,200 chars, `context_distiller`) — never a
   replay of the whole chat history.
3. **One LLM step** (`next_react_turn`) proposes at most one tool call. The
   reply streams to the UI as `assistant_delta` chunks; the final
   `assistant_message` always replaces the streamed text.
4. **Dispatch.** `dispatch_tool_call` runs in a worker thread
   (`asyncio.to_thread`), so a 60 s FreeCAD call never blocks other sessions.
5. **Loop** until the model answers in text, up to `MAX_REACT_ITERATIONS`
   (30). **Stop** (`abort_turn`) interrupts the LLM stream itself (the HTTP
   read, and `llm_lock` for local models), not just the display.

### Plan-and-Execute state machine

Per session: `planning → executing ⇄ validating → done`
(`_FSM_TABLE`). Geometry tools are gated until `create_plan` succeeds; each
task tracks the tools it expected and the tools that actually ran; a task
advances when its own tools succeed, and `mark_task_completed` on one whose
tools never ran succeeds with a warning. Plan order is advisory: a tool a
later task declared runs and is credited to that task (completed when the
plan reaches it); an undeclared tool runs with a note. Real dependencies
still block: an unknown or superseded object, positioning before measuring,
exporting before the collision check. A runaway streak of introspection
calls is blocked. These gates keep small and free models on rails.

### Tool budget

`_TOOL_TOKEN_BUDGET` = 2,000 tokens and `_MAX_ACTIVE_TOOLS` = 30 cap the
optional tools added to a call (`schema_minify.py` sends each description's
first sentence only). In a CAD session every FSM phase is bounded:

- **planning:** the core tools minus those that need an existing plan;
- **executing a task with declared tools:** those tools plus discovery and
  plan management (other core tools stay callable, their schemas are not
  sent); if a task declares enough heavy tools to pass the budget, plan
  management gives way first;
- **executing a task without them, validating, the wrong-tool escape
  hatch, plan done:** a capped set — discovery and plan management always
  (the escape hatch also keeps the task's own tools), then the phase's
  candidates (the loaded domain ranked by the hash retriever; the checks,
  screenshots and exports; the essential CAD set; the read-only checks),
  tools this turn already used first, until `_TOOL_FILL_TARGET` (1,850).
  What a phase must keep may still use the full 2,000.

The offline evals (`tests/evals/`) measure every turn: planning 1,521
tokens (1,637 once a session has geometry and `update_cad_parameters` is
offered), executing up to 1,850, validating up to 1,825, plan done up to
1,795. Filling to the budget itself used to put every capped turn at
1,990-1,999. A plan-done turn used to offer the whole
`freecad_full` domain (10,336 tokens, more than a local model's
8,192-token context), and executing carried the whole core set (2,586).

Under the `minimal` tool profile (`dana.core.tool_profiles`; the default when routing forbids cloud, or `DANA_TOOL_PROFILE=minimal`) none of the phases above apply: every CAD call offers the same eight single-part tools in a compact form (977 tokens) and there is no planning step. Holes, slots and countersinks go through `create_freecad_feature_on_face`. Dispatch still validates every call against the full ToolSpec.

`create_freecad_feature_on_face` measures u, v from the face centre by default; `origin="corner"` measures them from the face's minimum corner instead (u in [0, W], v in [0, H]; on the top face of a box at the origin, the plate's own x, y). The conversion happens in code against the real face, and a rebuild keeps a corner-referenced hole at its distance from the corner. A refused centre whose numbers fit the other frame says so and gives them converted.
The evals fail on any turn over 2,000, and
`test_no_cad_phase_offers_the_uncapped_catalog` drives every FSM state.
Tools are found lazily (`search_tool_catalog` / `load_specific_tool`; a load returns the tool's compact
schema, required arguments, types and enums, so its call never depends on the next turn's tool list;
a CAD tool loads only while a plan task is open, otherwise the load is refused with "call create_plan
first", never a "Loaded" the phase would not honour);
capability domains decay out after a few turns of disuse. Tool retrieval is a
384-d hash embedding on CPU — no neural embedding model.

### Human in the loop

Mutating tools ask for approval unless the user enabled auto-approve.
`ALWAYS_PROMPT_TOOL_IDS` (`execute_freecad_script`,
`modify_existing_freecad_document`, `dispatch_to_printer`) always ask, even
with auto-approve on. `modify_existing_freecad_document` only opens `.FCStd`
files inside Dana's workspace.

## CAD engine

- **One FreeCADCmd subprocess per call**, serialized by the engine lock, run
  through `_run_freecad_script` (with `_RUN_ONCE_WRAPPER`: FreeCADCmd would
  otherwise re-run a failing script as `__main__`).
- **One document per chat:** `freecad_output/sessions/<session_id>/Session_Active.FCStd`.
  Objects are resolved by name (Name, then Label, then case-insensitive).
- **Atomic saves:** a script that saves the session document gets a `.bak`
  copy first; a timeout, a failed run, or a run that leaves the file
  missing/empty restores it.
- **Timeouts:** 60 s per call; 180 s for collision checks, blueprints and
  printability (`DANA_FREECAD_HEAVY_TIMEOUT_S`).
- **Mock engine** (`dana/platform/mock.py`: the Space, CI, non-Windows): one
  trimesh mesh per object under `freecad_output/sessions/<id>/mock/`,
  placed like FreeCAD's (a box by its corner, a cylinder by its base centre).
  `query_topology` reports the mesh's smooth regions as faces (same schema;
  its own stable numbering), `check_printability` runs the real
  `build_report` on the mesh, and `validate_assembly_collisions` uses
  manifold3d for overlap volume and clearance. Pipes and helices are real
  sweeps, `position_assembly_part` moves the mesh, and
  `export_assembly_to_urdf` writes per-link meshes with exact mass
  properties. `generate_2d_blueprint` projects the mesh's creases,
  boundaries and per-view silhouettes into the same page layout TechDraw
  writes, hidden edges dashed (each edge's midpoint ray-cast toward the
  viewer), and renders the same PDF/SVG/DXF. `export_model(..., "step")`
  writes an AP214 faceted B-rep (one planar FACE_SURFACE per triangle).
  Per-part drawing sheets still need FreeCAD.
- **GUI:** shown only when `DANA_HEADLESS` is not `true` (the default lock is
  `true`). Dana's FreeCAD window runs with a private `user.cfg` (`-u`) and only
  the PID Dana launched is ever closed or screenshotted.

### Universal CAD IR

`dana/plugins/freecad/ir.py` defines each operation once as a step dict
(`from_args` for live calls, `from_record` for replay) rendered by one Jinja
template (`templates/universal_ir.py.jinja2`). Live execution, the macro
export (`py_export.py`), compiled skills (`skill_compiler.py`) and the
parametric rebuild all use it. Kinds: box, cylinder, pyramid, pipe, helix,
boolean, edge operation (fillet/chamfer), parameter/placement edits, mesh
solidify, pattern, the face-feature composite, and the eight
Sketcher/PartDesign features.

### Zero-token parametric rebuild

`dana/plugins/freecad/rebuild.py`. The session's `CadCallLog` is turned back
into IR steps; the Parameters tab lists their dimensions. A rebuild patches
the steps and renders them once into a **scratch** document, swapped over
`Session_Active.FCStd` only on success — a bad value never touches the live
model. On the mock engine the patched log is replayed through the mock
driver instead. No LLM call either way. Logs containing raw scripts or
assembly tools are reported as unsupported rather than rebuilt with
geometry missing.

The agent reaches the same rebuild through `update_cad_parameters`
({parameter id or label: value}); `dana.api.server` intercepts it (it needs
the session's call log) and runs `_perform_rebuild`, so object names, the
mesh and the Parameters tab stay in step. It is offered in every CAD phase
once the session has geometry. Editable: sizes, face-feature `u`/`v`, and a
box's or cylinder's `placement_x/y/z` (moving a hole's cylinder re-cuts every
boolean and fillet built on it).

### Turn 2 and later

A turn starts from [system, user] only. A final reply that asks the user
nothing closes a plan still holding unfinished tasks, so an earlier
request's leftovers never drive the next one. Every CAD turn's system prompt
therefore carries "## Current CAD model" (`server._cad_state_block`, at most
200 tokens): the standing solids with bounding boxes, and every editable
parameter's current value grouped by call (`[3] Hole: radius=4
placement_x=20`; the id is `3.radius`; a zero placement is left out),
including any Parameters-tab rebuild since the last turn.

A final reply is sent back (twice at most) while the session holds several
solids the user didn't ask for: helper bodies must be cut or fused. A pocket
on a plain Part solid fails fast toward `create_freecad_feature_on_face`,
which also cuts slots and (`countersink_diameter`, with the through-hole's `radius` required) 90° countersinks. A face feature cut at several `positions` exposes `spacing_u` / `spacing_v`, the distance between its outermost centres; editing one re-spaces every centre about the pattern's middle; `positions` itself is not editable, and an edit of it is refused with these parameters' ids and current values. A rebuild refreshes the records' bounding boxes for
this (FreeCAD: the final solid's; stale ones after the first change are
dropped).

### Sketch to CAD

`analyze_reference_design` reads a sketch into a Sketch Constraint Graph
(`dana/plugins/vision/sketch_constraints.py`): the base body, its features,
their qualitative placement and each printed dimension's text. The vision
model reports no coordinate or derived number; the schema refuses one.
`sketch_resolver.resolve_sketch` computes every number (units, ISO 273
clearance holes for M-threads, pattern positions, edge-margin and wall
checks) or returns clarification questions instead of guessing.
`build_part_from_sketch` then runs the resolved boxes, cylinders, cuts and
edge operations as ordinary recorded calls, so the part is in the call log,
editable with `update_cad_parameters` or the Parameters tab (a misread
dimension is fixed for 0 tokens) and exportable as a macro. Never retype a
sketch's numbers into other tools; pass the user's answers to its questions
as `answers={"<target>": "<dimension>"}`.

## Session persistence

`agent_workspace/data/sessions/<id>.json` (atomic writes) holds the chat,
the distilled summary, the terminal log, and a `state` payload
(`dana/api/session_state.py`): plan, object registry, topology DAG, assembly
state, gates, CAD call log, usage/cost totals. Each save also snapshots the
document to `freecad_output/sessions/<id>.FCStd` with its SHA-256; on resume
a mismatched document is restored from that snapshot or, failing that, the
object list is re-read from the document itself. Approvals, auto-approve,
API keys and suspended HITL turns are never written to disk.

## Hard constraints

- **8 GB VRAM (RTX 2080 reference).** `ollama_num_ctx()` ≤ 8192; local
  requests serialize on `llm_lock`; Ollama models unload (`keep_alive: 0`)
  when the last socket closes. OCR, TTS and tool retrieval stay on CPU; no
  persistent GPU daemons; torch is not in the base `requirements.txt`.
- **Token budget.** No full-history replay: each call sends the system
  prompt, the request, the last three exchanges verbatim, one ledger line
  per older exchange and the live CAD state, at most 5,500 tokens in all
  (`dana.core.context_manager.compact_history_to_ledger`); the tool budget
  above; one tool per LLM step; the planning/executing gates. Every Ollama
  call sends `num_ctx`, and a session never moves to the cloud when
  `allow_cloud: false`.
- **Process isolation.** One FreeCADCmd subprocess per call;
  `DANA_HEADLESS=true` by default; the trimesh mock keeps CI and the Space
  working (mock booleans need `manifold3d`).

## Repository

| Path | Role |
|---|---|
| `dana/api/` | Server, REST routers (sessions, CAD artifacts), session state |
| `dana/core/` | ReAct loop pieces, providers, routing, distillation, telemetry |
| `dana/plugins/` | Lazy plugins: freecad, manufacturing, hardware, planning, memory, os, web, vision, coder |
| `dana/platform/` | CAD/OS drivers (win32, darwin, mock) |
| `dana/tools/` | Tool schema/IR, CAD vision, OS control, misc tools |
| `frontend/` | Tauri/React app |
| `tests/` | pytest suite; `tests/e2e/` Playwright; `tests/evals/` offline agent evals |
| `scripts/ci/` | Boundary and dead-code gates, coverage floor |

## Verifying a change

```bash
DANA_HEADLESS=true DANA_OS_DRY_RUN=1 .venv/Scripts/python -m pytest tests --timeout=300
python scripts/ci/check_boundaries.py
python scripts/ci/check_dead_code_incremental.py --base origin/main
python scripts/run_offline_evals.py   # agent eval scorecard (also part of pytest)
cd frontend && npm run build && npx playwright test
```

Tests marked `e2e` drive real FreeCAD and skip when FreeCADCmd is not found.
