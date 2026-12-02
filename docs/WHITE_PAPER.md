# TolerCAD by Tolerium: Deterministic CAD & Manufacturing

> This paper retains historical benchmark observations from the project's earlier Dānā branding; the product is now TolerCAD and the company is Tolerium.

**Repository:** `dana` · **Status:** 2026-11-28 · **Companion:** [`../ARCHITECTURE.md`](../ARCHITECTURE.md) (the system reference this paper summarizes)

---

## Abstract

TolerCAD turns a plain-language request ("a 40 × 30 × 10 mm mounting plate with a centered 4 mm through-hole") into a verified FreeCAD model and the files needed to make it: STEP/STL, a dimensioned 2D drawing, a costed bill of materials, a printability report, G-code and a replayable macro. An LLM proposes one tool call at a time inside a phase-gated ReAct loop; deterministic code owns everything numeric — geometry, measurement, collision and stability checks, rebuilds. The design target is a single 8 GB GPU (an RTX 2080 running `qwen2.5-coder:14b` with an 8,192-token context) or free/cheap cloud models, which constrains how many tool schemas each turn may carry. An offline evaluation suite of five canonical CAD tasks, run through the real loop, passes 5/5 with no turn's tool schema over 2,000 tokens.

---

## 1. Problem and thesis

Small and free-tier language models fail at 3D CAD in predictable ways:

- **They invent numbers.** Asked to place a hole, a model guesses coordinates instead of measuring the part, or assumes the wrong placement convention (a box's corner vs. its center).
- **They drown in tools.** TolerCAD's catalog of 95 tools is ~18,000 tokens of JSON schema even with descriptions minified. Offered at once it overflows a local model's context and multiplies cloud cost; offered too narrowly, the right tool is missing.
- **They declare success without checking.** "The hole goes through" is a claim; whether it does is a property of the solid.
- **They are expensive to iterate with.** Changing one dimension by re-prompting re-runs the whole build through the model.

**Thesis.** Keep the model in the role it is good at — decomposing intent into a plan and choosing the next operation — and take every other responsibility away from it:

1. a **phase-gated state machine** decides which tools exist on each turn, within a fixed token budget;
2. a **typed intermediate representation** turns each tool call into geometry the same way every time, so a session can be replayed, re-parameterized or compiled without the model;
3. **deterministic verification** (B-Rep topology, boolean intersection, mass properties, mesh checks) decides whether a part is right.

---

## 2. System architecture

### 2.1 Turn pipeline

A FastAPI server exposes one WebSocket per chat (`/ws/chat`). Each user turn runs as a tracked `asyncio` task chained per session, so turns never overlap and the socket keeps reading (Stop interrupts the model's HTTP stream itself). Every turn sends only the system prompt, the user message and a distilled working-memory summary (≤ 1,200 characters) — never a replay of the whole chat. The model proposes at most one tool call per step; `dispatch_tool_call` runs it in a worker thread, so a 60 s FreeCAD call never blocks other sessions, and FreeCAD itself runs as **one `FreeCADCmd` subprocess per call** against a per-session document, with a backup restored on any failure. The loop ends when the model answers in text (or after 30 steps).

### 2.2 Phase-restricted tool retrieval

A CAD session moves through `planning → executing ⇄ validating → done`. Geometry tools do not exist until `create_plan` succeeds, each task declares the tools it expects, and a task advances when they have run. Each phase gets a bounded tool set:

| Phase | Tools offered |
|---|---|
| Planning | core tools minus those that need an existing plan |
| Executing a task with declared tools | exactly those tools + discovery and plan management (other core tools stay callable without their schemas) |
| Executing without declared tools, validating, wrong-tool escape hatch, plan done | discovery and plan management always; then the phase's candidates, ranked (tools this turn used first, then by a 384-d hash-embedding retriever against the task), until `_TOOL_TOKEN_BUDGET` (2,000 tokens) is spent |

Schema descriptions are minified to their first sentence (`schema_minify.py`), and any tool outside the offered set is one `search_tool_catalog` / `load_specific_tool` call away. The evaluation in §5 found and closed the paths where this used to fail: a finished plan's wrap-up turn offered the entire CAD domain (10,336 tokens — more than the local context on its own), and four other phases could fall back to it.

### 2.3 Fleet routing

Which model serves a turn is a pure function of configuration and turn state (`routing_config.yaml`, `dana/core/llm_router.py`): entries list provider, model, priority, context window and cost; an entry is eligible only if its context window (with a safety margin) fits the turn; eligible entries are tried in priority order with local Qwen as the terminal fallback. Planning turns are pinned to a cloud model, geometry-precision turns exclude local models (which were seen to hallucinate argument names there), bookkeeping turns prefer the local model, and `allow_cloud: false` makes the whole system local. An explicit `DANA_CLOUD_PROVIDER` outranks the configured priorities, and `DANA_FREE_ONLY=true` removes every priced entry, so a budget set in `.env` is never bypassed for a paid model. A failed entry falls through to the next.

### 2.4 Resource constraints

`ollama_num_ctx()` is capped at 8,192 (a larger KV cache ran out of VRAM on the reference GPU) and sent with every Ollama call; each call's whole prompt is held to 5,500 tokens by a deterministic ledger compaction (§5.3, RC2); local requests serialize on one lock; local models unload when the last connection closes; OCR, speech and tool retrieval run on CPU. Without FreeCAD (the hosted demo, Linux CI), a trimesh + manifold3d mock engine provides the same tool results from meshes, placed with FreeCAD's conventions.

---

## 3. Universal IR and zero-token parametric rebuilds

Every geometry tool is defined once in `dana/plugins/freecad/ir.py` as an IR kind: `from_args` builds a step dict from a live call, `from_record` rebuilds it from the session's call log, and one Jinja2 template (`universal_ir.py.jinja2`) renders steps into FreeCAD Python. Composite tools (a hole on a named face) unroll into atomic steps (a face-relative profile, then a boolean). Four consumers share this path:

- **live execution** — the tool call itself;
- **macro export** — the whole session as one standalone `.py` that rebuilds the part in stock FreeCAD, with a provenance header (editable parameters, LLM calls vs. free rebuilds);
- **skill compilation** — `compile_plan_as_skill` freezes a finished plan into a new parameterized tool;
- **parametric rebuild** — the Parameters tab.

**Zero-token rebuilds.** The Parameters tab lists every editable dimension recovered from the call log, with units and a warning where a downstream fillet selects edges by position. Changing a value patches the IR steps and renders them once into a *scratch* document, which replaces the live one only if the whole script succeeds — a bad value never touches the model. No LLM is called. Each parameter keeps the value the agent originally chose, so any field, or the whole model, can be reset to the agent's design, also for zero tokens. A live FreeCAD round-trip test checks that the live session, the exported macro and the compiled skill produce identical volumes.

---

## 4. Closed-loop manufacturing verification

- **Topology.** `query_topology` reports every face's surface type, area, centroid, normal and parametric extent from the B-Rep, so the agent (and the user) can verify a hole is a bore rather than trust a bounding box.
- **Collisions.** `validate_assembly_collisions` intersects every member pair's solids (`Shape.common`) after an axis-aligned bounding-box broadphase, and reports each pair's true minimum clearance; a pair that cannot be computed fails the check instead of passing as collision-free.
- **Stability.** The BOM computes each part's mass from its volume and material and checks whether the assembly's center of mass, dropped onto the ground plane, lies inside the convex hull of its ground-contact points, with a margin.
- **Printability.** The part is meshed and checked for closed, manifold, consistently wound geometry, build-volume fit (a PrusaSlicer profile, `DANA_PRINTER_BED_MM`, or a Prusa MK4) and overhangs beyond 45°; the six principal orientations are scored and the best one recommended.
- **Drawings and robotics.** TechDraw produces dimensioned orthographic and isometric sheets with a title block filled from the BOM (without FreeCAD, the same sheet is projected from the mock's mesh, with silhouettes and dashed hidden lines); `export_assembly_to_urdf` writes one link per part with its mesh, mass and inertia tensor, joined by the kinematic joints the agent declared.
- **DFM gate.** Every STL or STEP export carries a deterministic report: B-rep validity, closedness and solid count; a watertight, single-island mesh; build-volume fit; minimum wall thickness by inward rays; the share of the surface overhanging beyond 45°; and, when a slicer is installed, a dry-run slice with its print time and filament estimate. A failing part is not sliced by the pipeline.
- **Pipeline.** `run_full_manufacturing_pipeline` chains BOM → collisions → URDF → drawing → per-part printability → slicing, and reports `complete: false` with a reason (for example, colliding parts) rather than a partial success. It stops at G-code: sending a job to a printer is a separate call that always asks the user.

---

## 5. Empirical evaluation

### 5.1 Offline suite

`tests/evals/` runs seven canonical tasks through the real `/ws/chat` loop on the mock engine. The model is scripted, so runs are deterministic and free, but it must pass the real gates: load the CAD capability, create a plan the validator accepts, load tools it isn't offered, and call tools whose arguments are validated. Subprocesses and network access are blocked during a run. Geometry is checked against hand-computed values.

| Task | Result | Turns | Max tool-schema tokens | Retries | Geometry checks |
|---|---|---:|---:|---:|---:|
| Single primitive + topology check | PASS | 9 | 1,850 | 0 | 6/6 |
| Multi-feature part (holes + chamfer) | PASS | 11 | 1,795 | 1 | 5/5 |
| Boolean cut + tool-token budget | PASS | 6 | 1,795 | 0 | 5/5 |
| Assembly + manufacturing verdict | PASS | 17 | 1,795 | 1 | 11/11 |
| Zero-token parametric rebuild | PASS | 11 | 1,795 | 1 | 5/5 |
| Multi-turn edit (state block + `update_cad_parameters`) | PASS | 8 | 1,795 | 0 | 12/12 |
| Sketch to CAD (graph, resolver, build; OCR misread fixed for 0 tokens) | PASS | 6 | 1,795 | 0 | 10/10 |

Per-phase maxima across the seven tasks, in cl100k tokens of tool schema per call:

| Phase | First measurement | Now | Target |
|---|---:|---:|---:|
| Planning | 2,826 | 1,521 | ≤ 2,000 |
| Executing | 3,382 | 1,997 | ≤ 2,000 |
| Validating | (uncapped) | 1,949 | ≤ 2,000 |
| Plan done (wrap-up) | 10,336 | 1,991 | ≤ 2,000 |

Turns over 2,000 tokens: 0 of 70. Executing turns with declared tools are 756–1,312 tokens; the turns near 2,000 are the capped sets, which add optional tools by relevance until the budget is spent.

Retries are genuine self-corrections: an invalid face name rejected by the tool, and a part move blocked until the reference object was measured. The assembly task checks both verdicts: a colliding stand makes the pipeline report `complete: false` for that reason; once the post is lifted clear, collisions, URDF export, BOM masses and printability all pass. The rebuild task changes the plate from 80 to 100 mm with zero LLM calls and checks the new volume. The multi-turn task lengthens a plate in the Parameters tab between turns, then checks that turn 2's prompt shows the new value (a 126-token state block) and that "make the hole radius 6 mm" is one `update_cad_parameters` call. The sketch task builds from a blueprint whose 16 mm thickness was read as 18 mm, fixes it in the Parameters tab, and checks the drawing (PDF, SVG, DXF, true sizes) and the macro's corrected value. The ceilings are enforced: a turn that grows past them fails the suite (`pytest tests/evals/`, ~5 s; `python scripts/run_offline_evals.py` prints the scorecard).

### 5.2 Live-model check

The mounting-plate prompt from the abstract was run through the real router, the real loop and the mock engine.

**DeepSeek (paid).** The model planned three tasks with valid tool ids, called every tool correctly on the first attempt, stayed at or under 2,645 tool-schema tokens per turn, and produced a solid of 11,500.57 mm³ — exactly a 40 × 30 × 10 mm plate minus a 4 mm-radius through-hole (as a 32-segment mesh) — in six LLM calls, ~27,000 prompt tokens and 15 s. Earlier runs found two defects, since fixed: the mock engine centered primitives on their placement while FreeCAD places a box by its corner, and `query_topology` was missing from the only tool list the planner sees.

**OpenRouter free tier, $0.00.** With `DANA_CLOUD_PROVIDER=openrouter` and `DANA_FREE_ONLY=true`, every turn went to `nemotron-3-super-120b-a12b:free`. (Before that, the router ignored `DANA_CLOUD_PROVIDER` after planning and billed the paid priority-1 entry.) The weaker model exposed four more defects, each fixed and re-run:

- the placement parameters said "Global X-axis offset" without saying which point is placed, so it centered the hole's cylinder at mid-depth (11,750 mm³);
- `load_specific_tool` reported "available now" for a tool the active task would block, and the run gave up with no hole;
- the sketch-geometry error described a flat `[x, y, ...]` format, which the model then sent five times;
- arrays sent as JSON strings were rejected although only the encoding was wrong.

After the fixes, three consecutive runs built the correct 11,500.57 mm³ solid in 6, 9 and 17 LLM calls (19–47 s), with no turn over 2,000 tool-schema tokens. The cleanest used 1,503 tokens to plan, 876–1,100 per executing turn and 1,957 to wrap up. Earlier free-tier runs, before the fixes, also picked a sketch-and-pocket route the model could not finish; free models remain the least reliable lane, which is why `routing_config.yaml` ranks them below DeepSeek by default.

**Two turns, $0.00.** OpenRouter has since pulled that model; on `nemotron-3.5-lightning:free`, turn 1 built the plate, the user lengthened it to 60 mm in the Parameters tab, and turn 2 asked "Change the hole radius to 6 mm". The first run changed the radius but then re-ran turn 1's unfinished plan and cut a second hole. Four fixes followed: the edit tool offered in every CAD phase (it had been missing mid-plan), a final reply closing an unfinished plan, a cylinder's placement described as its centre "not a bounding-box corner", and the state block giving both corners of each box. Three consecutive runs then made the change with one `update_cad_parameters` call: 60 × 30 × 10 mm, 16,876.28 mm³ as expected, at most 1,999 tool-schema tokens per turn.

### 5.3 Live benchmark

One part is an anecdote, so the live checks became a committed benchmark (`scripts/live_check.py`): 12 parts in three tiers. Tier 1 is baseline parts (a plate with a bolt pattern, an L-bracket with a gusset, a flanged spacer, a shaft collar). Tier 2 is multi-feature parts (an enclosure base with standoffs, lip and side cutout, a sensor bracket with countersunk holes and a slot, a cable clamp with a cross channel and fillets, a NEMA 17 plate). Tier 3 is two- and three-turn revisions (thicken an open box's walls and floor by 1.5 mm, re-space two holes while keeping the fillets, add a front-face pocket and then open the bore, go from four bolt holes to six and then thicken the flange). Every turn is scored by code. Every LLM call must stay within the 2,000-token tool budget. The final solids, taken from the session's call log, are measured for sorted extents, volume range, solid count, through-holes (mesh genus), hole diameters, positions and bolt circle in a cross-section, and point probes. The probes catch what volume cannot: a wall thickened on one side only has the same volume as the correct part. Fillets and chamfers, which the mock leaves sharp, are checked in the part's build lineage. STEP and STL exports must be non-empty, and FreeCAD must read the STEP back as valid solids of the same volume. With `--engine freecad` (Phase 15) every call runs on real FreeCAD and the checks run on the real B-rep. Each case carries a scripted reference solution that pytest plays offline through the real loop; all 12 pass, so every assertion is satisfiable. Routing is pinned to the model under test, with no fallback to another provider. Tools that always ask for approval (model-written FreeCAD scripts) are not offered and are refused if called, since nobody is there to approve them (Phase 15; before that they were offered and then denied).

Writing the reference solutions found one more mock defect: `create_freecad_sketch_extrude` never registered its solid, so it could not be fused or measured on the mock (fixed).

**Baseline, `nemotron-3.5-lightning:free`, $0.00** (one case per tier, 88 LLM calls, 409 s): 0 of 3 cases passed and 1 of 4 turns passed. No call exceeded the 2,000-token budget (maximum 1,999). Tier 3's first turn was exact: a 120 × 50 × 8 mm plate, holes 80 mm apart, a 2 mm fillet in the lineage, 47,200.91 mm³, in 10 calls. The failures fall into three patterns:

- **Loose solids.** Every failing turn ended with 2–4 separate solids: tool bodies never cut (countersinks modelled as cylinders sitting on the plate), a second plate padded from a sketch instead of a hole cut, and stray primitives made during an edit, including a helper re-created under a name an earlier cut had consumed. The model's final reply did not mention any of them. (A first version of this paper also said a slot cut from the original block dropped both holes. That was wrong: the boolean redirected the stale name to the latest result, and the main plate kept both holes and the slot.)
- **The wrong route to a hole.** For the mounting plate the model never used `create_freecad_feature_on_face`. It tried a PartDesign sketch and pocket on a Part box (a pocket needs a Body), retried the sketch geometry format, and hit the 30-iteration cap.
- **Edits the product cannot express as parameters.** Re-spacing holes built from placed cylinders needs a placement change. `update_cad_parameters` exposes sizes (and face-feature `u`/`v`), not primitive placements, so the model called `modify_freecad_parameter(Placement)` until the repeated-call guard stopped it.

**Phase 13 fixes and what they changed.** Each pattern got a deterministic fix, locked in by tests that replay the baseline's own calls:

- *Loose solids.* A final reply is sent back, twice at most, while the session holds several solids nobody asked for; the message names each with its type and box. Separate bodies pass when they were asked for, assembled or mated, or when the model, once told, says so. Booleans now refuse three lossy references, naming the current solid: a new object reusing a consumed name, a tool already combined, and operands that resolve to one solid. The useful redirect of a stale base stays.
- *Hole route.* A pocket on a plain Part solid fails before the engine runs, naming the one call that cuts the hole. `create_freecad_feature_on_face` gains a 90° `countersink_diameter`; FreeCAD's volume matches the hand calculation to 1e-6. The tool's first sentence now says "hole, slot or countersink", for +5 schema tokens.
- *Positional edits.* Boxes and cylinders expose `placement_x/y/z`, and the rebuild re-cuts everything built on a moved primitive, on the mock and in FreeCAD. The state block lists only standing solids and groups parameters per call: the baseline's cylinder-built plate shows all 14 parameters in 178 tokens, where the old format showed 5 and "+7 more".

Two reruns of the same three cases on the same free model, at $0.00, both passed **0 of 3** cases and 0 of 4 turns. No call went over 2,000 tokens.

| | Phase 12 (`a43f59d`) | Phase 13, run A | Phase 13, run B |
|---|---|---|---|
| Cases passed | 0/3 | 0/3 | 0/3 |
| Turns passed | 1/4 | 0/4 | 0/4 |
| Checks passed | 45/62 | 45/62 | 41/62 |
| LLM calls (per turn) | 88 (22.0) | 125 (31.2) | 90 (22.5) |
| Max tool-schema tokens | 1,999 | 1,999 | 1,999 |
| Prompt / completion tokens | 591,266 / 60,990 | 901,347 / 130,169 | 598,807 / 47,645 |
| Wall-clock | 409 s | 892 s | 369 s |
| Turns ending with >1 solid | 3/4 | 3/4 | 2/4 |
| `modify_freecad_parameter(Placement)` calls | 9 | 0 | 0 |
| Pocket calls on a Part box | 6 | 4 | 0 |

The targeted behaviour changed. The placement loop is gone. In run B, re-spacing took 2 LLM calls with one successful `update_cad_parameters`, against 18. In run A, the pocket fail-fast sent the model to face features: 7 successful, against 0. The pass rate did not move, because the failures moved downstream:

- **Coordinate conventions.** Run B placed the hole cylinders at x = ±40, y = 0, as if the plate were centred on the origin. A box is placed by its corner, so one cylinder missed the plate and the other notched its edge. The cut succeeded and removed 200 mm³; turn 2's correct one-call edit then moved holes that never existed.
- **Abandoned attempts.** Twice the model gave up on a part and built it again correctly (run B's second plate had all four holes), but the system has no tool to delete the first attempt. The loose-solid guard asks for a cut or fuse it cannot give.
- **Plan and name bookkeeping.** The model inserted tasks and was then refused a valid hole cut as "out of order", or kept naming a consumed object after the error named its successor.

With one run per case, these results are noisy. The variance between the two reruns (31 against 22.5 calls per turn) is as large as any before/after difference.

**Phase 14.** Each downstream failure got a deterministic fix, again locked in by tests that replay the live calls:

- *Abandoned attempts.* `delete_freecad_object` removes a standing solid together with the history only it used, since deleting a boolean's result alone un-hides its operands in FreeCAD. It refuses a solid something was built on, naming the dependents.
- *Name churn.* `positions` cuts a whole bolt pattern in one face-feature call: one boolean, one result. A result reports `active_body`. A superseded name is refused naming its living descendant ("'Plate' was superseded by 'Hole2'. Retry using object_name='Hole2'"), never redirected.
- *Missed cuts.* A cut that removes no material is refused by the engine before anything is saved, naming both boxes and the corner-placement rule. A cut that only notches an edge succeeds with a warning. A face-feature centre off the face is refused with the valid u and v ranges.
- *Plan friction.* Plan order is advisory: a later task's tool runs and is credited to that task. Real dependencies (unknown or superseded objects, measuring before positioning) still block.
- *Token headroom.* The 1,999-token peaks were not schema bloat. Capped phases added optional tools until the next one would cross the 2,000 budget. They now fill to 1,850.

Replaying Phase 13's run A explained its t3 failure: the repair cut succeeded, but the mock named it `Cut` again where FreeCAD makes `Cut001`. That cycle in the topology graph made the strict fillet refuse the live solid; default names are now unique. A real-FreeCAD test of the bolt pattern found a bug older than the benchmark: the flat-face check picked the face with the nearest centre of mass, which for a corner hole is a side face. Every corner bolt pattern had failed on FreeCAD.

| | Phase 12 (`a43f59d`) | Phase 13 (`9e69995`) | Phase 14 (`4a1fd2a`) |
|---|---|---|---|
| Runs | 1 | 2 | 2 (plus 2 on `66b75b7`) |
| Cases passed | 0/3 | 0/6 | 2/6 (5/12 over all four) |
| Turns passed | 1/4 | 0/8 | 4/8 (9/16) |
| LLM calls per turn | 22.0 | 26.9 | 18.9 (18.5) |
| Max tool-schema tokens | 1,999 | 1,999 | 1,850 |
| Tokens per run (prompt + completion) | 652k | 839k | 556k |
| Wall-clock per run | 409 s | 631 s | 458 s |

Every smoke case has now passed at least once: t3 three times, t1 and t2 once each. The runs on `66b75b7` scored 1/3 and 2/3 and found three more gaps, fixed in `4a1fd2a`: `positions` is the complete list (the model sent u = v = 0 beside four corners and got a fifth hole); a name a standing object already has is refused (FreeCAD would suffix it, the mock overwrote it); and the benchmark's t2 check demanded a chamfer although the model used the real countersink. With one run per case a result swings by a case either way, and the two final runs averaged 1/3, below the 2/3 the brief set for running all 12 cases. What still stops the model: rebuilding from scratch under new names rather than repairing (it used `delete_freecad_object` once in four runs), repeating invented arguments until the 30-step cap, opening with a FreeCAD script (denied unattended), one dropped provider connection, and corner-relative coordinates that happen to lie inside the face.

**Phase 15: real B-rep, and more than one model.** Phases 12–14 measured one weak free model on the mock engine. Phase 15 changed both variables.

*Three leaks closed first.* In an unattended run, the tools that always ask for approval are no longer offered: model-written scripts and printer jobs (109–184 schema tokens each). They used to be advertised and then denied, which ended the turn. If called anyway, they are refused without running. An invented argument now gets one fixed-format line naming the unknown keys and the allowed names; the same invented key twice in a row ends the turn. The benchmark retries a dropped connection, a 5xx or a timeout twice and reports it separately from CAD failures. Peak tool tokens stayed at 1,850, which is the fill target: the tokens the script tool freed go to the next relevant optional tool.

*`--engine freecad`.* Every CAD call runs on headless FreeCAD. After each turn, one more FreeCADCmd call reads the final solids from the session document. Each must be `isValid()`, `isClosed()`, a single solid with non-zero volume. The volume check uses the exact B-rep volume. Holes, probes and genus are measured on a 0.01 mm tessellation of that B-rep. A fillet must exist as cylinder, torus or sphere faces of its radius; a chamfer as oblique planes or cones; a countersink as cones. Exports go through the real engine, and FreeCAD reads the STEP back.

Running the 12 reference solutions on real FreeCAD found three places where the mock had passed what OpenCASCADE refuses (10/12, then 12/12):

- t2's reference chamfered every edge of the part. The mock does not model chamfers, so the volume passed; on the real B-rep the part was 1,300 mm³ too light. The reference now uses the real `countersink_diameter`.
- A face-feature cut on a non-flat face (the side of a cylinder: the shaft collar's radial set-screw hole) was allowed by the mock and refused by FreeCAD. A cut now starts from the bounding-box plane on both engines; an add still needs a flat face.
- The cable clamp put its channel 2 mm above the bottom, where its 1 mm fillet met the bottom edge's exactly. OpenCASCADE refuses that geometry. The channel is now centred.

The first model run also found a harness bug: FreeCAD's mesher prints progress without a newline, which hid the B-rep result on multi-solid parts (fixed in `85bc8a0`; those runs failed for loose solids anyway).

*The matrix.* All runs below are on real FreeCAD at $0.00. A paid model was not needed: OpenRouter lists a much larger free tool-calling model.

| Model | Runs | Cases passed | Turns passed | LLM calls per turn | Max tool tokens | Wall-clock per case | Main failure |
|---|---|---|---|---|---|---|---|
| `nemotron-3.5-lightning:free` | smoke ×3 | 2/9 (T1 0/3, T2 0/3, T3 2/3) | 5/12 | 20.4 | 1,850 | 178 s | loose solids, then the 30-step cap (5 of 7 failures) |
| `nemotron-3-ultra-550b-a55b:free` | smoke ×2 | **6/6** | 8/8 | 13.4 | 1,844 | 155 s | none |
| `nemotron-3-ultra-550b-a55b:free` | all 12, once | **9/12** (T1 3/4, T2 3/4, T3 3/4) | 16/19 | 13.3 | 1,849 | 220 s | see below |
| `qwen2.5-coder:14b` (local, RC2, air-gapped) | smoke ×1 | 0/3 | 0/4 | 27.5 | 1,843 | 658 s | wrong tool arguments (`mark_task_completed` without features, malformed parameter ids), duplicated boolean operands |
| `qwen2.5-coder:7b` (local, RC2, air-gapped) | smoke ×1 | 0/3 | 0/4 | 11.8 | 1,849 | 67 s | an irrelevant tool called 72 times, raw-text plans refused |
| `qwen2.5-coder:14b` (local, RC3, minimal profile) | smoke ×1 | **1/3** | 1/4 | 6.0 | 948 | 183 s | off-face hole centres, a fillet the kernel refused |
| `qwen2.5-coder:7b` (local, RC3, minimal profile) | smoke ×1 | 0/3 | 0/4 | 7.0 | 948 | 32 s | hole centres from the corner, not the face centre |
| `qwen2.5-coder:14b` (local, RC4, face-origin hints) | smoke ×1 | 1/3 | 1/4 | 5.8 | 977 | 177 s | a diameter given as the radius, u and v swapped, a positions list edited as a parameter |
| `qwen2.5-coder:7b` (local, RC4, face-origin hints) | smoke ×1 | **1/3** | 1/4 | 12.0 | 977 | 55 s | a countersink without a radius (29 retries), centres mixing two frames |

No call went over 2,000 tool tokens (604 calls). One transient provider error was retried; no call was lost to the network. The same TolerCAD implementation and kernel score 2/9 or 6/6 on the same three cases depending on the model, so on those cases most of the remaining failure rate belongs to the weak model.

The three failures in the 12-case run:

- **t1 L-bracket (model).** It laid both legs flat in one plane: a 60 × 40 × 5 mm L with a gusset on top, where the brief asked for legs at 90° (extents 30 × 40 × 60).
- **t2 enclosure (model, with a product-side share).** It placed the lip on the outer half of the wall and left the side cutout box uncut when it hit the 30-step cap. 13 of its 31 calls were `mark_task_completed`, a no-op because the plan advances automatically: bookkeeping consumed the iteration budget. Over the whole run, 45 of 252 calls were such no-ops.
- **t3 flange, turn 3 (product-side, with a model share).** "Make it 12 mm thick; every hole still through" became one `update_cad_parameters` call. It raised the disc, the bore and bolt holes 1–2, but not bolt holes 3–6, leaving 3 through-holes of 7. The ≤200-token state block drops the newest calls' parameters first ("+N more calls"). After turn 2 that hid exactly the holes it missed. The model then reported every hole as updated.


**Phase 16: the two product-side levers, and sketch numbers taken away from the model.**

*Bookkeeping.* `mark_task_completed` is no longer offered while the active task has its own tools and will advance when they succeed. It is still offered for a task with no fixed tool and after the escape hatch. The state block now gives alike calls one line (`[3,5,7] BoltHole1..3: radius=4 height=10 at 3 x,y spots`). One override id (`3,5,7.height`) edits the whole group, and the oldest lines are trimmed first. A targeted two-case run cut the no-op calls from 17.9 % to 5.5 %. The same run found a kernel-level gap: an enclosure's MultiFuse returned a shape OpenCASCADE calls invalid, the engine reported success, and every later cut failed until the step cap. A boolean with an invalid result is now refused and the document restored (`1bd211e`).

*Sketch to CAD.* Before Phase 16, numbers read from a sketch passed through the LLM on their way into tool arguments. Now the VLM fills a typed Sketch Constraint Graph instead: a base kind, a list of features, and each callout's text attached to a target such as `holes.diameter`. The graph has no coordinate fields, and unknown fields are refused. Deterministic code does the rest:
- parses the callouts (`4x Ø4.5 THRU`, `M4`, `PCD 60`, fractions, units);
- applies ISO 273 clearances for metric threads;
- lays out corner, bolt-circle and linear patterns;
- checks every feature against the part, including the ligament rule (at least max(1 mm, half the hole diameter) of material);
- returns a question for each missing value instead of guessing.

`build_part_from_sketch` runs the result as ordinary recorded calls, so the part has a parameter table, Turn-2 edits, rebuilds and a macro. Tests: 46 resolver, 35 image-analysis, 8 build-tool and 4 end-to-end on real FreeCAD (M4 plate, L-bracket, PCD 60 flange, and an under-constrained sketch that asks two questions before building). The planning tool's hint grew by 12 tokens and planning stayed at 1,521.

*The rerun.* Same model (`nemotron-3-ultra-550b-a55b:free`, now the default free model), real FreeCAD, `1bd211e`, $0.00. The free tier's daily cap returned 429 for 6 cases partway through. They were re-run on the same SHA after the reset, and the 429s are counted nowhere.

| | Phase 15 (`5b8a24b`) | Phase 16 (`1bd211e`) |
|---|---|---|
| Cases passed | 9/12 (T1 3/4, T2 3/4, T3 3/4) | 7/12 (T1 3/4, T2 2/4, T3 2/4) |
| Turns passed | 16/19 | 13/19 |
| LLM calls per turn | 13.3 | 15.6 |
| Max tool tokens (budget 2,000) | 1,849 | 1,849 |
| `mark_task_completed` share of calls | 17.9 % | 8.4 % |
| Wall-clock | 2,645 s (220 s/case) | 2,897 s (241 s/case) |

Both targeted fixes held on the cases they came from. The flange's thickening turn was one `update_cad_parameters` call on the grouped holes, and the enclosure no longer spent its steps on bookkeeping. The score fell by two cases because other cases failed. Three failures are the model's: the L-bracket laid flat again, the cable clamp left its channel cylinder standing, and in the wall-thickness case's third turn the model took face-centre u, v for corner coordinates and cut a quarter hole. Two point back at TolerCAD:
- `batch_pattern_array`'s circular mode centres the circle on the source object, which its schema does not say. The model put its seed hole on the bolt circle, and 4 of 6 copies fell outside the flange.
- A boolean whose result holds two solids inside one valid shape is not flagged; the enclosure's lip left one.

One run per case cannot separate a two-case drop from run-to-run variation (Phase 15 measured swings of a case or more). Both levers are open.


**Phase 17: two runs per case, and a DFM gate.**

*Fixes.* A cut that splits a part into disconnected pieces is now refused, naming each piece's box and volume. Every result reports how many solids it holds, and the wrap-up guard counts pieces inside objects, not only objects. The `radius` description of `batch_pattern_array` says its circle is centred on the source object. Testing that on both engines found the mock turning copies about the world origin rather than the source's placement as FreeCAD does; fixed. The remaining `mark_task_completed` calls mostly came from one path: a task declaring two tools got it back after its first one. Only an undeclared tool brings it back now.

*DFM gate.* Every STL or STEP export carries a deterministic report: `fail` for an invalid or open B-rep, more than one solid, or a mesh that is not watertight or falls into islands; `warn` for a part outside the build volume (220 × 220 × 250 mm by default), a wall under 1.2 mm (an inward ray from each sampled facet to the next surface), more than 2 % of the surface overhanging beyond 45°, or zero-area facets; and a slicer dry run with print time and filament grams when PrusaSlicer, Orca or CuraEngine is installed. FreeCAD reports its B-rep facts from the export run it already makes. No tool schema changed.

*Two runs per case.* `--all --repeat 2` on `nemotron-3-ultra-550b-a55b:free`, real FreeCAD, `76ce22e`, $0.00:

| | Phase 15 (`5b8a24b`) | Phase 16 (`1bd211e`) | Phase 17 Run 1 | Phase 17 Run 2 | Phase 17 total |
|---|---|---|---|---|---|
| Cases passed | 9/12 | 7/12 | 5/12 | 6/12 | 11/24 (45.8 %) |
| Turns passed | 16/19 | 13/19 | 10/19 | 12/19 | 22/38 |
| LLM calls per turn | 13.3 | 15.6 | 13.1 | 10.6 | 11.8 |
| Max tool tokens (budget 2,000) | 1,849 | 1,849 | 1,842 | 1,849 | 1,849 |
| `mark_task_completed` share | 17.9 % | 8.4 % | 2.0 % | 4.5 % | 3.1 % |
| Wall-clock per case run | 220 s | 241 s | 190 s | 173 s | 181 s |

Five of the 12 cases had different outcomes in the two runs. With that much variation, a single 12-case run cannot rank code versions: 11/24 carries a standard error of about ±10 points, and the earlier 9/12 and 7/12 lie within it. Pooled over the three phases, the model passes 27 of 48 case runs (56 %). The bookkeeping fixes are clearly visible (no-op calls down to 3.1 %, fewer calls per turn); the pass rate is not distinguishable from the earlier runs.

Of the 13 failures, 9 are the model's (the L-bracket's legs laid flat in both runs, as in every phase; countersinks built as plain cylinders; a leftover PartDesign pad as a second solid). One is the pattern centre again: the flange's first run seeded its bolt pattern on the circle despite the new description, so the wording alone is not enough for this model. Three point at one TolerCAD convention: the model put a face feature's centre at the face's corner (u, v = (25, 10) on a 50 × 20 face) because it read u, v as corner coordinates; the engine accepted a centre exactly on the face edge and cut a quarter of the pocket. Refusing a centre on the boundary would turn those into a corrected retry. The DFM gate agreed with the harness where it applied: it failed both enclosures (a valid, closed B-rep that tessellates to a non-watertight mesh) and flagged the 0.086 mm sliver the corner hole left. On the 11 passing parts it reported 8 pass and 3 warn (overhang from a horizontal channel and from bottom-edge fillets).


**Phase 18: closing the face-centre lever, and the parts a user touches.**

*Two contracts.* A face feature whose centre lies on the face edge or corner (within 0.01 mm) is now refused like one beyond it, with the face size, the open interior range and a reminder that (u, v) are measured from the face centre. `batch_pattern_array` takes an explicit circular `center` and every circular result echoes the `pattern_center` it used. A targeted live run on the three cases these came from scored 4/6 (3/6 in Phase 17): the face cutout went from 0/2 to 2/2, and in one run the refusal fired on the top edge and the model corrected itself. The other two failures were a too-short drilling cylinder (model) and a dropped TLS connection (network); the failing flange run also sent `center_x`/`center_y` instead of `center`, which suggests accepting those aliases.

*A reproducible tool surface.* A clean checkout measured planning at 968 tool tokens, the developer box at 1,521. The cause was a gitignored `.env`: its `DANA_CLOUD_PRIMARY` made the provider `openrouter`, which keeps first-sentence descriptions, while a bare checkout fell back to `ollama`, whose schemas are stripped. The eval environment now pins the cloud surface, so every machine measures the same numbers.

*Edits without the model.* `GET /api/parametric/{session}` returns the parameter table and the latest DFM report; `POST .../rebuild` applies edits through the zero-token rebuild, exports, re-runs the DFM gate and returns the new preview, report and table. The Deliverables bar's DFM chip opens an itemised breakdown (B-rep validity, single solid, watertight mesh, minimum wall and where, overhang share, build volume, slicer). The wall-thickness rays are now bounded at 2 × 10^7 ray-facet tests, about 2 s; denser meshes are reported as not checked rather than under-sampled.

*Calibration.* On real FreeCAD the 12 reference parts are all valid B-reps, and the DFM gate passes 9 and warns on 3: a 1 mm enclosure lip, a horizontal cable channel's ceiling (5.7 % overhang) and bottom-edge fillets (3.8 %). Each warning is a real printing concern on a correct part; none of the 12 fails. Without a slicer installed, the thresholds are checked against known-good geometry only.

*Sketch to CAD, measured end to end.* Three committed sketches (an M4 plate, an L-bracket and a PCD 60 flange) go through the resolver, the build and the DFM gate: 3/3 on the mock and on FreeCAD, with volume errors of 0.0 %, 0.001 % and -0.041 %. `scripts/sketch_eval.py --live` sends the same images to a vision model and scores its graph field by field; it has not been run live yet (RC1 ran it on a local model, below).

**RC1: launch prep, measured against a real slicer and a local model.**

*Two contracts.* Phase 17's enclosure failed the DFM gate because its four lip boxes met only corner to corner. OpenCASCADE called the union valid, but four vertical edges were each shared by four faces, so no tessellation of it is watertight. A boolean that leaves an edge with more than two faces is now refused on FreeCAD and the mock, naming the edges and asking for a 0.1 mm overlap; a lip run through the corners exports watertight. `batch_pattern_array` folds `center_x`/`center_y`/`center_z` into `center` before validation, the spelling Phase 18's failing flange run used, at no schema cost (the executing peak is still 1,850).

*A real slicer.* PrusaSlicer 2.9.7 is found in its per-user Windows install, which is not on PATH. Without a filament profile its G-code says `; total filament used [g] = 0.00`, so grams now come from the cm³ line at 1.24 g/cm³ (PLA; `DANA_FILAMENT_DENSITY` overrides), and its "Detected print stability issues" console warning becomes a DFM warning. Calibration on the 12 reference parts (431 s):

| Part | DFM | Min wall mm | Overhang % | PrusaSlicer 2.9.7 | Est. time | Filament g |
|---|---|---:|---:|---|---:|---:|
| t1_mounting_plate | pass | 5 | 0.0 | sliced, no stability issues | 82 m 45 s | 20.14 |
| t1_l_bracket_gusset | pass | 5 | 0.0 | sliced, no stability issues | 40 m 00 s | 12.04 |
| t1_flanged_spacer | pass | 5 | 0.0 | sliced, no stability issues | 41 m 04 s | 9.73 |
| t1_shaft_collar | pass | 3.015 | 0.9 | sliced, no stability issues | 14 m 26 s | 4.02 |
| t2_enclosure | warn (1 mm lip) | 1 | 0.1 | sliced, no stability issues | 132 m 18 s | 31.89 |
| t2_sensor_bracket | pass | 5.569 | 0.0 | sliced, no stability issues | 32 m 47 s | 8.16 |
| t2_cable_clamp | warn (overhang) | 2.58 | 5.7 | sliced, no stability issues | 32 m 54 s | 8.38 |
| t2_motor_mount | pass | 5 | 1.1 | sliced, no stability issues | 46 m 36 s | 11.35 |
| t3_wall_thickness | pass | 3.5 | 0.0 | sliced, no stability issues | 73 m 25 s | 20.68 |
| t3_hole_spacing_fillets | warn (overhang) | 8 | 3.8 | sliced, no stability issues | 90 m 48 s | 25.15 |
| t3_face_cutout | pass | 7 | 0.5 | sliced, no stability issues | 59 m 37 s | 20.11 |
| t3_flange_bolt_count | pass | 5.998 | 0.0 | sliced, no stability issues | 100 m 47 s | 26.16 |

All 12 sliced, and PrusaSlicer reported no stability issues on any of them. The gate's two overhang warnings, 5.7 % on the clamp's channel roof and 3.8 % under the plate's bottom fillets, did not trouble the slicer, so the 2 % threshold looks conservative; it is kept until printed parts say otherwise. Times and grams use PrusaSlicer's default print settings.

*The local lane.* Ollama on an 8 GB RTX 2080 SUPER, real FreeCAD, the 3-case smoke set, `--num-ctx 8192`. **Correction (RC2): these runs were not air-gapped**; most of their calls were answered by OpenRouter (see RC2 below), so this table does not measure the local models:

| Same 3 smoke cases, real FreeCAD, $0 | Cloud free: `nemotron-3-ultra-550b-a55b:free` (Phase 18, `bec43d5`) | Local: `qwen2.5-coder:14b` (`da98925`) | Local: `qwen2.5-coder:7b` (`da98925`, run with an unrelated script edit in the tree) |
|---|---|---|---|
| Cases passed | **3/3** | 0/3 | 0/3 |
| LLM calls (per turn) | 48 (12.0) | 80 (20.0) | 38 (two turns lost to 600 s stalled calls) |
| Max tool-schema tokens | 1,846 | 1,849 | 1,849 |
| Prompt tokens per call, median / max (Ollama's count) | n/a | 7,379 / 11,847 | 6,927 / 11,047 |
| Latency per call, median / max | n/a | 7.6 s / 105 s | 4.7 s / 600 s |
| Wall-clock | 331 s | 1,247 s | 1,894 s |
| Network | cloud | 52 of 80 calls went to OpenRouter (found in RC2) | 19 of 38 calls went to OpenRouter (found in RC2) |
| Main failure | none | `cancel_active_task` loops (breaker), loose solids, 30-step cap | loose cylinders, stalled calls |

Both local models failed every case. RC1 read the 11.8k prompt counts as the local window overflowing; RC2 found they were OpenRouter's counts for uncompacted calls the Context Handoff had moved to the cloud.

*Sketch reading, live and local.* `sketch_eval.py --live --local-only` pins the read to Ollama, so it costs $0 by construction. `qwen2.5vl` answered all three sketches, and the schema refused each graph (numbers in `base`, invented target names, "t = 10" as a callout): 0/3, and nothing unchecked reached CAD.

*A print pack.* `reports/print_pack/` (gitignored) holds STL and STEP for four reference parts replayed on real FreeCAD: the mounting plate, the hole-spacing plate after its turn-2 edit with real fillets, the enclosure with its 1 mm lip, and the cable clamp. Each is watertight and sliced, and a caliper checklist lists its nominal dimensions with blank Measured and Delta columns. All four have since been printed on a Prusa MK4S in PLA (photos on the project site); the caliper measurements have not been logged yet.

**RC2: a whole-prompt budget, and the first truly air-gapped local run.**

*A correction to RC1.* RC1's "air-gapped" local runs were not air-gapped. Once a long session's estimated history reached 85 % of `num_ctx`, the Context Handoff latched it onto the cloud tool provider without checking `allow_cloud: false`: 52 of the 14b's 80 calls and 19 of the 7b's 38 were answered by OpenRouter's free `nemotron-3-super-120b`, at $0 but off the machine. The 11.8k-token prompts were those cloud calls, which were not compacted. Ollama itself enforces `num_ctx`: a 16k-token probe at 8,192 is silently truncated to 4,098 tokens, and an 80-exchange tool session to 8,172. Routed local calls also used the OpenAI-compatible `/v1`, which carries no `num_ctx`, so Ollama loaded its own default (the desktop app's 32k, more KV cache than an 8 GB card holds). Both are fixed: no handoff when routing forbids cloud, and every Ollama call uses the native endpoint with `options.num_ctx`.

*A whole-prompt budget.* One deterministic compaction now serves local and cloud. The system prompt and the request stay verbatim, as do the last three exchanges; every older exchange becomes one ledger line (tool, scalar arguments, outcome; an error keeps its reason); a runaway reply (one 7b call produced 4,096 tokens) is trimmed; and the live CAD state block (solids, bounding boxes, every editable parameter with its current value) rides in every call. A simulated 20-step session that would send over 9,000 tokens sends at most 5,500 with tool schemas at their 1,850 ceiling.

*The cancel trap was a deadlock.* `create_plan` counted cancelled tasks as unfinished, so once a model had cancelled its way out, it refused "an active plan" while `cancel_active_task` answered "nothing is active"; the refusal itself pointed small models at cancelling, and RC1's 14b sent the same reason ("the current plan needs to be canceled to create a new one") three times running. Cancelled tasks now close a plan, the refusal names the task to continue, and a repeated reason is refused; a different reason still cancels.

*RC1 → RC2 on real FreeCAD* (`7272a79` + `e22b46c`):

| Smoke set, real FreeCAD, $0 | Pass rate RC1 → RC2 | Prompt tokens per call, median / max | Calls per turn | Max call latency / stalls ≥ 300 s | Wall-clock | Calls answered off the machine |
|---|---|---|---|---|---|---|
| Local `qwen2.5-coder:7b` | 0/3 → **0/3** | 6,927 / 11,047 → **3,703 / 4,661** | 9.5 → 11.8 | 600 s, 2 → **59 s, 0** | 1,894 s → **202 s** | 19 of 38 → **0 of 47** |
| Local `qwen2.5-coder:14b` | 0/3 → **0/3** | 7,379 / 11,847 → **3,966 / 5,209** | 20.0 → 27.5 | 105 s, 0 → 84 s, 0 | 1,247 s → 1,974 s | 52 of 80 → **0 of 110** |
| Local sketches, `qwen2.5vl` | 0/3 → **0/3 built** (graphs accepted 0/3 → 1/3) | n/a | n/a | n/a | n/a | none |
| Cloud `nemotron-3-ultra-550b-a55b:free` | 3/3 → **3/3** | 5,003 / 8,366 → **4,060 / 6,073** | 12.0 → 12.0 | 24 s → 16 s, 0 | 331 s → 336 s | all (cloud) |

Context is no longer what stops the local models: every call stayed under 5,300 tokens and on the machine, and the 7b's stalls are gone. They still pass none of the three cases, now for their own tool use (an irrelevant tool called 72 times, task completions without feature names, malformed parameter ids), while the cloud model passes all three on the same code with 19 % smaller median prompts. The compaction did not cost the cloud lane accuracy.

*Sketch reading.* `t = N` thickness callouts now parse (accepted only for thickness, wall and floor fields). The prompt carries one compact valid graph of a part no fixture is, and the repair pass names each failing path, the value it got and what is allowed. `qwen2.5vl` now produces one acceptable graph of three; for that plate the resolver asked for the hole spacing the model had not read instead of guessing it. The other two still targeted `spacing` on features whose allowed fields the hint had listed. Every invalid graph is still refused before CAD.

**RC3: a single-part tool profile for the local lane.**

*Why the local models failed.* Classifying all 157 responses of RC2's air-gapped runs: 54 went to plan management, discovery or assembly tools on single-part jobs (the 14b alone 50), 27 were prose with no tool call (25 of them the 7b's, 19 in a row after a failed boolean, each re-sent by an uncapped override), 24 were malformed calls, and of the successful geometry calls 8 of 9 (7b) and 17 of 24 (14b) built the wrong shape: plates as cylinders, holes placed at mid-thickness so they never went through, wrong edit values.

*What changed* (`a995a2a` `b9f8a0c` `649a7ae` `10b754c`). A `minimal` tool profile, the default when routing forbids cloud: eight single-part CAD tools in a compact form (948 tokens instead of about 1,850), no planning step, and holes, slots and countersinks through `create_freecad_feature_on_face`, which cuts from a face and needs no z. Each compact schema takes its types from the real one and dispatch still validates against the full ToolSpec, so only what the model sees changes. A reply with no tool call that leaves a CAD request untouched gets one concise nudge, at most twice per turn, and the unacknowledged-failure override shares that cap (the turn then ends with the failure stated). A call that fails argument validation carries one line showing it done right, generated from the ToolSpec (`Call it as: perform_freecad_boolean(operation="cut"|"union"|"intersect", base_object=..., tool_object=...)`). The benchmark itself found one more defect: the face tool refused `positions` without `u`, `v`, though they are ignored then; the 14b sent exactly that in all three cases.

*RC2 → RC3 on real FreeCAD* (`2d545df` → `10b754c`, $0):

| Smoke set, real FreeCAD | Pass rate RC2 → RC3 | Prompt tokens per call, median / max | Tool tokens per call | LLM calls | Responses on plan/discovery/assembly tools | Prose-only replies | Wall-clock | Calls off the machine |
|---|---|---|---|---|---|---|---|---|
| Local `qwen2.5-coder:7b` | 0/3 → **0/3** | 3,703 / 4,661 → **1,839 / 2,688** | 1,849 → **948** | 47 → 28 | 4 → **0** | 25 → **0** | 202 s → **95 s** | 0 → **0** |
| Local `qwen2.5-coder:14b` | 0/3 → **1/3** | 3,966 / 5,209 → **1,787 / 2,293** | 1,843 → **948** | 110 → 24 | 50 → **0** | 2 → 5 (nudged) | 1,974 s → **550 s** | 0 → **0** |
| Local sketches, `qwen2.5vl` | 0/3 built (1/3 graphs accepted) → **0/3 built (2/3 accepted)** | n/a | n/a | n/a | n/a | n/a | n/a | none |
| Cloud `nemotron-3-ultra-550b-a55b:free` (full profile) | 3/3 → **3/3** | 4,060 / 6,073 → 4,450 / 6,075 | 1,849 → 1,811 | 48 → 53 | — | — | 336 s → 472 s | all (cloud) |

Before the `positions` fix (`649a7ae`) the 14b also scored 1/3 (30 calls, 765 s). Median call latency on the 8 GB card: 7b 1.7 s, 14b 15.4 s (max 121 s, the first call loading the model). Each lane ran once, so a single case's pass or fail is not a rate.

The profile removed the bookkeeping: neither local model called a plan, discovery or assembly tool, and both now finish in minutes. The failures that remain are geometry, not tool choice. The 7b gives hole centres measured from the plate's corner ([8, 8], [92, 52] on a 100 × 60 plate) where the tool takes them from the face centre ([-42, -22]); the refusal says so, and it repeated the same centres anyway (11 calls refused as off the face, 4 more that cut nothing). The 14b passed the sensor bracket (countersinks and a slot through the face tool) and failed the other two on an off-face centre and a fillet the kernel refused.

*Sketch reading.* A clean re-run reproduced RC2's three failures; none was a resolver or builder defect. The accepted plate had four corner holes read as a linear row with no spacing, and the resolver asked instead of guessing (a real-FreeCAD regression test pins both the question and that the same graph, once answered, builds one watertight solid). The prompt named each pattern's fields but never what it looks like; it now does. Every wrong callout target is reported in one validation error, each with its fix (the pattern that has the field, the exact bolt-circle callout for PCD text, a bare count belongs in the feature's `count`), and a Ø on a length field is a schema error the repair pass can fix. With these, `qwen2.5vl` reads the plate's corner pattern and the flange's bolt circle correctly; both stop at a question (the plate's edge margin, which it left out; the flange's hole face, given as 'front'). The L-bracket ignored the hint naming its spacing's pattern. No number was supplied or remapped by these changes.

**RC4: the face-origin frame, and a bounded context for every local call.**

*Why.* 15 of the RC3 7b's 22 failed tool calls were one coordinate frame (11 refused as off the face, 4 cuts that removed nothing): hole centres measured from the plate's corner ((8, 52) on a 100 x 60 plate, (60, 25) meaning the middle of a 120 x 50 one) where the tool measures from the face centre. The refusal said so in words; the model never converted. Separately, a Kobayashi Maru run nearly took Ollama down: its model is scripted, but the context distiller ran after every turn through the OpenAI-compatible `/v1` surface, which has no context knob, and Ollama loaded `qwen2.5-coder:14b` at 32,768 tokens (12.8 GB on the 8 GB card).

*What changed* (`6e8a6ae`). `create_freecad_feature_on_face` takes `origin`: `"center"` (the default, unchanged) or `"corner"` (u in [0, W], v in [0, H] from the face's minimum corner). The conversion u - W/2, v - H/2 runs in code at execution time against the real bounding box, on FreeCAD and the mock, so no model does the arithmetic, and a rebuild that lengthens the plate keeps a corner hole at its distance from the corner. A refused centre whose numbers would all fit the face in the other frame now says so and gives them converted: "These numbers look corner-referenced: either pass origin='corner' with these exact values, or use the centred values positions=[[-42, -22], [42, -22], [-42, 22], [42, 22]]." The same hint rides on a cut that removed nothing, and the identical text comes from both engines. The error digest's cap went from 400 to 600 characters, and FreeCAD's temp-file banner is stripped from face errors, because the cut otherwise fell inside the list. A defect found on the way: a hole pattern given only as `positions` could not be replayed, so every turn-2 edit of such a part failed ("can't rebuild"); it now replays. Every plain local completion now goes to Ollama's native `/api/chat` with `num_ctx` (8,192 unless `DANA_OLLAMA_NUM_CTX` says otherwise), and `run_kobayashi_maru.py` takes `--num-ctx`: the distiller's 14b now loads at a context of 8,192, 6.3 GB in VRAM. The minimal profile grew from 948 to 977 tool tokens; the full face tool's schema stays within its ceiling (619 of 621) because the u, v and extent descriptions got shorter, and the offline evals still show 0 of 68 turns over 2,000 with unchanged per-phase peaks.

*RC3 → RC4 on real FreeCAD* (`10b754c` → `6e8a6ae`, $0, the 3-case smoke set, one run each):

| Smoke set, real FreeCAD | Pass rate RC3 → RC4 | Prompt tokens per call, median / max | Tool tokens per call | LLM calls (per turn) | Off-face refusals / cuts that removed nothing | Wall-clock | Calls off the machine |
|---|---|---|---|---|---|---|---|
| Local `qwen2.5-coder:7b` | 0/3 → **1/3** | 1,839 / 2,688 → 2,382 / 4,132 | 948 → 977 | 28 (7.0) → 48 (12.0) | 11 / 4 → **4 / 0** | 95 s → 164 s | 0 → **0** of 48 |
| Local `qwen2.5-coder:14b` | 1/3 → 1/3 | 1,787 / 2,293 → 1,839 / 2,524 | 948 → 977 | 24 (6.0) → 23 (5.8) | 3 / 0 → 4 / 0 | 550 s → 531 s | 0 → **0** of 23 |
| Cloud `nemotron-3-ultra-550b-a55b:free` (full profile) | 3/3 → 2/3 (t2 re-run: 1/1) | 4,450 / 6,075 → 4,344 / 6,132 | 1,811 → 1,838 | 53 (13.2) → 47 (11.8) | 1 / 0 → 0 / 0 | 472 s → 1,085 s | all (cloud) |

The hint did what it was for. On the mounting plate both local models first sent corner centres, were refused, and answered with exactly the converted list the refusal gave; the 7b passed its first smoke case. Neither model chose `origin="corner"` by itself (the cloud model passed `"center"` explicitly twice). What still fails is no longer the frame. The 7b's sensor bracket left out `radius`, the refusal said the countersink "must exceed the hole diameter (0)", and the model raised the countersink diameter from 9 to 37 until the 30-step cap: that message is a product-side lever, since it never names the missing radius. On the hole-spacing plate both models mixed frames or swapped u and v ((60, ±25), (0, ±40)): numbers that fit neither frame, where the hint rightly stays silent. The 14b's mounting plate cut 10 mm holes (the 5 mm diameter sent as the radius), and both models' re-spacing turns tried to edit `positions`, which is not an editable parameter, so re-spacing a positions call still has no zero-token route. The cloud model's failed bracket offered the same capped tool set as in RC3 (9 tools, 1,374 tokens; its own plan left the face tool out); it fetched the tool with `load_specific_tool`, which returns no schema, guessed the arguments, and hit the turn timeout after a provider error. The same case passed on a re-run. Each lane ran once, so a single case's pass or fail is not a rate.

---

## 6. Limitations

- The offline suite uses a scripted model: it measures TolerCAD's loop, gates and geometry, not a model's planning ability. The live benchmark (§5.3) measures that. On real FreeCAD it has two free models so far: three smoke cases at 2–3 repeats, and the full 12 cases on the stronger model: once each in Phases 15 and 16 (9/12, 7/12) and twice in Phase 17 (11/24, with 5 of 12 cases flipping between runs, so a single run cannot rank code versions). Fully air-gapped with the minimal tool profile and RC4's face-origin hints, the local `qwen2.5-coder:14b` and `:7b` each score 1/3 on the smoke set (one run each; the 7b was 0/3 in RC3), failing on argument values (a missing or doubled radius, swapped u and v) rather than tool choice or the coordinate frame; RC1's local numbers were mostly cloud calls. One 12-case run swings by a case or more. With `--engine freecad`, fillets and chamfers are checked as B-rep faces. The mock still leaves them sharp, so a mock run checks them only by lineage.
- Sketch to CAD is deterministic from the Sketch Constraint Graph on, but the graph is still the VLM's reading of the sketch: a misread callout, or one attached to the wrong target, is possible. It covers five base kinds and four hole patterns, and every test uses a scripted VLM reply; a starter live benchmark (three sketches, `scripts/sketch_eval.py --live`) has so far met only a small local VLM: 0/3 built, one graph of three accepted in RC2 and two in RC3, each then stopped by a question rather than a guess.
- The mock engine approximates B-Rep topology with mesh regions; its STEP is a faceted B-rep (planar triangles, no analytic surfaces), fine for viewing and interchange but not a substitute for FreeCAD's exact geometry in production.
- Printability and the DFM gate are geometric heuristics, not a slicer simulation: the wall (1.2 mm) and overhang (2 %) thresholds pass 9 of the 12 known-good reference parts and warn on 3 for real reasons, and a real PrusaSlicer 2.9.7 slices all 12 with no stability issues, so the overhang threshold looks conservative. Neither threshold is calibrated against measured prints yet: the four print-pack parts have been printed on a Prusa MK4S in PLA, but their caliper checklist is still blank, and printer dispatch has only met stand-ins.
- A task's declared tools are never dropped to meet the budget. When a task declares several of the heaviest tools, their schemas are compacted instead (descriptions cut to the first clause, then to placement conventions only; names, types, enums and required flags kept), which fits even the five heaviest into 2,000 tokens; a model sees less prose about those tools on such turns.

---

## Code map

| Concern | Where |
|---|---|
| Turn loop, FSM, tool budget | `dana/api/server.py`, `dana/core/react_dispatch.py`, `dana/tools/schema_minify.py` |
| Routing | `routing_config.yaml`, `dana/core/llm_router.py`, `dana/core/model_provider.py` |
| CAD engine, IR, templates | `dana/plugins/freecad/engine.py`, `ir.py`, `templates/` |
| Macro export, skills, rebuild | `py_export.py`, `skill_compiler.py`, `rebuild.py` |
| Manufacturing | `dana/plugins/manufacturing/`, `dana/plugins/freecad/printability.py`, `techdraw_export.py`, `dana/tools/urdf_builder.py` |
| Mock engine | `dana/platform/mock.py` |
| Evaluation | `tests/evals/eval_harness.py`, `scripts/run_offline_evals.py`; live: `tests/evals/live_harness.py`, `live_cases.py`, `scripts/live_check.py` |
