# TolerCAD v1.1 issue drafts

The following are ready-to-file issue bodies based on the RC4 open levers documented in the White Paper and Agent Handoff.

## 1. Make missing countersink radius refusals actionable

**Area:** `create_freecad_feature_on_face` argument validation

### Problem

When a circular cut supplies `countersink_diameter` but omits `radius`, validation currently reports a hole diameter of `0`. It does not clearly say that `radius` is the missing through-hole field, so a model can retry by changing the countersink diameter rather than supplying the required radius.

### Reproduction

Call the face-feature tool with `shape="circle"`, `operation="cut"`, a positive `countersink_diameter`, and no `radius`. The rejection should identify the missing field instead of presenting `0` as the hole diameter.

### Acceptance criteria

- The refusal explicitly states that a positive `radius` is required for the through-hole.
- The message distinguishes the through-hole radius from the countersink cone diameter and states `countersink_diameter > 2 × radius`.
- Add focused tests for a missing radius, a diameter at or below the boundary, and a valid countersink; preserve the current geometry and schema behavior for valid calls.

## 2. Support turn-two spacing edits for face-feature `positions`

**Area:** Parameters panel, `update_cad_parameters`, and deterministic rebuild

### Problem

`create_freecad_feature_on_face` can create a multi-hole feature from `positions=[[u, v], ...]`, and RC4 made positions-only records replayable. However, the `positions` array itself is not exposed as an editable parameter. A follow-up request to change spacing in turn two therefore has no zero-LLM parameter-edit route.

### Expected behavior

For a face-feature call with a positions array, expose a stable editable value (or equivalent pitch/spacing controls) through the existing parameter and rebuild path. Applying a spacing change should update the feature without another LLM call and preserve dependent operations.

### Acceptance criteria

- A reference case builds two holes 80 mm apart from one positions-backed face feature, then changes them to 90 mm apart in turn two with one parameter update and zero LLM calls.
- The rebuilt result retains one valid solid, the expected hole count and centres, and downstream fillets or chamfers.
- Cover serialization/replay and the real FreeCAD B-rep path; keep existing placement-based edits working.

## 3. Return usable schema information from `load_specific_tool`

**Area:** lazy tool loading and provider-safe tool-call continuation

### Problem

`load_specific_tool` confirms that a tool is unlocked and includes its id in `unlocked_tools`, but its direct result does not contain the tool's argument schema. The schema is normally injected on the next model turn; when that continuation is interrupted by a provider error, the model can be left without actionable argument details and may guess.

### Expected behavior

Return the loaded tool's compact, authoritative schema in the tool result, or use an equivalent provider-safe continuation that makes the schema available before the model is asked to call the tool.

### Acceptance criteria

- A valid tool load exposes its name, required arguments, types, and relevant enums in a form the next model step can use.
- Unknown tool ids remain a hard refusal, and a loaded tool still passes normal dispatch validation.
- Keep returned schema material within the documented 2,000-token cloud ceiling and 1,000-token minimal-profile ceiling; test both normal and interrupted-continuation paths.
