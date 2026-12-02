# TolerCAD launch posts and transfer checklist

Founder/contact: Amirhosein Mohaddesi — [LinkedIn](https://www.linkedin.com/in/amohaddesi/)

## Show HN

**Title:** Show HN: TolerCAD – deterministic CAD workflow with FreeCAD B-rep and DFM checks

**Post:**

I built TolerCAD, an open-source mechanical CAD workflow where an LLM proposes operations but deterministic Python owns dimensions, rebuilds, and geometry checks. The pipeline uses a typed sketch-constraint graph, headless FreeCAD, and an export-time DFM gate.

The Parameters panel rebuilds a recorded design without another LLM call. In the verified offline suite, 7/7 scripted tasks passed and 0/68 turns exceeded 2,000 tool-schema tokens (peak 1,850). Real FreeCAD live-model results are less tidy: Phase 17 scored 11/24 case-runs across two runs per part, with five cases changing outcome between runs. The benchmark page keeps those denominators visible.

The project is AGPL-3.0. The internal Python package remains `dana` for v1.0 stability. The hosted demo is a legacy mock-engine deployment; the four product-gallery meshes are from verified FreeCAD print-pack exports.

- Product and benchmark site: https://tolerium.github.io/tolercad/
- Repository: https://github.com/tolerium/tolercad
- White Paper: https://github.com/tolerium/tolercad/blob/main/docs/WHITE_PAPER.md

Feedback on the CAD workflow, DFM gate, or benchmark design is welcome.

## LinkedIn — engineering / recruiter announcement

**Post:**

I’m launching TolerCAD, an open-source engineering project from Tolerium: deterministic AI for mechanical CAD and manufacturing.

The design rule is simple: the model proposes; Python owns the numbers. TolerCAD turns text or a drawing into recorded CAD operations, verifies geometry with FreeCAD, and checks exports through a DFM pipeline. Parameter edits rebuild with zero LLM calls.

Evidence and limits are both public:

- 1,983 pytest passes, 3 skips; 7/7 offline tasks.
- 0/68 offline turns over 2,000 tool-schema tokens; peak 1,850.
- 12/12 scripted reference solutions pass on real FreeCAD.
- The Phase 17 live-model benchmark scored 11/24 case-runs; five cases changed outcome between runs.
- RC4 local smoke runs sent 0/71 calls off-machine; each tested Qwen size passed 1/3 cases.
- PrusaSlicer 2.9.7 sliced all 12 calibration parts. The four print-pack parts have been printed on a Prusa MK4S in PLA; caliper measurements are not logged yet.

The repo is AGPL-3.0. The `dana` Python package and `DANA_*` configuration remain unchanged for v1.0 stability.

Product: https://tolerium.github.io/tolercad/

Code and audit trail: https://github.com/tolerium/tolercad
Founder/contact: Amirhosein Mohaddesi — https://www.linkedin.com/in/amohaddesi/

## r/FreeCAD and r/LocalLLaMA

**Suggested title:** I built an open-source text/sketch-to-CAD pipeline with deterministic FreeCAD checks — looking for technical feedback

**Post:**

I’m sharing TolerCAD, an AGPL-3.0 project that uses a language model to propose CAD operations while deterministic Python parses dimensions, rebuilds parameters, and checks geometry in FreeCAD.

For FreeCAD users: the DFM report is a gate, not a claim that every warning means a print failure. PrusaSlicer 2.9.7 sliced all 12 reference parts; it reported no stability warnings, while the gate warns on three parts. I have printed the four print-pack parts on a Prusa MK4S in PLA, but I have not logged caliper measurements yet, so the thresholds still need caliper-backed validation.

For local-model users: the RC4 air-gap audit recorded 0 of 71 calls off-machine with an 8 GB RTX 2080 SUPER and local Qwen models. Each model passed 1 of 3 real-FreeCAD smoke cases, so this is not a claim that small local models are reliable at CAD.

The Parameters panel rebuilds from the recorded design without another model call. The hosted demo uses a mock CAD engine; the product gallery shows separate print-pack STLs replayed and checked on real FreeCAD.

- Site: https://tolerium.github.io/tolercad/
- Repo: https://github.com/tolerium/tolercad
- White Paper and benchmark caveats: https://github.com/tolerium/tolercad/blob/main/docs/WHITE_PAPER.md

I’d especially value feedback on whether the constraint-graph boundary and DFM warnings are useful to practitioners.

## Manual GitHub setup and release commands

GitHub organization creation is done in the web UI. Repository transfer can be done either there or with GitHub's documented REST endpoint through `gh api`; the following commands are copy-pasteable in PowerShell from the local repository root.

1. Confirm the GitHub account you intend to use:

   ```powershell
   gh auth status
   ```

2. Create the free organization at <https://github.com/settings/organizations>. Choose **New organization**, select the plan, and set the organization name/slug to **Tolerium / `tolerium`**.
3. Transfer and rename the existing repository using the documented [GitHub REST API](https://docs.github.com/en/rest/repos/repos#transfer-a-repository):

   ```powershell
   gh api --method POST repos/Cascade-Router/Dana/transfer --field new_owner=tolerium --field new_name=tolercad
   ```

   Alternatively, transfer it from <https://github.com/Cascade-Router/Dana/settings> → **Settings → General → Danger Zone → Transfer ownership**. Enter `tolerium` as the new owner and `tolercad` as the repository name if prompted. The transfer requires the appropriate repository and organization permissions.

4. Confirm the destination, then point the local checkout at it and publish the current `main` branch:

   ```powershell
   gh repo view tolerium/tolercad
   git remote set-url origin https://github.com/tolerium/tolercad.git
   git remote -v
   git push --set-upstream origin main
   ```

5. Create and push the release tag:

   ```powershell
   git tag -a v1.0.0 -m "TolerCAD v1.0.0"
   git push origin v1.0.0
   ```

6. Publish the release from the prepared notes:

   ```powershell
   gh release create v1.0.0 --repo tolerium/tolercad --title "TolerCAD v1.0.0" --notes-file docs/launch/RELEASE_v1.0.0.md
   ```

7. After the transfer, open the three v1.1 issues:

   ```powershell
   gh issue create --repo tolerium/tolercad --title "Improve missing-radius hint for countersinks" --body "When a face cut supplies countersink_diameter without radius, identify radius as required and explain countersink_diameter > 2 x radius. Add missing, boundary, and valid-input tests."
   gh issue create --repo tolerium/tolercad --title "Support turn-two spacing edits for positions arrays" --body "Expose positions-backed face-feature hole centres or pitch as deterministic parameters so turn two can change spacing with zero LLM calls. Preserve one valid solid and downstream features."
   gh issue create --repo tolerium/tolercad --title "Return usable schema from load_specific_tool" --body "Include compact authoritative argument schema in the lazy-load result or a provider-safe continuation. Preserve hard rejection for unknown tools and the cloud/minimal token ceilings."
   ```

The commands above are instructions only; they have not been executed. No remote, push, tag, or GitHub issue is created by this launch kit.
