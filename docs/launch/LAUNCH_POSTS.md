# TolerCAD v1.1 launch posts and release commands

Founder/contact: Amirhosein Mohaddesi — [LinkedIn](https://www.linkedin.com/in/amohaddesi/)

**Media to attach.** The four print photos are in the repo at `website/public/images/prints/` (`t1_mounting_plate_print.jpg`, `t2_cable_clamp_print.jpg`, `t2_enclosure_print.jpg`, `t3_hole_spacing_fillets_print.jpg`; EXIF already stripped). A print-bed clip, if you have one, goes in `C:\Users\Amix\Desktop\TolerCAD_Print_Videos\ready_for_launch\` (kept outside git). The DFM drawer with the Print Readiness card is `website/public/images/toler-cad-dfm-breakdown.png`.

**Numbers used below** are from the v1.1.0 release notes, which state each number's scope:
- 2,052 pytest tests passed, 3 skipped
- 0/68 offline turns over 2,000 tool-schema tokens; 0 tokens added in v1.1; minimal profile 977
- analytical estimates within 2.0 % of real MK4S slices
- 4 parts → 2 plates under a 110-minute cap, sliced at 97.5 and 80.7 min
- 0 of 71 RC4 local calls off-machine

## LinkedIn

**Post:**

I took the parts my open-source CAD tool designs to a public library and printed them.

TolerCAD (by Tolerium) is my mechanical CAD project where an LLM proposes operations and deterministic Python owns every number. In v1.0 it produced verified FreeCAD solids and a slicer dry run. So I took the four benchmark parts to the library's Prusa MK4S, and printed all four in PLA. 📸 [attach the 4 print photos, or the print-bed clip]

The print run showed me the gap between "verified STL" and "printing":
- the slicer's command line silently fell back to a default 200 mm printer unless its profiles were flattened by hand;
- four parts had to share plates;
- every job had a hard 2-hour limit.

v1.1 turns that friction into code, still with zero LLM calls:
- Six printer profiles (Prusa, Bambu, Voron, UltiMaker, generic Marlin) plus your own; printers ranked per part by bed fit, enclosure need and time cap.
- A Print Readiness card: time, filament, supports, brim, each with its reason, and a badge saying whether a real slicer verified the numbers. Switching printers sends no request to the model.
- Deterministic .3MF plate packing under a time cap: the four parts became 2 plates, which PrusaSlicer sliced in place at 97.5 and 80.7 min, under the 2-hour limit.
- G-code only after you confirm the exact machine, and only from a real slicer.

The evidence and the limits are both public. 2,052 tests pass; 0 tokens were added to the LLM tool schemas; the analytical estimate is within 2 % of real MK4S slices. The parts are printed but not caliper-measured yet. Third-party slicers beyond PrusaSlicer are covered by the standard 3MF format and a scripted CLI test, not by hands-on runs.

Product: https://tolerium.github.io/tolercad/
Code and release notes: https://github.com/tolerium/tolercad
Founder/contact: Amirhosein Mohaddesi — https://www.linkedin.com/in/amohaddesi/

## Show HN

**Title:** Show HN: TolerCAD v1.1 – LLM-assisted CAD where code owns the numbers, now with print readiness

**Post:**

TolerCAD is an open-source (AGPL-3.0) mechanical CAD workflow:
- an LLM proposes operations;
- deterministic Python parses dimensions, rebuilds parameters and checks geometry on headless FreeCAD;
- every export goes through a DFM gate.

For v1.1 I printed the four benchmark parts on a public-library Prusa MK4S [photos on the product page]. Three things stood in the way:
- **G-code is machine-specific.** PrusaSlicer's CLI `--printer-profile` silently fell back to "- default FFF -" (a 200 mm bed), so a slice is now only called verified when the G-code header names the expected printer.
- **Several parts had to share a plate.**
- **The library caps each job at 2 hours.**

What v1.1 adds, all deterministic and outside the LLM's tool schemas (0 tokens added; 0/68 offline turns over the 2,000-token budget):
- **Profiles:** six printer profiles plus JSON/YAML custom profiles, and a pass/warn/reject printer recommendation.
- **Supports:** an overhang needs support when it reaches more than 6 mm from the wall or bed it builds from. That is half a 12 mm bridge, a hole roof up to about Ø17, or a 6 mm cantilever. All four printed parts pass; synthetic cantilevers and wide bores are flagged.
- **Analytical estimates:** half the profile's flow ceiling plus 7 s per layer, within 2.0 % of real MK4S slices on the four parts. Every estimate is labelled slicer-verified or analytical.
- **Plate packing:** MaxRects packing onto the fewest plates under a time cap, written as standard .3MF. Four parts on an MK4S under 110 min gave 2 plates, sliced in place at 97.5 / 80.7 min.
- **G-code:** gated behind an explicit machine confirmation and a real slicer. The API returns 400 without the confirmation and 503 without a slicer, and TolerCAD never fabricates G-code.

Limits: the printed parts are not caliper-measured yet. OrcaSlicer, Bambu Studio and Cura are covered by the 3MF spec and a scripted CLI test, not hands-on runs. Out of the box, G-code export has presets for the MK4S only.

- Site: https://tolerium.github.io/tolercad/
- Repo and v1.1.0 notes: https://github.com/tolerium/tolercad
- White Paper: https://github.com/tolerium/tolercad/blob/main/docs/WHITE_PAPER.md

## r/FreeCAD

**Suggested title:** Printed the parts my FreeCAD-based CAD pipeline designs, then built a brand-agnostic print-readiness check from what went wrong

**Post:**

TolerCAD drives headless FreeCAD (`FreeCADCmd`) from typed operations, checks the B-rep (valid, closed, single solid, STEP round trip), and runs a DFM gate on every export. I printed its four benchmark parts on a Prusa MK4S in 0.20 mm PLA. [attach photos: plate, cable clamp, enclosure with its 1 mm lip, filleted plate]

The DFM gate had warned about three features, and all of them printed: [say whether you used supports]
- the clamp's side bore;
- the enclosure's thin lip and window;
- the plate's bottom fillets.

PrusaSlicer also reports no stability issue on them without supports. So v1.1's support check measures something more useful than overhang share. Each overhang region gets anchored edges (resting on the bed, or with solid probed just below), and the check measures how far the region reaches from them. The clamp's Ø10.6 bore roof reaches 3.5 mm and passes; a 15 mm cantilever is flagged.

Also new:
- six printer profiles, plus your own;
- deterministic .3MF plate packing under a per-job time cap;
- G-code only after an explicit machine confirmation.

Calipers come next: the checklist is still blank, so the wall threshold isn't calibrated against measurements yet.

Site: https://tolerium.github.io/tolercad/ · Repo: https://github.com/tolerium/tolercad

## r/LocalLLaMA

**Suggested title:** Keeping the LLM out of the numbers: v1.1 of my CAD agent adds print planning with 0 tool-schema tokens

**Post:**

TolerCAD is a CAD agent built around one rule: the model chooses operations, code owns every number.

**The budgets:**
- Tool schemas stay under 2,000 tokens per turn; the offline suite records 0/68 turns over budget.
- The minimal profile for small local models is 977 tokens.
- On the RC4 air-gap audit, 0 of 71 local Qwen calls left the machine (8 GB RTX 2080 SUPER).

**v1.1 adds a whole print-planning stack without growing those budgets at all:**
- printer and material profiles;
- support and brim analysis;
- plate packing under a time cap;
- gated G-code.

It runs as plain REST plus a UI card. Switching printers sends no WebSocket frame and makes no LLM call; a parameter rebuild refreshes it for 0 tokens.

Motivation: I printed the four benchmark parts on a library Prusa MK4S [attach photos/video]. A model guessing print times or support needs is exactly the failure mode the project exists to avoid. The analytical estimator lands within 2 % of real slices and labels itself as analytical. Local models still score only 1/3 on the real-FreeCAD smoke set, and the README says so.

Repo: https://github.com/tolerium/tolercad · Benchmarks: https://tolerium.github.io/tolercad/benchmarks

## r/robotics

**Suggested title:** From text to printed robot-ready parts: deterministic CAD, DFM, and now print plates under a 2-hour makerspace cap

**Post:**

If you prototype robot brackets, clamps and enclosures at a makerspace, the hard part is often the last step rather than CAD itself: which printer, which plate, and will it finish inside the time slot.

TolerCAD already exported URDF, a costed BOM with a tip-over check, and STEP/STL from verified FreeCAD solids. v1.1 adds deterministic print readiness for six common printers, and packs parts onto .3MF plates that each fit a per-job time cap. Our four test parts became two plates under a 2-hour library limit (97.5 and 80.7 min when sliced). All four are printed on a Prusa MK4S. [attach photos/video]

No LLM call is involved in any of it. G-code is only exported after you confirm the exact machine, through a real slicer.

Repo: https://github.com/tolerium/tolercad · Site: https://tolerium.github.io/tolercad/

## Release commands (PowerShell, repo root)

These have not been run. They assume the GitHub CLI; install it once with `winget install --id GitHub.cli; gh auth login`.

1. Push `main`. Build, the website deploy and the Hugging Face sync run automatically. Watch Build:

   ```powershell
   git push origin main
   gh run watch --repo tolerium/tolercad $(gh run list --repo tolerium/tolercad --workflow build.yml --branch main --limit 1 --json databaseId -q '.[0].databaseId')
   ```

2. Tag `v1.1.0` on that commit and push the tag on its own. The Release workflow runs the full suite, packages `dana-engine-v1.1.0.tar.gz` and creates the release:

   ```powershell
   git tag -a v1.1.0 -m "TolerCAD v1.1.0" main
   git push origin v1.1.0
   gh run watch --repo tolerium/tolercad $(gh run list --repo tolerium/tolercad --workflow release.yml --limit 1 --json databaseId -q '.[0].databaseId')
   ```

3. Replace the auto-generated notes with the prepared ones:

   ```powershell
   gh release edit v1.1.0 --repo tolerium/tolercad --title "TolerCAD v1.1.0" --notes-file docs/launch/RELEASE_v1.1.0.md
   ```

   To paste the notes by hand instead, copy them as UTF-8. Windows PowerShell 5.1 otherwise reads the file in the ANSI code page and mangles `—`, `≤`, `°` and `Ø`:

   ```powershell
   Get-Content docs\launch\RELEASE_v1.1.0.md -Raw -Encoding UTF8 | Set-Clipboard
   ```

4. Optional: attach the processed print-bed video to the release:

   ```powershell
   gh release upload v1.1.0 (Get-ChildItem "$env:USERPROFILE\Desktop\TolerCAD_Print_Videos\ready_for_launch\*.mp4").FullName --repo tolerium/tolercad
   ```
