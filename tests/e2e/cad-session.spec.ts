import { expect, type Page, test } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";

/**
 * A whole CAD session in the browser, against tests/e2e/mock_backend.py: the
 * real dana.api.server with the trimesh mock engine and a scripted LLM that
 * goes through the real gates (load_capability -> create_plan -> load_specific_tool
 * -> tools) and streams its reply slowly. Covers what was only
 * typechecked before: streamed assistant_delta text, usage_update in the
 * CostBar, the Deliverables bar (macro export, mesh, BOM popover) and the
 * Parameters tab's zero-token rebuild.
 */

const API_BASE = "http://127.0.0.1:8765";
const PLATE_REPLY =
  "Built a 60 x 40 x 5 mm plate and chamfered its top edges by 1 mm. Every dimension is editable in the Parameters tab.";
const CAPTURE_ASSETS = process.env.TOLERCAD_CAPTURE_ASSETS === "1";
const ASSET_DIR = resolve(process.cwd(), "../website/public/images");

if (CAPTURE_ASSETS) {
  test.use({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
}

// Every test here drives a full session against the ONE shared mock backend
// (rebuilds, mesh rewrites, plate exports). Run in parallel they raced: about
// one run in two lost a rebuild wait or got ERR_CONTENT_LENGTH_MISMATCH on a
// mesh being rewritten. Serial keeps the other spec files parallel.
test.describe.configure({ mode: "serial" });

async function captureAsset(page: Page, filename: string): Promise<void> {
  if (!CAPTURE_ASSETS) return;
  await mkdir(ASSET_DIR, { recursive: true });
  await page.addStyleTag({ content: ".mesh-history-picker { display: none !important; }" });
  await page.screenshot({
    path: resolve(ASSET_DIR, filename),
    animations: "disabled",
    scale: "device",
  });
}

type Session = { consoleErrors: string[]; sentFrames: string[]; openedUrls: () => Promise<string[]> };

async function openCadSession(page: Page): Promise<Session> {
  const consoleErrors: string[] = [];
  const sentFrames: string[] = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => consoleErrors.push(err.message));
  page.on("websocket", (ws) => ws.on("framesent", (frame) => sentFrames.push(String(frame.payload))));
  // DeliverablesBar downloads through window.open; record instead of opening tabs.
  await page.addInitScript(() => {
    const opened: string[] = [];
    (window as unknown as { __opened: string[] }).__opened = opened;
    window.open = ((url?: string | URL) => {
      opened.push(String(url));
      return null;
    }) as typeof window.open;
  });

  await page.goto("/");
  await page.getByRole("button", { name: /CAD/ }).click();
  await page.locator(".viewer3d canvas").waitFor({ state: "visible", timeout: 15_000 });
  await expect(page.getByRole("button", { name: "Send" })).toBeEnabled({ timeout: 15_000 });
  // Layout regressions found by this spec at the default 1280x720: the
  // composer used to overflow so the 3D canvas covered Send, and the "no
  // blueprint" placeholder showed over the canvas in 3D mode.
  const composer = page.locator(".chat-panel__composer");
  expect(await composer.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(0);
  await expect(page.locator(".blueprint-viewer__placeholder")).toBeHidden();
  return {
    consoleErrors,
    sentFrames,
    openedUrls: () => page.evaluate(() => (window as unknown as { __opened: string[] }).__opened),
  };
}

async function send(page: Page, text: string): Promise<void> {
  await page.getByPlaceholder("Ask TolerCAD to do something...").fill(text);
  await page.getByRole("button", { name: "Send" }).click();
}

// At 1280x720 the Terminal tab used to be clipped off the dock's right edge
// (reachable only by scrolling the tab bar). Run once the Plan and Parameters
// badges are showing, which is when the tabs are widest.
async function expectInspectorTabsFit(page: Page): Promise<void> {
  const tabbar = page.locator(".inspector-dock__tabbar");
  expect(await tabbar.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(0);
  const bar = (await tabbar.boundingBox())!;
  const viewport = page.viewportSize()!;
  for (const label of ["Topology", "Plan", "Parameters", "Terminal"]) {
    const tab = page.locator(".inspector-dock__tab", { hasText: label });
    const box = (await tab.boundingBox())!;
    expect(box.x, label).toBeGreaterThanOrEqual(bar.x);
    expect(box.x + box.width, label).toBeLessThanOrEqual(Math.min(bar.x + bar.width, viewport.width));
    await tab.click();
    await expect(tab).toHaveClass(/inspector-dock__tab--active/);
  }
}

function expectNoConsoleErrors(errors: string[]): void {
  expect(errors, `unexpected console errors: ${JSON.stringify(errors, null, 2)}`).toEqual([]);
}

test("a plate session streams its reply, fills the CostBar, exports a macro and rebuilds for 0 tokens", async ({
  page,
}) => {
  test.setTimeout(180_000);
  const session = await openCadSession(page);
  await send(page, "Build a 60 x 40 x 5 mm plate with a 1 mm chamfer on the top edges");

  // --- streaming: partial text first, then replaced by the final message ---
  const streaming = page.locator(".chat-panel__bubble--streaming");
  await expect(streaming).toContainText("Built a", { timeout: 60_000 });
  const partial = (await streaming.innerText()).trim();
  expect(partial.length).toBeLessThan(PLATE_REPLY.length);
  expect(PLATE_REPLY.startsWith(partial)).toBe(true);

  const finalBubble = page.locator(".chat-panel__bubble--assistant", { hasText: PLATE_REPLY });
  await expect(finalBubble).toHaveCount(1, { timeout: 30_000 });
  await expect(streaming).toHaveCount(0);

  // --- usage_update -> CostBar ---
  await expect(page.locator(".cost-bar__model")).toHaveText("e2e/scripted-model");
  await expect(page.locator(".cost-bar__total")).toHaveText(/^\$0\.0\d{3}$|^\$0\.\d{2}$/);

  // --- Deliverables bar renders every control without overflowing ---
  const bar = page.locator(".deliverables-bar");
  await expect(bar).toBeVisible();
  for (const name of ["Macro .py", "STEP", "Blueprint", "PDF", "DXF", "BOM ▾"]) {
    await expect(bar.getByRole("button", { name, exact: true })).toBeVisible();
  }
  const meshButton = bar.getByRole("button", { name: /^(STL|GLB)$/ });
  await expect(meshButton).toBeEnabled({ timeout: 15_000 });
  // STEP too, without FreeCAD: the mock writes a faceted B-rep.
  await expect(bar.getByRole("button", { name: "STEP", exact: true })).toBeEnabled({ timeout: 15_000 });
  const overflow = await bar.evaluate((el) => el.scrollWidth - el.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);

  // --- Macro export: export_python_script -> python_script_exported -> download ---
  await bar.getByRole("button", { name: "Macro .py" }).click();
  await expect.poll(session.openedUrls, { timeout: 15_000 }).toContainEqual(
    expect.stringMatching(/\/api\/cad\/artifacts\/[^/]+\.py\/download\?session_id=/)
  );
  expect(session.sentFrames.some((f) => f.includes('"export_python_script"'))).toBe(true);
  const macroUrl = (await session.openedUrls()).find((u) => u.includes(".py/download"))!;
  const macro = await page.request.get(new URL(macroUrl, API_BASE).toString());
  expect(macro.status()).toBe(200);
  const macroText = await macro.text();
  expect(macroText).toContain("import FreeCAD");
  expect(macroText).toContain("Plate");
  await expect(bar.getByRole("button", { name: "Macro .py" })).toBeEnabled();

  await expectInspectorTabsFit(page);
  await page.getByRole("button", { name: /Parameters/ }).first().click();

  // --- DFM chip (Phase 18): live after the geometry calls, and clickable ---
  const dfmChip = bar.getByRole("button", { name: /^DFM / });
  await expect(dfmChip).toBeVisible({ timeout: 15_000 });
  await dfmChip.click();
  const drawer = page.getByRole("dialog", { name: "DFM breakdown" });
  await expect(drawer).toBeVisible();
  for (const check of ["B-rep valid and closed", "Single solid", "Watertight mesh", "Minimum wall", "Overhang",
                       "Build volume", "Slicer dry run"]) {
    await expect(drawer.locator(".deliverables-bar__dfm-name", { hasText: check })).toHaveCount(1);
  }
  await expect(drawer.locator(".deliverables-bar__dfm-check", { hasText: "Build volume" })).toContainText(
    "60 x 40 x 5 mm in 220 x 220 x 250 mm"
  );
  await expect(drawer.locator(".deliverables-bar__dfm-check", { hasText: "Minimum wall" })).toContainText(/mm at \(/);
  const slicerCheck = drawer.locator(".deliverables-bar__dfm-check", { hasText: "Slicer dry run" });
  await expect(slicerCheck).toContainText(/prusa:.*\d+ min,.*g/i);
  const drawerBox = (await drawer.boundingBox())!;
  const viewport = page.viewportSize()!;
  expect(drawerBox.x).toBeGreaterThanOrEqual(0);
  expect(drawerBox.x + drawerBox.width).toBeLessThanOrEqual(viewport.width);
  const readiness = drawer.getByRole("region", { name: "Print readiness" });
  const filamentPill = readiness.locator(".print-ready__pill", { hasText: "Filament" });
  await expect(filamentPill).toContainText(/\d+\.\d g/, { timeout: 15_000 });
  const gramsBefore = Number.parseFloat((await filamentPill.locator("strong").innerText()).replace(" g", ""));
  await readiness.scrollIntoViewIfNeeded();
  await captureAsset(page, "toler-cad-dfm-breakdown.png");
  await dfmChip.click();
  await expect(drawer).toBeHidden();

  // --- Parameters tab: units, dressup warning, edit, Apply & Rebuild ---
  await page.getByRole("button", { name: /Parameters/ }).first().click();
  await captureAsset(page, "toler-cad-workspace-parameters.png");
  // A name prefix: the warning icon's label is part of the input's accessible name.
  const length = page.getByRole("spinbutton", { name: /^Plate\.length/ });
  await expect(length).toHaveValue("60");
  await expect(page.locator(".parameters-tab__unit").first()).toHaveText("mm");
  await expect(page.locator(".parameters-tab__warning").first()).toBeVisible();

  await length.fill("80");
  const apply = page.getByRole("button", { name: "Apply & Rebuild (0 LLM calls)" });
  await expect(apply).toBeEnabled();
  await apply.click();
  await expect(page.locator(".parameters-tab__status")).toHaveText(/^Rebuilt/, { timeout: 30_000 });
  await expect(length).toHaveValue("80");
  await expect(page.locator(".cost-bar__rebuilds")).toHaveText("+1 free rebuild");
  expect(session.sentFrames.some((f) => f.includes('"type":"rebuild"'))).toBe(true);
  // The rebuild re-ran the DFM gate: the drawer shows the new size.
  await dfmChip.click();
  await expect(drawer).toBeVisible();
  await expect(drawer.locator(".deliverables-bar__dfm-check", { hasText: "Build volume" })).toContainText(
    "80 x 40 x 5 mm in 220 x 220 x 250 mm"
  );
  // ...and Print Readiness re-checked the rebuilt mesh: a longer plate needs more filament.
  await expect
    .poll(async () => Number.parseFloat((await filamentPill.locator("strong").innerText()).replace(" g", "")), {
      timeout: 15_000,
    })
    .toBeGreaterThan(gramsBefore * 1.2);
  await dfmChip.click();

  // --- Reset to the agent's design: the changed field shows its baseline,
  // one click rebuilds back to it, still for 0 tokens ---
  await expect(page.locator(".parameters-tab__was").first()).toHaveText("was 60 mm");
  const resetAll = page.getByRole("button", { name: /Reset all to TolerCAD's design \(1 changed, 0 tokens\)/ });
  await expect(resetAll).toBeEnabled();
  await resetAll.click();
  await expect(length).toHaveValue("60", { timeout: 30_000 });
  await expect(page.locator(".parameters-tab__status")).toHaveText(/^Rebuilt/);
  await expect(page.locator(".cost-bar__rebuilds")).toHaveText("+2 free rebuilds");
  await expect(resetAll).toHaveCount(0);
  await expect(page.locator(".parameters-tab__was")).toHaveCount(0);

  // The per-field reset puts the baseline back into the input for review.
  await length.fill("70");
  await apply.click();
  await expect(length).toHaveValue("70", { timeout: 30_000 });
  await page.getByRole("button", { name: "Reset Plate.length to 60" }).click();
  await expect(length).toHaveValue("60");
  await expect(apply).toBeEnabled();

  expectNoConsoleErrors(session.consoleErrors);
});

test("the DFM drawer's Print Readiness card switches printers and exports a plate with 0 LLM calls", async ({
  page,
}) => {
  test.setTimeout(120_000);
  const session = await openCadSession(page);
  await send(page, "Build a 60 x 40 x 5 mm plate with a 1 mm chamfer on the top edges");
  await expect(page.locator(".chat-panel__bubble--assistant", { hasText: PLATE_REPLY })).toHaveCount(1, {
    timeout: 90_000,
  });
  const bar = page.locator(".deliverables-bar");
  const dfmChip = bar.getByRole("button", { name: /^DFM / });
  await expect(dfmChip).toBeVisible({ timeout: 15_000 });
  await dfmChip.click();
  const card = page.getByRole("dialog", { name: "DFM breakdown" }).getByRole("region", { name: "Print readiness" });

  await expect(card.locator(".print-ready__status")).toHaveText("Ready", { timeout: 15_000 });
  await expect(card.locator(".print-ready__badge")).toHaveText(/Analytical estimate|Slicer verified/);
  for (const [pill, value] of [["Time", /\d+ min|\dh/], ["Filament", / g$/], ["Supports", "None"], ["Brim", "None"]]) {
    await expect(card.locator(".print-ready__pill", { hasText: pill }).locator("strong")).toHaveText(value);
  }

  // Switching printer, material and layer is deterministic: no websocket traffic.
  const framesBefore = session.sentFrames.length;
  await card.getByLabel("Printer", { exact: true }).selectOption("bambu_a1_mini");
  await card.getByLabel("Material", { exact: true }).selectOption("abs");
  await expect(card.locator(".print-ready__note--warn", { hasText: "needs an enclosure" })).toBeVisible();
  await card.getByLabel("Layer height", { exact: true }).selectOption("0.28");
  await expect(card.locator(".print-ready__badge")).toHaveText("Analytical estimate");
  await expect(card.locator(".print-ready__status")).toHaveText("Needs attention");
  expect(session.sentFrames.length).toBe(framesBefore);

  // Export .3MF Plate: two copies on the A1 mini, one downloadable plate.
  await card.getByLabel("Quantity", { exact: true }).fill("2");
  await card.getByRole("button", { name: "Export .3MF Plate" }).click();
  await expect(card.getByRole("list", { name: "Packed plates" })).toContainText("Plate 1: 2 parts");
  const plateUrl = (await session.openedUrls()).find((u) => u.includes(".3mf/download"))!;
  const plate = await page.request.get(new URL(plateUrl, API_BASE).toString());
  expect(plate.status()).toBe(200);
  expect(plate.headers()["content-type"]).toBe("model/3mf");

  // G-code stays locked until the user confirms the machine; with no slicer
  // profile for the A1 mini the server refuses instead of inventing G-code.
  const gcode = card.getByRole("button", { name: "Export .gcode (for selected printer)" });
  await expect(gcode).toBeDisabled();
  await card.getByLabel("I confirm this matches my exact printer, nozzle, and material").check();
  await expect(gcode).toBeEnabled();
  await gcode.click();
  await expect(card.getByRole("status")).toContainText("never writes G-code without a real slicer");
  expect(session.sentFrames.length).toBe(framesBefore);

  const drawerBox = (await page.getByRole("dialog", { name: "DFM breakdown" }).boundingBox())!;
  expect(drawerBox.x + drawerBox.width).toBeLessThanOrEqual(page.viewportSize()!.width);
  // The one expected console error is the browser logging that refusal's 503.
  expectNoConsoleErrors(session.consoleErrors.filter((e) => !/status of 503/.test(e)));
});

test("an assembly session's BOM popover opens inside the viewport with its stats", async ({ page }) => {
  test.setTimeout(180_000);
  const session = await openCadSession(page);
  await send(page, "Model a stand and give me its BOM");
  await expect(page.locator(".chat-panel__bubble--assistant", { hasText: "bill of materials is ready" })).toHaveCount(
    1,
    { timeout: 60_000 }
  );

  const bomButton = page.locator(".deliverables-bar").getByRole("button", { name: "BOM ▾" });
  await expect(bomButton).toBeEnabled();
  await bomButton.click();
  const popover = page.getByRole("dialog", { name: "Bill of materials summary" });
  await expect(popover).toBeVisible();
  await expect(popover).toContainText("Stand");
  await expect(popover.locator("dt", { hasText: "Parts" }).locator("+ dd")).toHaveText("2");
  await expect(popover.getByRole("button", { name: "Download CSV" })).toBeEnabled({ timeout: 15_000 });

  const box = await popover.boundingBox();
  const viewport = page.viewportSize()!;
  expect(box).not.toBeNull();
  expect(box!.x).toBeGreaterThanOrEqual(0);
  expect(box!.x + box!.width).toBeLessThanOrEqual(viewport.width);
  expect(box!.y + box!.height).toBeLessThanOrEqual(viewport.height);

  // A model built from assembly tools can't be replayed; the tab says so.
  await page.getByRole("button", { name: /Parameters/ }).first().click();
  await expect(page.getByText(/Rebuild is unavailable/)).toBeVisible();

  expectNoConsoleErrors(session.consoleErrors);
});

test("the mock engine draws a real 2D blueprint the Deliverables bar shows and downloads", async ({ page }) => {
  test.setTimeout(180_000);
  const session = await openCadSession(page);
  await send(page, "Make a bracket and give me its drawing");
  await expect(page.locator(".chat-panel__bubble--assistant", { hasText: "drawing is ready" })).toHaveCount(1, {
    timeout: 60_000,
  });

  // No FreeCAD here: the SVG/PDF are projected from the mock's own mesh.
  const bar = page.locator(".deliverables-bar");
  const blueprint = bar.getByRole("button", { name: "Blueprint", exact: true });
  await expect(blueprint).toBeEnabled({ timeout: 15_000 });
  await expect(bar.getByRole("button", { name: "PDF", exact: true })).toBeEnabled();
  await blueprint.click();
  const image = page.locator(".blueprint-viewer__image");
  await expect(image).toBeVisible({ timeout: 15_000 });
  const src = (await image.getAttribute("src"))!;
  expect(src).toMatch(/bracket_drawing\.svg/);
  const svg = await page.request.get(new URL(src, API_BASE).toString());
  expect(svg.status()).toBe(200);
  const svgText = await svg.text();
  expect(svgText).toContain("<svg");
  // The dimension labels are the part's true size: 50 x 8 front, 50 x 30 top.
  for (const size of ["50", "30", "8"]) expect(svgText).toContain(`>${size} mm<`);
  // Viewer3D stays mounted behind the 2D view.
  await expect(page.locator(".viewer3d canvas")).toHaveCount(1);

  await bar.getByRole("button", { name: "PDF", exact: true }).click();
  await expect.poll(session.openedUrls, { timeout: 15_000 }).toContainEqual(
    expect.stringMatching(/bracket_drawing\.pdf\/download\?session_id=/)
  );
  // The same sheet as DXF, for CAD/CAM.
  const dxfButton = bar.getByRole("button", { name: "DXF", exact: true });
  await expect(dxfButton).toBeEnabled();
  await dxfButton.click();
  await expect.poll(session.openedUrls, { timeout: 15_000 }).toContainEqual(
    expect.stringMatching(/bracket_drawing\.dxf\/download\?session_id=/)
  );
  const dxfUrl = (await session.openedUrls()).find((u) => u.includes(".dxf/download"))!;
  const dxf = await page.request.get(new URL(dxfUrl, API_BASE).toString());
  expect(dxf.status()).toBe(200);
  expect(await dxf.text()).toContain("ENTITIES");
  expectNoConsoleErrors(session.consoleErrors);
});
