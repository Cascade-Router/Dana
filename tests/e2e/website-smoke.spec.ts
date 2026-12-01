import { expect, test } from "@playwright/test";

test("launch site routes render cleanly at desktop and mobile widths", async ({ page }) => {
  const browserErrors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") browserErrors.push(`console: ${message.text()}`);
  });
  page.on("pageerror", (error) => browserErrors.push(`page: ${error.message}`));

  for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
    await page.setViewportSize(viewport);
    for (const route of ["/", "/product", "/benchmarks"]) {
      const response = await page.goto(route, { waitUntil: "networkidle" });
      expect(response?.status(), `${route} at ${viewport.width}px`).toBe(200);
      await expect(page.locator("main#main")).toBeVisible();
      expect(await page.title()).not.toBe("");
      expect(await page.locator('meta[name="description"]').getAttribute("content")).toBeTruthy();
      const ogImage = await page.locator('meta[property="og:image"]').getAttribute("content");
      expect(ogImage).toMatch(/^https?:\/\/.+\/images\/og-card\.png$/);
      expect(await page.locator('meta[name="twitter:image"]').getAttribute("content")).toBe(ogImage);
      expect(await page.locator('meta[name="twitter:card"]').getAttribute("content")).toBe("summary_large_image");
      expect(await page.locator("body").innerText()).not.toMatch(/ADD_YOUR_|\[ADD_/);
      if (route === "/") {
        const founderLink = page.locator("#founder-contact a.founder-link");
        await expect(founderLink).toBeVisible();
        await expect(founderLink).toHaveAttribute("href", /^https:\/\/www\.linkedin\.com\/in\/[\w-]+\/?$/);
        await expect(founderLink).toContainText("Amirhosein Mohaddesi");
      }
      const overflow = await page.locator("html").evaluate((root) => ({
        difference: root.scrollWidth - root.clientWidth,
        elements: Array.from(root.querySelectorAll("*"))
          .filter((element) => element.getBoundingClientRect().right > window.innerWidth + 1)
          .map((element) => ({
            tag: element.tagName,
            className: typeof element.className === "string" ? element.className : "",
            right: Math.round(element.getBoundingClientRect().right),
          }))
          .slice(0, 8),
      }));
      expect(overflow.difference, `${route} horizontal overflow: ${JSON.stringify(overflow.elements)}`).toBeLessThanOrEqual(1);

      const images = page.locator("img");
      await images.evaluateAll((elements) =>
        Promise.all(
          elements.map((element) => {
            const image = element as HTMLImageElement;
            image.loading = "eager";
            return image.decode();
          }),
        ),
      );
      const imageDimensions = await images.evaluateAll((elements) =>
        elements.map((element) => ({
          width: (element as HTMLImageElement).naturalWidth,
          height: (element as HTMLImageElement).naturalHeight,
        })),
      );
      expect(
        imageDimensions.every(({ width, height }) => width > 0 && height > 0),
        `${route} has a broken image`,
      ).toBe(true);

      const internalLinks = await page.locator("a[href]").evaluateAll((elements) =>
        elements
          .map((element) => (element as HTMLAnchorElement).href)
          .filter((href) => new URL(href).origin === window.location.origin),
      );
      for (const href of internalLinks) {
        const target = new URL(href);
        const response = await page.request.get(`${target.origin}${target.pathname}`);
        expect(response.status(), `internal link ${href}`).toBe(200);
        if (target.hash && target.pathname === new URL(page.url()).pathname) {
          const anchorId = decodeURIComponent(target.hash.slice(1));
          expect(
            await page.locator("body").evaluate(
              (body, id) => Array.from(body.querySelectorAll("[id]")).some((element) => element.id === id),
              anchorId,
            ),
            `anchor ${href}`,
          ).toBe(true);
        }
      }
    }
  }

  expect(browserErrors).toEqual([]);
});
