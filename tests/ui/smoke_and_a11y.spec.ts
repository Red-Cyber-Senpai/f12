import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const TABS = ["forecast", "explain", "signals", "models", "monitoring", "inventory"] as const;
const DATASETS = ["favorita", "walmart"] as const;

for (const dataset of DATASETS) {
  for (const tab of TABS) {
    test(`smoke + overflow + visual (${dataset}/${tab})`, async ({ page }) => {
      const errors: string[] = [];
      page.on("pageerror", (err) => errors.push(err.message));
      page.on("console", (msg) => {
        if (msg.type() === "error") errors.push(msg.text());
      });

      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto(`/?dataset=${dataset}&tab=${tab}`, { waitUntil: "networkidle" });

      const bodyText = await page.locator("body").innerText();
      expect(bodyText).not.toMatch(/\bNaN\b/);
      expect(bodyText).not.toMatch(/\bundefined\b/);
      expect(errors).toEqual([]);

      const overflowDesktop = await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth + 2
      );
      expect(overflowDesktop).toBe(true);

      const shotName = `${dataset}_${tab}_desktop.png`;
      if (process.env.F12_VISUAL_DIFF === "1") {
        await expect(page).toHaveScreenshot(shotName, { fullPage: true });
      } else {
        await page.screenshot({ path: `__screenshots__/v4/${shotName}`, fullPage: true });
      }

      // Mobile overflow check
      await page.setViewportSize({ width: 390, height: 844 });
      const overflowMobile = await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth + 2
      );
      expect(overflowMobile).toBe(true);
    });
  }
}

test("dataset switch updates URL to dataset=walmart", async ({ page }) => {
  await page.goto("/?dataset=favorita&tab=forecast", { waitUntil: "networkidle" });
  const walmartBtn = page.getByRole("button", { name: /walmart/i }).first();
  await walmartBtn.click();
  await expect(page).toHaveURL(/dataset=walmart/);
});

test("signals page renders unavailable state cleanly when ablation is unavailable", async ({
  page,
}) => {
  await page.route("**/api/v1/signals/ablation*", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ available: false, rows: [] }),
    });
  });
  await page.goto("/?dataset=favorita&tab=signals", { waitUntil: "networkidle" });
  const bodyText = await page.locator("body").innerText();
  expect(bodyText.trim().length).toBeGreaterThan(0);
  expect(bodyText).not.toMatch(/\bundefined\b/);
});

for (const tab of TABS) {
  test(`axe accessibility (${tab})`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(`/?dataset=favorita&tab=${tab}`, { waitUntil: "networkidle" });
    const results = await new AxeBuilder({ page }).analyze();
    const severe = results.violations.filter(
      (v) => v.impact === "critical" || v.impact === "serious"
    );
    expect(severe).toEqual([]);
  });
}

test("responsive visual baselines for forecast (tablet & mobile)", async ({ page }) => {
  for (const [label, size] of [
    ["tablet", { width: 768, height: 1024 }],
    ["mobile", { width: 390, height: 844 }],
  ] as const) {
    await page.setViewportSize(size);
    await page.goto("/?dataset=favorita&tab=forecast", { waitUntil: "networkidle" });
    await page.screenshot({
      path: `__screenshots__/v4/favorita_forecast_${label}.png`,
      fullPage: true,
    });
  }
});
