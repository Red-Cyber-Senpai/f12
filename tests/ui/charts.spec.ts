import { expect, test } from "@playwright/test";

for (const dataset of ["favorita", "walmart"] as const) {
  test(`ForecastChart hover, tooltip, and keyboard focus (${dataset})`, async ({ page }) => {
    await page.goto(`/?dataset=${dataset}&tab=forecast`);

    const chartRoot = page.locator('[data-testid="chart-root"]').first();
    await chartRoot.waitFor({ state: "visible" });

    const svg = chartRoot.locator("svg").first();
    await svg.waitFor({ state: "visible" });

    // Exactly 1 cutoff reference line
    await expect(svg.locator("text", { hasText: /Cutoff/i })).toHaveCount(1);

    const box = await svg.boundingBox();
    expect(box).not.toBeNull();
    if (!box) return;

    // Hover inside the forecast region (right half of the chart)
    await page.mouse.move(box.x + box.width * 0.75, box.y + box.height * 0.5);

    const cursors = await svg.locator(".recharts-tooltip-cursor").count();
    expect(cursors).toBeLessThanOrEqual(1);

    const activeDots = await svg.locator(".recharts-active-dot").count();
    expect(activeDots).toBeLessThanOrEqual(1);

    const tooltip = page.locator('[data-testid="chart-tooltip"]');
    await tooltip.waitFor({ state: "visible" });
    const tipText = (await tooltip.innerText()).trim();
    expect(tipText.length).toBeGreaterThan(0);
    expect(tipText).toMatch(/units/i);

    // If [P10-P90] interval is shown, verify q10 <= q50 <= q90
    const intervalMatch = tipText.match(/\[([\d,]+(?:\.\d+)?)\s*[–-]\s*([\d,]+(?:\.\d+)?)\]/);
    const valueMatch = tipText.match(/Forecast\s*\(P50\):\s*([\d,]+(?:\.\d+)?)/);
    if (intervalMatch && valueMatch) {
      const q10 = parseFloat(intervalMatch[1].replace(/,/g, ""));
      const q90 = parseFloat(intervalMatch[2].replace(/,/g, ""));
      const q50 = parseFloat(valueMatch[1].replace(/,/g, ""));
      expect(q10).toBeLessThanOrEqual(q50);
      expect(q50).toBeLessThanOrEqual(q90);
    }

    // Move mouse outside chart and verify tooltip hides
    await page.mouse.move(0, 0);
    await expect(tooltip).toHaveCount(0);

    // Keyboard focus & non-empty aria-label
    await chartRoot.focus();
    await expect(chartRoot).toBeFocused();
    const ariaLabel = await chartRoot.getAttribute("aria-label");
    expect((ariaLabel || "").trim().length).toBeGreaterThan(0);
  });
}
