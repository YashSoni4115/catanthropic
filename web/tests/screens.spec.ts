// Spec U1/U2 visual screenshots (board, port boats, every terrain). Test seed 300640.
import { expect, test } from "@playwright/test";

test("U2 screenshots: board, port boats, terrain models", async ({ page }) => {
  const errs: string[] = [];
  page.on("pageerror", (e) => errs.push(String(e)));
  await page.goto("/?still&fast&seed=300640");
  await page.evaluate(() => localStorage.clear());
  await page.goto("/?still&fast&seed=300640");
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  // the CC0 models must load (no fallback to bare terrain)
  await expect.poll(() => page.evaluate(() => { const s = (window as any).__catan.app.scene; return s.modelError ?? !!s.models; }), { timeout: 20_000 }).toBe(true);
  await page.waitForTimeout(1500);
  const heights = await page.evaluate(() => Object.fromEntries(Object.entries((window as any).__catan.app.scene.models).map(([k, m]: any) => [k, +m.h.toFixed(2)])));
  console.log("model heights (footprint=1):", JSON.stringify(heights));
  console.log("ship bbox:", await page.evaluate(() => JSON.stringify((window as any).__catan.app.scene.models.ship.geo.boundingBox)));
  await page.screenshot({ path: "/tmp/catan_u2_board.png" });
  const fps = await page.evaluate(() => (window as any).__catan.app.scene.fps as number);
  console.log(`fps (headless swiftshader, not representative): ${fps.toFixed(1)}`);
  for (const i of [0, 3]) {
    expect(await page.evaluate((k) => (window as any).__catan.app.scene.focusPort(k), i)).toBeTruthy();
    await page.waitForTimeout(500);
    await page.screenshot({ path: `/tmp/catan_u2_port${i}.png` });
  }
  for (const [res, d] of [["brick", 1.6], ["ore", 1.8], ["wood", 1.8], ["wheat", 1.8], ["sheep", 1.6], ["desert", 1.8]] as const) {
    expect(await page.evaluate(([r, dd]) => (window as any).__catan.app.scene.focusResource(r, dd), [res, d] as const)).toBeTruthy();
    await page.waitForTimeout(500);
    await page.screenshot({ path: `/tmp/catan_u2_${res}.png` });
  }
  expect(errs).toEqual([]);
});
