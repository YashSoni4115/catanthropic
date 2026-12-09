// Spec U1 visual screenshots (board, brick, ore, tokens). Test seed 300640.
import { expect, test } from "@playwright/test";

test("U1 screenshots: board, brick, ore, number tokens", async ({ page }) => {
  const errs: string[] = [];
  page.on("pageerror", (e) => errs.push(String(e)));
  await page.goto("/?still&fast&seed=300640");
  await page.evaluate(() => localStorage.clear());
  await page.goto("/?still&fast&seed=300640");
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: "/tmp/catan_u1_board.png" });
  const fps = await page.evaluate(() => (window as any).__catan.app.scene.fps as number);
  console.log(`fps (headless swiftshader, not representative): ${fps.toFixed(1)}`);
  for (const [res, d, name] of [["brick", 1.6, "brick"], ["ore", 1.6, "ore"], ["wheat", 3.2, "tokens"]] as const) {
    expect(await page.evaluate(([r, dd]) => (window as any).__catan.app.scene.focusResource(r, dd), [res, d] as const)).toBeTruthy();
    await page.waitForTimeout(500);
    await page.screenshot({ path: `/tmp/catan_u1_${name}.png` });
  }
  expect(errs).toEqual([]);
});
