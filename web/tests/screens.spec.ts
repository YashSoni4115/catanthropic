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

test("U3: random seat by default, roll and steal effects render", async ({ page }) => {
  const errs: string[] = [];
  page.on("pageerror", (e) => errs.push(String(e)));
  await page.goto("/?still&seed=300641&opp=weighted_random");
  await page.evaluate(() => localStorage.clear());
  await page.goto("/?still&seed=300641&opp=weighted_random");
  await expect(page.getByTestId("seat")).toHaveValue("r");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  // The board's first render is one long task under software WebGL (about 1.7-1.9 s on a loaded machine, docs/voice.md
  // VA8), and the dice overlay lives ~1.5 s: start the effects only once this game's board (with the 3D models, which
  // rebuild it when they arrive) has been drawn, i.e. two animation frames after it is built.
  await page.waitForFunction(() => {
    const app = (window as any).__catan?.app;
    const sc = app?.scene;
    return !!app?.state && sc?.lastBoard?.id === app.state.id && (sc.models !== null || sc.modelError !== null);
  }, undefined, { polling: 50 });
  await page.evaluate(() => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))));
  const human = await page.evaluate(() => (window as any).__catan.app.state.human as string);
  await page.evaluate((h) => {
    const app = (window as any).__catan.app;
    app.showDice([4, 2], "RED");
    app.scene.flashTiles(6, -1);
    app.flyCard("��", null, app.playerAnchor(h, "wheat"), 300, "res-wheat");
    app.flyCard("?", app.playerAnchor("RED", null), app.playerAnchor("BLUE", null), 0, "back", true);
    app.banner2("Red stole a card from Blue", "", 1700);
  }, human);
  await expect(page.getByTestId("fx-dice")).toBeVisible();
  // poll in the page: the overlay lives ~1.5 s, so a fixed sleep can miss it on a loaded machine
  await page.waitForFunction(() => document.querySelector(".fx-sum.show")?.textContent === "6", undefined, { polling: 50 });
  await page.screenshot({ path: "/tmp/catan_u3_roll.png" });
  await expect(page.getByTestId("fx-dice")).toHaveCount(0, { timeout: 3000 });
  await page.evaluate(() => (window as any).__catan.app.showDice([3, 4], "BLUE"));
  await page.waitForFunction(() => /ROBBER/.test(document.querySelector(".fx-sum.show")?.textContent ?? ""), undefined, { polling: 50 });
  await page.screenshot({ path: "/tmp/catan_u3_seven.png" });
  expect(errs).toEqual([]);
});
