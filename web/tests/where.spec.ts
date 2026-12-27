// Spots on the board are described by the hexes around them, never by id.
import { expect, test } from "@playwright/test";

test("tooltips, the log and the robber name hexes, not ids", async ({ page, request }) => {
  const o = "weighted_random";
  const s = await (await request.post("/api/games", { data: { seed: 300622, human_seat: 0, opponents: [o, o, o] } })).json();
  await page.goto(`/?still&fast#g=${s.id}`);
  await expect(page.getByTestId("turn-banner")).toContainText("place a settlement");
  const w = (kind: string, id: number | string) => page.evaluate(([k, i]) => (window as any).__catan.where(k, i), [kind, id] as const);
  // a standard board: 24 corners touch 3 hexes, 12 touch 2, 18 touch 1
  const counts = await page.evaluate(() => {
    const app = (window as any).__catan.app, c: Record<number, number> = {};
    for (const n of app.state.board.nodes) { const k = (app.where("node", n.id).match(/class="wh/g) || []).length - (app.where("node", n.id).match(/class="wh port/g) || []).length; c[k] = (c[k] || 0) + 1; }
    return c;
  });
  expect(counts).toEqual({ 1: 18, 2: 12, 3: 24 });
  // ports: 9 of them, 2 corners each
  expect(await page.evaluate(() => { const a = (window as any).__catan.app; return a.state.board.nodes.filter((n: any) => /port/.test(a.where("node", n.id))).length; })).toBe(18);
  // a settlement spot's tooltip reads like "Settlement: 6 [brick] 3 [wheat] Desert", with no id
  const label = await page.evaluate(() => { const a = (window as any).__catan.app; const m = a.markerSpecs()[0]; return { html: m.label, text: new DOMParser().parseFromString(m.label, "text/html").body.textContent }; });
  expect(label.text).toMatch(/^Settlement: /);
  expect(label.text).not.toMatch(/\bat \d+/);
  expect(label.html).toContain('class="wh');
  // an edge between two hexes names both; a coast road names one
  const edges = await page.evaluate(() => { const a = (window as any).__catan.app; return a.state.board.edges.map((e: any) => (a.where("edge", e.id).match(/class="wh/g) || []).length); });
  expect(edges.filter((n: number) => n === 2).length).toBe(42);
  expect(edges.filter((n: number) => n === 1).length).toBe(30);
  // the tile ids the log uses
  expect(await w("tile", s.board.tiles[0].id)).toContain('class="wh');
});

test("a build in the log says what it sits next to", async ({ page }) => {
  await page.goto("/?still&fast&seed=300622");
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("turn-banner")).toContainText("place a settlement");
  const key = (await page.evaluate(() => (window as any).__catan.markers()))[0];
  const p = await page.evaluate((k) => (window as any).__catan.project(k), key);
  await page.mouse.move(p.x, p.y);
  await expect(page.getByTestId("tooltip")).toContainText("Settlement:");
  await page.screenshot({ path: "/private/tmp/claude-501/s/420421835482/scratchpad/where_tip.png" });
  await page.mouse.click(p.x, p.y);
  await expect(page.getByTestId("log").locator("li", { hasText: "You built a settlement" }).first().locator(".nextto")).toHaveText("next to");
  await expect(page.getByTestId("log").locator("li", { hasText: "You built a settlement" }).first().locator(".wh").first()).toBeVisible();
  await page.screenshot({ path: "/private/tmp/claude-501/s/420421835482/scratchpad/where_log.png" });
});
