// Visible points show in the VP column; the real total (with victory point cards) is in brackets: next to your name, and
// on the win screen for every player who had some. The victory point card says VP, centred.
import { expect, test } from "@playwright/test";

test("real points in brackets, a VP card that says VP, and the win screen's real points", async ({ page, request }) => {
  const s = await (await request.post("/api/games", { data: { seed: 300626, human_seat: 0, opponents: ["weighted_random", "weighted_random", "weighted_random"] } })).json();
  await page.setViewportSize({ width: 1400, height: 850 });
  await page.goto(`/?still&fast&opp=weighted_random#g=${s.id}`);
  await expect(page.getByTestId("turn-banner")).not.toHaveText("Loading...");
  const feed = (patch: (cur: any) => Record<string, unknown>) => page.evaluate((src) => {
    const app = (window as any).__catan.app, cur = app.state;
    app.setState({ ...cur, ...(new Function("cur", `return (${src})(cur)`)(cur) as object), version: cur.version + 1 });
  }, patch.toString());
  // no hidden points: no brackets
  await expect(page.getByTestId("real-vp")).toHaveCount(0);
  // you hold a victory point card: 3 visible, 4 real
  await feed((cur) => ({ awaiting: "human", players: cur.players.map((p: any) => p.is_human
    ? { ...p, vp: 3, actual_vp: 4, dev_hand: { VICTORY_POINT: 1 } } : p) }));
  const row = page.locator(`[data-testid=player-${(await page.evaluate(() => (window as any).__catan.app.state.human))}]`);
  await expect(row.getByTestId("real-vp")).toHaveText("(4)");
  await expect(row.locator(".vp")).toHaveText("3 VP (4)"); // beside the visible points
  const card = page.locator(".rcard.dev").first();
  await expect(card).toContainText("VP");
  await expect(card.locator("svg")).toHaveCount(0); // no star
  const box = await card.boundingBox(), num = await card.locator("b").boundingBox();
  expect(Math.abs((num!.x + num!.width / 2) - (box!.x + box!.width / 2))).toBeLessThan(2); // the count is centred
  await page.screenshot({ path: "/private/tmp/claude-501/s/530449961525/scratchpad/vp.png" });
  // the win screen: everyone's visible points, real ones in brackets where a victory point card added to them
  await feed((cur) => ({ done: true, winner: cur.players.find((p: any) => !p.is_human).color, awaiting: "over",
    players: cur.players.map((p: any, i: number) => ({ ...p, vp: 8 + (i === 1 ? 1 : 0), actual_vp: p.is_human ? 8 : i === 1 ? 10 : 8 + (i === 2 ? 2 : 0) })) }));
  const over = page.getByTestId("gameover");
  await expect(over).toBeVisible();
  const reals = await over.locator("[data-testid^=real-vp-]").allTextContents();
  expect(reals.sort()).toEqual(["(10)", "(10)"].sort());
  await page.screenshot({ path: "/private/tmp/claude-501/s/530449961525/scratchpad/vp_over.png" });
});
