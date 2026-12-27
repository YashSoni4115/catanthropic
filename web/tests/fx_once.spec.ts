// Regression: after a roll, trade or threat updates (version bumps, `last` still the same ROLL) must not replay the dice.
import { expect, test } from "@playwright/test";

test("a roll's dice animation plays once however many updates follow it", async ({ page, request }) => {
  const s = await (await request.post("/api/games", { data: { seed: 300626, human_seat: 0, opponents: ["weighted_random", "weighted_random", "weighted_random"] } })).json();
  await page.goto(`/?still&opp=weighted_random#g=${s.id}`);
  await expect(page.getByTestId("turn-banner")).not.toHaveText("Loading...");
  await page.evaluate(() => {
    (window as any).__dice = 0;
    new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => { if ((n as HTMLElement).dataset?.testid === "fx-dice") (window as any).__dice++; })))
      .observe(document.body, { childList: true, subtree: true });
  });
  const dice = () => page.evaluate(() => (window as any).__dice as number);
  const feed = (patch: Record<string, unknown>) => page.evaluate((p) => {
    const app = (window as any).__catan.app, cur = app.state;
    app.setState({ ...cur, awaiting: "human", ...p, version: cur.version + 1 });
  }, patch);
  const roll = { n: 900, color: "RED", type: "ROLL", dice: [3, 4], gains: {} }; // n: the server numbers each action
  await feed({ last: roll, log: [{ n: 901, color: "RED", text: "Red rolled 7 (3+4)" }] });
  await expect.poll(dice).toBe(1);
  for (let i = 0; i < 4; i++) await feed({}); // threat / trade steps: same last, same log, higher versions
  await page.waitForTimeout(300);
  expect(await dice()).toBe(1);
  // a bot's threat at its 7 (bot against bot too): each step adds a log line, but `last` is still the same roll
  const lines = [{ n: 901, color: "RED", text: "Red rolled 7 (3+4)" }];
  for (const n of [902, 903, 904]) { lines.push({ n, color: "RED", text: `threat step ${n}` }); await feed({ log: [...lines] }); }
  await page.waitForTimeout(300);
  expect(await dice()).toBe(1);
  await feed({ turn: 77, last: { ...roll, n: 950 }, log: [{ n: 950, color: "BLUE", text: "Blue rolled 7 (3+4)" }] }); // a genuinely new roll
  await expect.poll(dice).toBe(2);
});

test("builds, bought cards and the two awards get a small chip; the awards also pop their badge", async ({ page, request }) => {
  const s = await (await request.post("/api/games", { data: { seed: 300626, human_seat: 0, opponents: ["weighted_random", "weighted_random", "weighted_random"] } })).json();
  await page.goto(`/?still&fast&opp=weighted_random#g=${s.id}`);
  await expect(page.getByTestId("turn-banner")).not.toHaveText("Loading...");
  const feed = (patch: Record<string, unknown>) => page.evaluate((p) => {
    const app = (window as any).__catan.app, cur = app.state;
    app.setState({ ...cur, awaiting: "human", ...p, version: cur.version + 1 });
  }, patch);
  const chips = () => page.evaluate(() => (window as any).__chips as string[]);
  await page.evaluate(() => {
    (window as any).__chips = [];
    new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => {
      const e = n as HTMLElement;
      if (e.dataset?.testid === "fx-chip") (window as any).__chips.push(e.textContent);
    }))).observe(document.body, { childList: true, subtree: true });
  });
  const base = (await page.evaluate(() => (window as any).__catan.app.state)) as any;
  const other = base.players.find((p: any) => p.color !== base.human).color;
  await feed({ turn: 90, last: { n: 800, color: other, type: "BUILD_SETTLEMENT", target: 1 }, log: [{ n: 800, color: other, text: "built a settlement" }] });
  await feed({ turn: 91, last: { n: 801, color: other, type: "BUY_DEVELOPMENT_CARD" }, log: [{ n: 801, color: other, text: "bought a development card" }] });
  await expect.poll(async () => (await chips()).join("|")).toMatch(/built a settlement.*bought a development card/);
  const give = (key: string, color: string | null) => base.players.map((p: any) => ({ ...p, [key]: p.color === color }));
  await feed({ turn: 92, last: { n: 802, color: other, type: "BUILD_ROAD", target: "1-2" }, players: give("longest_road", other), log: [{ n: 802, color: other, text: "built a road" }] });
  await expect.poll(async () => (await chips()).some((t) => /Longest road.*\+2 VP/.test(t))).toBe(true);
  await expect(page.locator(`[data-testid=player-${other}] .badge.road.gain`)).toHaveCount(1);
  await feed({ turn: 93, last: { n: 803, color: other, type: "PLAY_KNIGHT" }, players: give("largest_army", other), log: [{ n: 803, color: other, text: "played a knight" }] });
  await expect.poll(async () => (await chips()).some((t) => /Largest army.*\+2 VP/.test(t))).toBe(true);
});
