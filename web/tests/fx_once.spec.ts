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
  const roll = { color: "RED", type: "ROLL", dice: [3, 4], gains: {} };
  await feed({ last: roll, log: [{ n: 901, color: "RED", text: "Red rolled 7 (3+4)" }] });
  await expect.poll(dice).toBe(1);
  for (let i = 0; i < 4; i++) await feed({}); // threat / trade steps: same last, same log, higher versions
  await page.waitForTimeout(300);
  expect(await dice()).toBe(1);
  await feed({ turn: 77, last: roll, log: [{ n: 950, color: "BLUE", text: "Blue rolled 7 (3+4)" }] }); // a genuinely new roll
  await expect.poll(dice).toBe(2);
});
