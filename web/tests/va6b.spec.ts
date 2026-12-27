// Spec VA6b: threats that mean something. A bot's threat at its 7 opens a popup before its robber moves (Accept: the
// robber goes elsewhere and the agreed trade goes through; Decline, or no answer in time: the robber goes on you and it
// steals from you); a refused knight threat is carried out at once (the knight, then the robber on you). Test seeds from
// VA6b's range (docs/baselines.md): 301931 seat 3 (a 7-time threat you can pay) and 301943 seat 2 (a knight threat),
// found with this file's own scripted play. Every game here is created with deals on and VA6b's rules.
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const L2 = ["L2", "L2", "L2"];
const BOOT_MS = 30_000;
const SEVEN = { seed: 301931, seat: 3 };
const KNIGHT = { seed: 301943, seat: 2 };

const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

/** Scripted API human (places, rolls, discards, moves the robber, ends turns, declines offers and threats) until stop(s). */
async function play(request: APIRequestContext, seed: number, seat: number, stop: (s: any) => boolean) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: seat, opponents: L2, deals: "on", deal_rules: "va6b" } })).json();
  const post = async (path: string, data: object) => (await request.post(`/api/games/${s.id}/${path}`, { data: { version: s.version, ...data } })).json();
  for (let i = 0; i < 6000 && !s.done && !stop(s); i++) {
    if (s.threat) s = await post("trade", { kind: "reject" });
    else if (s.awaiting === "ai") s = await post("step", { n: 1 });
    else if (!s.legal.length) s = await post("trade", { kind: s.trade.stage === "responding" ? "reject" : "cancel" });
    else {
      const groups = s.initial_phase ? ["settlement", "road"] : ["discard", "robber", "roll", "end"];
      const g = groups.find((x) => s.legal.some((a: any) => a.group === x))!;
      s = await post("action", { index: s.legal.find((a: any) => a.group === g).index });
    }
  }
  return s;
}

const appState = (page: Page) => page.evaluate(() => (window as any).__catan.app.state);
const title = (c: string) => c.charAt(0) + c.slice(1).toLowerCase();
/** The log lines written after version v (the game moves on by itself: the page steps the bots). */
const after = async (page: Page, v: number) => ((await appState(page)).log || []).filter((l: any) => l.n > v);

test("a bot's threat at its 7: Accept moves the robber elsewhere and the trade goes through", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await play(request, SEVEN.seed, SEVEN.seat, (x) => !!x.threat);
  expect(s.threat?.can_accept).toBe(true);
  expect(s.legal).toEqual([]);
  const bot = s.threat.offerer as string;
  await page.goto(`/?still&fast&voice_delay=0&respond_ms=600000#g=${s.id}`);
  const box = page.getByTestId("threat-offer");
  await expect(box).toBeVisible({ timeout: BOOT_MS });
  await expect(box).toContainText(new RegExp(`${title(bot)}( \\(L2\\))? rolled a 7`));
  await expect(page.getByTestId("threat-promise")).toContainText("won't rob you for 2 turns");
  await expect(page.getByTestId("threat-or")).toContainText("the robber goes on you");
  await page.screenshot({ path: "/tmp/catan_va6b_seven_popup.png" });
  await page.getByTestId("threat-accept").click();
  await expect(box).toHaveCount(0, { timeout: 30_000 });
  await expect.poll(async () => {
    const lines = await after(page, s.version);
    const rob = lines.find((l: any) => l.color === bot && /moved the robber/.test(l.text));
    const traded = lines.some((l: any) => l.color === bot && /traded .* with You/.test(l.text));
    return rob ? !/stole from You/.test(rob.text) && traded : null;
  }, { timeout: 60_000 }).toBe(true);
  await page.screenshot({ path: "/tmp/catan_va6b_seven_accept.png" });
});

test("a bot's threat at its 7: Decline puts the robber on you and it steals from you", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await play(request, SEVEN.seed, SEVEN.seat, (x) => !!x.threat);
  const bot = s.threat.offerer as string;
  await page.goto(`/?still&fast&voice_delay=0&respond_ms=600000#g=${s.id}`);
  await expect(page.getByTestId("threat-offer")).toBeVisible({ timeout: BOOT_MS });
  await page.getByTestId("threat-decline").click();
  await expect(page.getByTestId("threat-offer")).toHaveCount(0, { timeout: 30_000 });
  await expect.poll(async () => {
    const rob = (await after(page, s.version)).find((l: any) => l.color === bot && /moved the robber/.test(l.text));
    return rob ? /stole from You/.test(rob.text) : null;
  }, { timeout: 60_000 }).toBe(true);
  await page.screenshot({ path: "/tmp/catan_va6b_seven_decline.png" });
});

test("a bot's threat at its 7: no answer in time counts as Decline", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await play(request, SEVEN.seed, SEVEN.seat, (x) => !!x.threat);
  const bot = s.threat.offerer as string;
  await page.goto(`/?still&fast&voice_delay=0&respond_ms=4000#g=${s.id}`);
  await expect(page.getByTestId("threat-offer")).toBeVisible({ timeout: BOOT_MS });
  await expect(page.getByTestId("threat-offer")).toHaveCount(0, { timeout: 30_000 }); // nothing clicked
  await expect.poll(async () => {
    const rob = (await after(page, s.version)).find((l: any) => l.color === bot && /moved the robber/.test(l.text));
    return rob ? /stole from You/.test(rob.text) : null;
  }, { timeout: 60_000 }).toBe(true);
});

test("a refused knight threat is carried out at once", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await play(request, KNIGHT.seed, KNIGHT.seat, (x) => x.awaiting === "human" && x.trade?.promise?.kind === "knight"
    && x.trade.offerer !== x.human && x.trade.stage === "responding");
  const bot = s.trade.offerer as string;
  await page.goto(`/?still&fast&voice_delay=0&respond_ms=600000#g=${s.id}`);
  await expect(page.getByTestId("trade-offer")).toBeVisible({ timeout: BOOT_MS });
  await expect(page.getByTestId("offer-or")).toContainText(`${bot.toLowerCase()} plays a knight on you right away`);
  await page.screenshot({ path: "/tmp/catan_va6b_knight_popup.png" });
  await page.getByTestId("offer-decline").click();
  await expect.poll(async () => {
    const lines = (await after(page, s.version)).filter((l: any) => l.color === bot && !/^\s/.test(l.text));
    const k = lines.findIndex((l: any) => /played a knight/.test(l.text));
    if (k < 0 || k + 1 >= lines.length) return null;
    return k === 0 && /moved the robber .* and stole from You/.test(lines[k + 1].text); // nothing else of its first
  }, { timeout: 60_000 }).toBe(true);
  await page.screenshot({ path: "/tmp/catan_va6b_knight_done.png" });
});

test("a threat's steps do not roll the dice again (the roll is one action; the threat only adds log lines)", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await play(request, SEVEN.seed, SEVEN.seat, (x) => !!x.threat);
  const bot = s.threat.offerer as string;
  await page.goto(`/?still&fast&voice_delay=0&respond_ms=600000#g=${s.id}`);
  await expect(page.getByTestId("threat-offer")).toBeVisible({ timeout: BOOT_MS });
  await page.evaluate(() => {
    (window as any).__dice = 0;
    new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => {
      if ((n as HTMLElement).dataset?.testid === "fx-dice") (window as any).__dice++;
    }))).observe(document.body, { childList: true, subtree: true });
  });
  await page.getByTestId("threat-decline").click();
  await expect(page.getByTestId("threat-offer")).toHaveCount(0, { timeout: 30_000 });
  await expect.poll(async () => (await after(page, s.version)).some((l: any) => l.color === bot && /moved the robber/.test(l.text)),
    { timeout: 60_000 }).toBe(true);
  expect(await page.evaluate(() => (window as any).__dice)).toBe(0);
});
