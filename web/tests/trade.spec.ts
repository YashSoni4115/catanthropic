// Spec T1 player trading in the UI. Test seeds 300650-300669 (UI range 300600-300699).
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const WR = ["weighted_random", "weighted_random", "weighted_random"];
const BOOT_MS = 30_000; // first paint after navigation loads the 3D scene; slow on software GL under load

const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

/** Scripted API human that never builds after setup (so it holds cards) until stop(s). */
async function hoard(request: APIRequestContext, seed: number, seat: number, stop: (s: any) => boolean, opponents = WR) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: seat, opponents } })).json();
  const post = async (path: string, data: object) => (await request.post(`/api/games/${s.id}/${path}`, { data: { version: s.version, ...data } })).json();
  for (let i = 0; i < 4000 && !s.done && !stop(s); i++) {
    if (s.awaiting === "ai") s = await post("step", { n: 1 });
    else if (!s.legal.length) s = await post("trade", { kind: s.trade.stage === "responding" ? "reject" : "cancel" });
    else {
      const groups = s.initial_phase ? ["settlement", "road"] : ["discard", "robber", "roll", "end"];
      const g = groups.find((x) => s.legal.some((a: any) => a.group === x))!;
      s = await post("action", { index: s.legal.find((a: any) => a.group === g).index });
    }
  }
  return s;
}

const me = (s: any) => s.players.find((p: any) => p.is_human);
const appState = (page: Page) => page.evaluate(() => (window as any).__catan.app.state);

test("trade window: validation, answers per player, confirm a trade", async ({ page, request }) => {
  test.setTimeout(180_000);
  const s = await hoard(request, 300650, 0, (x) => x.can_offer && Object.values(me(x).hand).reduce((a: any, b: any) => a + b, 0) >= 5);
  expect(s.can_offer).toBeTruthy();
  await page.goto(`/?still&fast#g=${s.id}`);
  await expect(page.getByTestId("btn-trade")).toBeEnabled({ timeout: BOOT_MS });
  await page.getByTestId("btn-trade").click();
  await expect(page.getByTestId("trade-window")).toBeVisible();
  await expect(page.getByTestId("trade-players")).toBeDisabled();
  await expect(page.getByTestId("trade-bank")).toBeDisabled();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("trade-window")).toHaveCount(0);
  let confirmed = false;
  for (let k = 0; k < 12 && !confirmed; k++) {
    const st = await appState(page);
    const hand = me(st).hand;
    const have = RES.filter((r) => hand[r] > 0);
    const give = have[k % have.length];
    const get = RES.filter((r) => r !== give)[k % 4];
    // colonist-style: clicking your cards opens the window and offers them; bank-row cards ask for one
    for (let i = 0; i < Math.min(hand[give], 1 + (k % 3)); i++) await page.getByTestId(`hand-${give}`).click();
    await page.getByTestId(`want-${get}`).click();
    await expect(page.getByTestId(`offer-give-${give}`)).toBeVisible();
    await expect(page.getByTestId("trade-players")).toBeEnabled();
    if (k === 0) await page.screenshot({ path: "/tmp/catan_t1_builder.png" });
    await page.getByTestId("trade-players").click();
    await expect(page.getByTestId("offer-status")).toBeVisible();
    // answers arrive one by one; then either confirm buttons or "No one accepted"
    await expect.poll(async () => {
      const x = await appState(page);
      return x.awaiting === "human" && (!x.trade || x.trade.stage === "confirming");
    }, { timeout: 30_000 }).toBeTruthy();
    const x = await appState(page);
    if (x.trade) {
      await page.screenshot({ path: "/tmp/catan_t1_answers.png" });
      const who = Object.entries(x.trade.responses).find(([, v]) => v === "accept")![0];
      const v0 = x.version;
      await page.getByTestId(`confirm-${who}`).click();
      await expect.poll(async () => (await appState(page)).version).toBeGreaterThan(v0);
      await expect(page.getByTestId("log")).toContainText("You traded");
      await expect(page.getByTestId("offer-status")).toHaveCount(0);
      confirmed = true;
    } else await expect(page.getByTestId("log")).toContainText("No one accepted");
  }
  expect(confirmed, "some bot should accept one of the offers").toBeTruthy();
});

test("incoming bot offer: accept, decline, and auto-decline on timeout", async ({ page, request }) => {
  test.setTimeout(180_000);
  const incoming = (x: any) => x.awaiting === "human" && !!x.trade && x.trade.offerer !== x.human;
  for (const [seed, how] of [[300651, "accept"], [300652, "decline"], [300653, "timeout"]] as const) {
    const s = await hoard(request, seed, 1, incoming);
    expect(incoming(s), `seed ${seed} should reach a bot offer`).toBeTruthy();
    // a distinct query string forces a real navigation (a hash-only change keeps the old game loaded)
    await page.goto(`/?still&fast&run=${seed}&respond_ms=${how === "timeout" ? 1500 : 60000}#g=${s.id}`);
    await expect(page.getByTestId("trade-offer")).toBeVisible({ timeout: BOOT_MS });
    await expect(page.getByTestId("turn-banner")).toContainText("offers you a trade");
    if (how === "accept") {
      await page.screenshot({ path: "/tmp/catan_t1_incoming.png" });
      await expect(page.getByTestId("offer-accept")).toBeEnabled();
      await page.getByTestId("offer-accept").click();
    } else if (how === "decline") await page.getByTestId("offer-decline").click();
    await expect(page.getByTestId("trade-offer")).toHaveCount(0, { timeout: 10_000 });
    const log = await page.getByTestId("log").innerText();
    if (how === "accept") expect(log).toMatch(/You accepted/);
  }
});
