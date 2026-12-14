// Spec VA6: deals in the web app. A typed deal opens the trade window with its promise and goes out only with Offer; a
// bot's extortion shows its promise in the offer popup; a request for a gift gets an answer. Test seeds 301511-301513
// (VA6 test-only range 301500-301599); every game here is created with deals on.
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const L2 = ["L2", "L2", "L2"];
const BOOT_MS = 30_000;

const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

/** Scripted API human (places, rolls, discards, moves the robber, ends turns, declines offers) until stop(s). */
async function play(request: APIRequestContext, seed: number, stop: (s: any) => boolean) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: 0, opponents: L2, deals: "on" } })).json();
  const post = async (path: string, data: object) => (await request.post(`/api/games/${s.id}/${path}`, { data: { version: s.version, ...data } })).json();
  for (let i = 0; i < 6000 && !s.done && !stop(s); i++) {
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

async function say(page: Page, text: string) {
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
}

test("a typed deal opens the trade window with its promise and goes out only with Offer", async ({ page, request }) => {
  test.setTimeout(240_000);
  const s = await play(request, 301511, (x) => x.can_offer && RES.some((r) => me(x).hand[r] > 0));
  expect(s.can_offer).toBeTruthy();
  const give = RES.find((r) => me(s).hand[r] > 0)!;
  const get = RES.find((r) => r !== give)!;
  const bot = s.players.find((p: any) => !p.is_human).color as string;
  const sent: string[] = [];
  page.on("request", (r) => { if (r.method() === "POST" && /\/(trade|action)$/.test(r.url())) sent.push(r.postData() || ""); });
  await page.goto(`/?still&fast&voice_delay=0#g=${s.id}`);
  await expect(page.getByTestId("btn-trade")).toBeEnabled({ timeout: BOOT_MS });

  await say(page, `${bot.toLowerCase()} gimme a ${get} for a ${give} or the robber's on u`);
  await expect(page.getByTestId("trade-window")).toBeVisible();
  await expect(page.getByTestId(`offer-give-${give}`)).toContainText("1");
  await expect(page.getByTestId(`offer-get-${get}`)).toBeVisible();
  const name = bot.charAt(0) + bot.slice(1).toLowerCase();
  await expect(page.getByTestId("trade-promise")).toContainText(`You won't rob ${name} for 2 turns`);
  await expect(page.getByTestId("chat-hint").last()).toContainText("deal ready:");
  await page.waitForTimeout(1200);
  expect(sent).toEqual([]);
  expect((await appState(page)).version).toBe(s.version);
  await page.screenshot({ path: "/tmp/catan_va6_deal_draft.png" });

  await page.getByTestId("trade-players").click();
  await expect.poll(() => sent.length).toBe(1);
  expect(JSON.parse(sent[0])).toMatchObject({ kind: "offer", give: { [give]: 1 }, get: { [get]: 1 }, to: bot,
    promise: { type: "no_rob", by: "me" } });
  await expect.poll(async () => {
    const x = await appState(page);
    return (x.chat || []).filter((l: any) => l.kind === "bot" && l.color === bot && l.n > s.version).length;
  }, { timeout: 30_000 }).toBeGreaterThan(0);
  await page.screenshot({ path: "/tmp/catan_va6_deal_answer.png" });
});

test("a bot's extortion shows its promise in the offer popup", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await play(request, 301512, (x) => x.awaiting === "human" && x.trade && x.trade.promise
    && x.trade.offerer !== x.human && x.trade.stage === "responding");
  expect(s.trade?.promise).toBeTruthy();
  const p = s.trade.promise;
  expect(p.promiser).toBe(s.trade.offerer);
  expect(p.promisee).toBe(s.human);
  await page.goto(`/?still&fast&voice_delay=0&respond_ms=600000#g=${s.id}`);
  await expect(page.getByTestId("trade-offer")).toBeVisible({ timeout: BOOT_MS });
  await expect(page.getByTestId("offer-promise")).toContainText(/won't (rob|block) you for 2 turns/);
  await page.screenshot({ path: "/tmp/catan_va6_extortion_popup.png" });
  await page.getByTestId("offer-decline").click();
  await expect(page.getByTestId("trade-offer")).toHaveCount(0, { timeout: 30_000 });
});

test("asking a bot for a gift gets an answer in the chat", async ({ page, request }) => {
  test.setTimeout(240_000);
  const s = await play(request, 301513, (x) => x.can_offer);
  const bot = s.players.find((p: any) => !p.is_human).color as string;
  await page.goto(`/?still&fast&voice_delay=0#g=${s.id}`);
  await expect(page.getByTestId("btn-trade")).toBeEnabled({ timeout: BOOT_MS });
  // the bot's counter trade (its "counter" hint) shows with the bot's answer, below it, never before it (the answer
  // waits its turn in the speech queue)
  const n0 = await page.locator(`[data-testid=chat-line][data-kind=bot][data-color=${bot}]`).count();
  await page.evaluate(([c, n]) => {
    const w = window as any;
    w.__hint = { early: false, above: false };
    const list = document.querySelector("[data-testid=chat-log]")!;
    new MutationObserver(() => {
      const rows = Array.from(list.children) as HTMLElement[];
      const answers = rows.filter((r) => r.dataset.testid === "chat-line" && r.dataset.kind === "bot" && r.dataset.color === c);
      const hint = rows.findIndex((r) => r.dataset.testid === "chat-hint" && /counter/.test(r.textContent || ""));
      if (hint >= 0 && answers.length <= n) w.__hint.early = true;
      if (hint >= 0 && answers.length > n && rows.indexOf(answers[answers.length - 1]) > hint) w.__hint.above = true;
    }).observe(list, { childList: true, subtree: true });
  }, [bot, n0] as const);
  await say(page, `${bot.toLowerCase()} just give me a wheat`);
  const answer = page.locator(`[data-testid=chat-line][data-kind=bot][data-color=${bot}]`).last();
  await expect(answer).toContainText(/gift|trade|free/, { timeout: 30_000 });
  await expect(page.getByTestId("chat-hint").last()).toContainText(`${bot.toLowerCase()}'s counter:`, { timeout: 10_000 });
  expect(await page.evaluate(() => (window as any).__hint)).toEqual({ early: false, above: false });
  expect((await appState(page)).version).toBe(s.version); // asking changes nothing in the game
  await page.screenshot({ path: "/tmp/catan_va6_gift.png" });
});
