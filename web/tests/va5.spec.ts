// Spec VA5: a trade offer typed in the chat pre-fills the trade window; nothing is sent until you press Offer.
// Test seeds 301195-301199 (VA5 test-only range 301100-301199).
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const WR = ["weighted_random", "weighted_random", "weighted_random"];
const BOOT_MS = 30_000;

const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

/** Scripted API human that only places, rolls, discards, moves the robber and ends turns, until stop(s). */
async function hoard(request: APIRequestContext, seed: number, seat: number, stop: (s: any) => boolean) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: seat, opponents: WR } })).json();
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

async function say(page: Page, text: string) {
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
}

/** A card you can trade with the bank (you hold at least its rate n) but hold fewer than 2n of: a typed offer of 2n of
 * it is one you can't afford whose give count the bank rate divides (the case the bank button must refuse). */
function bankable(s: any): { r: string; n: number } | null {
  const hand = me(s).hand;
  for (const a of s.legal.filter((x: any) => x.group === "trade" && x.target?.give)) {
    const r = a.target.give, n = a.target.n;
    if (hand[r] >= n && hand[r] < 2 * n && 2 * n <= 9) return { r, n };
  }
  return null;
}

test("a typed offer pre-fills the trade window and is sent only by the Offer button", async ({ page, request }) => {
  test.setTimeout(180_000);
  const s = await hoard(request, 301195, 0, (x) => x.can_offer && !!bankable(x));
  expect(s.can_offer).toBeTruthy();
  const { r: give, n } = bankable(s)!;
  const get = RES.find((r) => r !== give && s.bank[r] >= 2)!;
  const bot = s.players.find((p: any) => !p.is_human).color as string;
  const trades: string[] = [];
  page.on("request", (r) => { if (r.method() === "POST" && /\/(trade|action)$/.test(r.url())) trades.push(r.postData() || ""); });
  await page.goto(`/?still&fast&voice_delay=0#g=${s.id}`);
  await expect(page.getByTestId("btn-trade")).toBeEnabled({ timeout: BOOT_MS });

  // an offer you can't afford: pre-filled as typed, with the builder's warning; neither the players nor the bank
  // can be sent it, even though the bank rate divides its count
  await say(page, `ill give ${2 * n} ${give} for 2 ${get}`);
  await expect(page.getByTestId("trade-window")).toBeVisible();
  await expect(page.getByTestId(`offer-give-${give}`)).toContainText(String(2 * n));
  await expect(page.getByTestId(`offer-get-${get}`)).toBeVisible();
  await expect(page.getByTestId("trade-warning")).toBeVisible();
  await expect(page.getByTestId("trade-players")).toBeDisabled();
  await expect(page.getByTestId("trade-bank")).toBeDisabled();
  await expect(page.getByTestId("chat-hint").last()).toContainText(
    `offer ready: ${2 * n} ${give} for 2 ${get} to everyone, but you don't have those cards`);

  await page.waitForTimeout(1100); // the chat takes one message a second
  // an offer you can afford, to one bot: pre-filled with its target; the game has not moved and nothing was sent
  await say(page, `${bot.toLowerCase()} ill give u a ${give} for a ${get}`);
  await expect(page.getByTestId(`offer-give-${give}`)).toContainText("1");
  await expect(page.getByTestId(`offer-get-${get}`)).toBeVisible();
  await expect(page.getByTestId("trade-warning")).toHaveCount(0);
  await expect(page.getByTestId("trade-to")).toBeVisible();
  await expect(page.getByTestId("chat-hint").last()).toContainText(`to ${bot.toLowerCase()}, press Offer to send`);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: "/tmp/catan_va5_draft.png" });
  const st = await appState(page);
  expect(trades).toEqual([]);
  expect(st.version).toBe(s.version);
  expect(st.trade).toBeFalsy();
  await expect(page.getByTestId("trade-players")).toBeEnabled();

  // pressing Offer sends exactly the draft; the bot you named answers in the chat
  await page.getByTestId("trade-players").click();
  await expect.poll(() => trades.length).toBe(1);
  expect(JSON.parse(trades[0])).toMatchObject({ kind: "offer", give: { [give]: 1 }, get: { [get]: 1 }, to: bot });
  await expect.poll(async () => {
    const x = await appState(page);
    return (x.chat || []).filter((l: any) => l.kind === "bot" && l.color === bot && l.n > s.version).length;
  }, { timeout: 30_000 }).toBeGreaterThan(0);
  await page.screenshot({ path: "/tmp/catan_va5_answer.png" });
});
