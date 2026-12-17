// Specs VA0, VA2 and VA4 voice UI. Test seeds 300850-300869 (VA0 range 300800-300899), 300960-300969 (VA2) and
// 301098-301099 (VA4, test-only 301000-301099).
// Opponents come from the ?opp= test hook (main's setup dialog has no opponent picker).
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const WR = "weighted_random";
const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  page.on("console", (m) => {
    // main's index.html loads Google Fonts: offline, that request's console error is not a voice failure
    if (m.type() === "error" && !/status of 40[49]/.test(m.text()) && !/fonts\.(googleapis|gstatic)\.com/.test(m.location().url || ""))
      errs.push(m.text());
  });
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

async function startGame(page: Page, seed: number, seat: number, fast = true, extra = "") {
  await page.goto(`/?still${fast ? "&fast" : ""}&opp=${WR}&seed=${seed}${extra}`);
  await page.evaluate(() => localStorage.clear());
  await page.goto(`/?still${fast ? "&fast" : ""}&opp=${WR}&seed=${seed}${extra}`);
  await page.getByTestId("seat").selectOption(String(seat));
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
}

const app = (page: Page) => page.evaluate(() => {
  const s = (window as any).__catan.app.state;
  return { awaiting: s?.awaiting as string, version: s?.version as number, human: s?.human as string, voices: s?.voices as Record<string, unknown> };
});
const speaking = (page: Page) => page.evaluate(() => document.body.dataset.speaking || "");
const glow = (page: Page, c: string) => page.evaluate((col) => {
  const el = document.querySelector(`[data-testid="player-${col}"]`);
  return el ? getComputedStyle(el).boxShadow : "missing";
}, c);

async function quiet(page: Page) {
  await expect.poll(() => speaking(page), { timeout: 30_000 }).toBe("");
  await expect(page.getByTestId("voice-bubble")).toHaveCount(0);
  // the short fade after the last line ends too (the glow itself is already off)
  await expect.poll(() => page.evaluate(() => document.body.dataset.voiceFade || ""), { timeout: 5_000 }).toBe("");
}

async function say(page: Page, text: string) {
  await page.waitForTimeout(1100); // the input sends at most one message per second
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
}

test("bots greet with a bubble by the speaker's box; accent and tone labels stay hidden", async ({ page }) => {
  await startGame(page, 300860, 3); // VA2: only big moments talk, so the opening has the greetings (1-2 bots)
  const lines = page.locator('[data-testid=chat-line][data-kind=bot]');
  await expect(lines.first()).toBeVisible();
  const n = await lines.count();
  expect(n).toBeGreaterThanOrEqual(1);
  expect(n).toBeLessThanOrEqual(2);
  await expect(lines.first()).toHaveAttribute("data-n", "0");
  const color = (await lines.first().getAttribute("data-color"))!;
  await expect(lines.first()).toContainText(/\w/);
  await expect(page.locator("[data-testid=chat-log] small")).toHaveCount(0); // no accent / tone label
  await expect(page.getByTestId("chat-log")).not.toContainText("·");
  expect(Object.keys((await app(page)).voices)).toHaveLength(3); // the payload keeps the summaries (TTS later)
  await expect(page.locator(`[data-testid=voice-bubble][data-color=${color}]`)).toBeVisible({ timeout: 15_000 });
  await page.screenshot({ path: "/tmp/catan_va2_bubble.png" });
});

test("the speaking bot glows only while it speaks; typed lines appear; chat renders as text", async ({ page }) => {
  await startGame(page, 300861, 0, true, "&voice_delay=0"); // greetings speak now, so quiet() can wait them out
  await expect.poll(async () => (await app(page)).awaiting, { timeout: 30_000 }).toBe("human");
  await quiet(page);
  const s = await app(page);
  const bots = Object.keys(s.voices);
  expect(bots).toHaveLength(3);
  const target = bots[1];
  const name = target.charAt(0) + target.slice(1).toLowerCase();
  for (const c of [...bots, s.human]) expect(await glow(page, c)).toBe("none");
  await say(page, `hey ${name}, nice spot`);
  await expect(page.locator('[data-testid=chat-line][data-kind=human]').last()).toHaveText(new RegExp(`hey ${name}, nice spot`));
  // the addressed bot answers: bubble + glow on that bot only
  await expect(page.locator(`[data-testid=voice-bubble][data-color=${target}]`)).toBeVisible({ timeout: 10_000 });
  await expect.poll(() => speaking(page)).toBe(target);
  expect(await glow(page, target)).not.toBe("none");
  for (const c of [...bots.filter((b) => b !== target), s.human]) expect(await glow(page, c)).toBe("none");
  await page.screenshot({ path: "/tmp/catan_va0_glow.png" });
  // and it is gone once the line is done (typing + hold + fade)
  await expect(page.locator(`[data-testid=voice-bubble][data-color=${target}]`)).toHaveCount(0, { timeout: 15_000 });
  await expect.poll(() => speaking(page)).toBe("");
  await expect.poll(() => glow(page, target), { timeout: 3_000 }).toBe("none");
  // XSS: chat text is rendered as text, never as HTML
  await say(page, `<img src=x onerror="window.__xss=1"><b>bold</b>`);
  const last = page.locator('[data-testid=chat-line][data-kind=human]').last();
  await expect(last).toContainText('<img src=x onerror="window.__xss=1"><b>bold</b>');
  expect(await page.locator("[data-testid=chat-log] img, [data-testid=chat-log] b:not(:first-child), #voice-bubbles img").count()).toBe(0);
  expect(await page.evaluate(() => (window as any).__xss)).toBeUndefined();
  expect((await app(page)).version).toBe(s.version); // chat never changes the game
});

// Skipped 2026-12-17: the Quiet and speaker buttons were removed from the chat header (the logic is kept in voice.ts).
test.skip("mute and hide-chat persist across reloads; a muted bot line shows in the log without a bubble", async ({ page }) => {
  // without voices, as the app ships by default (Spec VA8: with voices on, mute silences them instead; va8.spec.ts)
  await page.route("**/api/meta", async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, json: { ...(await r.json()), tts: null } });
  });
  await startGame(page, 300862, 0, true, "&voice_delay=0");
  await expect.poll(async () => (await app(page)).awaiting, { timeout: 30_000 }).toBe("human");
  await page.getByTestId("voice-mute").click();
  await expect(page.getByTestId("voice-mute")).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await expect(page.getByTestId("voice-mute")).toHaveAttribute("aria-pressed", "true");
  await expect.poll(async () => (await app(page)).awaiting, { timeout: 30_000 }).toBe("human");
  const before = await page.locator('[data-testid=chat-line][data-kind=bot]').count();
  await say(page, "gg everyone");
  await expect(page.locator('[data-testid=chat-line][data-kind=bot]')).toHaveCount(before + 1, { timeout: 10_000 });
  await page.waitForTimeout(800);
  await expect(page.getByTestId("voice-bubble")).toHaveCount(0);
  expect(await speaking(page)).toBe("");
  // unmute, hide the chat, reload: both persisted
  await page.getByTestId("voice-mute").click();
  await page.getByTestId("chat-toggle").click();
  await expect(page.getByTestId("chat-log")).toBeHidden();
  await page.reload();
  await expect(page.getByTestId("voice-mute")).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("chat-log")).toBeHidden();
  await page.getByTestId("chat-toggle").click();
  await expect(page.getByTestId("chat-log")).toBeVisible();
  // the resumed game shows its stored chat (no replay of old lines as speech)
  await expect(page.locator('[data-testid=chat-line][data-kind=human]')).toContainText(["gg everyone"]);
  await page.waitForTimeout(500);
  await expect(page.getByTestId("voice-bubble")).toHaveCount(0);
});

test("the mic button is hidden unless ?stt=1", async ({ page }) => {
  await startGame(page, 300863, 0);
  await expect(page.getByTestId("chat-mic")).toHaveCount(0);
  await page.goto(`/?still&fast&stt=1`);
  await expect(page.getByTestId("chat-mic")).toHaveCount(1);
});

const botLines = (page: Page) => page.locator('[data-testid=chat-line][data-kind=bot]');

// Skipped 2026-12-17: the Quiet and speaker buttons were removed from the chat header (the logic is kept in voice.ts).
test.skip("quiet mode: the toggle persists and reaches the game; a new game starts quiet; quiet bots still answer you", async ({ page }) => {
  await startGame(page, 301098, 0, true, "&voice_delay=0");
  const gameId = () => page.evaluate(() => (window as any).__catan.app.state.id as string);
  const quietOf = (id: string) => page.evaluate(async (g) => (await (await fetch(`/api/games/${g}`)).json()).voice_quiet, id);
  const gid = await gameId();
  await expect(page.getByTestId("chat-quiet")).toHaveAttribute("aria-pressed", "false");
  expect(await quietOf(gid)).toBe(false);
  await page.getByTestId("chat-quiet").click();
  await expect(page.getByTestId("chat-quiet")).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => quietOf(gid)).toBe(true);
  await page.reload();
  await expect(page.getByTestId("chat-quiet")).toHaveAttribute("aria-pressed", "true");
  expect(await quietOf(gid)).toBe(true);
  // the setup dialog's next game starts quiet (the panel's cookie): no greetings. Forget only the saved game (the
  // page would resume it), not the quiet setting
  await page.evaluate(() => localStorage.removeItem("catanthropic.game"));
  await page.goto(`/?still&fast&opp=${WR}&seed=301099&voice_delay=0`);
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await expect.poll(gameId).not.toBe(gid);
  const gid2 = await gameId();
  expect(await quietOf(gid2)).toBe(true);
  await page.waitForTimeout(1500);
  await expect(botLines(page)).toHaveCount(0);
  await say(page, "gg everyone");
  await expect(botLines(page)).toHaveCount(1, { timeout: 10_000 });
  await page.screenshot({ path: "/tmp/catan_va4_quiet.png" });
  await page.getByTestId("chat-quiet").click();
  await expect(page.getByTestId("chat-quiet")).toHaveAttribute("aria-pressed", "false");
  await expect.poll(() => quietOf(gid2)).toBe(false);
});

test("idle nudges: level 1, then level 2 from a different bot, at most 2 per turn", async ({ page }) => {
  await startGame(page, 300960, 0, true, "&voice_delay=0&nudge_ms=1500");
  await expect.poll(async () => (await app(page)).awaiting, { timeout: 30_000 }).toBe("human");
  const n0 = await botLines(page).count();
  await expect(botLines(page)).toHaveCount(n0 + 1, { timeout: 10_000 }); // level 1 after 1.5 s without input
  await expect(botLines(page)).toHaveCount(n0 + 2, { timeout: 10_000 }); // level 2 after 0.75 s more
  const c1 = await botLines(page).nth(n0).getAttribute("data-color");
  const c2 = await botLines(page).nth(n0 + 1).getAttribute("data-color");
  expect(c1).not.toBe(c2);
  await page.waitForTimeout(4000);
  await expect(botLines(page)).toHaveCount(n0 + 2); // never a third one this turn
  // a new game started from this page (same seat: it also opens on your move at turn 0) gets its own nudges
  await page.getByTestId("btn-new").click();
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await expect.poll(async () => (await app(page)).awaiting, { timeout: 30_000 }).toBe("human");
  const m0 = await botLines(page).count();
  await expect(botLines(page)).toHaveCount(m0 + 1, { timeout: 10_000 });
});

test("idle nudges reset on input and after an action, and pause while a modal is open", async ({ page }) => {
  await startGame(page, 300961, 0, true, "&voice_delay=0&nudge_ms=2500");
  await expect.poll(async () => (await app(page)).awaiting, { timeout: 30_000 }).toBe("human");
  const n0 = await botLines(page).count();
  for (let i = 0; i < 3; i++) { await page.waitForTimeout(1500); await page.keyboard.press("Shift"); }
  await expect(botLines(page)).toHaveCount(n0); // 4.5 s passed, never 2.5 s without input
  // an action resets it too, with no input event at all (the app's own submit, as a click would call it): the
  // first settlement 1.5 s in, then 1.5 s later still nothing (without the reset it would be 3 s idle)
  await page.waitForTimeout(1500);
  const v0 = (await app(page)).version;
  await page.evaluate(() => { const a = (window as any).__catan.app; return a.submit(a.state.legal[0].index); });
  await expect.poll(async () => (await app(page)).version).toBeGreaterThan(v0);
  await page.waitForTimeout(1500);
  await expect(botLines(page)).toHaveCount(n0);
  // a modal pauses it (the setup dialog opened from "New game", then cancelled)
  await page.getByTestId("btn-new").click();
  await expect(page.getByTestId("setup-modal")).toBeVisible();
  await page.waitForTimeout(4000);
  await expect(botLines(page)).toHaveCount(n0);
  await page.locator("[data-modal=cancel]").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await expect(botLines(page)).toHaveCount(n0 + 1, { timeout: 10_000 }); // resumes once it is closed
});

/** A scripted API human that never builds after setup (so it holds cards) until it may offer a trade. */
async function toTradeTurn(request: APIRequestContext, seed: number) {
  let s = await (await request.post("/api/games", { data: { seed, human_seat: 0, opponents: [WR, WR, WR] } })).json();
  const post = async (path: string, data: object) =>
    (await request.post(`/api/games/${s.id}/${path}`, { data: { version: s.version, ...data } })).json();
  for (let i = 0; i < 4000 && !s.done && !s.can_offer; i++) {
    if (s.awaiting === "ai") s = await post("step", { n: 1 });
    else if (!s.legal.length) s = await post("trade", { kind: s.trade.stage === "responding" ? "reject" : "cancel" });
    else {
      const g = (s.initial_phase ? ["settlement", "road"] : ["discard", "robber", "roll", "end"])
        .find((x) => s.legal.some((a: any) => a.group === x));
      s = await post("action", { index: (g ? s.legal.find((a: any) => a.group === g) : s.legal[0]).index });
    }
  }
  return s;
}

test("idle nudges pause while the trade window is open", async ({ page, request }) => {
  test.setTimeout(120_000);
  const s = await toTradeTurn(request, 300962);
  expect(s.can_offer).toBeTruthy();
  await page.goto(`/?still&fast&nudge_ms=6000#g=${s.id}`);
  await expect(page.getByTestId("btn-trade")).toBeEnabled({ timeout: 30_000 });
  await page.getByTestId("btn-trade").click();
  await expect(page.getByTestId("trade-window")).toBeVisible();
  const n0 = await botLines(page).count();
  await page.waitForTimeout(8000);
  await expect(botLines(page)).toHaveCount(n0); // 8 s without input, but the trade window is open
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("trade-window")).toHaveCount(0);
  await expect(botLines(page)).toHaveCount(n0 + 1, { timeout: 15_000 }); // resumes once it is closed
});
