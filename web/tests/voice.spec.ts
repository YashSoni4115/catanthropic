// Spec VA0 voice UI. Test seeds 300850-300869 (VA0 range 300800-300899).
import { expect, test, type Page } from "@playwright/test";

const WR = "weighted_random";
const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error" && !/status of 40[49]/.test(m.text())) errs.push(m.text()); });
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

async function startGame(page: Page, seed: number, seat: number, fast = true, extra = "") {
  await page.goto(`/?still${fast ? "&fast" : ""}&seed=${seed}${extra}`);
  await page.evaluate(() => localStorage.clear());
  await page.goto(`/?still${fast ? "&fast" : ""}&seed=${seed}${extra}`);
  await page.getByTestId("seat").selectOption(String(seat));
  for (const i of [0, 1, 2]) await page.getByTestId(`opp-${i}`).selectOption(WR);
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

test("bots greet and talk during AI turns, with a bubble by the speaker's box", async ({ page }) => {
  await startGame(page, 300860, 3); // the human places last: three AI turns first
  const lines = page.locator('[data-testid=chat-line][data-kind=bot]');
  await expect(lines.first()).toBeVisible();
  // a line said during an AI move (version > 0), before the human ever acted
  const ai = page.locator('[data-testid=chat-line][data-kind=bot]:not([data-n="0"])');
  await expect(ai.first()).toBeVisible({ timeout: 20_000 });
  const n = Number(await ai.first().getAttribute("data-n"));
  expect(n).toBeGreaterThan(0);
  expect(n).toBeLessThanOrEqual(6);
  const color = (await ai.first().getAttribute("data-color"))!;
  await expect(ai.first()).toContainText(/\w/);
  await expect(ai.first().locator("small")).toContainText(/·/); // accent · tone tag
  await expect(page.locator(`[data-testid=voice-bubble][data-color=${color}]`)).toBeVisible({ timeout: 15_000 });
  await page.screenshot({ path: "/tmp/catan_va0_bubble.png" });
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

test("mute and hide-chat persist across reloads; a muted bot line shows in the log without a bubble", async ({ page }) => {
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
