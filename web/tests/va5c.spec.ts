// Spec VA5c: natural chat flow. Your line shows at once (pending, then the stored line), a typing indicator runs, the
// replies come one by one with natural pauses, failures (429, 400, network) behave as designed, and a reload shows the
// chat once, in order, without replaying it. Test seeds 301400-301403, 301407 and 301408 (VA5c test-only range
// 301400-301499).
// The Playwright server runs without the reply model (template replies), so an answer comes long before reply 1 is
// due (600 ms at the earliest) unless a test delays it on purpose.
import { expect, test, type Page, type Route } from "@playwright/test";
import { flowOf, readTrace, traceInit, type TraceEv } from "./chattrace";

const WR = "weighted_random";
const errors = new WeakMap<Page, string[]>();
test.beforeEach(async ({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  page.on("console", (m) => {
    // offline font requests and 404/409s are not page errors (as in voice.spec.ts); nor are the failed chat requests
    // these tests make on purpose (400, 429 and aborted)
    const url = m.location().url || "";
    if (m.type() === "error" && !/status of 40[49]/.test(m.text()) && !/fonts\.(googleapis|gstatic)\.com/.test(url)
      && !(/\/api\/games\/[^/]+\/chat$/.test(url) && /status of (400|429)|ERR_FAILED/.test(m.text())))
      errs.push(m.text());
  });
  await page.addInitScript(traceInit);
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

/** Nothing queued, typing or on the floor. */
const settled = (page: Page) => expect.poll(() => page.evaluate(() => (window as any).__voice.speech.idle()
  && !document.querySelector("#voice-bubbles > div, [data-testid=chat-typing]")), { timeout: 30_000 }).toBe(true);

/** A new game on `seed` (you in seat 0, fast weighted-random bots), on your move with the greetings done. */
async function startGame(page: Page, seed: number, extra = "") {
  const url = `/?still&fast&opp=${WR}&seed=${seed}&voice_delay=0${extra}`;
  await page.goto(url);
  await page.evaluate(() => localStorage.clear());
  await page.goto(url);
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => (window as any).__catan.app.state?.awaiting), { timeout: 30_000 }).toBe("human");
  await settled(page);
  return page.evaluate(() => {
    const s = (window as any).__catan.app.state;
    return { human: s.human as string, bots: Object.keys(s.voices) as string[] };
  });
}

async function say(page: Page, text: string) {
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
}

// (hasText matches a substring and ignores \u200b and \u00ad on both sides, so it can't tell a line from its cleaned copy)
const mine = (page: Page, text: string) => page.locator("[data-testid=chat-line][data-kind=human]", { hasText: text });
const typingRow = (page: Page) => page.getByTestId("chat-typing");
const name = (c: string) => c.charAt(0) + c.slice(1).toLowerCase();
const recruit = (bot: string) => `get this guy ${bot.toLowerCase()} bro`;
/** The log as it reads: each line's id (none while yours is unsent), kind, colour and text. */
const snapshot = (page: Page) => page.evaluate(() => Array.from(document.querySelectorAll<HTMLElement>("[data-testid=chat-line]"))
  .map((li) => `${li.dataset.id}|${li.dataset.kind}|${li.dataset.color}|${li.querySelector("span")?.textContent}`));
const waitReplies = (page: Page, text: string, n: number, timeout = 30_000) => expect.poll(async () =>
  flowOf(await readTrace(page), text).replies.length, { timeout }).toBeGreaterThanOrEqual(n);
const since = async (page: Page, t: number) => (await readTrace(page)).filter((e) => e.t >= t);
const count = async (page: Page, t: number, ev: string) => (await since(page, t)).filter((e) => e.ev === ev).length;
const gameId = (page: Page) => page.evaluate(() => (window as any).__catan.app.state?.id as string);
/** The measured numbers behind each gate, one line each (collected into docs/voice.md's gate table). */
const report = (what: string, x: object) => console.log(`VA5C ${what} ${JSON.stringify(x)}`);
const ms = (x: number) => Math.round(x);

/** Delays the server's chat answers by `ms` (the request is served at once; its answer waits); only the first `only`
 * requests, the rest go straight through. */
async function slowChat(page: Page, ms: number, only = Infinity) {
  let n = 0;
  await page.route("**/api/games/*/chat", async (route: Route) => {
    if (++n > only) return route.continue();
    const r = await route.fetch();
    await new Promise((res) => setTimeout(res, ms));
    await route.fulfill({ response: r });
  });
}

test("your line shows at once with a typing indicator; replies come one by one; no duplicates after the merge or a reload", async ({ page }) => {
  test.setTimeout(120_000);
  const g = await startGame(page, 301400);

  // the server's answer comes 1.5 s late: your line and "..." show at once anyway
  await slowChat(page, 1500);
  const m1 = recruit(g.bots[0]);
  await say(page, m1);
  await expect(mine(page, m1)).toHaveAttribute("data-state", "sending");
  await expect(typingRow(page)).toBeVisible();
  await expect(typingRow(page)).not.toHaveAttribute("data-color", /./);
  await page.screenshot({ path: "/tmp/catan_va5c_sending.png" });
  await waitReplies(page, m1, 2);
  let f = flowOf(await readTrace(page), m1);
  expect(f.echo - f.send).toBeLessThan(150); // gate: his line within 150 ms of Send
  expect(f.typing[0].color).toBe(""); // gate: "..." shows while the request is in flight
  expect(f.typing[0].t - f.send).toBeLessThan(150);
  expect(f.answer! - f.send).toBeGreaterThanOrEqual(1500);
  expect(f.stored).toBeGreaterThanOrEqual(f.answer!); // reconciled into the stored line when the answer came
  expect(f.replies.length).toBeGreaterThanOrEqual(2);
  expect(f.replies[0].id).toBeGreaterThan(f.hid); // gate: after his line, in order, at least 500 ms apart
  expect(f.replies[1].id).toBeGreaterThan(f.replies[0].id);
  expect(f.replies[0].t - f.echo).toBeGreaterThanOrEqual(500);
  expect(f.replies[1].t - f.replies[0].t).toBeGreaterThanOrEqual(500);
  // the second reply is announced by name before it shows; the bubbles follow the replies in order
  const r2 = f.replies[1];
  expect(f.typing.some((x) => x.color === r2.color && x.text === `${name(r2.color)} is typing...` && x.t > f.replies[0].t
    && x.t <= r2.t)).toBe(true);
  expect(f.bubbles.slice(0, 2).map((b) => b.color)).toEqual(f.replies.slice(0, 2).map((r) => r.color));
  report("slow", { line: ms(f.echo - f.send), typing: ms(f.typing[0].t - f.send), answer: ms(f.answer! - f.send),
    replies: f.replies.map((r) => ms(r.t - f.echo)), gap: ms(f.replies[1].t - f.replies[0].t) });
  await page.unroute("**/api/games/*/chat");
  await settled(page);

  // at the server's normal speed reply 1 still waits a natural pause, announced by name in the chat and by its box
  const m2 = recruit(g.bots[1]);
  await say(page, m2);
  await expect(page.getByTestId("typing-bubble")).toBeVisible({ timeout: 3000 });
  await page.screenshot({ path: "/tmp/catan_va5c_typing.png" });
  await waitReplies(page, m2, 2);
  f = flowOf(await readTrace(page), m2);
  const r1 = f.replies[0];
  const tr = await since(page, f.send);
  expect(f.echo - f.send).toBeLessThan(150);
  expect(tr.some((e) => e.ev === "typing" && e.color === r1.color && e.text === `${name(r1.color)} is typing...`
    && e.t >= f.answer! && e.t < r1.t)).toBe(true);
  expect(tr.some((e) => e.ev === "typing-bubble" && e.color === r1.color && e.t >= f.answer! && e.t < r1.t)).toBe(true);
  expect(r1.t - f.echo).toBeGreaterThanOrEqual(590); // 600-1800 ms after his line
  expect(r1.t - f.echo).toBeLessThan(1800 + 1000); // (plus slack for a busy test page)
  expect(f.replies[1].t - r1.t).toBeGreaterThanOrEqual(500);
  report("normal", { line: ms(f.echo - f.send), answer: ms(f.answer! - f.send), named: ms(tr.find((e) => e.ev === "typing"
    && e.color === r1.color)!.t - f.send), replies: f.replies.map((r) => ms(r.t - f.echo)), gap: ms(f.replies[1].t - r1.t) });
  await settled(page);

  // no duplicates: every stored line once, his lines once each, nothing left pending
  const before = await snapshot(page);
  expect(new Set(before).size).toBe(before.length);
  expect(before.filter((x) => x.startsWith("undefined|"))).toEqual([]);
  for (const m of [m1, m2]) expect(before.filter((x) => x.endsWith(`|human|${g.human}|${m}`))).toHaveLength(1);
  // a reload shows the same chat once, in order, without replaying it
  await page.reload();
  await expect.poll(() => snapshot(page), { timeout: 15_000 }).toEqual(before);
  await page.waitForTimeout(2500);
  expect((await readTrace(page)).filter((e) => ["bubble", "typing-bubble"].includes(e.ev) || (e.ev === "typing" && e.color !== "-")))
    .toEqual([]);
  expect(await snapshot(page)).toEqual(before);
  report("reload", { lines: before.length, distinct: new Set(before).size, same_after_reload: true });
});

test("429 keeps your line with a slow-down hint, 400 removes it, a network error marks it failed with a retry", async ({ page }) => {
  test.setTimeout(120_000);
  const g = await startGame(page, 301401);
  const bots = page.locator("[data-testid=chat-line][data-kind=bot]");
  const n0 = await bots.count();

  // 429: kept with "slow down", no typing, no reply; its retry sends it
  await page.route("**/api/games/*/chat", (r) => r.fulfill({ status: 429, contentType: "application/json",
    body: JSON.stringify({ error: "at most one message per second" }) }));
  const m1 = recruit(g.bots[0]);
  await say(page, m1);
  await expect(mine(page, m1)).toHaveAttribute("data-state", "limited");
  await expect(mine(page, m1)).toContainText("slow down");
  await expect(page.locator(".voice-hint.show")).toContainText("Slow down");
  await expect(typingRow(page)).toHaveCount(0);
  await page.screenshot({ path: "/tmp/catan_va5c_429.png" });
  await page.waitForTimeout(2500);
  await expect(bots).toHaveCount(n0);
  await page.unroute("**/api/games/*/chat");
  await mine(page, m1).getByTestId("chat-retry").click();
  await waitReplies(page, m1, 1);
  await expect(mine(page, m1)).not.toHaveAttribute("data-state", /./);
  await settled(page);

  // 400: removed, with a short notice; the text goes back in the box
  await page.route("**/api/games/*/chat", (r) => r.fulfill({ status: 400, contentType: "application/json",
    body: JSON.stringify({ error: "message longer than 200 characters" }) }));
  const m2 = "this one bounces";
  await say(page, m2);
  await expect(page.locator(".voice-hint.show")).toContainText("Not sent: message longer than 200 characters");
  await expect(mine(page, m2)).toHaveCount(0);
  await expect(page.getByTestId("chat-input")).toHaveValue(m2);
  await expect(typingRow(page)).toHaveCount(0);
  await page.unroute("**/api/games/*/chat");
  await page.getByTestId("chat-input").fill("");

  // a network error: failed, with a retry; the retry sends it (answered 0.8 s late, so its sending state is seen)
  await page.route("**/api/games/*/chat", (r) => r.abort("failed"));
  const m3 = recruit(g.bots[1]);
  await say(page, m3);
  await expect(mine(page, m3)).toHaveAttribute("data-state", "failed");
  await expect(mine(page, m3)).toContainText("not sent");
  await expect(typingRow(page)).toHaveCount(0);
  await page.screenshot({ path: "/tmp/catan_va5c_failed.png" });
  await page.unroute("**/api/games/*/chat");
  await slowChat(page, 800);
  await mine(page, m3).getByTestId("chat-retry").click();
  await expect(mine(page, m3)).toHaveAttribute("data-state", "sending");
  await expect(typingRow(page)).toBeVisible();
  await waitReplies(page, m3, 1);
  await expect(mine(page, m3)).not.toHaveAttribute("data-state", /./);
  await page.unroute("**/api/games/*/chat");
  await settled(page);

  // a lost answer: the server stored the line but its answer never came; the retry finds the stored copy and sends
  // nothing again
  const tL = await page.evaluate(() => performance.now());
  await page.route("**/api/games/*/chat", async (r) => { await r.fetch(); await r.abort("failed"); });
  const m4 = "did that go through";
  await say(page, m4);
  await expect(mine(page, m4)).toHaveAttribute("data-state", "failed");
  await page.unroute("**/api/games/*/chat");
  await mine(page, m4).getByTestId("chat-retry").click();
  await expect(mine(page, m4)).not.toHaveAttribute("data-state", /./);
  await settled(page);
  expect(await count(page, tL, "request")).toBe(1);

  // the same when the server's cleaning (VA5d) changes the stored text: the soft hyphen is dropped from the stored copy,
  // which still replaces the failed row, and the retry sends nothing again (added at the merge with voice/chat-fuzz)
  const tS = await page.evaluate(() => performance.now());
  await page.route("**/api/games/*/chat", async (r) => { await r.fetch(); await r.abort("failed"); });
  const m5 = "did that\u00ad one go through";
  const m5s = "did that one go through";
  await say(page, m5);
  await expect(mine(page, m5)).toHaveAttribute("data-state", "failed");
  await page.unroute("**/api/games/*/chat");
  await mine(page, m5).getByTestId("chat-retry").click();
  await expect(page.locator("[data-testid=chat-line][data-kind=human][data-state]")).toHaveCount(0); // the failed row is gone
  await expect(mine(page, m5s)).not.toHaveAttribute("data-state", /./); // one line with that text (strict): the stored copy
  await settled(page);
  expect(await count(page, tS, "request")).toBe(1);

  // stored once each, the bounced line never; the same after a reload
  const before = await snapshot(page);
  expect(new Set(before).size).toBe(before.length);
  for (const m of [m1, m3, m4, m5s]) expect(before.filter((x) => x.endsWith(`|human|${g.human}|${m}`))).toHaveLength(1);
  expect(before.some((x) => x.endsWith(`|${m2}`))).toBe(false);
  await page.reload();
  await expect.poll(() => snapshot(page), { timeout: 15_000 }).toEqual(before);

  // at most 3 lines of yours wait to go out: a 4th is refused with "Slow down" and stays in the box (the first one's
  // answer never comes, so all three are still waiting)
  await page.route("**/api/games/*/chat", () => new Promise<void>(() => undefined));
  for (const m of ["one", "two", "three"]) await say(page, m);
  await say(page, "four");
  await expect(page.locator(".voice-hint.show")).toContainText("Slow down");
  await expect(page.getByTestId("chat-input")).toHaveValue("four");
  await expect(page.locator("[data-testid=chat-line][data-kind=human][data-state=sending]")).toHaveCount(3);
  await page.unrouteAll({ behavior: "ignoreErrors" });
  report("failures", { limited_kept: true, rejected_removed: true, failed_retried_once: true, lost_answer_adopted: true,
    fourth_refused: true, lines: before.length,
    distinct: new Set(before).size });
});

// Skipped 2026-12-17: the Quiet and speaker buttons were removed from the chat header (the logic is kept in voice.ts).
test.skip("muted: replies still come one by one, with the typing row but no bubbles", async ({ page }) => {
  test.setTimeout(90_000);
  // without voices, as the app ships by default (Spec VA8: with voices on, mute silences them and the bubbles stay;
  // va8.spec.ts), so this holds with PW_TTS=fake too
  await page.route("**/api/meta", async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, json: { ...(await r.json()), tts: null } });
  });
  const g = await startGame(page, 301402);
  await page.getByTestId("voice-mute").click();
  const m = recruit(g.bots[2]);
  await say(page, m);
  await waitReplies(page, m, 2);
  const f = flowOf(await readTrace(page), m);
  expect(f.echo - f.send).toBeLessThan(150);
  expect(f.typing.some((x) => x.color === f.replies[0].color && x.t < f.replies[0].t)).toBe(true);
  expect(f.replies[0].t - f.echo).toBeGreaterThanOrEqual(590);
  expect(f.replies[1].t - f.replies[0].t).toBeGreaterThanOrEqual(500);
  expect((await since(page, f.send)).filter((e) => ["bubble", "typing-bubble", "speaking"].includes(e.ev))).toEqual([]);
  // replies to two messages in a row, both short and already due: still at least 600 ms apart while muted
  await settled(page);
  const shown = await page.evaluate(async (c) => {
    const q = (window as any).__voice.speech;
    const times: number[] = [];
    const reveal = q.host.reveal;
    q.host.reveal = (l: unknown) => { times.push(performance.now()); reveal(l); };
    const line = (id: number, text: string) => ({ id, n: 0, color: c, kind: "bot", text });
    q.reply([line(990011, "ok")], performance.now() - 5000);
    q.reply([line(990012, "lol")], performance.now() - 5000);
    while (times.length < 2) await new Promise((r) => setTimeout(r, 50));
    q.host.reveal = reveal;
    return times;
  }, g.bots[0]);
  expect(shown[1] - shown[0]).toBeGreaterThanOrEqual(590);
  report("muted", { line: ms(f.echo - f.send), replies: f.replies.map((r) => ms(r.t - f.echo)), gap: ms(f.replies[1].t - f.replies[0].t),
    bubbles: 0, two_messages_gap: ms(shown[1] - shown[0]) });
});

test("one speech queue: replies go before queued event lines, each line after the previous one finished", async ({ page }) => {
  test.setTimeout(90_000);
  const g = await startGame(page, 301403);
  const t0 = await page.evaluate(() => performance.now());
  // white-box: two event lines, then two replies, through the page's own queue (these lines are not stored, so only
  // their bubbles show)
  await page.evaluate(([a]) => {
    const line = (id: number, color: string, text: string) => ({ id, n: 0, color, kind: "bot", text });
    (window as any).__voice.speech.event(line(990001, a, "event one"));
  }, g.bots);
  // once "event one" is speaking, another event line and then two replies are queued
  await expect.poll(async () => (await since(page, t0)).filter((e) => e.ev === "bubble").length, { timeout: 10_000 }).toBe(1);
  await page.evaluate(([a, b, c]) => {
    const q = (window as any).__voice.speech;
    const line = (id: number, color: string, text: string) => ({ id, n: 0, color, kind: "bot", text });
    q.event(line(990002, b, "event two"));
    q.reply([line(990003, c, "reply one"), line(990004, a, "reply two")], performance.now());
  }, g.bots);
  await expect.poll(async () => (await since(page, t0)).filter((e) => e.ev === "bubble-end").length, { timeout: 30_000 }).toBe(4);
  const tr: TraceEv[] = (await since(page, t0)).filter((e) => e.ev === "bubble" || e.ev === "bubble-end");
  // the replies go ahead of "event two", which was queued before them; one bubble at a time
  expect(tr.filter((e) => e.ev === "bubble-end").map((e) => e.text)).toEqual(["event one", "reply one", "reply two", "event two"]);
  expect(tr.map((e) => e.ev)).toEqual(["bubble", "bubble-end", "bubble", "bubble-end", "bubble", "bubble-end", "bubble", "bubble-end"]);
  expect(tr[4].t - tr[3].t).toBeGreaterThanOrEqual(650); // reply two: 700-1500 ms after reply one finished speaking
  // the log keeps the newest 60 stored lines; local trade hints ride on top and never push a stored line out
  const kept = await page.evaluate(() => {
    const line = (id: number, kind: string) => ({ id, n: 0, color: "RED", kind, text: `l${id}` });
    const lines = [...Array.from({ length: 65 }, (_, k) => line(k + 1, "bot")), line(3.5, "system"), line(30.5, "system"),
      line(64.5, "system")].sort((a, b) => a.id - b.id);
    return ((window as any).__voice.trim(lines) as { id: number }[]).map((l) => l.id);
  });
  expect(kept).toEqual([...Array.from({ length: 60 }, (_, k) => k + 6), 30.5, 64.5].sort((a, b) => a - b));
  // a voice that fails (its speak() rejects before any text) is skipped: the next line still plays
  const t1 = await page.evaluate(() => performance.now());
  await page.evaluate(([a, b]) => {
    const v = (window as any).__voice;
    const speak = v.out.speak.bind(v.out);
    let once = true;
    v.out.speak = (...args: unknown[]) => (once ? ((once = false), Promise.reject(new Error("no voice"))) : speak(...args));
    const line = (id: number, color: string, text: string) => ({ id, n: 0, color, kind: "bot", text });
    v.speech.reply([line(990005, a, "this one fails")], performance.now());
    v.speech.event(line(990006, b, "this one plays"));
  }, g.bots);
  await expect.poll(async () => (await since(page, t1)).filter((e) => e.ev === "bubble-end").map((e) => e.text), { timeout: 15_000 })
    .toEqual(["this one plays"]);
  report("queue", { order: tr.filter((e) => e.ev === "bubble-end").map((e) => e.text), reply_gap: ms(tr[4].t - tr[3].t),
    after_failed_voice: "next line played" });
});

test("lines sent quickly never vanish or swap, and payloads that arrive during a send merge after its answer", async ({ page }) => {
  test.setTimeout(240_000);
  // without voices (as in the muted test): this race needs text timing's long hold, which audio doesn't have
  await page.route("**/api/meta", async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, json: { ...(await r.json()), tts: null } });
  });
  // bubbles stay up 6 s, so m1's replies are still waiting when m2's answer comes (checked below)
  const g = await startGame(page, 301407, "&voice_hold=6000&nudge_ms=600000"); // (no idle nudge in the long wait)
  const t0 = await page.evaluate(() => performance.now());
  // the answers to m1 and m2 wait until the test lets them go (polled here, not in the busy page); later ones go through
  const release: (() => void)[] = [];
  let n = 0;
  await page.route("**/api/games/*/chat", async (route: Route) => {
    const k = n++;
    if (k > 1) return route.continue();
    const r = await route.fetch();
    await new Promise<void>((res) => { release[k] = res; });
    await route.fulfill({ response: r });
  });
  const m1 = recruit(g.bots[0]);
  await say(page, m1);
  // while m1 is in flight (and stored: its held answer is ready), other game payloads arrive, as main.ts passes on every
  // answer: they already hold m1 and its replies. (Fetched rather than played, so the page's 3D board stays idle.)
  await expect.poll(() => !!release[0], { timeout: 15_000 }).toBe(true);
  const injected: { t: number; has: boolean }[] = [];
  for (let k = 0; k < 3; k++) {
    await page.waitForTimeout(250);
    injected.push(await page.evaluate(async (m) => {
      const r = await fetch(`/api/games/${(window as any).__catan.app.state.id}`);
      const s = await r.json();
      (window as any).__voice.update(s);
      return { t: performance.now(), has: s.chat.some((l: any) => l.kind === "human" && l.text === m) };
    }, m1));
  }
  expect(injected.every((x) => x.has)).toBe(true);
  // m2 while m1 is still in flight (it goes out 1 s after m1's answer), then m1's answer
  const m2 = recruit(g.bots[1]);
  await say(page, m2);
  await expect(mine(page, m2)).toHaveAttribute("data-state", "sending");
  release[0]();
  // m3 while m2 is in flight, then m2's answer (m1's replies still waiting)
  await expect.poll(() => !!release[1], { timeout: 15_000 }).toBe(true);
  const m3 = "whos winning rn";
  await say(page, m3);
  await expect(mine(page, m3)).toHaveAttribute("data-state", "sending");
  release[1]();
  await waitReplies(page, m3, 1, 150_000); // after m1's and m2's replies
  await page.unroute("**/api/games/*/chat");
  await settled(page);
  const tr = await since(page, t0);
  const f1 = flowOf(tr, m1);
  const f2 = flowOf(tr, m2);
  // stored lines of yours never leave the log; a line still sending leaves only for its stored copy, in the same frame
  expect(tr.filter((e) => e.ev === "gone" && e.kind === "human" && (e.id !== null || e.replaced !== true))).toEqual([]);
  // your lines always read once each, in the order you sent them
  const sent = [m1, m2, m3];
  for (const e of tr.filter((x) => x.ev === "mine")) {
    const texts = (e.texts as string[]).filter((x) => sent.includes(x));
    expect(new Set(texts).size).toBe(texts.length);
    const idx = texts.map((x) => sent.indexOf(x));
    expect(idx).toEqual([...idx].sort((a, b) => a - b));
  }
  // the races this test is about really happened (else the checks above prove nothing): the other payloads arrived
  // while m1 was in flight, m2's answer came while m1's last reply still waited, and m3 was sent while m2 was in flight
  const during = injected.filter((x) => x.t < f1.answer!).length;
  expect(during).toBe(3);
  expect(f2.answer!).toBeGreaterThan(f1.answer!);
  expect(f2.answer!).toBeLessThan(f1.replies[f1.replies.length - 1].t);
  expect(flowOf(tr, m3).send).toBeLessThan(f2.answer!);
  // each got its replies, after it and one by one; nothing doubled, here or after a reload
  expect(f1.replies.length).toBeGreaterThanOrEqual(2);
  expect(f1.replies[1].t - f1.replies[0].t).toBeGreaterThanOrEqual(500);
  for (const m of sent) expect(flowOf(tr, m).replies.length).toBeGreaterThanOrEqual(1);
  const before = await snapshot(page);
  expect(new Set(before).size).toBe(before.length);
  for (const m of sent) expect(before.filter((x) => x.endsWith(`|human|${g.human}|${m}`))).toHaveLength(1);
  await page.reload();
  await expect.poll(() => snapshot(page), { timeout: 15_000 }).toEqual(before);
  report("quick", { sends: 3, payloads_during_m1: during, human_rows_gone: 0, order_checks: tr.filter((x) => x.ev === "mine").length,
    m1_replies: f1.replies.map((r) => ms(r.t - f1.echo)), m2_answer_before_m1_last_reply: ms(f1.replies[f1.replies.length - 1].t - f2.answer!),
    lines: before.length });
});

test("a new game while a line is sending: the old answer is ignored and the new game's chat goes out at once", async ({ page }) => {
  test.setTimeout(120_000);
  await startGame(page, 301408);
  const old = await gameId(page);
  const t0 = await page.evaluate(() => performance.now());
  // the old line's answer waits until the test lets it go: after the new game's first line has been answered
  const release: (() => void)[] = [];
  let n = 0;
  await page.route("**/api/games/*/chat", async (route: Route) => {
    if (n++ > 0) return route.continue();
    const r = await route.fetch();
    await new Promise<void>((res) => { release[0] = res; });
    await route.fulfill({ response: r }).catch(() => undefined); // (on a slow machine the page may have given up on it)
  });
  await say(page, "anyone here");
  await expect(mine(page, "anyone here")).toHaveAttribute("data-state", "sending");
  // a new game from the setup dialog while that line is in flight
  await page.getByTestId("btn-new").click();
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click();
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
  await expect.poll(() => gameId(page)).not.toBe(old);
  await expect(mine(page, "anyone here")).toHaveCount(0); // it went with its game
  await expect(typingRow(page)).toHaveCount(0);
  const bots = await page.evaluate(() => Object.keys((window as any).__catan.app.state.voices));
  const m = recruit(bots[0]);
  await say(page, m);
  // the new line goes out and is answered while the old request is still held
  const answerOf = async (k: number) => {
    const tr = await since(page, t0);
    const reqs = tr.filter((e) => e.ev === "request");
    return reqs.length > k ? tr.find((e) => e.ev === "answer" && e.start === reqs[k].t) : undefined;
  };
  await expect.poll(async () => !!(await answerOf(1)), { timeout: 30_000 }).toBe(true);
  expect(await answerOf(0)).toBeUndefined();
  // then the old answer comes back, a real one: nothing of the old game shows
  await expect.poll(() => !!release[0]).toBe(true);
  release[0]();
  await expect.poll(async () => !!(await answerOf(0)), { timeout: 10_000 }).toBe(true);
  const [oldAns, newAns] = [(await answerOf(0))!, (await answerOf(1))!];
  expect(oldAns.status).toBe(200);
  expect(oldAns.t).toBeGreaterThan(newAns.t);
  await waitReplies(page, m, 1);
  const f = flowOf(await readTrace(page), m);
  expect(f.answer! - f.send).toBeLessThan(1000);
  await settled(page);
  await expect(mine(page, "anyone here")).toHaveCount(0);
  const snap = await snapshot(page);
  expect(new Set(snap).size).toBe(snap.length);
  expect(snap.some((x) => x.endsWith("|anyone here"))).toBe(false);
  await page.unroute("**/api/games/*/chat");
  report("newgame", { new_line_answered_ms: ms(f.answer! - f.send), old_answer_status: oldAns.status,
    old_answer_after_new_ms: ms(oldAns.t - newAns.t), old_line_shown: 0 });
});
