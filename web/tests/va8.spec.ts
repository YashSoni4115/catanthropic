// Spec VA8: bot voices out loud (AudioSpeechOutput, web/src/voice_audio.ts). The test server runs the app as it ships
// (voices off, playwright.config.ts), so these tests give the page its voices themselves: /api/meta reports TTS and
// each GET /api/games/<id>/tts/<line_id> is answered with a WAV made here (the server's endpoint is covered by
// catan_rl/tests/test_va8.py; PW_TTS=fake runs it end to end). Playback is stubbed: headless Chromium's audio clock is
// not exact, so the stub "plays" each clip for exactly its length and logs it, and a MutationObserver logs the glow.
// Test seeds 301650-301653 (VA8 test-only 301600-301699, docs/baselines.md).
import { expect, test, type Page } from "@playwright/test";

const WR = "weighted_random";
const errors = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  errors.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error" && !/status of 40[49]/.test(m.text()) && !/fonts\.(googleapis|gstatic)\.com/.test(m.location().url || ""))
      errs.push(m.text());
  });
});
test.afterEach(({ page }) => { expect(errors.get(page)).toEqual([]); });

type AudioEv = { ev: "play" | "ended" | "pause"; src: string; t: number; dur?: number };
type GlowEv = { t: number; speaking: string };

/** Timer-driven playback for every media element, plus logs of playback (__audioLog) and of the glow (__glowLog). */
function stubAudio() {
  const w = window as unknown as { __audioLog: AudioEv[]; __glowLog: GlowEv[] };
  const log: AudioEv[] = (w.__audioLog = []);
  const glow: GlowEv[] = (w.__glowLog = []);
  const playing = new WeakMap<HTMLMediaElement, { t0: number; timer: number }>();
  const P = HTMLMediaElement.prototype;
  const ct = Object.getOwnPropertyDescriptor(P, "currentTime")!;
  Object.defineProperty(P, "currentTime", {
    configurable: true,
    get(this: HTMLMediaElement) { const s = playing.get(this); return s ? (performance.now() - s.t0) / 1000 : ct.get!.call(this); },
    set(this: HTMLMediaElement, v: number) { ct.set!.call(this, v); },
  });
  Object.defineProperty(P, "paused", { configurable: true, get(this: HTMLMediaElement) { return !playing.has(this); } });
  const pending = new WeakMap<HTMLMediaElement, () => void>(); // a play() still waiting for its clip's metadata
  P.play = function (this: HTMLMediaElement) {
    const el = this;
    pending.get(el)?.(); // like a browser: a newer play() (a new source) aborts the one still loading
    const old = playing.get(el); // and the old clip is gone (no late "ended" from it)
    if (old) { window.clearTimeout(old.timer); playing.delete(el); }
    return new Promise<void>((resolve, reject) => {
      const go = () => {
        pending.delete(el);
        const dur = el.duration;
        if (!Number.isFinite(dur)) { reject(new DOMException("no audio", "NotSupportedError")); return; }
        const t0 = performance.now();
        const timer = window.setTimeout(() => {
          playing.delete(el);
          log.push({ ev: "ended", src: el.src, t: performance.now() });
          el.dispatchEvent(new Event("ended"));
        }, dur * 1000);
        playing.set(el, { t0, timer });
        log.push({ ev: "play", src: el.src, t: t0, dur });
        resolve();
        // the mute test presses mute 200 ms into the next line (a click from the test could come after a short line ends)
        if ((w as unknown as { __muteAtNextLine?: boolean }).__muteAtNextLine && dur > 0.1) {
          (w as unknown as { __muteAtNextLine?: boolean }).__muteAtNextLine = false;
          window.setTimeout(() => document.querySelector<HTMLElement>("[data-testid=voice-mute]")?.click(), 200);
        }
      };
      if (el.readyState >= 1) { go(); return; }
      const bad = () => { pending.delete(el); el.removeEventListener("loadedmetadata", go); reject(new DOMException("bad audio", "NotSupportedError")); };
      el.addEventListener("loadedmetadata", go, { once: true });
      el.addEventListener("error", bad, { once: true });
      pending.set(el, () => {
        el.removeEventListener("loadedmetadata", go);
        el.removeEventListener("error", bad);
        reject(new DOMException("interrupted by a new load request", "AbortError"));
      });
    });
  };
  P.pause = function (this: HTMLMediaElement) {
    const s = playing.get(this);
    if (!s) return;
    window.clearTimeout(s.timer);
    playing.delete(this);
    log.push({ ev: "pause", src: this.src, t: performance.now() });
  };
  const watch = () => new MutationObserver(() => {
    const v = document.body?.dataset.speaking || "";
    if (!glow.length || glow[glow.length - 1].speaking !== v) glow.push({ t: performance.now(), speaking: v });
  }).observe(document.documentElement, { subtree: true, attributes: true, attributeFilter: ["data-speaking"] });
  if (document.documentElement) watch(); else document.addEventListener("readystatechange", watch, { once: true });
}

/** A mono 16-bit WAV of a soft tone, ``seconds`` long (8 kHz keeps it small). */
function toneWav(seconds: number): Buffer {
  const rate = 8000, n = Math.round(rate * seconds), buf = Buffer.alloc(44 + 2 * n);
  buf.write("RIFF", 0); buf.writeUInt32LE(36 + 2 * n, 4); buf.write("WAVE", 8); buf.write("fmt ", 12);
  buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22); buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(2 * rate, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34); buf.write("data", 36);
  buf.writeUInt32LE(2 * n, 40);
  for (let i = 0; i < n; i++) buf.writeInt16LE(Math.round(2000 * Math.sin((2 * Math.PI * 220 * i) / rate)), 44 + 2 * i);
  return buf;
}

/** The page sees a server with voices: /api/meta reports TTS, and each line's audio is a tone of 0.8-1.6 s (by line id).
 * With PW_TTS=fake the server has voices of its own and answers itself. Returns the line ids whose audio was asked for. */
async function giveVoices(page: Page): Promise<number[]> {
  const asked: number[] = [];
  page.on("request", (r) => { const m = /\/tts\/(\d+)$/.exec(r.url()); if (m) asked.push(Number(m[1])); });
  if (process.env.PW_TTS === "fake") return asked;
  await page.route("**/api/meta", async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, json: { ...(await r.json()), tts: { engine: "fake", ready: true, error: null } } });
  });
  await page.route(/\/api\/games\/\w+\/tts\/\d+$/, (route) => {
    const id = Number(/\/tts\/(\d+)$/.exec(route.request().url())![1]);
    return route.fulfill({ status: 200, contentType: "audio/wav", body: toneWav(0.8 + (id % 5) * 0.2) });
  });
  return asked;
}

async function startGame(page: Page, seed: number, extra = "") {
  const url = `/?still&fast&opp=${WR}&seed=${seed}&voice_delay=0${extra}`;
  await page.goto(url);
  await page.evaluate(() => localStorage.clear());
  await page.goto(url);
  await page.getByTestId("seat").selectOption("0");
  await page.getByTestId("start").click(); // the first user gesture: audio may start from here on
  await expect(page.getByTestId("setup-modal")).toHaveCount(0);
}

async function say(page: Page, text: string) {
  await page.waitForTimeout(1100); // the input sends at most one message per second
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
}

const audioLog = (page: Page) => page.evaluate(() => (window as unknown as { __audioLog: AudioEv[] }).__audioLog);
const glowLog = (page: Page) => page.evaluate(() => (window as unknown as { __glowLog: GlowEv[] }).__glowLog);
/** Plays of line audio (the unlock clip is 10 ms of silence). */
const linePlays = async (page: Page) => (await audioLog(page)).filter((e) => e.ev === "play" && (e.dur ?? 0) > 0.1);
const botLines = (page: Page) => page.locator("[data-testid=chat-line][data-kind=bot]");
const speaking = (page: Page) => page.evaluate(() => document.body.dataset.speaking || "");
/** Everything said: nothing queued, typing or sending (VA5c: replies wait their turn in the speech queue, so the glow and
 * the bubbles alone can be off between two replies), then no glow and no bubble. */
const idle = async (page: Page) => {
  await expect.poll(() => page.evaluate(() => (window as unknown as { __voice: { speech: { idle(): boolean } } }).__voice.speech.idle()
    && !document.querySelector("#voice-bubbles > div, [data-testid=chat-typing]")), { timeout: 30_000 }).toBe(true);
  await expect.poll(() => speaking(page), { timeout: 30_000 }).toBe("");
  await expect(page.getByTestId("voice-bubble")).toHaveCount(0, { timeout: 15_000 });
};

test("every bot line is fetched and played once, one at a time, and the glow lasts as long as its audio", async ({ page }) => {
  test.setTimeout(120_000);
  await page.addInitScript(stubAudio);
  const asked = await giveVoices(page);
  await startGame(page, 301650);
  await expect(botLines(page).first()).toBeVisible({ timeout: 15_000 });
  await idle(page);
  for (const text of ["hey red whats up", "gg everyone", "who's winning?"]) {
    await say(page, text);
    await idle(page);
  }
  const spoken = await page.evaluate(() => (window as unknown as { __voice: { chat: { id: number; kind: string }[] } })
    .__voice.chat.filter((l) => l.kind === "bot").map((l) => l.id));
  expect(spoken.length).toBe(await botLines(page).count());
  expect(spoken.length).toBeGreaterThanOrEqual(3);
  // each line's audio was requested (at most twice: the prefetch and the line's turn share one fetch)
  expect([...new Set(asked)].sort((a, b) => a - b)).toEqual([...spoken].sort((a, b) => a - b));
  const plays = await linePlays(page);
  expect(plays.length).toBe(spoken.length);
  const log = await audioLog(page);
  const ends = log.filter((e) => e.ev === "ended" && plays.some((p) => p.src === e.src));
  expect(ends.length).toBe(plays.length);
  // never two lines at once
  for (let k = 1; k < plays.length; k++) expect(plays[k].t).toBeGreaterThanOrEqual(ends[k - 1].t);
  // the glow: on from the line's start to its end, within 300 ms of the audio's length
  const glow = await glowLog(page);
  const rows = plays.map((p, k) => {
    const on = [...glow].reverse().find((g) => g.t <= p.t + 50 && g.speaking !== "");
    const off = on && glow.find((g) => g.t > on.t && g.speaking === "");
    return { on, off, glow: on && off ? off.t - on.t : NaN, dur: p.dur! * 1000, late: ends[k].t - p.t - p.dur! * 1000 };
  });
  // "late": how far past its length the stub's clip ended (a busy main thread delays its timer, and so the glow)
  console.log(`VA8 glow minus audio, ms per line: ${rows.map((r) => Math.round(r.glow - r.dur)).join(", ")}` +
    ` (clip ended late by: ${rows.map((r) => Math.round(r.late)).join(", ")})`);
  for (const r of rows) {
    expect(r.on, "glow on at the line's start").toBeTruthy();
    expect(r.off, "glow off after the line").toBeTruthy();
    expect(Math.abs(r.glow - r.dur) / 1000).toBeLessThanOrEqual(0.3);
  }
  // the volume control reaches the audio and is saved
  await page.getByTestId("voice-volume").fill("0.35");
  await expect.poll(() => page.evaluate(() => localStorage.getItem("catanthropic.voice.volume"))).toBe("0.35");
  expect(await page.evaluate(() => (window as unknown as { __voice: { audio: { el: HTMLAudioElement } } }).__voice.audio.el.volume))
    .toBeCloseTo(0.35, 5);
  await page.screenshot({ path: "/tmp/catan_va8_panel.png" });
});

// Skipped 2026-12-17: the Quiet and speaker buttons were removed from the chat header (the logic is kept in voice.ts).
test.skip("mute stops the voice at once and later lines speak in bubbles only; unmute brings the voices back", async ({ page }) => {
  test.setTimeout(120_000);
  await page.addInitScript(stubAudio);
  await giveVoices(page);
  await startGame(page, 301651);
  await expect(botLines(page).first()).toBeVisible({ timeout: 15_000 });
  await idle(page);
  const before = (await linePlays(page)).length;
  await page.evaluate(() => { (window as unknown as { __muteAtNextLine: boolean }).__muteAtNextLine = true; });
  await say(page, "hey red");
  await expect(page.getByTestId("voice-mute")).toHaveAttribute("aria-pressed", "true", { timeout: 15_000 });
  const playing = (await linePlays(page))[before];
  const log = await audioLog(page);
  const paused = log.find((e) => e.ev === "pause" && e.src === playing.src);
  expect(paused, "the sound stops at once").toBeTruthy();
  expect(log.some((e) => e.ev === "ended" && e.src === playing.src)).toBeFalsy();
  await idle(page);
  // the bubble and glow finish the line silently: on past the mute, off about when the audio would have ended
  const off = (await glowLog(page)).find((g) => g.t > paused!.t && g.speaking === "");
  const due = playing.t + playing.dur! * 1000 + 150;
  expect(off, "the glow ends after the line").toBeTruthy();
  expect(off!.t - paused!.t).toBeGreaterThanOrEqual(Math.min(400, due - paused!.t - 300));
  console.log(`VA8 muted line: glow off ${Math.round(off!.t - due)} ms from where its audio would have ended`);
  expect(Math.abs(off!.t - due), `glow off ${Math.round(off!.t - due)} ms from where the audio would end`).toBeLessThanOrEqual(300);
  const n0 = (await linePlays(page)).length;
  const lines0 = await botLines(page).count();
  await say(page, "hey everyone");
  await expect(page.getByTestId("typing-bubble")).toBeVisible({ timeout: 5_000 }); // the reply's typing bubble shows too
  await expect(botLines(page)).toHaveCount(lines0 + 1, { timeout: 10_000 });
  await expect(page.getByTestId("voice-bubble")).toHaveCount(1, { timeout: 10_000 }); // the bubble still shows
  await idle(page);
  expect((await linePlays(page)).length).toBe(n0); // but nothing played
  // so does an event line (talk about a move, a nudge, a deal line), which a game payload brings rather than a chat
  // answer (white-box: merged as a payload merges it; not a stored line, and muted, so its audio is never asked for)
  await page.evaluate(() => {
    type S = { version: number; voices: Record<string, unknown>; chat?: unknown[] };
    const w = window as unknown as { __voice: { update(s: unknown): void }; __catan: { app: { state: S } } };
    const s = w.__catan.app.state;
    const line = { id: 990021, n: s.version, color: Object.keys(s.voices)[0], kind: "bot", text: "that robber move was cold" };
    w.__voice.update({ ...s, chat: [...(s.chat || []), line] });
  });
  await expect(page.getByTestId("voice-bubble")).toHaveText("that robber move was cold", { timeout: 10_000 });
  await idle(page);
  expect((await linePlays(page)).length).toBe(n0);
  await page.getByTestId("voice-mute").click();
  await say(page, "gg");
  await expect.poll(async () => (await linePlays(page)).length, { timeout: 15_000 }).toBe(n0 + 1);
});

// Skipped 2026-12-17: the Quiet and speaker buttons were removed from the chat header (the logic is kept in voice.ts).
test.skip("text-only fallback: no TTS on the server, or no audio for a line, gives text bubbles and no playback", async ({ page }) => {
  test.setTimeout(120_000);
  await page.addInitScript(stubAudio);
  // the server reports no TTS: no line is ever requested
  await page.route("**/api/meta", async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, json: { ...(await r.json()), tts: null } });
  });
  const asked: string[] = [];
  page.on("request", (r) => { if (r.url().includes("/tts/")) asked.push(r.url()); });
  await startGame(page, 301652);
  await expect(page.getByTestId("voice-bubble").first()).toBeVisible({ timeout: 15_000 });
  await idle(page);
  expect(asked).toEqual([]);
  expect(await linePlays(page)).toEqual([]);
  // without voices there is no volume to set, and mute hides the bubbles as it did before VA8
  await expect(page.getByTestId("voice-volume")).toBeHidden();
  await page.getByTestId("voice-mute").click();
  const n0 = await botLines(page).count();
  await say(page, "hey everyone");
  await expect(botLines(page)).toHaveCount(n0 + 1, { timeout: 10_000 });
  await page.waitForTimeout(800);
  await expect(page.getByTestId("voice-bubble")).toHaveCount(0);
  await page.getByTestId("voice-mute").click();
  // TTS on, but a line has no audio (204, as when it is still being made after 2 s) or bad audio: text timing
  await page.unroute("**/api/meta");
  await page.route("**/api/meta", async (route) => {
    const r = await route.fetch();
    await route.fulfill({ response: r, json: { ...(await r.json()), tts: { engine: "fake", ready: true, error: null } } });
  });
  let k = 0;
  await page.route("**/tts/*", (route) => (k++ % 2 ? route.fulfill({ status: 204, body: "" })
    : route.fulfill({ status: 200, contentType: "audio/wav", body: "not a wav" })));
  await page.reload();
  await expect.poll(() => page.evaluate(() => !!(window as unknown as { __catan?: { app: { state: unknown } } }).__catan?.app.state),
    { timeout: 30_000 }).toBeTruthy();
  await page.getByTestId("chat-input").click(); // a gesture, so audio would be allowed
  const lines0 = await botLines(page).count();
  for (const text of ["hey red", "gg all"]) {
    await say(page, text);
    await expect(page.getByTestId("voice-bubble")).toHaveCount(1, { timeout: 10_000 });
    await idle(page);
  }
  expect(await botLines(page).count()).toBeGreaterThanOrEqual(lines0 + 2);
  expect(k).toBeGreaterThanOrEqual(2);
  expect(await linePlays(page)).toEqual([]);
});

test("no audio before the first user gesture: a resumed page speaks in bubbles until you click", async ({ page, request }) => {
  test.setTimeout(120_000);
  await page.addInitScript(stubAudio);
  await giveVoices(page);
  const g = await (await request.post("/api/games", { data: { seed: 301653, human_seat: 0, opponents: [WR, WR, WR] } })).json();
  await page.goto(`/?still&fast&nudge_ms=4000#g=${g.id}`); // nudges 4 s, then 2 s, without input
  const n0 = await botLines(page).count();
  await expect(botLines(page)).toHaveCount(n0 + 1, { timeout: 20_000 }); // the first nudge, with no gesture yet
  await expect(page.getByTestId("voice-bubble")).toHaveCount(1, { timeout: 5_000 });
  await page.getByTestId("chat-log").click({ position: { x: 5, y: 5 } }); // a gesture, while that bubble is up
  await expect(botLines(page)).toHaveCount(n0 + 2, { timeout: 15_000 }); // the second nudge, 2 s after the click
  await expect.poll(async () => (await linePlays(page)).length, { timeout: 10_000 }).toBe(1); // only that one plays
  await idle(page);
  expect((await linePlays(page)).length).toBe(1);
});
