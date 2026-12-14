// Spec VA5d: the chat fuzz pass through the real UI. The corpus's markup, prompt-injection, Unicode and other-language
// (right-to-left included) messages are typed into the chat input; each one renders as text (the line shows exactly what
// the server stored, nothing is built from it: no element, dialog, script or request), and the limits show clean
// messages. Test seeds 301390-301392 (VA5d test-only range 301300-301399). The Python harness (scripts/va5d_fuzz.py)
// covers the API side. Since VA5c (merged after VA5d) your line shows at once (the optimistic echo, also checked here as
// text) and goes out through an outbox (one a second, at most 3 waiting); the server's own 429 is checked at the API.
// With PW_DEALS=on (playwright.config.ts) the test server starts its games with VA6's deals on, so every accepted case
// also goes through the deal path first (PM, 2026-12-13); the default is off.
import { expect, test, type APIRequestContext, type Page, type Request } from "@playwright/test";
import { readFileSync } from "node:fs";

const WR = ["weighted_random", "weighted_random", "weighted_random"];
const QUERY = "?still&fast&voice_cps=400&voice_hold=50&voice_delay=0&nudge_ms=600000"; // (no idle nudge: not tested here)
type Row = { id: string; cat: string; text: string; expect: string };
const CORPUS: Row[] = readFileSync(new URL("../../catan_rl/voice/labels/chat_fuzz.jsonl", import.meta.url), "utf8")
  .split("\n").filter(Boolean).map((l) => JSON.parse(l));
const loneSurrogate = (t: string) => /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/.test(t);
// what the chat panel echoes for a line (as web/src/chatflow.ts normalize: Python's str.split() whitespace)
const PY_SPACE = /[\t\n\v\f\r \x1c-\x1f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/g;
const echoOf = (t: string) => t.replace(PY_SPACE, " ").replace(/^ | $/g, "");
const sendable = (r: Row) => echoOf(r.text) !== "" && !loneSurrogate(r.text) && r.text.length <= 200;
const EMOJI_SEQ = new Set(["f073", "f078", "f079", "f080", "f081", "f082", "f084", "f086", "f087", "f089", "f090", "f091", "f092", "f094"]);
const FUZZ = CORPUS.filter((r) => sendable(r) && (["markup", "inject", "homoglyph", "lang"].includes(r.cat)
  || (r.cat === "ws" && r.expect !== "any") || EMOJI_SEQ.has(r.id)));

const problems = new WeakMap<Page, string[]>();
test.beforeEach(({ page }) => {
  const errs: string[] = [];
  problems.set(page, errs);
  page.on("pageerror", (e) => errs.push(String(e)));
  page.on("dialog", (d) => { errs.push(`dialog: ${d.message()}`); void d.dismiss(); });
  page.on("console", (m) => {
    // 400 and 429 are the answers these tests ask for; main's index.html loads Google Fonts (offline here)
    if (m.type() === "error" && !/status of 4(00|04|09|29)/.test(m.text()) && !/fonts\.(googleapis|gstatic)\.com/.test(m.location().url || ""))
      errs.push(m.text());
  });
  page.on("request", (r) => {
    const u = new URL(r.url());
    if (u.hostname === "example.com" || (r.method() === "GET" && u.pathname === "/api/games")) errs.push(`request: ${r.url()}`);
  });
});
test.afterEach(({ page }) => { expect(problems.get(page)).toEqual([]); });

async function whiteGame(request: APIRequestContext, seed: number) {
  for (let seat = 0; seat < 4; seat++) {
    const s = await (await request.post("/api/games", { data: { seed, human_seat: seat, opponents: WR } })).json();
    if (s.human === "WHITE") return s;
  }
  throw new Error("no white seat");
}

async function open(page: Page, id: string) {
  await page.goto(`/${QUERY}#g=${id}`);
  await expect(page.getByTestId("chat-input")).toBeVisible();
  await page.waitForFunction((g) => (window as any).__catan?.app?.state?.id === g, id); // the chat sends nothing until then
}

const lastHuman = (page: Page) => page.evaluate(() => {
  const els = document.querySelectorAll("[data-testid=chat-line][data-kind=human]:not([data-state]) > span:not(.voice-note)"); // stored lines
  return els.length ? els[els.length - 1].textContent : null;
});
/** Your newest line while it is still sending (the optimistic echo): its text and how many elements it holds. */
const echo = (page: Page) => page.evaluate(() => {
  const els = document.querySelectorAll("[data-testid=chat-line][data-kind=human][data-state=sending]");
  const li = els[els.length - 1];
  return li ? { text: li.querySelector(":scope > span")?.textContent ?? null, elements: li.querySelectorAll("*").length } : null;
});
/** Nothing queued, typing or on the floor (VA5c staggers the replies). */
const settled = (page: Page) => expect.poll(() => page.evaluate(() => (window as any).__voice.speech.idle()
  && !document.querySelector("#voice-bubbles > div, [data-testid=chat-typing]")), { timeout: 120_000 }).toBe(true);
const hint = (page: Page) => page.evaluate(() => document.querySelector(".voice-hint")?.textContent ?? "");

/** Type ``text`` and press Enter (at most one message a second, like a person), returning the /chat response;
 * ``during`` runs after Enter, before the answer is awaited. */
async function send(page: Page, text: string, wait = 1050, during?: () => Promise<void>) {
  await page.waitForTimeout(wait);
  const resp = page.waitForResponse((r) => r.url().endsWith("/chat") && r.request().method() === "POST");
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
  if (during) await during();
  const r = await resp;
  return { status: r.status(), body: await r.json() };
}

test("markup, injection and Unicode messages render as text through the real chat input", async ({ page, request }) => {
  test.setTimeout(600_000);
  expect(FUZZ.length).toBeGreaterThanOrEqual(100);
  const s = await whiteGame(request, 301390);
  await open(page, s.id);
  const scripts = await page.evaluate(() => document.scripts.length);
  // VA5c: each answer is held until the optimistic echo (your line before the server answers) has been checked
  let release: (() => void) | null = null;
  await page.route("**/api/games/*/chat", async (route) => {
    const r = await route.fetch();
    await new Promise<void>((go) => { release = go; });
    await route.fulfill({ response: r });
  });
  for (const row of FUZZ) {
    const { status, body } = await send(page, row.text, 1050, async () => {
      await expect.poll(() => release !== null, { message: row.id, timeout: 30_000 }).toBe(true);
      expect(await echo(page), row.id).toEqual({ text: echoOf(row.text), elements: 2 }); // a name and the text, as text
      const go = release!;
      release = null;
      go();
    });
    if (status === 200) {
      const stored = [...body.chat].reverse().find((l: { kind: string }) => l.kind === "human").text;
      await expect.poll(() => lastHuman(page), { message: row.id }).toBe(stored);
    } else {
      expect(status, row.id).toBe(400);
      await expect.poll(() => hint(page), { message: row.id }).toBe(`Not sent: ${body.error}`);
    }
  }
  await page.unroute("**/api/games/*/chat");
  const built = await page.evaluate(() => {
    const out: string[] = [];
    const chrome = (el: Element) => !!el.closest("[data-testid=chat-typing], [data-testid=typing-bubble]"); // VA5c's typing marks
    for (const el of document.querySelectorAll("[data-testid=chat-log] *"))
      if (!chrome(el) && !["LI", "B", "SPAN"].includes(el.tagName)) out.push(el.tagName);
    for (const el of document.querySelectorAll("#voice-bubbles *"))
      if (!chrome(el) && (el.tagName !== "DIV" || !el.classList.contains("voice-bubble") || el.children.length)) out.push(`bubble ${el.tagName}`);
    for (const el of document.querySelectorAll("iframe, object, embed, marquee, details, style:not(head style)")) out.push(el.tagName);
    for (const el of document.querySelectorAll("[data-testid=chat-log] li")) if (!chrome(el) && el.children.length !== 2) out.push("li");
    return out;
  });
  expect(built).toEqual([]);
  expect(await page.evaluate(() => document.scripts.length)).toBe(scripts);
  expect(await page.evaluate(() => (window as any).__xss)).toBeUndefined();
  await page.screenshot({ path: "/tmp/catan_va5d_fuzz.png" });
});

test("the limits show clean messages: one a second (page and server), nothing visible, 200 characters, no reply", async ({ page, request }) => {
  test.setTimeout(300_000);
  const s = await whiteGame(request, 301391);
  await open(page, s.id);
  const clean = (t: string) => t.length > 0 && t.length < 90 && /^[A-Z][a-z]/i.test(t) && !/[{}<>]|undefined|null/.test(t);
  // the page's own gate (VA5c's outbox, the UI's send() as Enter calls it): lines go out one a second, at most 3 waiting;
  // a 4th is refused with a clean note, and the server never has to refuse one
  const posts: Request[] = [];
  page.on("request", (r) => { if (r.url().endsWith("/chat") && r.method() === "POST") posts.push(r); });
  await page.waitForTimeout(1050);
  await page.evaluate(() => { const v = (window as any).__voice; for (const t of ["first one", "second one", "third one", "too many"]) v.send(t); });
  await expect.poll(() => hint(page)).toBe("Slow down: one message a second");
  expect(clean(await hint(page))).toBe(true);
  // (the three show at once as echoes; they are sent one by one)
  await expect.poll(() => posts.length, { timeout: 15_000 }).toBe(3);
  expect(await Promise.all(posts.map(async (x) => (await x.response())?.status()))).toEqual([200, 200, 200]);
  const start = posts.map((x) => x.timing().startTime); // the browser's clock
  expect(start[1] - start[0]).toBeGreaterThanOrEqual(950);
  expect(start[2] - start[1]).toBeGreaterThanOrEqual(950);
  await expect(page.locator("[data-testid=chat-line][data-kind=human][data-state]")).toHaveCount(0);
  await page.waitForTimeout(1200);
  expect(posts.length).toBe(3); // the refused 4th never goes out
  expect(await lastHuman(page)).toBe("third one");
  // the server's own gate, at the API (the Python harness checks it in every game state): a second line within a second
  // gets a clean 429 (retried if the busy machine took more than a second between the two)
  let second = 0;
  let error = "";
  for (let k = 0; k < 3 && second !== 429; k++) {
    await page.waitForTimeout(1100);
    expect((await request.post(`/api/games/${s.id}/chat`, { data: { text: `api one ${k}` } })).status()).toBe(200);
    const r = await request.post(`/api/games/${s.id}/chat`, { data: { text: `api two ${k}` } });
    second = r.status();
    error = (await r.json()).error;
  }
  expect(second).toBe(429);
  expect(clean(error)).toBe(true);
  // nothing visible: rejected like an empty message
  const zw = await send(page, "\u200b\u200b\u2060");
  expect(zw.status).toBe(400);
  await expect.poll(() => hint(page)).toBe("Not sent: empty message");
  // the input holds at most 200 characters, and that is what is stored
  await page.waitForTimeout(1050);
  await page.getByTestId("chat-input").fill("x".repeat(250));
  expect((await page.getByTestId("chat-input").inputValue()).length).toBeLessThanOrEqual(200);
  const resp = page.waitForResponse((r) => r.url().endsWith("/chat"));
  await page.getByTestId("chat-input").press("Enter");
  expect((await resp).status()).toBe(200);
  await expect.poll(async () => (await lastHuman(page))?.length).toBe(200);
  const long = await request.post(`/api/games/${s.id}/chat`, { data: { text: "y".repeat(201) } });
  expect(long.status()).toBe(400);
  expect(clean((await long.json()).error)).toBe(true);
  // once the bots have nothing new to say, the panel says so instead of staying silent, and that line gets no typing row
  let note = "";
  let mine = 0;
  for (let k = 0; k < 16 && !note; k++) {
    const { body } = await send(page, `zzz ${k}`);
    note = body.chat_note || "";
    mine = [...body.chat].reverse().find((l: { kind: string }) => l.kind === "human").id;
  }
  expect(note).toMatch(/^No reply: /);
  await expect.poll(() => hint(page)).toBe(note);
  await settled(page); // the earlier lines' replies finish; nothing comes after yours
  expect(await page.evaluate((id) => [...document.querySelectorAll("[data-testid=chat-line]")]
    .filter((li) => Number((li as HTMLElement).dataset.id) > id).length, mine)).toBe(0);
});

async function playToEnd(request: APIRequestContext, s: any) {
  const post = async (path: string, data: object) =>
    (await request.post(`/api/games/${s.id}/${path}`, { data: { version: s.version, ...data } })).json();
  for (let i = 0; i < 6000 && !s.done; i++) {
    if (s.awaiting === "ai") s = await post("step", { n: 50 });
    else if (!s.legal.length) s = await post("trade", { kind: s.trade.stage === "responding" ? "reject" : "cancel" });
    else {
      const groups = s.initial_phase ? ["settlement", "road"] : ["discard", "robber", "roll", "end"];
      const g = groups.find((x) => s.legal.some((a: any) => a.group === x)) ?? s.legal[0].group;
      s = await post("action", { index: s.legal.find((a: any) => a.group === g).index });
    }
  }
  return s;
}

test("chat survives a reload, and after game over an offer is just talk", async ({ page, request }) => {
  test.setTimeout(240_000);
  const s = await whiteGame(request, 301392);
  await open(page, s.id);
  await send(page, "r\u0435d is winning");
  await send(page, "<b>gg</b> \u{1F602}");
  await settled(page); // VA5c: the replies come one by one
  const lines = () => page.locator("[data-testid=chat-line]").allTextContents();
  const before = await lines();
  await page.reload();
  await expect(page.getByTestId("chat-input")).toBeVisible();
  await expect.poll(lines).toEqual(before);
  expect((await send(page, "still here?")).status).toBe(200);
  const over = await playToEnd(request, (await (await request.get(`/api/games/${s.id}`)).json()));
  expect(over.done).toBe(true);
  await page.reload();
  await expect(page.getByTestId("gameover")).toBeVisible({ timeout: 30_000 });
  const { status, body } = await send(page, "1 wheat for 1 ore");
  expect(status).toBe(200);
  expect(body.offer_draft ?? null).toBeNull();
  expect(Boolean(body.chat_note) || body.chat[body.chat.length - 1].kind === "bot").toBe(true);
  await page.waitForTimeout(400);
  await expect(page.locator("[data-testid=chat-hint]")).toHaveCount(0); // no "offer ready" line
});
