// Spec VA5d: the chat fuzz pass through the real UI. The corpus's markup, prompt-injection, Unicode and other-language
// (right-to-left included) messages are typed into the chat input; each one renders as text (the line shows exactly what
// the server stored, nothing is built from it: no element, dialog, script or request), and the limits show clean
// messages. Test seeds 301390-301392 (VA5d test-only range 301300-301399). The Python harness (scripts/va5d_fuzz.py)
// covers the API side.
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";

const WR = ["weighted_random", "weighted_random", "weighted_random"];
const QUERY = "?still&fast&voice_cps=400&voice_hold=50&voice_delay=0";
type Row = { id: string; cat: string; text: string; expect: string };
const CORPUS: Row[] = readFileSync(new URL("../../catan_rl/voice/labels/chat_fuzz.jsonl", import.meta.url), "utf8")
  .split("\n").filter(Boolean).map((l) => JSON.parse(l));
const loneSurrogate = (t: string) => /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/.test(t);
const sendable = (r: Row) => r.text.replace(/\s+/g, " ").trim() !== "" && !loneSurrogate(r.text) && r.text.length <= 200;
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
}

const lastHuman = (page: Page) => page.evaluate(() => {
  const els = document.querySelectorAll("[data-testid=chat-line][data-kind=human] span");
  return els.length ? els[els.length - 1].textContent : null;
});
const hint = (page: Page) => page.evaluate(() => document.querySelector(".voice-hint")?.textContent ?? "");

/** Type ``text`` and press Enter (at most one message a second, like a person), returning the /chat response. */
async function send(page: Page, text: string, wait = 1050) {
  await page.waitForTimeout(wait);
  const resp = page.waitForResponse((r) => r.url().endsWith("/chat") && r.request().method() === "POST");
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
  const r = await resp;
  return { status: r.status(), body: await r.json() };
}

test("markup, injection and Unicode messages render as text through the real chat input", async ({ page, request }) => {
  test.setTimeout(420_000);
  expect(FUZZ.length).toBeGreaterThanOrEqual(100);
  const s = await whiteGame(request, 301390);
  await open(page, s.id);
  const scripts = await page.evaluate(() => document.scripts.length);
  for (const row of FUZZ) {
    const { status, body } = await send(page, row.text);
    if (status === 200) {
      const stored = [...body.chat].reverse().find((l: { kind: string }) => l.kind === "human").text;
      await expect.poll(() => lastHuman(page), { message: row.id }).toBe(stored);
    } else {
      expect(status, row.id).toBe(400);
      await expect.poll(() => hint(page), { message: row.id }).toBe(body.error);
    }
  }
  const built = await page.evaluate(() => {
    const out: string[] = [];
    for (const el of document.querySelectorAll("[data-testid=chat-log] *"))
      if (!["LI", "B", "SPAN"].includes(el.tagName)) out.push(el.tagName);
    for (const el of document.querySelectorAll("#voice-bubbles *"))
      if (el.tagName !== "DIV" || !el.classList.contains("voice-bubble") || el.children.length) out.push(`bubble ${el.tagName}`);
    for (const el of document.querySelectorAll("iframe, object, embed, marquee, details, style:not(head style)")) out.push(el.tagName);
    for (const el of document.querySelectorAll("[data-testid=chat-log] li")) if (el.children.length !== 2) out.push("li");
    return out;
  });
  expect(built).toEqual([]);
  expect(await page.evaluate(() => document.scripts.length)).toBe(scripts);
  expect(await page.evaluate(() => (window as any).__xss)).toBeUndefined();
  await page.screenshot({ path: "/tmp/catan_va5d_fuzz.png" });
});

test("the limits show clean messages: one a second (page and server), nothing visible, 200 characters, no reply", async ({ page, context, request }) => {
  test.setTimeout(180_000);
  const s = await whiteGame(request, 301391);
  await open(page, s.id);
  const clean = (t: string) => t.length > 0 && t.length < 90 && /^[A-Z][a-z]/i.test(t) && !/[{}<>]|undefined|null/.test(t);
  // the page's own gate: a second message within a second is not sent (the UI's send(), as Enter calls it)
  await page.waitForTimeout(1050);
  await page.evaluate(async () => { const v = (window as any).__voice; await v.send("first one"); await v.send("too soon"); });
  await expect.poll(() => hint(page)).toBe("One message per second");
  expect(await lastHuman(page)).toBe("first one");
  // the server's gate: another tab on the same game, within the same second (retried if the busy machine was slower)
  const page2 = await context.newPage();
  problems.set(page2, []);
  page2.on("pageerror", (e) => problems.get(page)!.push(String(e)));
  await open(page2, s.id);
  await page2.waitForFunction(() => !!(window as any).__catan?.app?.state);
  let second = { status: 0, body: {} as any };
  for (let k = 0; k < 3 && second.status !== 429; k++) {
    await page.waitForTimeout(1100);
    expect((await request.post(`/api/games/${s.id}/chat`, { data: { text: `from tab one ${k}` } })).status()).toBe(200);
    const resp = page2.waitForResponse((r) => r.url().endsWith("/chat"));
    await page2.evaluate((t) => (window as any).__voice.send(t), `from tab two ${k}`);
    const r = await resp;
    second = { status: r.status(), body: await r.json() };
  }
  expect(second.status).toBe(429);
  await expect.poll(() => hint(page2)).toBe(second.body.error);
  expect(clean(second.body.error)).toBe(true);
  await page2.close();
  // nothing visible: rejected like an empty message
  const zw = await send(page, "\u200b\u200b\u2060");
  expect(zw.status).toBe(400);
  await expect.poll(() => hint(page)).toBe("empty message");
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
  // once the bots have nothing new to say, the panel says so instead of staying silent
  let note = "";
  for (let k = 0; k < 16 && !note; k++) {
    const { body } = await send(page, `zzz ${k}`);
    note = body.chat_note || "";
  }
  expect(note).toMatch(/^No reply: /);
  await expect.poll(() => hint(page)).toBe(note);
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
  await page.waitForTimeout(600);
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
