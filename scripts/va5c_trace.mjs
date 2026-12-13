// Spec VA5c: a timing trace of real sends in a real game (three L2 bots) against a running server, for example the
// reply model on (scripts/play.sh, or `.venv-rl/bin/python -m catan_rl.web.app --port 8912 --store <dir> --dist <dir>`).
// It plays the game to your first turn after the opening through the API, opens it in a headless browser at normal
// speed (no ?fast), and sends a few messages on your turn and a few while the bots play. The in-page recorder
// (web/tests/chattrace.ts) times each send on one clock: Enter, your line in the chat, the typing row, the server's
// answer, and each reply line and bubble. Works on the frontend before VA5c too (its lines have no ids).
// Usage (Node 23.6+ for the .ts import): node scripts/va5c_trace.mjs --url http://127.0.0.1:8912 --seed 301410 --out runs/VA5c/trace_after.json
import { createRequire } from "node:module";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { traceInit } from "../web/tests/chattrace.ts";

const { chromium } = createRequire(new URL("../web/package.json", import.meta.url))("@playwright/test");
const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const URL_ = arg("url", "http://127.0.0.1:8912");
const SEED = Number(arg("seed", "301410"));
const OUT = arg("out", "runs/VA5c/trace.json");
if (!(SEED >= 301400 && SEED <= 301499)) throw new Error("VA5c seeds only (301400-301499)");
const OWN = ["get this guy {0} bro", "whos winning rn", "chill im not winning", "{1} ur cooked lol"];
const DURING = ["{2} hurry up", "nice roll"];

async function api(path, body) {
  const r = await fetch(URL_ + path, { method: body ? "POST" : "GET", headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}

/** Your first turn after the opening, rolled: a scripted hand places, rolls, discards and moves the robber. */
async function toMyTurn() {
  let s = await api("/api/games", { seed: SEED, human_seat: 0, opponents: ["L2", "L2", "L2"] });
  for (let i = 0; i < 4000; i++) {
    if (s.awaiting === "ai") { s = await api(`/api/games/${s.id}/step`, { version: s.version, n: 1 }); continue; }
    if (!s.legal.length) { s = await api(`/api/games/${s.id}/trade`, { version: s.version, kind: s.trade.stage === "responding" ? "reject" : "cancel" }); continue; }
    const groups = s.initial_phase ? ["settlement", "road"] : ["discard", "robber", "roll"];
    const g = groups.find((x) => s.legal.some((a) => a.group === x));
    if (!g) return s;
    s = await api(`/api/games/${s.id}/action`, { version: s.version, index: s.legal.find((a) => a.group === g).index });
  }
  throw new Error("no turn of yours");
}

const trace = (page) => page.evaluate(() => window.__chatTrace);

/** Until the send's answer came and the chat has been quiet (no bubble, no typing row, the queue idle) for 1.2 s. */
async function settle(page, since) {
  let quietFor = 0;
  for (let k = 0; k < 300 && quietFor < 1200; k++) {
    await page.waitForTimeout(100);
    const ok = await page.evaluate((t) => window.__chatTrace.some((e) => e.ev === "answer" && e.t >= t)
      && !document.querySelector("#voice-bubbles > div, [data-testid=chat-typing]")
      && (window.__voice?.speech?.idle?.() ?? true), since);
    quietFor = ok ? quietFor + 100 : 0;
  }
}

async function send(page, text) {
  const t = await page.evaluate(() => performance.now());
  await page.getByTestId("chat-input").fill(text);
  await page.getByTestId("chat-input").press("Enter");
  await settle(page, t);
}

/** One send: Enter, your line, the typing row, the answer, each reply line (in the order it showed) and bubble. */
function summarize(tr, text, during) {
  const s = tr.filter((e) => e.ev === "send" && e.text === text).pop();
  const next = tr.find((e) => e.ev === "send" && e.t > s.t);
  const win = tr.filter((e) => e.t >= s.t && (!next || e.t < next.t));
  const mine = win.find((e) => (e.ev === "pending" || e.ev === "line") && e.kind === "human" && e.text === text);
  const stored = win.find((e) => e.ev === "line" && e.kind === "human" && e.text === text);
  const answer = win.find((e) => e.ev === "answer");
  const body = win.find((e) => e.ev === "answer-body");
  const isReply = (e) => (body?.replies ?? []).some((r) => r.color === e.color && r.text === e.text && (e.id == null || e.id === r.id));
  const replies = win.filter((e) => e.ev === "line" && e.kind === "bot" && isReply(e));
  const others = win.filter((e) => e.ev === "line" && e.kind === "bot" && !isReply(e));
  const ms = (x) => (x == null ? null : Math.round(x - s.t));
  return {
    text, during_bots_turn: during, sent: 0, your_line: ms(mine?.t), stored: ms(stored?.t), answer: ms(answer?.t),
    status: answer?.status ?? null,
    typing: win.filter((e) => e.ev === "typing").map((e) => ({ at: ms(e.t), who: e.color === "-" ? "none" : e.color || "..." })),
    replies: replies.map((e) => ({ at: ms(e.t), color: e.color, text: e.text })),
    other_bot_lines: others.map((e) => ({ at: ms(e.t), color: e.color, text: e.text })),
    bubbles: win.filter((e) => e.ev === "bubble").map((e) => ({ at: ms(e.t), color: e.color })),
  };
}

const s0 = await toMyTurn();
const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1400, height: 860 } });
await page.addInitScript(traceInit);
await page.goto(`${URL_}/?still#g=${s0.id}`);
await page.waitForFunction(() => window.__catan?.app?.state?.awaiting === "human", null, { timeout: 60_000 });
const bots = s0.players.filter((p) => !p.is_human).map((p) => p.color.toLowerCase());
const fill = (m) => m.replace(/\{(\d)\}/g, (_, k) => bots[Number(k)]);
const sends = [];
for (const m of OWN) { await page.waitForTimeout(1500); await send(page, fill(m)); sends.push([fill(m), false]); }
// end your turn, then talk while the bots play (their moves come every 1.2 s, with their own lines)
await page.evaluate(() => { const a = window.__catan.app; const e = a.state.legal.find((x) => x.group === "end"); return a.submit(e.index); });
for (const m of DURING) { await page.waitForTimeout(1200); await send(page, fill(m)); sends.push([fill(m), true]); }
const tr = await trace(page);
const res = { url: URL_, seed: SEED, game: s0.id, meta: await api("/api/meta"), sends: sends.map(([t, d]) => summarize(tr, t, d)), raw: tr };
await browser.close();
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify(res, null, 1));
for (const x of res.sends) console.log(JSON.stringify({ ...x, typing: x.typing.map((y) => `${y.at}:${y.who}`).join(" ") }));
