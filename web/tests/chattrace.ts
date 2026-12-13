// Spec VA5c: an in-page recorder of the chat flow, installed with page.addInitScript before the app loads. On one
// clock (performance.now()) it records:
// - "send": Enter in the chat input;
// - "pending" and "line": each chat row the first time it shows (a line of yours before it is stored, with its state;
//   a stored line, with its id); "gone": a row leaving the log (a line of yours still sending is "replaced" when its
//   stored copy shows in the same frame); "mine": the order of your lines whenever it changes;
// - "typing": the typing row ("-" none, "" someone, else a colour); "bubble", "typing-bubble" and their "-end"; the
//   speaking glow ("speaking");
// - "request" when a chat POST starts, "answer" when it is answered, "answer-body" with the replies it carried, and
//   "api" for the game's other answers (action, step, trade, idle, voice).
// Used by va5c.spec.ts and by scripts/va5c_trace.mjs (the timing trace of real sends).
import type { Page } from "@playwright/test";

export interface TraceEv { t: number; ev: string; [k: string]: unknown }

export function traceInit(): void {
  const w = window as unknown as { __chatTrace: TraceEv[] };
  const T: TraceEv[] = (w.__chatTrace = []);
  const seen = new Set<string>();
  const live = new Map<HTMLElement, string>();
  type Row = { id: number | null; cid: string | null; state: string | null; kind: string; color: string; text: string };
  let rows = new Map<string, Row>(); // the log's rows in the last scan
  let game = "";
  let mine = "";
  let typing = "-";
  let speaking = "";
  document.addEventListener("keydown", (e) => {
    const el = e.target as HTMLInputElement | null;
    if (e.key === "Enter" && el?.dataset?.testid === "chat-input") T.push({ t: performance.now(), ev: "send", text: el.value });
  }, true);
  const plain = window.fetch.bind(window);
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const chat = /\/api\/games\/[^/]+\/chat$/.test(url);
    const other = url.match(/\/api\/games\/[^/]+\/(action|step|trade|idle|voice)$/)?.[1];
    const start = performance.now();
    if (chat) T.push({ t: start, ev: "request" });
    try {
      const r = await plain(input, init);
      if (other) T.push({ t: performance.now(), ev: "api", path: other, status: r.status, start });
      if (chat) {
        T.push({ t: performance.now(), ev: "answer", status: r.status, start });
        // the answer's own replies: the bot lines after your stored line (event lines are told apart by id and text)
        if (r.ok) r.clone().json().then((j: { chat?: { id: number; kind: string; color: string; text: string }[] }) => {
          const c = j.chat ?? [];
          const last = c.map((x) => x.kind).lastIndexOf("human");
          T.push({ t: performance.now(), ev: "answer-body", mine: last >= 0 ? c[last].id : null,
            replies: c.slice(last + 1).filter((x) => x.kind === "bot").map((x) => ({ id: x.id, color: x.color, text: x.text })) });
        }).catch(() => undefined);
      }
      return r;
    } catch (err) {
      if (chat) T.push({ t: performance.now(), ev: "answer", status: 0, start });
      throw err;
    }
  };
  const scan = () => {
    const t = performance.now();
    // a new game starts its ids over (the same seed even repeats them): forget the old game's rows
    const gid = (window as unknown as { __catan?: { app?: { state?: { id?: string } } } }).__catan?.app?.state?.id ?? "";
    if (gid !== game) {
      game = gid;
      seen.clear();
      rows = new Map();
    }
    const log = document.querySelector("[data-testid=chat-log]");
    if (log) {
      const now = new Map<string, Row>();
      for (const li of Array.from(log.children) as HTMLElement[]) {
        const d = li.dataset;
        if (d.testid !== "chat-line") continue;
        const text = li.querySelector("span")?.textContent ?? "";
        // stored lines by id; yours before they are stored by client id and state; a frontend without ids (before
        // VA5c) by what the line says
        const key = d.id ? `id:${d.id}` : d.cid ? `cid:${d.cid}:${d.state}` : `n:${d.n}|${d.kind}|${d.color}|${text}`;
        const row: Row = { id: d.id ? Number(d.id) : null, cid: d.cid ?? null, state: d.state ?? null, kind: d.kind ?? "",
          color: d.color ?? "", text };
        now.set(key, row);
        if (seen.has(key)) continue;
        seen.add(key);
        T.push({ t, ev: d.cid ? "pending" : "line", ...row });
      }
      // a row that left the log; a line of yours still unsent counts as replaced when its stored copy shows in the
      // same frame
      for (const [key, row] of rows) {
        if (now.has(key)) continue;
        const replaced = row.cid ? [...now.values()].some((x) => x.kind === "human" && x.id !== null && x.text === row.text)
          || [...now.values()].some((x) => x.cid === row.cid) : null;
        T.push({ t, ev: "gone", ...row, replaced });
      }
      rows = now;
      const order = JSON.stringify([...now.values()].filter((x) => x.kind === "human").map((x) => x.text));
      if (order !== mine) {
        mine = order;
        T.push({ t, ev: "mine", texts: JSON.parse(order) });
      }
      const row = log.querySelector<HTMLElement>("[data-testid=chat-typing]");
      const ty = row ? row.dataset.color ?? "" : "-";
      if (ty !== typing) {
        typing = ty;
        T.push({ t, ev: "typing", color: ty, text: row?.textContent ?? "" });
      }
    }
    for (const b of Array.from(document.querySelectorAll<HTMLElement>("#voice-bubbles > div"))) {
      if (live.has(b)) continue;
      const kind = b.dataset.testid === "typing-bubble" ? "typing-bubble" : "bubble";
      live.set(b, kind);
      T.push({ t, ev: kind, color: b.dataset.color });
    }
    for (const [b, kind] of live) {
      if (b.isConnected) continue;
      live.delete(b);
      T.push({ t, ev: `${kind}-end`, color: b.dataset.color, text: b.textContent });
    }
    const sp = document.body?.dataset.speaking ?? "";
    if (sp !== speaking) {
      speaking = sp;
      T.push({ t, ev: "speaking", v: sp });
    }
  };
  new MutationObserver(scan).observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ["data-speaking"] });
}

export const readTrace = (page: Page) => page.evaluate(() => (window as unknown as { __chatTrace: TraceEv[] }).__chatTrace);

export interface Flow {
  send: number; echo: number; hid: number; stored: number; answer: number | null; status: number | null;
  replies: { id: number; color: string; text: string; t: number }[]; typing: { t: number; color: string; text: string }[];
  bubbles: { t: number; color: string }[];
}

/** One send of `text` in the trace (the last one): when it was sent, echoed, answered and stored, its replies (the
 * stored bot lines after it until your next line) and the typing and bubble events from the send on. */
export function flowOf(tr: TraceEv[], text: string): Flow {
  const sends = tr.filter((e) => e.ev === "send" && e.text === text);
  const send = sends[sends.length - 1].t;
  const after = tr.filter((e) => e.t >= send);
  const echo = after.find((e) => e.ev === "pending" && e.text === text && e.state === "sending")?.t ?? NaN;
  const line = after.find((e) => e.ev === "line" && e.kind === "human" && e.text === text);
  const hid = line ? (line.id as number) : -1;
  // its own answer: the one whose body stored this line (answers come one at a time), else the first after the send
  const body = hid >= 0 ? after.find((e) => e.ev === "answer-body" && e.mine === hid) : undefined;
  const ans = body ? after.filter((e) => e.ev === "answer" && e.t <= body.t).pop() : after.find((e) => e.ev === "answer");
  const nextHuman = after.filter((e) => e.ev === "line" && e.kind === "human" && (e.id as number) > hid).map((e) => e.id as number);
  const until = nextHuman.length ? Math.min(...nextHuman) : Infinity;
  const replies = hid < 0 ? [] : after.filter((e) => e.ev === "line" && e.kind === "bot" && (e.id as number) > hid && (e.id as number) < until)
    .map((e) => ({ id: e.id as number, color: e.color as string, text: e.text as string, t: e.t }));
  return {
    send, echo, hid, stored: line?.t ?? NaN, answer: ans?.t ?? null, status: (ans?.status as number) ?? null, replies,
    typing: after.filter((e) => e.ev === "typing").map((e) => ({ t: e.t, color: e.color as string, text: e.text as string })),
    bubbles: after.filter((e) => e.ev === "bubble").map((e) => ({ t: e.t, color: e.color as string })),
  };
}
