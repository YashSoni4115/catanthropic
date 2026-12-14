// Spec VA5c: natural chat flow. Your line shows the moment you press Send (an optimistic echo with a client id,
// reconciled with the stored line by its id), a typing indicator runs while the request is in flight and while each
// bot "types", and the replies come one after another: reply 1 600-1800 ms after your line appeared (by its length and
// the bot's speaking rate), each next reply 700-1500 ms after the previous one finished speaking. Replies and the bots'
// event lines share one speech queue that waits for each line's SpeechOutput to finish, so a TTS voice (VA8) sets the
// pacing by its own length; the queue only tells its host when a line is queued (`prepare`: VA8 fetches its audio).
import "./chatflow.css";
import type { ChatLine, VoiceState } from "./voice";

export const GAP_MS = 350; // pause between two lines
export const REPLY_SPACING_MS = 600; // replies never show closer together than this (also muted, and across messages)
export const MAX_QUEUE = 8; // a long burst of event lines skips its oldest (they stay in the log)
export const SEND_TIMEOUT_MS = 15_000; // no answer by then: the line is marked failed, with a retry
const TYPE_CPS = 40; // how fast a bot "types" a reply before it appears (characters per second at rate 1.0)

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
/** The pause before reply 1, counted from your line appearing: 600-1800 ms by its length and the bot's rate. */
export const firstDelay = (text: string, rate = 1) => clamp(400 + (1000 * text.length) / (TYPE_CPS * (rate || 1)), 600, 1800);
/** The pause before each next reply, after the previous one finished: 700-1500 ms by its length and the bot's rate. */
export const nextDelay = (text: string, rate = 1) => clamp(300 + (1000 * text.length) / (TYPE_CPS * (rate || 1)), 700, 1500);

// Python's str.split() whitespace: the server stores " ".join(text.split()) of its cleaned text, so for ordinary text
// the echo shows exactly the stored text
const PY_SPACE = /[\t\n\v\f\r \x1c-\x1f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/g;
export const normalize = (raw: string) => raw.replace(PY_SPACE, " ").replace(/^ | $/g, "");
/** A key that is the same for a line as you typed it and as the server stored it (VA5d's chat_text.clean drops format
 * characters, lone surrogates and invisible variation selectors, and turns control characters and blank-looking
 * letters into spaces), to recognize the stored copy of a line whose answer was lost. clean keeps a zero-width joiner
 * between emoji and a flag's tags; the key drops them on both sides, so the keys still match. */
export const storedKey = (t: string) => normalize(t.replace(/[\p{Cf}\p{Cs}\u{E0100}-\u{E01EF}]/gu, "")
  .replace(/[\p{Cc}\p{Zl}\p{Zp}\u115f\u1160\u3164\uffa0\u2800]/gu, " "));

/** Your line before the server stored it: sending (waiting in the outbox or in flight), limited (429) or failed. While
 * it sends it sits below every stored line (in send order); a limited or failed line stays at `anchor`. `after`: the
 * newest stored line known when it was sent (its stored copy can only come later). */
export interface Pending {
  cid: string; seq: number; gid: string; text: string; state: "sending" | "limited" | "failed"; shownAt: number; anchor: number;
  after: number;
}

/** A chat POST's answer, sorted for the flow: ok; limited (429: kept, slow down); rejected (another 4xx: removed);
 * failed (no answer, a timeout or a 5xx: kept with a retry). */
export type ChatResult = { kind: "ok"; body: VoiceState } | { kind: "limited"; msg: string } | { kind: "rejected"; msg: string }
  | { kind: "failed"; msg: string };

export async function postChat(gid: string, text: string, timeoutMs = SEND_TIMEOUT_MS): Promise<ChatResult> {
  const ctl = new AbortController();
  const timer = window.setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(`/api/games/${gid}/chat`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }), signal: ctl.signal });
    const j = (await r.json().catch(() => null)) as (VoiceState & { error?: string }) | null;
    if (r.ok && j && typeof j.id === "string") return { kind: "ok", body: j };
    const msg = j?.error || r.statusText || `error ${r.status}`;
    if (r.status === 429) return { kind: "limited", msg };
    return { kind: r.status >= 400 && r.status < 500 ? "rejected" : "failed", msg };
  } catch {
    return { kind: "failed", msg: "network error" };
  } finally {
    window.clearTimeout(timer);
  }
}

/** The typing indicator: a bot by colour, or colour null for "someone" (the server hasn't said who yet). */
export interface Typing { color: string | null }

export interface QueueHost {
  /** mute hides the bubbles: lines take the floor silently (Spec VA8: only without voices; with them a muted line
   * still has its bubble and glow, at text timing) */
  muted(): boolean;
  /** the bot's speaking rate (1.0 is average) */
  rate(color: string): number;
  /** how long a reply holds the floor while muted (no SpeechOutput runs) */
  silentMs(l: ChatLine): number;
  /** a reply's turn came: show it in the log */
  reveal(l: ChatLine): void;
  /** a line joined the queue: get it ready before its turn (Spec VA8: fetch its audio while earlier lines play) */
  prepare?(l: ChatLine): void;
  /** speak a line (bubble, glow and the SpeechOutput); resolves once the SpeechOutput finished */
  speak(l: ChatLine): Promise<void>;
  /** the typing indicator changed */
  typing(t: Typing | null): void;
}

interface Reply { line: ChatLine; earliest: number; gap: number }

/** One speech queue for event lines and replies. Replies to your lines go first, in order, each when it is due; event
 * lines wait while a line of yours is sending or replies are waiting. Every line starts only after the previous
 * line's SpeechOutput finished, so the voice's own length sets the pace. */
export class SpeechQueue {
  private events: ChatLine[] = [];
  private replies: Reply[] = [];
  private running = false;
  private wakeUp: (() => void) | null = null;
  private lastEnd = -Infinity;
  private lastReply = -Infinity; // when the last reply showed
  private holdUntil = 0;
  private replying = false; // a reply holds the floor (speaking, or its muted typing time)
  private sending = 0;
  private epoch = 0; // bumped by clear(): a loop from before stops at its next step
  private shown = "-"; // the typing state the host last got: "-" none, "" someone, else a colour

  constructor(private host: QueueHost) {}

  /** Replies waiting their turn, in order. */
  staged(): ChatLine[] { return this.replies.map((r) => r.line); }

  /** Nothing queued, sending or on the floor. */
  idle(): boolean { return !this.running; }

  event(l: ChatLine) {
    this.events.push(l);
    while (this.events.length > MAX_QUEUE) this.events.shift();
    this.host.prepare?.(l);
    this.kick();
  }

  /** The replies to your line that appeared at `shownAt` (performance.now()), in order. */
  reply(lines: ChatLine[], shownAt: number) {
    lines.forEach((l, k) => {
      const rate = this.host.rate(l.color);
      this.replies.push(k === 0 ? { line: l, earliest: shownAt + firstDelay(l.text, rate), gap: GAP_MS }
        : { line: l, earliest: 0, gap: nextDelay(l.text, rate) });
      this.host.prepare?.(l);
    });
    this.kick();
  }

  /** How many lines of yours are sending (event lines wait meanwhile: replies may be on their way). */
  setSending(n: number) {
    if (n === this.sending) return;
    this.sending = n;
    this.kick();
  }

  /** Event lines start no earlier than `t` (a new game's greetings wait for the board to settle). */
  hold(t: number) { this.holdUntil = t; }

  /** Muted: queued event lines go (they stay in the log); replies keep their pace, silently. */
  dropEvents() { this.events = []; }

  /** A new game: everything goes. */
  clear() {
    this.epoch++;
    this.events = [];
    this.replies = [];
    this.replying = false;
    this.sending = 0;
    this.lastEnd = -Infinity;
    this.lastReply = -Infinity;
    this.wake();
    this.emit();
  }

  typing(): Typing | null {
    if (this.replying) return this.sending > 0 && !this.replies.length ? { color: null } : null;
    if (this.replies.length) return { color: this.replies[0].line.color };
    return this.sending > 0 ? { color: null } : null;
  }

  private emit() {
    const t = this.typing();
    const key = t === null ? "-" : t.color ?? "";
    if (key === this.shown) return;
    this.shown = key;
    this.host.typing(t);
  }

  private kick() {
    this.emit();
    if (this.running) this.wake();
    else void this.run();
  }

  private wake() {
    const w = this.wakeUp;
    this.wakeUp = null;
    w?.();
  }

  /** Sleep up to `ms` (Infinity: until woken); a new line or a state change wakes it. */
  private nap(ms: number): Promise<void> {
    return new Promise((done) => {
      let timer = 0;
      const end = () => {
        window.clearTimeout(timer);
        if (this.wakeUp === end) this.wakeUp = null;
        done();
      };
      if (Number.isFinite(ms)) timer = window.setTimeout(end, Math.max(0, ms));
      this.wakeUp = end;
    });
  }

  private async run() {
    this.running = true;
    const epoch = this.epoch;
    try {
      while (epoch === this.epoch) {
        const now = performance.now();
        const r = this.replies[0];
        if (r) {
          const due = Math.max(r.earliest, this.lastEnd + r.gap, this.lastReply + REPLY_SPACING_MS);
          if (due > now) { await this.nap(due - now); continue; }
          this.replies.shift();
          this.replying = true;
          this.lastReply = now;
          this.emit();
          try {
            this.host.reveal(r.line);
            if (this.host.muted()) {
              const end = performance.now() + this.host.silentMs(r.line);
              while (epoch === this.epoch && performance.now() < end) await this.nap(end - performance.now());
            } else await this.host.speak(r.line).catch(() => undefined); // a voice that fails never stops the queue
          } finally {
            this.replying = false;
            this.lastEnd = performance.now();
          }
          this.emit();
          continue;
        }
        if (this.sending > 0) { await this.nap(Infinity); continue; }
        const e = this.events[0];
        if (!e) break;
        const due = Math.max(this.holdUntil, this.lastEnd + GAP_MS);
        if (due > now) { await this.nap(due - now); continue; }
        this.events.shift();
        if (this.host.muted()) continue;
        try {
          await this.host.speak(e).catch(() => undefined);
        } finally {
          this.lastEnd = performance.now();
        }
      }
    } finally {
      this.running = false;
      if (epoch !== this.epoch && (this.replies.length || this.events.length)) void this.run(); // a new game's lines
    }
  }
}

/** Three dots that pulse one after another (static with reduced motion). */
export function dots(): HTMLElement {
  const s = document.createElement("span");
  s.className = "voice-dots";
  for (let k = 0; k < 3; k++) {
    const i = document.createElement("i");
    i.textContent = ".";
    s.appendChild(i);
  }
  return s;
}
