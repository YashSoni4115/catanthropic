// Bot voices (Specs VA0, VA2, VA4, VA5c): chat panel, speech bubbles typed at each bot's rate, a glow on the speaking
// bot's player box, typed input, quiet / mute / hide toggles, idle nudges, and the SpeechOutput (TTS) / SpeechInput (STT)
// interfaces. Lines play one after another (an exchange reads like a conversation) and accent / tone labels stay
// hidden (Yash, VA2; the payload keeps them for TTS). All chat text is set with textContent, never as HTML. The glow is a body attribute
// (body[data-speaking~=COLOR]) because main.ts rebuilds #panel on every render; bubbles live in their own
// overlay outside #panel. VA5c (chatflow.ts): your line shows at once, a typing indicator runs, and the replies come
// one by one through the same speech queue as event lines. VA8 (voice_audio.ts): with the server's voices on, each line
// plays its local audio through that queue (fetched when the line is queued), and mute silences the audio only.
import "./voice.css";
import { PHONE } from "./mobile";
import type { GameState } from "./api";
import { dots, normalize, postChat, SpeechQueue, storedKey, type ChatResult, type Pending, type Typing } from "./chatflow";
import { AudioSpeechOutput } from "./voice_audio";

export interface ChatLine { id: number; n: number; color: string; kind: "bot" | "human" | "system"; text: string }
export interface VoiceSummary { accent: string; family: string; tone: string; rate: number }
/** Spec VA5: an offer parsed from your chat line. Nothing is sent: it only pre-fills the trade window. */
export interface OfferDraft { give: Record<string, number>; get: Record<string, number>; to: string | null; desc: string; text: string }
export type VoiceState = GameState & { chat?: ChatLine[]; voices?: Record<string, VoiceSummary>; voice_quiet?: boolean;
  offer_draft?: OfferDraft | null; chat_note?: string | null };

/** Spec VA8: the stored chat line being spoken (an audio implementation fetches that line's audio). */
export interface SpeechLine { gid: string; id: number }

/** TTS: speak a line in a voice, resolving when done. TextSpeechOutput types it at the voice's rate; AudioSpeechOutput
 * (voice_audio.ts, Spec VA8) plays the line's local Kokoro audio and falls back to text timing. The glow follows it. */
export interface SpeechOutput {
  speak(text: string, voice: VoiceSummary | undefined, onText: (shown: string) => void, line?: SpeechLine): Promise<void>;
  cancel(): void;
  /** Optional: get a line ready ahead of time (its audio), so its bubble and glow start with the sound. */
  prepare?(line: SpeechLine): Promise<void>;
}

/** STT groundwork: transcripts go through the same path as typed text. */
export interface SpeechInput {
  readonly available: boolean;
  onTranscript: ((text: string) => void) | null;
  start(): void;
  stop(): void;
}

const params = new URLSearchParams(location.search);
const CPS = Number(params.get("voice_cps")) || 30; // typed characters per second at rate 1.0
const HOLD_MS = Number(params.get("voice_hold")) || 1400; // bubble stays (and the box glows) after typing
const TICK_MS = 90; // typing updates (coarse on purpose: cheap on a busy main thread)
const START_DELAY_MS = Number(params.get("voice_delay") ?? 2500); // a new game's greetings wait for the board to settle
const MAX_CHARS = 200;
const MIN_GAP_MS = 1000; // the server takes one message a second: the next POST goes 1 s after the last answer
const MAX_OUTBOX = 3; // lines of yours sending at once (in flight or waiting their second)
const SENDING_ROW = 1e12; // sort key base for your lines still sending: below every stored line
const SPEAK_CAP_MS = 30_000; // a SpeechOutput that never finishes is cut off, so the queue moves on
// idle nudges: level 1 after 35-55 s of no input on your turn, level 2 12-18 s later (?nudge_ms=N: N, then N/2)
const NUDGE_MS = Number(params.get("nudge_ms")) || 0;
const NUDGE_TICK = 250;
const rand = (a: number, b: number) => a + Math.random() * (b - a);
const LS_MUTE = "catanthropic.voice.mute";
const LS_HIDE = "catanthropic.voice.hide";
const LS_QUIET = "catanthropic.voice.quiet";
// quiet mode also lives in a cookie, so the game the setup dialog creates starts quiet (no greetings) without a body field
const QUIET_COOKIE = "catan_voice_quiet";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Text-only speech: reveals the line at the voice's rate, then holds it. */
export class TextSpeechOutput implements SpeechOutput {
  private cancelled = 0;
  async speak(text: string, voice: VoiceSummary | undefined, onText: (shown: string) => void) {
    const token = this.cancelled;
    const per = Math.max(1, Math.round(CPS * (voice?.rate || 1) * TICK_MS / 1000)); // chars per tick
    for (let i = per; i < text.length + per; i += per) {
      if (token !== this.cancelled) return;
      onText(text.slice(0, i));
      await sleep(TICK_MS);
    }
    for (let t = 0; t < HOLD_MS && token === this.cancelled; t += 100) await sleep(Math.min(100, HOLD_MS - t));
  }
  cancel() { this.cancelled++; }
}

type Recognition = { lang: string; interimResults: boolean; start(): void; stop(): void;
  onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null; onend: (() => void) | null };

/** Optional browser STT behind ?stt=1 (Chrome sends audio to Google, Safari to Apple). */
export class WebSpeechInput implements SpeechInput {
  onTranscript: ((text: string) => void) | null = null;
  private rec: Recognition | null = null;
  readonly available: boolean;
  constructor() {
    const w = window as unknown as { SpeechRecognition?: new () => Recognition; webkitSpeechRecognition?: new () => Recognition };
    const Ctor = w.SpeechRecognition || w.webkitSpeechRecognition;
    this.available = !!Ctor;
    if (Ctor) {
      this.rec = new Ctor();
      this.rec.lang = "en-US";
      this.rec.interimResults = false;
      this.rec.onresult = (e) => {
        const last = e.results[e.results.length - 1];
        const t = last && last[0] ? last[0].transcript.trim() : "";
        if (t) this.onTranscript?.(t);
      };
    }
  }
  start() { this.rec?.start(); }
  stop() { this.rec?.stop(); }
}

export interface VoiceHost {
  gameId(): string | null;
  /** VA5: open the trade window pre-filled with a typed offer (never sends it); false if it can't open now. */
  prefillOffer?(d: OfferDraft): boolean;
  /** The state that came back with a chat line of yours. */
  chatted?(s: VoiceState): void;
}

export class VoiceUI {
  readonly audio = new AudioSpeechOutput(new TextSpeechOutput()); // VA8: bot voices out loud, text timing as fallback
  readonly out: SpeechOutput = this.audio;
  readonly mic: SpeechInput | null;
  private root: HTMLElement;
  private list: HTMLOListElement;
  private input: HTMLInputElement;
  private hint: HTMLElement;
  private bubbles: HTMLElement;
  private gid: string | null = null;
  private placeQueued = false;
  private chat: ChatLine[] = [];
  private voices: Record<string, VoiceSummary> = {};
  private human = "";
  private seen = new Set<number>();
  private awaiting = "";
  private version = -1;
  private turn = -1;
  private nudgeLevel = 0;
  private idleMs = 0;
  private nudgeDelay = Infinity;
  private nudging = false;
  private expectNew = false; // the setup dialog's Start was clicked: the next new game greets out loud
  private speaking = new Set<string>();
  private bubbleOf = new Map<string, HTMLElement>();
  // VA5c: your lines until stored, the outbox (one POST at a time, a second apart), lines from other payloads that
  // arrive while a POST is in flight (merged after its answer), and stored lines held back until a reply's turn
  private pending: Pending[] = [];
  private outbox: Pending[] = [];
  private posting: Pending | null = null;
  private nextPost = 0;
  private postTimer = 0;
  private deferred = new Map<number, ChatLine>();
  private held = new Set<number>();
  private cids = 0;
  private typingNow: Typing | null = null;
  private typingBubble: HTMLElement | null = null;
  readonly speech = new SpeechQueue({
    muted: () => this.bubblesMuted, // VA8: with voices, a muted line still has its bubble and glow (text timing)
    rate: (c) => this.voices[c]?.rate || 1,
    silentMs: (l) => (1000 * l.text.length) / (CPS * (this.voices[l.color]?.rate || 1)),
    reveal: (l) => this.reveal(l),
    prepare: (l) => { if (this.gid) void this.out.prepare?.({ gid: this.gid, id: l.id }); }, // VA8: its audio, early
    speak: (l) => this.speakLine(l),
    typing: (t) => this.setTyping(t),
  });
  private quietSent = ""; // "gid:quiet" last sent to the server, so a refused sync is not retried in a loop
  muted = localStorage.getItem(LS_MUTE) === "1";
  hidden = localStorage.getItem(LS_HIDE) === "1";
  quiet = localStorage.getItem(LS_QUIET) === "1";

  private quietBtn: HTMLButtonElement;
  private muteBtn: HTMLButtonElement;

  constructor(private host: VoiceHost) {
    this.root = document.createElement("section");
    this.root.id = "voice-chat";
    this.root.dataset.testid = "chat-panel";
    const head = document.createElement("header");
    const title = document.createElement("span");
    title.textContent = "Table talk";
    // The Quiet and speaker buttons are not shown (2026-12-17); the elements stay as detached state holders so quiet/mute still work from code.
    this.quietBtn = this.button("chat-quiet", "Quiet", () => this.setQuiet(!this.quiet));
    this.muteBtn = this.button("voice-mute", "", () => this.setMuted(!this.muted));
    const toggle = this.button("chat-toggle", "", () => this.setHidden(!this.hidden));
    head.append(title, this.audio.volumeInput(), toggle);
    this.list = document.createElement("ol");
    this.list.className = "voice-log";
    this.list.dataset.testid = "chat-log";
    this.list.addEventListener("click", (e) => {
      const b = (e.target as HTMLElement | null)?.closest?.<HTMLElement>("[data-testid=chat-retry]");
      if (b?.dataset.cid) void this.retry(b.dataset.cid);
    });
    const form = document.createElement("form");
    form.dataset.testid = "chat-form";
    this.input = document.createElement("input");
    this.input.dataset.testid = "chat-input";
    this.input.maxLength = MAX_CHARS;
    this.input.placeholder = "Talk to the table…";
    this.input.autocomplete = "off";
    const send = this.button("chat-send", "Send", () => {});
    send.type = "submit";
    form.append(this.input, send);
    this.mic = params.get("stt") === "1" ? new WebSpeechInput() : null;
    if (this.mic) {
      const m = this.mic;
      m.onTranscript = (t) => void this.send(t);
      let on = false;
      const btn = this.button("chat-mic", "🎤", () => { on = !on; on ? m.start() : m.stop(); btn.classList.toggle("on", on); });
      btn.disabled = !m.available;
      btn.title = m.available ? "Speak (browser speech recognition)" : "Speech recognition is not available in this browser";
      form.insertBefore(btn, send);
    }
    form.addEventListener("submit", (e) => { e.preventDefault(); void this.send(this.input.value); });
    this.hint = document.createElement("div");
    this.hint.className = "voice-hint";
    this.root.append(head, this.list, form, this.hint);
    document.body.appendChild(this.root);
    this.bubbles = document.createElement("div");
    this.bubbles.id = "voice-bubbles";
    this.bubbles.setAttribute("aria-hidden", "true");
    document.body.appendChild(this.bubbles);
    this.setMuted(this.muted);
    this.setHidden(this.hidden);
    this.setQuiet(this.quiet, false);
    window.addEventListener("resize", () => this.place());
    for (const ev of ["pointerdown", "keydown", "wheel"]) document.addEventListener(ev, () => { this.idleMs = 0; }, true);
    document.addEventListener("click", (e) => {
      if ((e.target as HTMLElement | null)?.closest?.("[data-testid=start]")) this.expectNew = true;
    }, true);
    window.setInterval(() => this.nudgeTick(), NUDGE_TICK);
    (window as unknown as { __voice: VoiceUI }).__voice = this;
  }

  private button(testid: string, label: string, onClick: () => void): HTMLButtonElement {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.testid = testid;
    b.textContent = label;
    b.addEventListener("click", onClick);
    return b;
  }

  /** With voices on, mute silences them and bubbles still show (Spec VA8); text-only, it hides the bubbles as before. */
  private get bubblesMuted() { return this.muted && !this.audio.voiced; }

  setMuted(m: boolean) {
    this.muted = m;
    localStorage.setItem(LS_MUTE, m ? "1" : "0");
    const b = this.muteBtn;
    b.textContent = m ? "🔇" : "🔊";
    b.title = m ? "Unmute bot voices" : "Mute bot voices";
    b.setAttribute("aria-pressed", String(m));
    this.audio.setMuted(m);
    if (this.bubblesMuted) this.stopAll();
    else this.syncTypingBubble();
  }

  setHidden(h: boolean) {
    this.hidden = h;
    localStorage.setItem(LS_HIDE, h ? "1" : "0");
    this.root.classList.toggle("collapsed", h);
    document.body.classList.toggle("voice-chat-hidden", h);
    const b = this.root.querySelector<HTMLButtonElement>("[data-testid=chat-toggle]")!;
    b.textContent = h ? "▴" : "▾";
    b.title = h ? "Show chat" : "Hide chat";
    b.setAttribute("aria-expanded", String(!h));
  }

  /** Quiet mode (Spec VA4): bots speak only when you talk to them, about trades with you, idle nudges and game over.
   * Saved in localStorage (and the cookie new games read) and sent to the server for the current game. */
  setQuiet(q: boolean, send = true) {
    this.quiet = q;
    localStorage.setItem(LS_QUIET, q ? "1" : "0");
    document.cookie = `${QUIET_COOKIE}=${q ? 1 : 0}; path=/; max-age=31536000; SameSite=Lax`;
    const b = this.quietBtn;
    b.setAttribute("aria-pressed", String(q));
    b.title = q ? "Quiet mode on: bots talk only when you talk to them, about trades with you, nudges and game over"
      : "Quiet mode: bots talk way less";
    const gid = send ? this.host.gameId() : null;
    if (gid) void this.syncQuiet(gid);
  }

  private async syncQuiet(gid: string) {
    this.quietSent = `${gid}:${this.quiet}`;
    try {
      const r = await fetch(`/api/games/${gid}/voice`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ quiet: this.quiet }) });
      if (!r.ok) return;
      const j = (await r.json()) as VoiceState;
      if (j.id === this.gid) this.update(j);
    } catch {
      this.quietSent = ""; // a network error: the next payload retries (a refused sync does not)
    }
  }

  /** Called with every game payload (main.ts setState), nudge and quiet-mode answer. Chat answers go through post(). */
  update(s: VoiceState) {
    if (this.bubbleOf.size || this.typingBubble) this.place(); // main.ts just re-rendered the player boxes
    const fresh = s.id !== this.gid;
    if (fresh) {
      this.stopAll();
      this.speech.clear();
      this.gid = s.id;
      this.chat = [];
      this.seen.clear();
      this.held.clear();
      this.pending = [];
      this.outbox = [];
      this.deferred.clear();
      window.clearTimeout(this.postTimer);
      this.postTimer = 0;
      this.nextPost = 0;
      // the nudge countdown starts over with the new game
      this.awaiting = "";
      this.version = -1;
      this.turn = -1;
      this.nudgeLevel = 0;
      this.nudgeDelay = Infinity;
      this.idleMs = 0;
      this.speech.hold(performance.now() + (s.version === 0 ? START_DELAY_MS : 0));
    }
    this.human = s.human;
    this.voices = s.voices || {};
    // a game saved in the other mode (another tab, an older page) follows this page's toggle
    if (typeof s.voice_quiet === "boolean" && s.voice_quiet !== this.quiet && this.quietSent !== `${s.id}:${this.quiet}`)
      void this.syncQuiet(s.id);
    this.trackTurn(s);
    if (!fresh && this.posting?.gid === s.id) { // its lines may come before or after yours: sorted out by the answer
      for (const l of s.chat || []) this.deferred.set(l.id, l);
      return;
    }
    // a resumed game (reload, restart) shows its chat without replaying it; a game this page just started greets
    const speak = !fresh || (this.expectNew && s.version === 0);
    if (fresh) this.expectNew = false;
    this.merge(s.chat || [], speak, fresh);
  }

  /** Add stored lines to the log in id order. `mine`: the line of yours this chat answer stored; the answer's last line
   * of yours is its stored copy (the server stores it and its replies under the game's lock), and the bot lines after
   * it are its replies: held back and played one by one. Bot lines after a held reply wait for it too; your own lines
   * never wait (the earlier replies show above them when due, the order a reload shows). */
  private merge(lines: ChatLine[], speak: boolean, fresh = false, mine?: Pending) {
    const known = new Set(this.chat.map((l) => l.id));
    const added = lines.filter((l) => !known.has(l.id)).sort((a, b) => a.id - b.id);
    if (!added.length && !fresh) return;
    const hid = mine ? Math.max(-1, ...added.filter((l) => l.kind === "human").map((l) => l.id)) : -1;
    const replies = hid >= 0 ? added.filter((l) => l.id > hid && l.kind === "bot") : [];
    this.adopt(added.filter((l) => l.kind === "human" && l.id !== hid));
    this.chat = this.trim([...this.chat, ...added].sort((a, b) => a.id - b.id));
    if (!fresh) {
      const first = Math.min(...this.speech.staged().map((l) => l.id), ...replies.map((l) => l.id));
      for (const l of added) if (l.id >= first && l.kind !== "human") this.held.add(l.id);
    }
    for (const l of added) {
      if (this.seen.has(l.id)) continue;
      this.seen.add(l.id);
      if (speak && l.kind === "bot" && !this.bubblesMuted && !replies.includes(l)) this.speech.event(l);
    }
    this.render();
    if (replies.length) this.speech.reply(replies, mine!.shownAt);
  }

  /** The newest 60 stored lines (the payload's window), with the local trade hints among them on top of that, so a
   * hint never pushes a stored line out (it would come back as new with the next payload). */
  private trim(lines: ChatLine[]): ChatLine[] {
    const stored = lines.filter((l) => l.kind !== "system");
    return stored.length <= 60 ? lines : lines.filter((l) => l.id >= stored[stored.length - 60].id);
  }

  /** A line of yours the server stored although its answer was lost shows once: a stored copy, newer than every line
   * known when it was sent, replaces the failed row or the same line still waiting in the outbox. */
  private adopt(stored: ChatLine[]) {
    for (const l of stored) {
      const p = this.pending.find((x) => storedKey(x.text) === storedKey(l.text) && l.id > x.after
        && (x.state === "failed" || this.outbox.includes(x)));
      if (!p) continue;
      this.pending.splice(this.pending.indexOf(p), 1);
      if (this.outbox.includes(p)) this.outbox.splice(this.outbox.indexOf(p), 1);
      this.speech.setSending(this.sendingCount());
    }
  }

  /** A reply's turn: it shows, and so do the lines held behind it that no other waiting reply holds back. */
  private reveal(l: ChatLine) {
    this.held.delete(l.id);
    const first = Math.min(...this.speech.staged().map((x) => x.id));
    for (const id of [...this.held]) if (id < first) this.held.delete(id);
    this.render();
  }

  private name(c: string) { return c === this.human ? "You" : c.charAt(0) + c.slice(1).toLowerCase(); }

  /** The log: stored lines by id (held ones left out), your lines still sending below them in send order, a limited or
   * failed line where it stopped, then the typing row. `bottom`: scroll to the end (new lines); else only stay there. */
  private render(bottom = true) {
    const end = this.list.scrollHeight - this.list.scrollTop - this.list.clientHeight < 24;
    const rows: [number, HTMLLIElement][] = [];
    for (const l of this.chat) if (!this.held.has(l.id)) rows.push([l.id, this.lineEl(l)]);
    for (const p of this.pending) rows.push([p.state === "sending" ? SENDING_ROW + p.seq : p.anchor, this.pendingEl(p)]);
    rows.sort((a, b) => a[0] - b[0]);
    const frag = document.createDocumentFragment();
    for (const [, li] of rows) frag.appendChild(li);
    if (this.typingNow) frag.appendChild(this.typingRow(this.typingNow));
    this.list.replaceChildren(frag);
    if (bottom || end) this.list.scrollTop = this.list.scrollHeight;
  }

  private lineEl(l: ChatLine): HTMLLIElement {
    const li = document.createElement("li");
    li.dataset.testid = "chat-line";
    li.dataset.kind = l.kind;
    li.dataset.color = l.color;
    li.dataset.n = String(l.n);
    li.style.setProperty("--vc", `var(--voice-${l.color.toLowerCase()}, #25e6ff)`);
    if (l.kind === "system") li.dataset.testid = "chat-hint";
    else li.dataset.id = String(l.id);
    const who = document.createElement("b");
    who.textContent = l.kind === "system" ? "Trade" : this.name(l.color);
    li.appendChild(who);
    const txt = document.createElement("span");
    txt.textContent = l.text;
    li.appendChild(txt);
    return li;
  }

  /** Your line before it is stored: sending (dimmed), or limited / failed with a note and a retry. */
  private pendingEl(p: Pending): HTMLLIElement {
    const li = this.lineEl({ id: 0, n: 0, color: this.human, kind: "human", text: p.text });
    delete li.dataset.id;
    delete li.dataset.n;
    li.dataset.state = p.state;
    li.dataset.cid = p.cid;
    if (p.state !== "sending") {
      const note = document.createElement("span");
      note.className = "voice-note";
      note.textContent = p.state === "limited" ? "slow down" : "not sent";
      const retry = this.button("chat-retry", "retry", () => {}); // clicks are delegated (the log is rebuilt often)
      retry.dataset.cid = p.cid;
      li.append(note, retry);
    }
    return li;
  }

  /** "..." while the server hasn't said who answers, then "Red is typing". */
  private typingRow(t: Typing): HTMLLIElement {
    const li = document.createElement("li");
    li.dataset.testid = "chat-typing";
    li.dataset.kind = "typing";
    if (t.color) {
      li.dataset.color = t.color;
      li.style.setProperty("--vc", `var(--voice-${t.color.toLowerCase()}, #25e6ff)`);
      const who = document.createElement("b");
      who.textContent = this.name(t.color);
      li.append(who, " is typing");
    }
    li.appendChild(dots());
    return li;
  }

  /** Your line shows at once, then goes out through the outbox (one request at a time, a second apart). */
  send(raw: string) {
    const text = normalize(raw).slice(0, MAX_CHARS).replace(/ $/, "");
    const gid = this.host.gameId();
    if (!text || !gid || gid !== this.gid) return;
    if (this.outboxFull()) return;
    this.input.value = "";
    const seq = ++this.cids;
    const p: Pending = { cid: `c${seq}`, seq, gid, text, state: "sending", shownAt: performance.now(), anchor: 0, after: this.newest() };
    this.pending.push(p);
    this.render();
    this.queuePost(p);
  }

  private outboxFull(): boolean {
    if (this.sendingCount() < MAX_OUTBOX) return false;
    this.flash("Slow down: one message a second");
    return true;
  }

  /** The newest stored line known (held ones too). */
  private newest(): number {
    return Math.max(0, ...this.chat.filter((l) => l.kind !== "system").map((l) => l.id));
  }

  /** Where a line of yours that stopped sending (429 or failed) stays: after every line known now (held ones too). */
  private anchor(p: Pending): number {
    const last = this.chat.length ? this.chat[this.chat.length - 1].id : 0;
    return Math.floor(last) + 0.6 + p.seq * 1e-6;
  }

  private async retry(cid: string) {
    const p = this.pending.find((x) => x.cid === cid);
    if (!p || p.state === "sending" || p.gid !== this.gid || this.outboxFull()) return;
    if (p.state === "failed") { // its answer may have been lost after the server stored it: look before sending it again
      try {
        const r = await fetch(`/api/games/${p.gid}`);
        const s = r.ok ? ((await r.json()) as VoiceState) : null;
        if (s?.id === this.gid) {
          const known = new Set(this.chat.map((l) => l.id));
          const stored = (s.chat || []).some((l) => l.kind === "human" && storedKey(l.text) === storedKey(p.text) && l.id > p.after
            && !known.has(l.id));
          this.update(s); // its stored copy replaces the failed row now, or after the answer in flight
          if (stored) return;
        }
      } catch {
        /* still unknown: send it */
      }
      if (!this.pending.includes(p) || (p.state as Pending["state"]) === "sending" || p.gid !== this.gid || this.outboxFull()) return;
    }
    p.seq = ++this.cids; // it goes out after the lines already waiting, so it reads after them
    p.shownAt = performance.now();
    this.queuePost(p);
    this.render();
  }

  private sendingCount() { return this.outbox.length + (this.posting?.gid === this.gid ? 1 : 0); }

  private queuePost(p: Pending) {
    p.state = "sending";
    this.outbox.push(p);
    this.speech.setSending(this.sendingCount());
    this.pump();
  }

  private pump() {
    if (this.posting?.gid === this.gid || this.postTimer || !this.outbox.length) return;
    const wait = this.nextPost - performance.now();
    if (wait > 0) {
      this.postTimer = window.setTimeout(() => { this.postTimer = 0; this.pump(); }, wait);
      return;
    }
    void this.post(this.outbox.shift()!);
  }

  private async post(p: Pending) {
    this.posting = p;
    const r = await postChat(p.gid, p.text);
    if (this.posting === p) this.posting = null; // (a new game's line may be posting already)
    try {
      if (p.gid !== this.gid) return; // a new game started meanwhile: its lines were cleared
      this.nextPost = performance.now() + MIN_GAP_MS; // the server's one-a-second clock started before it answered
      if (this.pending.includes(p)) this.settle(p, r);
      const d = [...this.deferred.values()];
      this.deferred.clear();
      if (d.length) this.merge(d, true);
    } finally {
      this.speech.setSending(this.sendingCount());
      this.render(false);
      this.pump();
    }
  }

  private settle(p: Pending, r: ChatResult) {
    if (r.kind === "limited" || r.kind === "failed") {
      p.state = r.kind; // kept where it is now, with a retry
      p.anchor = this.anchor(p);
      this.flash(r.kind === "limited" ? "Slow down: one message a second" : `Not sent (${r.msg})`);
      return;
    }
    this.pending.splice(this.pending.indexOf(p), 1);
    if (r.kind === "rejected") {
      this.flash(`Not sent: ${r.msg}`);
      if (!this.input.value) this.input.value = p.text;
      return;
    }
    if (r.body.id !== this.gid) return;
    this.merge(r.body.chat || [], true, false, p);
    if (r.body.offer_draft) this.draftReady(r.body.offer_draft);
    this.host.chatted?.(r.body); // haggling: your line may have settled a trade
    if (r.body.chat_note) this.flash(r.body.chat_note); // VA5d: no bot could answer; no reply queues, so no typing row
  }

  /** VA5: a typed offer: pre-fill the trade window and say so in the log (a local line, never stored or spoken). */
  private draftReady(d: OfferDraft) {
    const opened = this.host.prefillOffer?.(d) ?? false;
    const text = opened ? d.text : `${d.desc}: you can only offer on your turn, after rolling`;
    const last = this.chat.length ? this.chat[this.chat.length - 1] : null;
    const hint: ChatLine = { id: (last?.id ?? 0) + 0.5, n: last?.n ?? 0, color: this.human, kind: "system", text };
    this.chat = this.trim([...this.chat, hint]);
    if (last && this.held.has(last.id)) this.held.add(hint.id); // a bot's counter (VA6) shows with that bot's answer
    this.render();
  }

  private flash(msg: string) {
    this.hint.textContent = msg;
    this.hint.classList.add("show");
    window.setTimeout(() => this.hint.classList.remove("show"), 1800);
  }

  // ------------------------------------------------------------------ idle nudges (Spec VA2)
  private trackTurn(s: VoiceState) {
    if (s.version !== this.version) this.idleMs = 0; // an action is input too
    const newTurn = s.turn !== this.turn;
    if (newTurn) { this.turn = s.turn; this.nudgeLevel = 0; this.nudgeDelay = Infinity; }
    if (s.awaiting === "human" && (newTurn || this.awaiting !== "human") && this.nudgeLevel === 0) this.nudgeDelay = NUDGE_MS || rand(35_000, 55_000);
    this.awaiting = s.awaiting;
    this.version = s.version;
  }

  /** Paused while a modal, a popover or the trade window (bank and player offers) is open, or the tab is hidden. */
  private nudgePaused(): boolean {
    return document.hidden || !!document.querySelector("#modal-root .modal, [data-testid=trade-window]")
      || !document.getElementById("popover")?.hidden;
  }

  private nudgeTick() {
    if (!this.gid || this.awaiting !== "human" || this.nudgeLevel >= 2 || this.nudging || this.nudgePaused()) return;
    this.idleMs += NUDGE_TICK;
    if (this.idleMs >= this.nudgeDelay) void this.nudge(this.nudgeLevel + 1);
  }

  private async nudge(level: number) {
    const gid = this.gid;
    this.nudging = true;
    try {
      const r = await fetch(`/api/games/${gid}/idle`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version: this.version, level }) });
      if (!r.ok || gid !== this.gid) return;
      this.nudgeLevel = level;
      this.idleMs = 0;
      this.nudgeDelay = level === 1 ? (NUDGE_MS ? NUDGE_MS / 2 : rand(12_000, 18_000)) : Infinity;
      this.update((await r.json()) as VoiceState);
    } catch {
      /* a lost nudge is harmless */
    } finally {
      this.nudging = false;
    }
  }

  // ------------------------------------------------------------------ speech, bubbles, glow
  /** One line on the floor (the speech queue, chatflow.ts, decides which and when): the bubble and the glow follow
   * the speaker while its SpeechOutput runs, from the line's first text on (VA8: when the sound starts, for audio). Its
   * audio comes first (fetched when the line was queued; a line whose game was replaced by a new one meanwhile says
   * nothing). A voice that never finishes is cut off after SPEAK_CAP_MS, its audio's wait included. */
  private async speakLine(l: ChatLine) {
    const gid = this.gid;
    const line = gid ? { gid, id: l.id } : undefined;
    let bubble: HTMLElement | null = null;
    let done = false; // a voice that calls onText after it was cut off draws nothing
    let cap = 0;
    const say = async () => {
      if (line) await this.out.prepare?.(line);
      if (done || gid !== this.gid) return;
      await this.out.speak(l.text, this.voices[l.color], (shown) => {
        if (done) return;
        if (!bubble) {
          bubble = this.bubble(l.color);
          this.setSpeaking(l.color, true);
          this.syncTypingBubble();
        }
        bubble.textContent = shown;
      }, line);
    };
    try {
      await Promise.race([
        say(),
        new Promise<void>((res) => { cap = window.setTimeout(() => { this.out.cancel(); res(); }, SPEAK_CAP_MS); }),
      ]);
    } finally {
      done = true;
      window.clearTimeout(cap);
      const b = bubble as HTMLElement | null;
      if (b) {
        this.setSpeaking(l.color, false);
        b.remove();
        if (this.bubbleOf.get(l.color) === b) this.bubbleOf.delete(l.color);
        this.syncTypingBubble();
      }
    }
  }

  private setTyping(t: Typing | null) {
    this.typingNow = t;
    this.render(false);
    this.syncTypingBubble();
  }

  /** The small typing bubble by the typing bot's box: not while mute hides bubbles, nor while that bot's speech bubble
   * is up. */
  private syncTypingBubble() {
    const t = this.typingNow?.color;
    const c = t && !this.bubblesMuted && !this.bubbleOf.has(t) ? t : null;
    if (this.typingBubble && this.typingBubble.dataset.color !== c) {
      this.typingBubble.remove();
      this.typingBubble = null;
    }
    if (!c || this.typingBubble) return;
    const b = document.createElement("div");
    b.className = "voice-typing";
    b.dataset.testid = "typing-bubble";
    b.dataset.color = c;
    b.style.setProperty("--vc", `var(--voice-${c.toLowerCase()}, #25e6ff)`);
    b.appendChild(dots());
    this.bubbles.appendChild(b);
    this.typingBubble = b;
    this.place();
  }

  private bubble(color: string): HTMLElement {
    this.bubbleOf.get(color)?.remove();
    const b = document.createElement("div");
    b.className = "voice-bubble";
    b.dataset.testid = "voice-bubble";
    b.dataset.color = color;
    b.style.setProperty("--vc", `var(--voice-${color.toLowerCase()}, #25e6ff)`);
    this.bubbles.appendChild(b);
    this.bubbleOf.set(color, b);
    this.place();
    return b;
  }

  /** Put bubbles beside their player boxes: on creation, after each render and on resize (once per frame). */
  private place() {
    if (this.placeQueued) return;
    this.placeQueued = true;
    requestAnimationFrame(() => {
      this.placeQueued = false;
      const all = [...this.bubbleOf];
      if (this.typingBubble) all.push([this.typingBubble.dataset.color!, this.typingBubble]);
      for (const [c, b] of all) {
        const box = document.querySelector<HTMLElement>(`[data-testid="player-${c}"]`);
        if (!box) { b.style.display = "none"; continue; }
        const r = box.getBoundingClientRect();
        b.style.display = "";
        const onLeft = !PHONE.matches && r.left < innerWidth / 4;
        b.classList.toggle("from-left", onLeft);
        if (PHONE.matches) { // the players are a strip along the top: the bubble hangs below its chip
          b.style.right = "auto";
          b.style.left = `${Math.max(8, Math.min(r.left, innerWidth - b.offsetWidth - 8))}px`;
          b.style.top = `${r.bottom + 48}px`;
        } else if (onLeft) {
          b.style.right = "auto";
          b.style.left = `${r.right + 12}px`;
          b.style.top = `${r.top + r.height / 2}px`;
        } else {
          b.style.left = "";
          b.style.right = `${Math.max(8, innerWidth - r.left + 12)}px`;
          b.style.top = `${r.top + r.height / 2}px`;
        }
      }
    });
  }

  private setSpeaking(color: string, on: boolean) {
    if (on) this.speaking.add(color); else this.speaking.delete(color);
    const v = [...this.speaking].sort().join(" ");
    if (v) document.body.dataset.speaking = v; else delete document.body.dataset.speaking;
    // a short fade after speaking (a separate attribute: the glow itself is on only while speaking)
    const fading = new Set((document.body.dataset.voiceFade || "").split(" ").filter(Boolean));
    if (on) fading.delete(color); else {
      fading.add(color);
      window.setTimeout(() => {
        const f = new Set((document.body.dataset.voiceFade || "").split(" ").filter(Boolean));
        f.delete(color);
        if (f.size) document.body.dataset.voiceFade = [...f].sort().join(" "); else delete document.body.dataset.voiceFade;
      }, 450);
    }
    if (fading.size) document.body.dataset.voiceFade = [...fading].sort().join(" "); else delete document.body.dataset.voiceFade;
  }

  private stopAll() {
    this.out.cancel();
    this.speech.dropEvents();
    for (const b of this.bubbleOf.values()) b.remove();
    this.bubbleOf.clear();
    this.speaking.clear();
    delete document.body.dataset.speaking;
    this.syncTypingBubble();
  }
}
