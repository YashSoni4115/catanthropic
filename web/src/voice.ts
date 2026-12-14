// Bot voices (Specs VA0, VA2, VA4): chat panel, speech bubbles typed at each bot's rate, a glow on the speaking
// bot's player box, typed input, quiet / mute / hide toggles, idle nudges, and the SpeechOutput (TTS) / SpeechInput (STT)
// interfaces. Lines play one after another (an exchange reads like a conversation) and accent / tone labels stay
// hidden (Yash, VA2; the payload keeps them for TTS). All chat text is set with textContent, never as HTML. The glow is a body attribute
// (body[data-speaking~=COLOR]) because main.ts rebuilds #panel on every render; bubbles live in their own
// overlay outside #panel.
import "./voice.css";
import type { GameState } from "./api";
import { AudioSpeechOutput } from "./voice_audio";

export interface ChatLine { id: number; n: number; color: string; kind: "bot" | "human" | "system"; text: string }
export interface VoiceSummary { accent: string; family: string; tone: string; rate: number }
/** Spec VA5: an offer parsed from your chat line. Nothing is sent: it only pre-fills the trade window. */
export interface OfferDraft { give: Record<string, number>; get: Record<string, number>; to: string | null; desc: string; text: string }
export type VoiceState = GameState & { chat?: ChatLine[]; voices?: Record<string, VoiceSummary>; voice_quiet?: boolean;
  offer_draft?: OfferDraft | null };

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
const MIN_GAP_MS = 1000;
const GAP_MS = 350; // pause between two lines
const MAX_QUEUE = 8; // a long burst skips its oldest lines (they stay in the log)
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
  private holdUntil = 0;
  private chat: ChatLine[] = [];
  private voices: Record<string, VoiceSummary> = {};
  private human = "";
  private seen = new Set<number>();
  private queue: ChatLine[] = [];
  private draining = false;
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
  private lastSend = 0;
  private sending = false;
  private quietSent = ""; // "gid:quiet" last sent to the server, so a refused sync is not retried in a loop
  muted = localStorage.getItem(LS_MUTE) === "1";
  hidden = localStorage.getItem(LS_HIDE) === "1";
  quiet = localStorage.getItem(LS_QUIET) === "1";

  constructor(private host: VoiceHost) {
    this.root = document.createElement("section");
    this.root.id = "voice-chat";
    this.root.dataset.testid = "chat-panel";
    const head = document.createElement("header");
    const title = document.createElement("span");
    title.textContent = "Table talk";
    const quiet = this.button("chat-quiet", "Quiet", () => this.setQuiet(!this.quiet));
    const mute = this.button("voice-mute", "", () => this.setMuted(!this.muted));
    const toggle = this.button("chat-toggle", "", () => this.setHidden(!this.hidden));
    head.append(title, quiet, mute, this.audio.volumeInput(), toggle);
    this.list = document.createElement("ol");
    this.list.className = "voice-log";
    this.list.dataset.testid = "chat-log";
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
    const b = this.root.querySelector<HTMLButtonElement>("[data-testid=voice-mute]")!;
    b.textContent = m ? "🔇" : "🔊";
    b.title = m ? "Unmute bot voices" : "Mute bot voices";
    b.setAttribute("aria-pressed", String(m));
    this.audio.setMuted(m);
    if (this.bubblesMuted) this.stopAll();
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
    const b = this.root.querySelector<HTMLButtonElement>("[data-testid=chat-quiet]")!;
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

  /** Called with every game payload (main.ts setState) and every chat response. */
  update(s: VoiceState) {
    if (this.bubbleOf.size) this.place(); // main.ts just re-rendered the player boxes
    const fresh = s.id !== this.gid;
    if (fresh) {
      this.stopAll();
      this.gid = s.id;
      this.chat = [];
      this.seen.clear();
      // the nudge countdown starts over with the new game
      this.awaiting = "";
      this.version = -1;
      this.turn = -1;
      this.nudgeLevel = 0;
      this.nudgeDelay = Infinity;
      this.idleMs = 0;
      this.holdUntil = performance.now() + (s.version === 0 ? START_DELAY_MS : 0);
    }
    this.human = s.human;
    this.voices = s.voices || {};
    // a game saved in the other mode (another tab, an older page) follows this page's toggle
    if (typeof s.voice_quiet === "boolean" && s.voice_quiet !== this.quiet && this.quietSent !== `${s.id}:${this.quiet}`)
      void this.syncQuiet(s.id);
    this.trackTurn(s);
    const known = new Set(this.chat.map((l) => l.id));
    const added = (s.chat || []).filter((l) => !known.has(l.id));
    if (!added.length && !fresh) return;
    this.chat = [...this.chat, ...added].sort((a, b) => a.id - b.id).slice(-60);
    this.render();
    // a resumed game (reload, restart) shows its chat without replaying it; a game this page just started greets
    const speak = !fresh || (this.expectNew && s.version === 0);
    if (fresh) this.expectNew = false;
    for (const l of added) {
      if (this.seen.has(l.id)) continue;
      this.seen.add(l.id);
      if (speak && l.kind === "bot" && !this.bubblesMuted) this.enqueue(l);
    }
  }

  private name(c: string) { return c === this.human ? "You" : c.charAt(0) + c.slice(1).toLowerCase(); }

  private render() {
    const frag = document.createDocumentFragment();
    for (const l of this.chat) {
      const li = document.createElement("li");
      li.dataset.testid = "chat-line";
      li.dataset.kind = l.kind;
      li.dataset.color = l.color;
      li.dataset.n = String(l.n);
      li.style.setProperty("--vc", `var(--voice-${l.color.toLowerCase()}, #25e6ff)`);
      if (l.kind === "system") li.dataset.testid = "chat-hint";
      const who = document.createElement("b");
      who.textContent = l.kind === "system" ? "Trade" : this.name(l.color);
      li.appendChild(who);
      const txt = document.createElement("span");
      txt.textContent = l.text;
      li.appendChild(txt);
      frag.appendChild(li);
    }
    this.list.replaceChildren(frag);
    this.list.scrollTop = this.list.scrollHeight;
  }

  async send(raw: string) {
    const text = raw.replace(/\s+/g, " ").trim().slice(0, MAX_CHARS);
    const gid = this.host.gameId();
    if (!text || !gid || this.sending) return;
    const now = performance.now();
    if (now - this.lastSend < MIN_GAP_MS) { this.flash("One message per second"); return; }
    this.lastSend = now;
    this.sending = true;
    this.input.value = "";
    try {
      const r = await fetch(`/api/games/${gid}/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) { this.flash((j as { error?: string }).error || "Could not send"); return; }
      if ((j as VoiceState).id === this.gid) {
        this.update(j as VoiceState);
        const d = (j as VoiceState).offer_draft;
        if (d) this.draftReady(d);
      }
    } catch {
      this.flash("Network error");
    } finally {
      this.sending = false;
    }
  }

  /** VA5: a typed offer: pre-fill the trade window and say so in the log (a local line, never stored or spoken). */
  private draftReady(d: OfferDraft) {
    const opened = this.host.prefillOffer?.(d) ?? false;
    const text = opened ? d.text : `${d.desc}: you can only offer on your turn, after rolling`;
    const last = this.chat.length ? this.chat[this.chat.length - 1] : null;
    const hint: ChatLine = { id: (last?.id ?? 0) + 0.5, n: last?.n ?? 0, color: this.human, kind: "system", text };
    this.chat = [...this.chat, hint].slice(-60);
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
  private enqueue(l: ChatLine) {
    this.queue.push(l);
    while (this.queue.length > MAX_QUEUE) this.queue.shift();
    if (this.gid) void this.out.prepare?.({ gid: this.gid, id: l.id }); // VA8: fetch its audio while earlier lines play
    if (!this.draining) void this.drain();
  }

  /** One line at a time, in chat order: the bubble and the glow follow each speaker (and its audio, VA8). */
  private async drain() {
    this.draining = true;
    const gid = this.gid;
    try {
      const wait = this.holdUntil - performance.now();
      if (wait > 0) await sleep(wait);
      for (;;) {
        if (!gid || gid !== this.gid || this.bubblesMuted) break;
        const l = this.queue.shift();
        if (!l) break;
        const line = { gid, id: l.id };
        await this.out.prepare?.(line); // VA8: its audio first
        if (gid !== this.gid) break;
        // the bubble and the glow start with the line's first text: at once for text, when the sound starts for audio
        let bubble: HTMLElement | null = null;
        try {
          await this.out.speak(l.text, this.voices[l.color], (shown) => {
            if (!bubble) { bubble = this.bubble(l.color); this.setSpeaking(l.color, true); }
            bubble.textContent = shown;
          }, line);
        } finally {
          if (bubble) {
            this.setSpeaking(l.color, false);
            (bubble as HTMLElement).remove();
            this.bubbleOf.delete(l.color);
          }
        }
        await sleep(GAP_MS);
      }
    } finally {
      this.draining = false;
      if (this.queue.length > 0 && this.gid && !this.bubblesMuted) void this.drain(); // lines of a new game
    }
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
      for (const [c, b] of this.bubbleOf) {
        const box = document.querySelector<HTMLElement>(`[data-testid="player-${c}"]`);
        if (!box) { b.style.display = "none"; continue; }
        const r = box.getBoundingClientRect();
        b.style.display = "";
        b.style.right = `${Math.max(8, innerWidth - r.left + 12)}px`;
        b.style.top = `${r.top + r.height / 2}px`;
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
    this.queue = [];
    for (const b of this.bubbleOf.values()) b.remove();
    this.bubbleOf.clear();
    this.speaking.clear();
    delete document.body.dataset.speaking;
  }
}
