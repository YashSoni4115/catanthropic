// Bot voices (Spec VA0): chat panel, speech bubbles typed at each bot's rate, a glow on the speaking
// bot's player box, typed input, mute / hide toggles, and the SpeechOutput (TTS) / SpeechInput (STT)
// interfaces. All chat text is set with textContent, never as HTML. The glow is a body attribute
// (body[data-speaking~=COLOR]) because main.ts rebuilds #panel on every render; bubbles live in their own
// overlay outside #panel.
import "./voice.css";
import type { GameState } from "./api";

export interface ChatLine { id: number; n: number; color: string; kind: "bot" | "human"; text: string }
export interface VoiceSummary { accent: string; family: string; tone: string; rate: number }
export type VoiceState = GameState & { chat?: ChatLine[]; voices?: Record<string, VoiceSummary> };

/** TTS groundwork: speak a line in a voice, resolving when done. Text-only now; a local TTS engine
 * (Kokoro-82M) implements the same interface later, and the glow follows it unchanged. */
export interface SpeechOutput {
  speak(text: string, voice: VoiceSummary | undefined, onText: (shown: string) => void): Promise<void>;
  cancel(): void;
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
const LS_MUTE = "catanthropic.voice.mute";
const LS_HIDE = "catanthropic.voice.hide";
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

export interface VoiceHost { gameId(): string | null }

export class VoiceUI {
  readonly out: SpeechOutput = new TextSpeechOutput();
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
  private queues = new Map<string, ChatLine[]>();
  private busyColors = new Set<string>();
  private speaking = new Set<string>();
  private bubbleOf = new Map<string, HTMLElement>();
  private lastSend = 0;
  private sending = false;
  muted = localStorage.getItem(LS_MUTE) === "1";
  hidden = localStorage.getItem(LS_HIDE) === "1";

  constructor(private host: VoiceHost) {
    this.root = document.createElement("section");
    this.root.id = "voice-chat";
    this.root.dataset.testid = "chat-panel";
    const head = document.createElement("header");
    const title = document.createElement("span");
    title.textContent = "Table talk";
    const mute = this.button("voice-mute", "", () => this.setMuted(!this.muted));
    const toggle = this.button("chat-toggle", "", () => this.setHidden(!this.hidden));
    head.append(title, mute, toggle);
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
    window.addEventListener("resize", () => this.place());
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

  setMuted(m: boolean) {
    this.muted = m;
    localStorage.setItem(LS_MUTE, m ? "1" : "0");
    const b = this.root.querySelector<HTMLButtonElement>("[data-testid=voice-mute]")!;
    b.textContent = m ? "🔇" : "🔊";
    b.title = m ? "Unmute bot voices" : "Mute bot voices";
    b.setAttribute("aria-pressed", String(m));
    if (m) this.stopAll();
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

  /** Called with every game payload (main.ts setState) and every chat response. */
  update(s: VoiceState) {
    if (this.bubbleOf.size) this.place(); // main.ts just re-rendered the player boxes
    const fresh = s.id !== this.gid;
    if (fresh) {
      this.stopAll();
      this.gid = s.id;
      this.chat = [];
      this.seen.clear();
      this.holdUntil = performance.now() + (s.version === 0 ? START_DELAY_MS : 0);
    }
    this.human = s.human;
    this.voices = s.voices || {};
    const known = new Set(this.chat.map((l) => l.id));
    const added = (s.chat || []).filter((l) => !known.has(l.id));
    if (!added.length && !fresh) return;
    this.chat = [...this.chat, ...added].sort((a, b) => a.id - b.id).slice(-60);
    this.render();
    // a resumed game shows its chat without replaying it; a brand-new game greets
    const speak = !fresh || s.version === 0;
    for (const l of added) {
      if (this.seen.has(l.id)) continue;
      this.seen.add(l.id);
      if (speak && l.kind === "bot" && !this.muted) this.enqueue(l);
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
      const who = document.createElement("b");
      who.textContent = this.name(l.color);
      li.appendChild(who);
      const v = this.voices[l.color];
      if (l.kind === "bot" && v) {
        const tag = document.createElement("small");
        tag.textContent = `${v.accent} · ${v.tone}`;
        li.appendChild(tag);
      }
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
      if ((j as VoiceState).id === this.gid) this.update(j as VoiceState);
    } catch {
      this.flash("Network error");
    } finally {
      this.sending = false;
    }
  }

  private flash(msg: string) {
    this.hint.textContent = msg;
    this.hint.classList.add("show");
    window.setTimeout(() => this.hint.classList.remove("show"), 1800);
  }

  // ------------------------------------------------------------------ speech, bubbles, glow
  private enqueue(l: ChatLine) {
    const q = this.queues.get(l.color) || [];
    q.push(l);
    while (q.length > 2) q.shift(); // a chatty bot skips old lines (they stay in the log)
    this.queues.set(l.color, q);
    if (!this.busyColors.has(l.color)) void this.drain(l.color);
  }

  private async drain(color: string) {
    this.busyColors.add(color);
    const gid = this.gid;
    try {
      const wait = this.holdUntil - performance.now();
      if (wait > 0) await sleep(wait);
      for (;;) {
        if (this.muted || gid !== this.gid) break;
        const l = this.queues.get(color)?.shift();
        if (!l) break;
        const bubble = this.bubble(color);
        this.setSpeaking(color, true);
        try {
          await this.out.speak(l.text, this.voices[color], (shown) => { bubble.textContent = shown; });
        } finally {
          this.setSpeaking(color, false);
          bubble.remove();
          this.bubbleOf.delete(color);
        }
        await sleep(250);
      }
    } finally {
      this.busyColors.delete(color);
      if (!this.muted && (this.queues.get(color)?.length ?? 0) > 0) void this.drain(color); // lines of a new game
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
    this.queues.clear();
    for (const b of this.bubbleOf.values()) b.remove();
    this.bubbleOf.clear();
    this.speaking.clear();
    delete document.body.dataset.speaking;
  }
}
