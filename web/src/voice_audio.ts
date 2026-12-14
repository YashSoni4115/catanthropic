// Spec VA8: bot lines out loud. AudioSpeechOutput implements SpeechOutput with the server's local Kokoro audio for each
// stored bot line (GET /api/games/<id>/tts/<line_id>): one shared <audio> element, so two lines never play at once; the
// bubble text is revealed with the audio, and speak() resolves when the audio ends, so the speech queue (and the glow)
// follows the sound. Text timing (the wrapped SpeechOutput) takes over whenever there is no audio: TTS off or broken on
// the server, a line without audio within the server's 2 s, a playback error, mute, or before the first user gesture
// (browser autoplay rules). With voices on, mute silences them (bubbles still show; VoiceUI keeps the pre-VA8 mute,
// which hides bubbles, when the server has no voices); the volume slider shows only with voices, saved in localStorage.
import "./voice_audio.css";
import type { SpeechLine, SpeechOutput, VoiceSummary } from "./voice";

const LS_VOLUME = "catanthropic.voice.volume";
const HOLD_MS = 150; // the bubble stays this long after the audio ends (the glow follows the audio within 300 ms)
const LEAD_S = 0.2; // the bubble text runs this far ahead of the voice
const TICK_MS = 90;
const MAX_CLIPS = 24;
const WATCHDOG_MS = 1500; // a line whose audio never reports its end is ended this long after its length
const RETRY_MS = 1000; // a line that had no audio is asked for again only after this long (never twice in a row)
const GESTURES = ["pointerdown", "keydown", "touchend"];

type Clip = { url: string; duration: number };

/** 10 ms of silence as a WAV: played inside the first user gesture, it unlocks the element for later lines (Safari). */
function silentWav(): string {
  const n = 80, v = new DataView(new ArrayBuffer(44 + 2 * n));
  const tag = (at: number, t: string) => { for (let i = 0; i < 4; i++) v.setUint8(at + i, t.charCodeAt(i)); };
  tag(0, "RIFF"); v.setUint32(4, 36 + 2 * n, true); tag(8, "WAVE"); tag(12, "fmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 8000, true); v.setUint32(28, 16000, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); tag(36, "data"); v.setUint32(40, 2 * n, true);
  return URL.createObjectURL(new Blob([v.buffer], { type: "audio/wav" }));
}

/** Seconds of audio in a PCM WAV (0 if the header can't be read). */
export function wavSeconds(buf: ArrayBuffer): number {
  const v = new DataView(buf);
  if (buf.byteLength < 12 || v.getUint32(0) !== 0x52494646 || v.getUint32(8) !== 0x57415645) return 0;
  let rate = 0, bytesPerSec = 0;
  for (let p = 12; p + 8 <= buf.byteLength;) {
    const id = v.getUint32(p), size = v.getUint32(p + 4, true);
    if (id === 0x666d7420 && p + 20 <= buf.byteLength) { rate = v.getUint32(p + 12, true); bytesPerSec = v.getUint32(p + 16, true); }
    if (id === 0x64617461) return rate && bytesPerSec ? Math.min(size, buf.byteLength - p - 8) / bytesPerSec : 0;
    p += 8 + size + (size & 1);
  }
  return 0;
}

export class AudioSpeechOutput implements SpeechOutput {
  volume: number;
  muted = false;
  voiced = false; // the server has voices (TTS on, not broken): known once /api/meta answers
  private el: HTMLAudioElement | null = null;
  private server: Promise<boolean>;
  private slider: HTMLInputElement | null = null;
  private clips = new Map<string, Promise<Clip | null>>();
  private missed = new Map<string, number>(); // lines that had no audio, and when
  private stopCurrent: (() => void) | null = null;
  private muteCurrent: (() => void) | null = null;

  constructor(private text: SpeechOutput) {
    const saved = localStorage.getItem(LS_VOLUME);
    this.volume = saved !== null && Number.isFinite(Number(saved)) ? Math.min(1, Math.max(0, Number(saved))) : 0.8;
    const unlock = () => {
      if (!this.voiced) return; // no voices: no audio element and no audio device at all (the next gesture may unlock)
      for (const ev of GESTURES) document.removeEventListener(ev, unlock, true);
      this.el = new Audio();
      this.el.preload = "auto";
      this.el.src = silentWav();
      this.el.play().catch(() => { /* nothing to hear: the point is the gesture */ });
    };
    for (const ev of GESTURES) document.addEventListener(ev, unlock, true);
    // the server says whether it has TTS (null: off; error: broken): without it no line is ever requested
    this.server = fetch("/api/meta").then((r) => r.json()).then((j) => !!j?.tts && !j.tts.error).catch(() => false);
    void this.server.then((v) => {
      this.voiced = v;
      if (this.slider) this.slider.hidden = !v; // no voices, no volume
      if (!v) for (const ev of GESTURES) document.removeEventListener(ev, unlock, true);
    });
  }

  /** Fetch a line's audio ahead of time, so its bubble and glow start with the sound (a no-op while it would be text). */
  async prepare(line: SpeechLine): Promise<void> {
    if (this.el && !this.muted) await this.clip(line);
  }

  private clip(line: SpeechLine): Promise<Clip | null> {
    const key = `${line.gid}:${line.id}`;
    const have = this.clips.get(key);
    if (have) return have;
    const t = this.missed.get(key);
    if (t !== undefined && performance.now() - t < RETRY_MS) return Promise.resolve(null);
    const p: Promise<Clip | null> = this.fetchClip(line).then((c) => {
      if (!c && this.clips.get(key) === p) { // no audio yet: asked again later (the server may have it by then)
        this.clips.delete(key);
        this.missed.set(key, performance.now());
        while (this.missed.size > MAX_CLIPS) this.missed.delete(this.missed.keys().next().value as string);
      }
      return c;
    });
    this.clips.set(key, p);
    while (this.clips.size > MAX_CLIPS) {
      const [old, oldP] = this.clips.entries().next().value as [string, Promise<Clip | null>];
      this.clips.delete(old);
      void oldP.then((c) => c && window.setTimeout(() => URL.revokeObjectURL(c.url), 60_000));
    }
    return p;
  }

  private async fetchClip(line: SpeechLine): Promise<Clip | null> {
    if (!(await this.server)) return null;
    try {
      const r = await fetch(`/api/games/${line.gid}/tts/${line.id}`);
      if (r.status !== 200) return null;
      const buf = await r.arrayBuffer();
      const duration = wavSeconds(buf);
      return duration > 0 ? { url: URL.createObjectURL(new Blob([buf], { type: "audio/wav" })), duration } : null;
    } catch {
      return null;
    }
  }

  async speak(text: string, voice: VoiceSummary | undefined, onText: (shown: string) => void, line?: SpeechLine) {
    const clip = line && this.el && !this.muted ? await this.clip(line) : null;
    const el = this.el;
    if (!clip || !el || this.muted) return this.text.speak(text, voice, onText);
    this.stopCurrent?.();
    await new Promise<void>((resolve) => {
      let tick = 0, watchdog = 0, settled = false, started = false;
      let quietFrom = -1, quietAt = 0; // muted mid-line: the rest of it runs silently on this clock
      const length = () => (Number.isFinite(el.duration) && el.duration > 0 ? el.duration : clip.duration);
      const elapsed = () => (quietFrom >= 0 ? quietAt + (performance.now() - quietFrom) / 1000 : el.currentTime);
      const cleanup = () => {
        settled = true;
        window.clearInterval(tick);
        window.clearTimeout(watchdog);
        el.onended = el.onerror = null;
        if (this.stopCurrent === stop) this.stopCurrent = null;
        if (this.muteCurrent === mute) this.muteCurrent = null;
      };
      const end = (hold: boolean) => {
        if (settled) return;
        cleanup();
        onText(text);
        if (hold) window.setTimeout(resolve, HOLD_MS); else resolve();
      };
      // blocked, undecodable or broken: this line gets text timing instead
      const fallback = () => {
        if (settled) return;
        cleanup();
        void this.text.speak(text, voice, onText).then(resolve);
      };
      const stop = () => { el.pause(); end(false); };
      // mute mid-line: the sound stops now; the bubble finishes the line at the audio's pace
      const mute = () => {
        if (settled || !started || quietFrom >= 0) return;
        quietAt = el.currentTime;
        quietFrom = performance.now();
        el.onended = el.onerror = null;
        el.pause();
        window.clearTimeout(watchdog);
        watchdog = window.setTimeout(() => end(true), Math.max(0, length() - quietAt) * 1000);
      };
      this.stopCurrent = stop;
      this.muteCurrent = mute;
      el.onended = () => end(true);
      el.onerror = () => fallback();
      el.pause(); // whatever this element was playing (the unlock clip) stops first
      el.src = clip.url;
      el.volume = this.volume;
      el.play().then(() => {
        if (settled) return;
        started = true;
        onText("");
        tick = window.setInterval(() => {
          onText(text.slice(0, Math.ceil(text.length * Math.min(1, (elapsed() + LEAD_S) / length()))));
        }, TICK_MS);
        watchdog = window.setTimeout(() => end(true), clip.duration * 1000 + WATCHDOG_MS);
        if (this.muted) mute(); // muted while it was starting
      }).catch(fallback);
    });
  }

  cancel() {
    this.text.cancel();
    this.stopCurrent?.();
  }

  /** Mute silences the audio (the line playing now goes silent and its bubble finishes); bubbles keep showing. */
  setMuted(m: boolean) {
    this.muted = m;
    if (m) this.muteCurrent?.();
  }

  setVolume(v: number) {
    this.volume = Math.min(1, Math.max(0, v));
    localStorage.setItem(LS_VOLUME, String(this.volume));
    if (this.el) this.el.volume = this.volume;
  }

  /** The volume slider for the chat panel's header. */
  volumeInput(): HTMLInputElement {
    const vol = document.createElement("input");
    vol.type = "range";
    vol.min = "0";
    vol.max = "1";
    vol.step = "0.05";
    vol.value = String(this.volume);
    vol.dataset.testid = "voice-volume";
    vol.title = "Voice volume";
    vol.setAttribute("aria-label", "Voice volume");
    vol.addEventListener("input", () => this.setVolume(Number(vol.value)));
    vol.hidden = !this.voiced;
    this.slider = vol;
    return vol;
  }
}
