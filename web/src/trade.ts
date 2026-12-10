// Player-to-player trading UI (Spec T1): offer builder, your offer's answers + confirm, and
// incoming offers with Accept / Decline (auto-declines after RESPOND_MS).
import "./trade.css";
import type { GameState } from "./api";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const ICON: Record<string, string> = { wood: "🌲", brick: "🧱", sheep: "🐑", wheat: "🌾", ore: "⛰️" };
export const RESPOND_MS = Number(new URLSearchParams(location.search).get("respond_ms")) || 15000;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

export const cardsText = (c: Record<string, number>) =>
  RES.filter((r) => c[r]).map((r) => `${c[r]} ${ICON[r]}`).join(" + ");

export interface TradeHost {
  send(body: Record<string, unknown>): Promise<void>;
  pname(color: string): string;
  busy(): boolean;
}

export class TradeUI {
  root: HTMLElement;
  building = false;
  give: Record<string, number> = {};
  get: Record<string, number> = {};
  to = "all";
  private s: GameState | null = null;
  private timer = 0;
  private timerKey = "";
  private html = "";
  private kind = "";

  constructor(private host: TradeHost) {
    this.root = document.createElement("div");
    this.root.id = "trade-root";
    document.body.appendChild(this.root);
    this.root.addEventListener("click", (e) => this.onClick(e));
    this.root.addEventListener("change", (e) => {
      const t = e.target as HTMLSelectElement;
      if (t.dataset.testid === "offer-to") this.to = t.value;
    });
    this.reset();
  }

  private reset() {
    this.give = Object.fromEntries(RES.map((r) => [r, 0]));
    this.get = Object.fromEntries(RES.map((r) => [r, 0]));
    this.to = "all";
  }

  openBuilder() { this.reset(); this.building = true; this.render(this.s); }
  close() { this.building = false; this.render(this.s); }

  /** True while an incoming offer waits for the human (the action bar is empty then). */
  incomingOpen(s: GameState | null = this.s) {
    return !!s && !!s.trade && s.awaiting === "human" && s.trade.offerer !== s.human && s.trade.stage === "responding";
  }

  render(s: GameState | null) {
    this.s = s;
    let html = "", kind = "";
    if (s && this.incomingOpen(s)) { html = this.incoming(s); kind = "incoming"; }
    else if (s && s.trade && s.trade.offerer === s.human) { html = this.status(s); kind = "status"; }
    else if (s && this.building && s.can_offer) { html = this.builder(s); kind = "builder"; }
    else this.building = false;
    if (kind && kind === this.kind) html = html.replace('class="trade-box', 'class="trade-box steady'); // animate only on entry
    if (html !== this.html) this.root.innerHTML = this.html = html; // identical: keep the DOM (and the countdown)
    this.kind = kind;
    this.arm(s);
  }

  private hand(s: GameState) { return s.players.find((p) => p.is_human)?.hand || {}; }

  private builder(s: GameState) {
    const h = this.hand(s);
    const chip = (side: "give" | "get", r: string) => {
      const n = (side === "give" ? this.give : this.get)[r];
      const max = side === "give" ? h[r] ?? 0 : 9;
      return `<div class="tchip res-${r}"><button data-t="${side}-minus" data-r="${r}" data-testid="${side}-${r}-minus" ${n ? "" : "disabled"}>−</button>`
        + `<span>${ICON[r]}<b>${n}</b></span>`
        + `<button data-t="${side}-plus" data-r="${r}" data-testid="${side}-${r}-plus" ${n < max ? "" : "disabled"}>+</button></div>`;
    };
    const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
    const opps = s.players.filter((p) => !p.is_human);
    return `<div class="trade-box" data-testid="offer-builder"><h3>Offer a trade</h3>
      <div class="trade-row"><span class="lbl">You give</span>${RES.map((r) => chip("give", r)).join("")}</div>
      <div class="trade-row"><span class="lbl">You get</span>${RES.map((r) => chip("get", r)).join("")}</div>
      <label class="trade-to">To <select data-testid="offer-to"><option value="all">Everyone</option>${opps.map((p) =>
        `<option value="${p.color}" ${this.to === p.color ? "selected" : ""}>${esc(this.host.pname(p.color))}</option>`).join("")}</select></label>
      <div class="trade-actions"><button data-t="close" class="ghost" data-testid="offer-close">Close</button>
      <button data-t="send" class="primary" data-testid="offer-send" ${sum(this.give) && sum(this.get) ? "" : "disabled"}>Send offer</button></div></div>`;
  }

  private status(s: GameState) {
    const t = s.trade!;
    const word = { pending: "thinking…", accept: "accepts", reject: "declines" };
    const rows = Object.entries(t.responses).map(([c, v]) =>
      `<li class="resp ${v}" data-testid="resp-${c}">${esc(this.host.pname(c))}: ${word[v]}</li>`).join("");
    const confirming = t.stage === "confirming" && s.awaiting === "human";
    const yes = Object.entries(t.responses).filter(([, v]) => v === "accept").map(([c]) => c);
    const actions = confirming
      ? yes.map((c) => `<button data-t="confirm" data-c="${c}" data-testid="confirm-${c}" class="primary">Trade with ${esc(this.host.pname(c))}</button>`).join("")
        + `<button data-t="cancel" data-testid="offer-cancel" class="ghost">Cancel</button>`
      : `<span class="muted">Waiting for answers…</span>`;
    return `<div class="trade-box" data-testid="offer-status"><h3>Your offer: ${cardsText(t.give)} for ${cardsText(t.get)}${
      t.to ? ` <span class="muted">to ${esc(this.host.pname(t.to))}</span>` : ""}</h3>
      <ul class="resps">${rows}</ul><div class="trade-actions">${actions}</div></div>`;
  }

  private incoming(s: GameState) {
    const t = s.trade!;
    return `<div class="trade-box incoming" data-testid="trade-offer"><h3>${esc(this.host.pname(t.offerer))} offers you a trade</h3>
      <div class="deal"><div>You get <b>${cardsText(t.give)}</b></div><div>You give <b>${cardsText(t.get)}</b></div></div>
      <div class="countdown"><i style="animation-duration:${RESPOND_MS}ms"></i></div>
      <div class="trade-actions"><button data-t="decline" class="ghost" data-testid="offer-decline">Decline</button>
      <button data-t="accept" class="primary" data-testid="offer-accept" ${t.can_accept ? "" : "disabled"}>Accept</button></div></div>`;
  }

  /** Auto-decline an incoming offer after RESPOND_MS (one timer per game version). */
  private arm(s: GameState | null) {
    const key = s && this.incomingOpen(s) ? `${s.id}:${s.version}` : "";
    if (key === this.timerKey) return;
    clearTimeout(this.timer);
    this.timerKey = key;
    if (key) this.timer = window.setTimeout(() => { if (this.timerKey === key && !this.host.busy()) void this.host.send({ kind: "reject" }); }, RESPOND_MS);
  }

  private onClick(e: Event) {
    const b = (e.target as HTMLElement).closest("button") as HTMLButtonElement | null;
    if (!b || b.disabled || this.host.busy()) return;
    const r = b.dataset.r!;
    const bump = (mine: Record<string, number>, other: Record<string, number>, d: number) => {
      mine[r] = Math.max(0, mine[r] + d);
      if (mine[r]) other[r] = 0; // a resource is either given or asked for
      this.render(this.s);
    };
    switch (b.dataset.t) {
      case "give-plus": bump(this.give, this.get, 1); break;
      case "give-minus": bump(this.give, this.get, -1); break;
      case "get-plus": bump(this.get, this.give, 1); break;
      case "get-minus": bump(this.get, this.give, -1); break;
      case "close": this.close(); break;
      case "send": {
        const body = { kind: "offer", give: { ...this.give }, get: { ...this.get }, to: this.to === "all" ? null : this.to };
        this.building = false;
        void this.host.send(body);
        break;
      }
      case "accept": void this.host.send({ kind: "accept" }); break;
      case "decline": void this.host.send({ kind: "reject" }); break;
      case "confirm": void this.host.send({ kind: "confirm", partner: b.dataset.c }); break;
      case "cancel": void this.host.send({ kind: "cancel" }); break;
    }
  }
}
