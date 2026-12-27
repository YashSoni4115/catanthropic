// Player-to-player trading UI (Spec T1). Colonist-style trade window in the bottom dashboard: click your
// cards to offer them and bank cards to ask for them, then trade with the bank or offer to everyone.
// Your offer's answers + confirm, and incoming offers with Accept / Decline (auto-decline after RESPOND_MS).
// Spec VA5: an offer typed in the chat opens the window pre-filled (``prefill``) with its target; it is sent only by
// the normal Offer button, and one you can't afford stays as typed with a warning (never sent).
// Spec VA6: in games with deals the window carries a promise (typed or picked with the promise button) and the
// popups show the promise of the offer on the table. Spec VA6b: a bot's threat at its 7 (before its robber moves)
// opens the same popup with Accept and Decline (auto-decline after RESPOND_MS), and a threat names what it stands on.
import "./trade.css";
import type { GameState } from "./api";
import { type DealPromise, cap, nextPromise, promiseText } from "./deal";
import { PLAYER_COLORS } from "./scene";
import { resIcon, resTag, uiIcon } from "./icons";

const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const ANSWER_MS = 45000; // time to type an answer to a bot's question, or to read its reason
export const RESPOND_MS = Number(new URLSearchParams(location.search).get("respond_ms")) || 15000;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

export const cardsText = (c: Record<string, number>) =>
  RES.filter((r) => c[r]).map((r) => `<span class="rq">${c[r]}${resTag(r)}</span>`).join(" + "); // HTML

/** More than one card of a kind shows the edges of the cards stacked behind it (two at most). */
export const stackClass = (n: number) => (n >= 3 ? " stack3" : n === 2 ? " stack2" : "");

/** A resource card with an optional count. */
export const resCard = (r: string, n: number, attrs: string, label: string) =>
  `<button class="rcard res-${r}${stackClass(n)}" ${attrs} aria-label="${label}" title="${label}"><span class="rico" aria-hidden="true">${resIcon(r)}</span>${n ? `<b>${n}</b>` : ""}</button>`;

export interface TradeHost {
  send(body: Record<string, unknown>): Promise<void>;
  bank(plan: { give: string; get: string }[]): Promise<void>;
  refresh(): void;
  pname(color: string): string;
  busy(): boolean;
}

export class TradeUI {
  root: HTMLElement;
  building = false; // the trade window is open
  give: Record<string, number> = {};
  get: Record<string, number> = {};
  to: string | null = null; // VA5: the player a typed offer names (null: everyone)
  promise: DealPromise | null = null; // VA6: the deal's promise (null: a plain trade)
  private draft = false; // VA5: the window holds a typed offer as typed (not clamped to your hand until you edit it)
  private entered = false;
  private s: GameState | null = null;
  private timer = 0;
  private timerKey = "";
  private html = "";
  private kind = "";

  constructor(private host: TradeHost) {
    this.root = document.createElement("div");
    this.root.id = "trade-root";
    document.body.appendChild(this.root);
    this.root.addEventListener("click", (e) => {
      const b = (e.target as HTMLElement).closest("button") as HTMLButtonElement | null;
      if (b) this.handle(b);
    });
    this.reset();
  }

  private reset() {
    this.give = Object.fromEntries(RES.map((r) => [r, 0]));
    this.get = Object.fromEntries(RES.map((r) => [r, 0]));
    this.to = null;
    this.promise = null;
    this.draft = false;
    this.entered = false;
  }

  /** VA5: open the window with an offer typed in the chat (nothing is sent). False if the window can't open now. */
  prefill(give: Record<string, number>, get: Record<string, number>, to: string | null, promise: DealPromise | null = null): boolean {
    if (!this.canOpen(this.s)) return false;
    this.reset();
    for (const r of RES) { this.give[r] = Math.min(9, give[r] ?? 0); this.get[r] = this.give[r] ? 0 : Math.min(9, get[r] ?? 0); }
    this.to = to;
    this.promise = promise && (this.s as { deals?: unknown } | null)?.deals ? promise : null;
    this.draft = true;
    this.building = true;
    this.host.refresh();
    return true;
  }

  /** Cards the offer gives that you don't hold (a typed offer you can't afford). */
  private short(s: GameState): string[] {
    const h = this.hand(s);
    return RES.filter((r) => this.give[r] > (h[r] ?? 0)).map((r) => `<span class="rq">${this.give[r] - (h[r] ?? 0)}${resTag(r)}</span>`);
  }

  /** Your turn, no offer in flight, and the players or the bank will trade with you. */
  canOpen(s: GameState | null): boolean {
    return !!s && s.awaiting === "human" && !s.trade && (s.can_offer || s.legal.some((a) => a.group === "trade"));
  }

  /** Closes the window once trading stops being possible and clamps the offer to your hand. */
  sync(s: GameState | null): boolean {
    this.s = s;
    if (this.building && !this.canOpen(s)) this.building = false;
    if (this.building && s && !this.draft) { const h = this.hand(s); for (const r of RES) this.give[r] = Math.min(this.give[r], h[r] ?? 0); }
    return this.building;
  }

  open() { if (!this.canOpen(this.s)) return; this.reset(); this.building = true; this.host.refresh(); }
  close() { this.building = false; this.host.refresh(); }

  /** One of your cards was clicked: open the window if needed and offer one more of it. */
  addGive(r: string) {
    if (!this.s || (!this.building && !this.canOpen(this.s))) return;
    if (!this.building) { this.reset(); this.building = true; }
    this.draft = false;
    if (this.give[r] < (this.hand(this.s)[r] ?? 0)) { this.give[r]++; this.get[r] = 0; }
    this.host.refresh();
  }

  /** True while an incoming offer waits for the human (the action bar is empty then). */
  incomingOpen(s: GameState | null = this.s) {
    if (s && s.threat && s.awaiting === "human") return true; // VA6b: a threat at a bot's 7 waits for your answer
    return !!s && !!s.trade && s.awaiting === "human" && s.trade.offerer !== s.human && s.trade.stage === "responding";
  }

  render(s: GameState | null) {
    this.s = s;
    let html = "", kind = "";
    if (s && this.incomingOpen(s)) { html = s.threat ? this.threat(s) : this.incoming(s); kind = s.threat ? "threat" : "incoming"; }
    else if (s && s.trade && s.trade.offerer === s.human) { html = this.status(s); kind = "status"; }
    if (kind && kind === this.kind) html = html.replace('class="trade-box', 'class="trade-box steady'); // animate only on entry
    if (html !== this.html) this.root.innerHTML = this.html = html; // identical: keep the DOM (and the countdown)
    this.kind = kind;
    this.arm(s);
  }

  private hand(s: GameState) { return s.players.find((p) => p.is_human)?.hand || {}; }

  /** Lowest bank/port rate for giving r right now (Infinity if you can't). */
  private rate(s: GameState, r: string) {
    return Math.min(...s.legal.filter((a) => a.group === "trade" && a.target?.give === r).map((a) => a.target!.n!));
  }

  /** The offer as a list of bank trades (each: rate x give for 1 get), or null if the bank can't do it. */
  bankPlan(s: GameState): { give: string; get: string }[] | null {
    if (this.short(s).length) return null; // a typed offer you can't afford is never traded, with the bank either
    const units: string[] = [];
    for (const r of RES) {
      if (!this.give[r]) continue;
      const n = this.rate(s, r);
      if (!isFinite(n) || this.give[r] % n) return null;
      for (let i = 0; i < this.give[r] / n; i++) units.push(r);
    }
    const wants = RES.flatMap((r) => Array<string>(this.get[r]).fill(r));
    if (!units.length || units.length !== wants.length || RES.some((r) => this.get[r] > (s.bank[r] ?? 0))) return null;
    return units.map((g, i) => ({ give: g, get: wants[i] }));
  }

  /** Bank row (click to ask for a card) and the offer: players ▼ what you get, you ▲ what you give. */
  panels(s: GameState): string {
    const line = (side: "get" | "give") => {
      const o = side === "get" ? this.get : this.give;
      const cards = RES.filter((r) => o[r]).map((r) => resCard(r, o[r], `data-t="${side}-minus" data-r="${r}" data-testid="offer-${side}-${r}"`,
        `${side === "get" ? "Asking for" : "Offering"} ${o[r]} ${r}, click to remove one`)).join("");
      return cards || `<span class="muted">${side === "get" ? "Click a card above to ask for it" : "Click your cards below to offer them"}</span>`;
    };
    const enter = this.entered ? "" : " enter"; // the open animation plays once, not on every re-render
    this.entered = true;
    const short = this.short(s);
    const note = (this.to ? `<div class="tw-note" data-testid="trade-to">Offer to ${esc(this.host.pname(this.to))}</div>` : "")
      + (short.length ? `<div class="tw-note warn" data-testid="trade-warning">You don't have ${short.join(" + ")} for this offer</div>` : "")
      + this.dealRow(s);
    return `<div class="tw${enter}" data-testid="trade-window">
      <div class="dpanel tw-bankrow">${RES.map((r) => resCard(r, 0, `data-t="want" data-r="${r}" data-testid="want-${r}" ${this.get[r] >= 9 ? "disabled" : ""}`,
        `Ask for 1 ${r} (bank has ${s.bank[r] ?? 0})`)).join("")}
        <button class="rcard dev" disabled aria-label="Development cards can't be traded" title="Development cards can't be traded"><span aria-hidden="true">?</span></button>
        <span class="tw-bankico" aria-hidden="true" title="Bank">${uiIcon("bank", 24)}</span></div>
      <div class="dpanel tw-offer">
        <div class="tw-line" role="group" aria-label="You get"><span class="tw-who" aria-hidden="true">${uiIcon("players", 20)}</span><span class="tw-arrow in" aria-hidden="true">▼</span>${line("get")}</div>
        <div class="tw-line" role="group" aria-label="You give"><span class="tw-who me" style="--pc:${PLAYER_COLORS[s.human] || "#fff"}" aria-hidden="true"></span><span class="tw-arrow out" aria-hidden="true">▲</span>${line("give")}</div>
      </div>${note}</div>`;
  }

  /** VA6: the deal's promise (games with deals only), with a button to pick another one or none. */
  private dealRow(s: GameState): string {
    if (!(s as { deals?: unknown }).deals) return "";
    const name = (c: string) => c.charAt(0) + c.slice(1).toLowerCase();
    const text = this.promise ? `${uiIcon("deal")} ${esc(promiseText(this.promise, this.to, name))}` : "No promise: a plain trade";
    return `<div class="tw-deal${this.promise ? "" : " none"}" data-testid="trade-promise"><span>${text}</span>
      <button data-t="promise" data-testid="promise-cycle" title="Attach a promise to this trade">${this.promise ? "Change" : "Add promise"}</button></div>`;
  }

  /** Right-hand column while trading: bank, players (each ticked when that trade is possible), close. */
  column(s: GameState): string {
    const sum = (o: Record<string, number>) => RES.reduce((a, r) => a + o[r], 0);
    const bankOk = !!this.bankPlan(s);
    const playersOk = s.can_offer && sum(this.give) > 0 && sum(this.get) > 0 && !this.short(s).length;
    const who = (this.promise ? "Offer deal" : "Offer") + (this.to ? ` to ${esc(this.host.pname(this.to))}` : " to all players");
    const rates = RES.filter((r) => isFinite(this.rate(s, r))).map((r) => `${this.rate(s, r)} ${r}`).join(", ");
    const bankTip = rates ? `Trade with the bank: ${rates} for 1 card` : "Trade with the bank: needs 4 of a kind (3 or 2 at your ports)";
    const ok = `<i class="ok" aria-hidden="true">✓</i>`;
    return `<div class="dash-side tw-col">
      <button class="tw-btn" data-t="bank" data-testid="trade-bank" ${bankOk ? "" : "disabled"} aria-label="Trade with the bank" title="${esc(bankTip)}">${uiIcon("bank", 34)}${bankOk ? ok : ""}</button>
      <button class="tw-btn" data-t="players" data-testid="trade-players" ${playersOk ? "" : "disabled"} aria-label="${who}" title="${s.can_offer ? who : "Players only trade after you roll"}">${uiIcon("players", 34)}${playersOk ? ok : ""}</button>
      <button class="tw-btn close" data-t="close" data-testid="trade-close" aria-label="Close trade" title="Close (Esc)">✕</button></div>`;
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
      : `<span class="muted" data-testid="offer-wait">${s.question ? `${esc(this.host.pname(s.question.bot))} asked you something: answer in chat` : "Waiting for answers…"}</span>`;
    return `<div class="trade-box" data-testid="offer-status"><h3>Your offer: ${cardsText(t.give)} for ${cardsText(t.get)}${
      t.to ? ` <span class="muted">to ${esc(this.host.pname(t.to))}</span>` : ""}</h3>${this.promiseLine(t)}
      <ul class="resps">${rows}</ul><div class="trade-actions">${actions}</div></div>`;
  }

  private incoming(s: GameState) {
    const t = s.trade!;
    return `<div class="trade-box incoming" data-testid="trade-offer"><h3>${esc(this.host.pname(t.offerer))} offers you a trade</h3>
      <div class="deal"><div>You get <b>${cardsText(t.give)}</b></div><div>You give <b>${cardsText(t.get)}</b></div></div>${this.promiseLine(t)}
      <div class="countdown"><i style="animation-duration:${this.chatted(s) ? ANSWER_MS : RESPOND_MS}ms"></i></div>
      ${t.can_accept ? "" : `<div class="cant" data-testid="cant-pay">You don't have the cards it asks for, so you can only decline.</div>`}
      <div class="trade-actions"><button data-t="decline" class="ghost" data-testid="offer-decline">Decline</button>
      <button data-t="accept" class="primary" data-testid="offer-accept" ${t.can_accept ? "" : "disabled"}>Accept</button></div></div>`;
  }

  /** VA6b: a bot's threat at its 7: its terms, its promise, and what happens if you decline. */
  private threat(s: GameState) {
    const t = s.threat!;
    return `<div class="trade-box incoming" data-testid="threat-offer"><h3>${esc(this.host.pname(t.offerer))} rolled a 7</h3>
      <div class="deal"><div>You get <b>${cardsText(t.give)}</b></div><div>You give <b>${cardsText(t.get)}</b></div></div>
      <div class="deal-promise" data-testid="threat-promise">${uiIcon("deal")} ${esc(cap(t.text))}</div>
      <div class="deal-or" data-testid="threat-or">${esc(cap(t.or))}</div>
      <div class="countdown"><i style="animation-duration:${RESPOND_MS}ms"></i></div>
      ${t.can_accept ? "" : `<div class="cant" data-testid="cant-pay">You don't have the cards it asks for, so you can only decline.</div>`}
      <div class="trade-actions"><button data-t="decline" class="ghost" data-testid="threat-decline">Decline</button>
      <button data-t="accept" class="primary" data-testid="threat-accept" ${t.can_accept ? "" : "disabled"}>Accept</button></div></div>`;
  }

  /** VA6: the promise of the offer on the table, in the server's words ("red won't rob you for 2 turns"); VA6b: and
   * what the threat stands on ("or red plays a knight on you right away"). */
  private promiseLine(t: NonNullable<GameState["trade"]>): string {
    if (!t.promise) return "";
    const or = t.promise.or ? `<div class="deal-or" data-testid="offer-or">${esc(cap(t.promise.or))}</div>` : "";
    return `<div class="deal-promise" data-testid="offer-promise">${uiIcon("deal")} ${esc(cap(t.promise.text))}</div>${or}`;
  }

  /** You have said something in chat since this offer appeared. */
  private chatted(s: GameState) { return !!(s as GameState & { chat?: { kind: string; n: number }[] }).chat?.some((l) => l.kind === "human" && l.n === s.version); }

  /** Auto-decline an incoming offer after RESPOND_MS (one timer per game version). */
  private arm(s: GameState | null) {
    // a bot's question gets a longer timer; so does an incoming offer once you have chatted about it
    const asked = !!s?.question;
    const chatted = !!s && this.incomingOpen(s) && this.chatted(s);
    const key = s && (asked || this.incomingOpen(s)) ? `${s.id}:${s.version}${chatted ? ":chat" : ""}` : "";
    if (key === this.timerKey) return;
    clearTimeout(this.timer);
    this.timerKey = key;
    if (key) this.timer = window.setTimeout(() => { if (this.timerKey === key && !this.host.busy()) void this.host.send({ kind: "reject" }); }, asked || chatted ? ANSWER_MS : RESPOND_MS);
  }

  /** Clicks from the trade window (dashboard) and from #trade-root (answers, incoming offers). */
  handle(b: HTMLButtonElement) {
    if (b.disabled || this.host.busy()) return;
    const r = b.dataset.r!;
    const bump = (mine: Record<string, number>, other: Record<string, number>, d: number) => {
      this.draft = false; // edited: the usual clamping to your hand applies again
      mine[r] = Math.max(0, Math.min(9, mine[r] + d));
      if (mine[r]) other[r] = 0; // a resource is either given or asked for
      this.host.refresh();
    };
    switch (b.dataset.t) {
      case "want": bump(this.get, this.give, 1); break;
      case "get-minus": bump(this.get, this.give, -1); break;
      case "give-minus": bump(this.give, this.get, -1); break;
      case "close": this.close(); break;
      case "bank": {
        const plan = this.s && this.bankPlan(this.s);
        if (plan) { this.building = false; void this.host.bank(plan); }
        break;
      }
      case "promise": this.promise = nextPromise(this.promise); this.host.refresh(); break;
      case "players": {
        const body = { kind: "offer", give: { ...this.give }, get: { ...this.get }, to: this.to, ...(this.promise ? { promise: { ...this.promise } } : {}) };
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
