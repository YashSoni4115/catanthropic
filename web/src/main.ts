import "./style.css";
import { api, ApiError, turnOwner, type GameState, type Legal } from "./api";
import { HoloScene, PLAYER_COLORS, type MarkerSpec } from "./scene";
import { TradeUI, cardsText, resCard, stackClass } from "./trade";
import { resIcon, resTag, devIcon, uiIcon } from "./icons";
import { VoiceUI } from "./voice";
import type { DealPromise } from "./deal";
import { DevPick, pickOptions, type PickKind } from "./devpick";
import { initMobile, PHONE } from "./mobile";
import { edgeWhere, nodeWhere, tileWhere } from "./where";

const params = new URLSearchParams(location.search);
const FAST = params.has("fast");
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches; // the OS asks for less motion: no flights, pops or flashes (the board still updates)
const TEST_SEED = params.get("seed") ? Number(params.get("seed")) : undefined;
// UI games face only our best model, L2 (checkpoints/ppo_FINAL.pt); ?opp= is a test hook for faster bots.
const OPP = params.get("opp") || "L2";
const INTRO = !params.has("still") && !FAST && !matchMedia("(prefers-reduced-motion: reduce)").matches;
// pause before each AI step: slow enough to follow every bot move (and your own auto-moves)
const AI_DELAY = FAST ? 15 : 1200;
const FORCED_DELAY = FAST ? 10 : 500;
const TRADE_DELAY = FAST ? 10 : 700;
// roll / steal effect durations (colonist-style: the game pauses for the show)
const FX_ROLL = FAST ? 60 : 1500;
const FX_STEAL = FAST ? 60 : 1700;
const FX_MONO = FAST ? 60 : 3000;
const RES_COLORS: Record<string, string> = { wood: "#3dffa2", brick: "#ff5a4a", sheep: "#a6ff6b", wheat: "#ffd84d", ore: "#9fd8ff" };
const RES = ["wood", "brick", "sheep", "wheat", "ore"];
const DEV_NAME: Record<string, string> = {
  KNIGHT: "Knight", YEAR_OF_PLENTY: "Year of plenty", MONOPOLY: "Monopoly", ROAD_BUILDING: "Road building", VICTORY_POINT: "Victory point",
};
// Spec UX1: a development card in your hand is played by clicking it; Year of plenty and Monopoly open a picker, the others play at once
const DEV_PLAYS: { type: string; card: string; id: string; pick?: PickKind }[] = [
  { type: "PLAY_KNIGHT_CARD", card: "KNIGHT", id: "knight" },
  { type: "PLAY_ROAD_BUILDING", card: "ROAD_BUILDING", id: "road" },
  { type: "PLAY_YEAR_OF_PLENTY", card: "YEAR_OF_PLENTY", id: "yop", pick: "yop" },
  { type: "PLAY_MONOPOLY", card: "MONOPOLY", id: "mono", pick: "monopoly" },
];
// screen corners, clockwise from yours (bottom right): the turn glow travels round the table
const CORNERS = ["br", "bl", "tl", "tr"];
const LS_KEY = "catanthropic.game";
// 3x3 pip grids for die faces 1..6 (index 0 unused)
const PIPS: number[][] = [[], [0,0,0,0,1,0,0,0,0], [1,0,0,0,0,0,0,0,1], [1,0,0,0,1,0,0,0,1], [1,0,1,0,0,0,1,0,1], [1,0,1,0,1,0,1,0,1], [1,0,1,1,0,1,1,0,1]];

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
/** What went wrong, in words a player can act on (the server's own sentences when they are already readable). */
function friendly(e: unknown): string {
  if (!(e instanceof ApiError)) return "Can't reach the game server. Check your connection; your game is saved and will be here when it's back.";
  if (e.message === "stale version") return "The game had already moved on, so the board was refreshed. Try again.";
  if (e.status === 404) return "That game no longer exists on the server. Start a new game.";
  if (e.status === 429) return "Slow down a little: one message per second.";
  return e.message;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

interface MenuItem { label: string; testid?: string; disabled?: boolean; onSelect: () => void }

class App {
  state: GameState | null = null;
  busy = false; // a request is in flight: every control is locked
  aiLoop = 0; // token of the running AI loop (0 = none)
  popAnchor: HTMLElement | null = null;
  scene: HoloScene;
  modalOpen: "setup" | "over" | null = null;
  setupDismissable = false;
  trade: TradeUI;
  voice = new VoiceUI({ gameId: () => this.state?.id ?? null,
    chatted: (s) => { // haggling: take the new state when your line settled a trade, or a trade popup is up
      if (this.state && s.id === this.state.id && s.version >= this.state.version && (s.version > this.state.version || s.trade)) this.setState(s);
    },
    prefillOffer: (d) => this.trade.prefill(d.give, d.get, d.to,
    (d as { promise?: DealPromise | null }).promise ?? null) }); // VA6: a typed deal brings its promise

  constructor() {
    this.trade = new TradeUI({
      send: (b) => this.tradeSend(b), bank: (p) => this.bankTrade(p), refresh: () => this.render(),
      pname: (c) => this.pname(c), busy: () => this.busy || this.modalOpen !== null,
    });
    this.scene = new HoloScene($("stage"), {
      onPick: (key, x, y) => this.onPick(key, x, y),
      onHover: (label, x, y) => this.tooltip(label, x, y),
    }, { drift: !params.has("still"), intro: INTRO });
    if (INTRO) this.bootIntro();
    // All listeners are registered once here (delegation), never per render.
    $("actionbar").addEventListener("click", (e) => this.onBarClick(e));
    $("panel").addEventListener("click", (e) => this.onBarClick(e));
    $("popover").addEventListener("click", (e) => this.onBarClick(e));
    $("modal-root").addEventListener("click", (e) => this.onModalClick(e));
    document.addEventListener("pointerdown", (e) => this.onOutside(e), true);
    document.addEventListener("keydown", (e) => this.onKey(e));
    window.addEventListener("resize", () => { this.closePopover(); this.tooltip(null, 0, 0); });
    PHONE.addEventListener("change", () => this.render()); // the two layouts draw the players in different places
    window.addEventListener("blur", () => this.tooltip(null, 0, 0));
    (window as unknown as { __catan: unknown }).__catan = {
      app: this,
      project: (key: string) => this.scene.project(key),
      markers: () => this.markerSpecs().map((m) => m.key),
      where: (kind: "node" | "edge" | "tile", id: number | string) => this.where(kind, id),
    };
  }

  /** Hologram boot on page open: CSS reveals the HUD while the scene scans in. Any key or click skips it. */
  bootIntro() {
    document.body.classList.add("booting");
    const end = (skipped: boolean) => {
      document.body.classList.remove("booting");
      window.removeEventListener("pointerdown", skip, true);
      window.removeEventListener("keydown", skip, true);
      clearTimeout(timer);
      if (skipped) this.scene.skipIntro();
    };
    const skip = () => end(true);
    const timer = window.setTimeout(() => end(false), 1900);
    window.addEventListener("pointerdown", skip, true);
    window.addEventListener("keydown", skip, true);
  }

  async boot() {
    const id = location.hash.match(/g=([0-9a-f]+)/)?.[1] || localStorage.getItem(LS_KEY);
    if (id) {
      try { this.setState(await api.get(id)); return; } catch { localStorage.removeItem(LS_KEY); }
    }
    this.openSetup(false);
  }

  // ------------------------------------------------------------------ state
  setState(s: GameState) {
    const prev = this.state;
    const newGame = prev?.id !== s.id;
    this.state = s;
    if (newGame) this.spots.clear();
    this.noteBuild(s);
    localStorage.setItem(LS_KEY, s.id);
    if (location.hash !== `#g=${s.id}`) history.replaceState(null, "", `${location.pathname}${location.search}#g=${s.id}`);
    // `last` stays the same action while trade or threat steps bump the version, so play an action's effects only once
    const fxKey = `${s.id}|${s.turn}|${s.last?.n ?? s.log.at(-1)?.n}|${JSON.stringify(s.last)}`; // last.n: a threat step adds log lines, not an action
    const fresh = fxKey !== this.fxKey;
    this.fxKey = fxKey;
    const effects = !newGame && !!prev && fresh && s.version > prev.version && !!s.last;
    // a roll that pays out: keep showing the cards from before it until the dice have landed and the cards flown in
    clearTimeout(this.holdTimer);
    this.held = null;
    const paid = effects && s.last!.type === "ROLL" ? Object.values(s.last!.gains || {}).flatMap((g) => Object.values(g)).reduce((a, n) => a + n, 0) : 0;
    if (paid) {
      this.held = prev;
      const landed = FAST ? 60 : 650 + 750 + (paid - 1) * 70; // dice settle, then the last card's flight (see playEffects)
      this.holdTimer = window.setTimeout(() => this.release(), landed);
      this.fxUntil = performance.now() + landed; // the next bot move waits for it too
    }
    this.closePopover();
    this.tooltip(null, 0, 0);
    this.scene.setBoard(s.id, s.board);
    this.scene.update(s);
    this.render();
    this.voice.update(s);
    if (effects) this.playEffects(s, prev!);
    if (s.awaiting === "ai") void this.runAI();
    if (s.done) this.openOver();
  }

  /** The dice are done: show the new hand. A card you didn't hold yet slides from where it flew to into its place. */
  private release() {
    const s = this.state!, gains = s.last?.gains?.[s.human] || {};
    const fresh = Object.keys(gains).filter((r) => !document.querySelector(`[data-testid=hand-${r}]`));
    this.held = null;
    this.render();
    const spot = this.newCardSpot();
    for (const r of fresh) {
      const el = document.querySelector<HTMLElement>(`[data-testid=hand-${r}]`);
      if (!el || !spot) continue;
      const b = el.getBoundingClientRect();
      el.animate([{ transform: `translate(${spot.x - b.left - b.width / 2}px, ${spot.y - b.top - b.height / 2}px) scale(.65)` }, { transform: "none" }],
        { duration: FAST ? 40 : 420, easing: "cubic-bezier(.3,.7,.3,1)" });
    }
  }

  /** Where a card new to your hand flies first: just left of the Roll button (on a phone, where the buttons sit under
   * the hand, the hand's right end). */
  private newCardSpot(): { x: number; y: number } | null {
    const hand = document.querySelector("[data-testid=hand]")?.getBoundingClientRect();
    if (!hand) return null;
    const roll = document.querySelector("[data-testid=btn-roll]")?.getBoundingClientRect();
    const beside = roll && roll.top < hand.bottom && roll.bottom > hand.top;
    return { x: (beside ? roll.left : hand.right) - 32, y: hand.top + hand.height / 2 };
  }

  // ------------------------------------------------------------------ roll / steal effects
  fxUntil = 0;
  private fxKey = "";
  private held: GameState | null = null; // the state before a roll, shown while its dice are still in the air
  private holdTimer = 0;
  fxRoot(): HTMLElement {
    let r = document.getElementById("fx-root");
    if (!r) { r = document.createElement("div"); r.id = "fx-root"; document.body.appendChild(r); }
    return r;
  }

  playEffects(s: GameState, prev?: GameState) {
    const last = s.last!;
    this.playMarks(s, prev, last);
    if (last.type === "ROLL" && last.dice) {
      this.fxUntil = Math.max(this.fxUntil, performance.now() + FX_ROLL);
      this.showDice(last.dice, last.color);
      const sum = last.dice[0] + last.dice[1];
      window.setTimeout(() => {
        if (sum !== 7) this.scene.flashTiles(sum, s.robber);
        let k = 0;
        for (const [c, g] of Object.entries(last.gains || {}))
          for (const [r, n] of Object.entries(g))
            for (let i = 0; i < n; i++) {
              const fresh = c === s.human && !document.querySelector(`[data-testid=hand-${r}]`);
              this.flyCard(resIcon(r, 24), null, fresh ? this.newCardSpot() : this.playerAnchor(c, r), k++ * 70, `res-${r}`);
            }
      }, FAST ? 0 : 650);
    } else if (last.type === "PLAY_MONOPOLY" && last.monopoly) {
      this.playMonopoly(s, prev, last.color, last.monopoly.res, last.monopoly.total);
    } else if (last.trade) {
      const t = last.trade;
      this.fxUntil = performance.now() + FX_STEAL;
      let k = 0;
      for (const [r, n] of Object.entries(t.give))
        for (let i = 0; i < n; i++) this.flyCard(resIcon(r, 24), this.playerAnchor(t.offerer, r), this.playerAnchor(t.partner, r), k++ * 90, `res-${r}`);
      for (const [r, n] of Object.entries(t.get))
        for (let i = 0; i < n; i++) this.flyCard(resIcon(r, 24), this.playerAnchor(t.partner, r), this.playerAnchor(t.offerer, r), k++ * 90, `res-${r}`);
      const mine = s.human === t.offerer || s.human === t.partner;
      this.banner2(`${esc(this.pname(t.offerer))} traded ${cardsText(t.give)} for ${cardsText(t.get)} with ${esc(this.pname(t.partner))}`, mine ? "good" : "", FX_STEAL);
    } else if (last.steal) {
      const st = last.steal;
      this.fxUntil = performance.now() + FX_STEAL;
      this.flyCard(st.card ? resIcon(st.card, 28) : "?", this.playerAnchor(st.victim, st.card), this.playerAnchor(st.thief, st.card), 250, st.card ? `res-${st.card}` : "back", true);
      const txt = `${esc(this.pname(st.thief))} stole ${st.card ? `${resTag(st.card, 26)} ${st.card}` : "a card"} from ${esc(this.pname(st.victim))}`;
      this.banner2(txt, st.victim === s.human ? "bad" : st.thief === s.human ? "good" : "", FX_STEAL);
    }
  }

  /** Small, quiet cues for the moves people miss: a chip near the top says who built or bought what, the player's row flashes in
   *  their colour, a bought card flies from the deck, and a new Longest road or Largest army gets a longer gold or red chip and a
   *  popping badge. Nothing here blocks the next bot move (no fxUntil). */
  playMarks(s: GameState, prev: GameState | undefined, last: NonNullable<GameState["last"]>) {
    const who = esc(this.pname(last.color));
    const flash = (color: string, ms = 1400) => {
      if (REDUCED) return;
      const row = this.playerAnchor(color, null);
      row?.animate([{ background: `${PLAYER_COLORS[color] || "#25e6ff"}66` }, { background: "transparent" }], { duration: FAST ? 40 : ms });
    };
    const KIND: Record<string, [string, string]> = {
      BUILD_SETTLEMENT: ["build", "built a settlement"], BUILD_CITY: ["build", "upgraded to a city"], BUILD_ROAD: ["route", "built a road"],
      BUY_DEVELOPMENT_CARD: ["devcard", "bought a development card"],
    };
    const k = KIND[last.type];
    if (k) {
      this.chip(`${uiIcon(k[0], 16)}<b>${who}</b> ${k[1]}`, last.color, "");
      flash(last.color);
      if (last.type === "BUY_DEVELOPMENT_CARD" && !REDUCED) {
        const row = this.playerAnchor(last.color, null);
        const deck = document.querySelector<HTMLElement>("[data-testid=bank-dev]");
        this.flyCard(uiIcon("devcard", 22), deck, row, 0, "dev");
        row?.querySelectorAll<HTMLElement>(".st")[1]?.animate([{ transform: "scale(1.5)", color: "#fff" }, { transform: "scale(1)" }], { duration: FAST ? 40 : 700, delay: FAST ? 0 : 600 });
      }
    }
    if (!prev) return;
    for (const p of s.players) {
      const q = prev.players.find((x) => x.color === p.color);
      if (!q) continue;
      for (const [key, name, icon, cls, count] of [
        ["longest_road", "Longest road", "route", "road", `${p.road_length}`], ["largest_army", "Largest army", "army", "army", `${p.knights} knights`],
      ] as const) {
        if (!p[key] || q[key]) continue;
        const from = prev.players.find((x) => x[key] && x.color !== p.color);
        this.chip(`${uiIcon(icon, 18)}<b>${esc(this.pname(p.color))}</b> ${from ? "takes" : "gets"} ${name} (${count})${from ? ` from ${esc(this.pname(from.color))}` : ""} <span class="vp2">+2 VP</span>`, p.color, `award ${cls}`, FAST ? 80 : 4200);
        flash(p.color, 2400);
        document.querySelector<HTMLElement>(`[data-testid=player-${p.color}] .badge.${cls}`)?.classList.add("gain");
      }
    }
  }

  /** A small notice stacked near the top of the board; the newest three stay. */
  chip(html: string, color: string, cls: string, ms = FAST ? 60 : 2600) {
    const root = this.fxRoot();
    let box = root.querySelector<HTMLElement>(".fx-chips");
    if (!box) { box = document.createElement("div"); box.className = "fx-chips"; root.appendChild(box); }
    const el = document.createElement("div");
    el.className = `fx-chip ${cls}`;
    el.dataset.testid = "fx-chip";
    el.style.setProperty("--pc", PLAYER_COLORS[color] || "#25e6ff");
    el.innerHTML = html;
    box.appendChild(el);
    while (box.children.length > 3) box.firstElementChild?.remove();
    window.setTimeout(() => el.classList.add("out"), Math.max(0, ms - 300));
    window.setTimeout(() => el.remove(), ms);
  }

  /** Monopoly, made loud: the resource blazes in the middle, every victim's cards stream to the player who played it,
   *  and each victim's row shows what it lost. Who lost how many comes from the public card counts before and after. */
  playMonopoly(s: GameState, prev: GameState | undefined, thief: string, res: string, total: number) {
    const dur = FAST ? 60 : FX_MONO;
    this.fxUntil = performance.now() + dur;
    const col = RES_COLORS[res] || "#b04dff";
    const others = s.players.filter((p) => p.color !== thief);
    let lost = others.map((p) => ({ color: p.color, n: Math.max(0, (prev?.players.find((q) => q.color === p.color)?.cards ?? p.cards) - p.cards) }));
    if (lost.reduce((a, v) => a + v.n, 0) !== total) { // states skipped: spread the known total instead
      const each = Math.floor(total / Math.max(1, others.length));
      lost = others.map((p, i) => ({ color: p.color, n: each + (i < total - each * others.length ? 1 : 0) }));
    }
    const root = this.fxRoot();
    const box = document.createElement("div");
    box.className = "fx-mono";
    box.dataset.testid = "fx-monopoly";
    box.style.setProperty("--mc", col);
    box.innerHTML = `<div class="mono-ring"></div><div class="mono-ring r2"></div><div class="mono-ico">${resIcon(res, 84)}</div>
      <div class="mono-title">MONOPOLY</div><div class="mono-sub">${esc(this.pname(thief))} takes every ${esc(res)}: +${total}</div>`;
    root.appendChild(box);
    window.setTimeout(() => box.classList.add("out"), dur - (FAST ? 20 : 450));
    window.setTimeout(() => box.remove(), dur);
    let k = 0;
    const dest = this.playerAnchor(thief, res);
    for (const v of lost) {
      if (v.n <= 0) continue;
      const from = this.playerAnchor(v.color, null);
      for (let i = 0; i < Math.min(v.n, 6); i++) this.flyCard(resIcon(res, 24), from, dest, (FAST ? 0 : 500) + k++ * 130, `res-${res}`);
      if (from) {
        const r = from.getBoundingClientRect();
        const tag = document.createElement("div");
        tag.className = "fx-tag loss";
        tag.dataset.testid = "fx-monopoly-loss";
        tag.textContent = `-${v.n}`;
        tag.style.left = `${r.right - 64}px`; tag.style.top = `${r.top + r.height / 2}px`;
        root.appendChild(tag);
        from.animate([{ background: "rgba(255,59,79,.45)" }, { background: "transparent" }], { duration: FAST ? 40 : 1600, delay: FAST ? 0 : 450 });
        window.setTimeout(() => tag.remove(), dur);
      }
    }
    if (dest) {
      const r = dest.getBoundingClientRect();
      const tag = document.createElement("div");
      tag.className = "fx-tag gain";
      tag.textContent = `+${total}`;
      tag.style.left = `${r.left + r.width / 2}px`; tag.style.top = `${r.top - 6}px`;
      root.appendChild(tag);
      window.setTimeout(() => tag.remove(), dur);
    }
  }

  playerAnchor(color: string, res: string | null): HTMLElement | null {
    if (this.state && color === this.state.human && res)
      return document.querySelector(`[data-testid=hand-${res}]`) ?? document.querySelector("[data-testid=hand]");
    return document.querySelector(`[data-testid=player-${color}]`);
  }

  showDice(d: number[], color: string) {
    const root = this.fxRoot();
    const box = document.createElement("div");
    box.className = "fx-dice" + (d[0] + d[1] === 7 ? " seven" : "");
    box.dataset.testid = "fx-dice";
    box.style.setProperty("--pc", PLAYER_COLORS[color] || "#25e6ff");
    box.innerHTML = `<div class="die3 tumble a"></div><div class="die3 tumble b"></div><div class="fx-sum"></div>`;
    root.appendChild(box);
    const dice = box.querySelectorAll<HTMLElement>(".die3");
    const face = (el: HTMLElement, n: number) => { el.innerHTML = PIPS[n].map((on) => `<i class="${on ? "on" : ""}"></i>`).join(""); };
    let ticks = 0;
    const spin = window.setInterval(() => { dice.forEach((el) => face(el, 1 + Math.floor(Math.random() * 6))); if (++ticks > 9) settle(); }, FAST ? 5 : 60);
    const settle = () => {
      clearInterval(spin);
      dice.forEach((el, i) => { face(el, d[i]); el.classList.remove("tumble"); el.classList.add("land"); });
      const sum = box.querySelector(".fx-sum") as HTMLElement;
      sum.textContent = d[0] + d[1] === 7 ? "7 · ROBBER!" : String(d[0] + d[1]);
      sum.classList.add("show");
    };
    window.setTimeout(() => box.classList.add("out"), FX_ROLL - (FAST ? 20 : 300));
    window.setTimeout(() => { clearInterval(spin); box.remove(); }, FX_ROLL);
  }

  flyCard(icon: string, from: HTMLElement | null, to: HTMLElement | { x: number; y: number } | null, delay: number, cls: string, big = false) {
    const root = this.fxRoot();
    const st = $("stage").getBoundingClientRect();
    const c = (el: HTMLElement | null, fb: { x: number; y: number }) => {
      if (!el) return fb;
      const r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    };
    const a = c(from, { x: st.left + st.width / 2, y: st.top + st.height / 2 });
    const b = to && !(to instanceof HTMLElement) ? to : c(to, { x: innerWidth - 120, y: 120 });
    const card = document.createElement("div");
    card.className = `fx-card ${cls}${big ? " big" : ""}`;
    card.innerHTML = icon;
    card.style.left = `${a.x}px`; card.style.top = `${a.y}px`;
    root.appendChild(card);
    const dx = b.x - a.x, dy = b.y - a.y, dur = FAST || REDUCED ? 40 : big ? 1100 : 750;
    const anim = card.animate([
      { transform: "translate(-50%,-50%) scale(0.3)", opacity: 0 },
      { transform: `translate(-50%,-50%) translate(0px,-40px) scale(${big ? 2.2 : 1.5})`, opacity: 1, offset: 0.3 },
      { transform: `translate(-50%,-50%) translate(${dx}px,${dy}px) scale(0.8)`, opacity: 0.9 },
    ], { duration: dur, delay, easing: "cubic-bezier(.3,.7,.3,1)", fill: "both" });
    anim.onfinish = () => { card.remove(); if (to instanceof HTMLElement) to.animate([{ transform: "scale(1.12)", filter: "brightness(1.8)" }, { transform: "scale(1)", filter: "none" }], { duration: 300 }); };
  }

  banner2(html: string, kind: string, ms: number) {
    const el = document.createElement("div");
    el.className = `fx-banner ${kind}`;
    el.dataset.testid = "fx-banner";
    el.innerHTML = html;
    this.fxRoot().appendChild(el);
    window.setTimeout(() => el.remove(), ms);
  }

  canAct() { return !!this.state && this.state.awaiting === "human" && !this.busy && this.modalOpen === null; }
  legal(group?: string): Legal[] { return (this.state?.legal || []).filter((a) => !group || a.group === group); }

  async submit(index: number) {
    if (!this.canAct() || !this.state) return;
    this.busy = true;
    this.render(); // lock controls synchronously before awaiting
    try {
      const s = await api.act(this.state.id, this.state.version, index);
      this.busy = false;
      this.setState(s);
    } catch (e) {
      this.busy = false;
      await this.recover(e);
    }
  }

  async recover(e: unknown) {
    this.toast(friendly(e));
    if (this.state) {
      try { this.setState(await api.get(this.state.id)); } catch { this.render(); }
    }
  }

  async runAI() {
    if (this.aiLoop) return;
    const token = (this.aiLoop = Math.random() + 1);
    try {
      while (this.aiLoop === token && this.state && this.state.awaiting === "ai") {
        const s0 = this.state;
        const forced = s0.current === s0.human;
        const pace = s0.trade || s0.threat ? TRADE_DELAY : forced ? FORCED_DELAY : AI_DELAY;
        await sleep(Math.max(pace, this.fxUntil - performance.now()));
        if (this.aiLoop !== token || this.state !== s0) break;
        try {
          const s = await api.step(s0.id, s0.version);
          if (this.aiLoop !== token) break;
          this.aiLoop = 0; // let setState restart the loop if needed
          this.setState(s);
          return;
        } catch (e) {
          if (this.aiLoop !== token) break;
          this.aiLoop = 0; // release the loop before recover() so its setState can restart it
          await sleep(300);
          await this.recover(e);
          return;
        }
      }
    } finally {
      if (this.aiLoop === token) {
        this.aiLoop = 0;
        // The state changed under us while we slept (a chat line, a poll): the setState that did it called runAI() while
        // this loop was still running and got nothing. Nobody else will restart it, so do it here.
        if (this.state && this.state.awaiting === "ai") queueMicrotask(() => void this.runAI());
      }
    }
  }

  // ------------------------------------------------------------------ board markers
  markerSpecs(): MarkerSpec[] {
    if (!this.canAct()) return [];
    const out: MarkerSpec[] = [];
    const seen = new Set<string>();
    for (const a of this.legal()) {
      const t = a.target;
      if (!t || !["node", "edge", "tile"].includes(t.kind)) continue;
      const key = `${t.kind}:${t.id}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const n = this.legal().filter((b) => b.target && `${b.target.kind}:${b.target.id}` === key);
      out.push({ key, kind: t.kind as MarkerSpec["kind"], id: t.id!, label: this.markerLabel(a, n.length > 1) });
    }
    return out;
  }

  /** The hexes around a board spot, as HTML ("" if the board doesn't say). */
  where(kind: "node" | "edge" | "tile", id: number | string): string {
    const b = this.state?.board;
    if (!b) return "";
    return kind === "node" ? nodeWhere(b, id) : kind === "edge" ? edgeWhere(b, id) : tileWhere(b, id);
  }

  /** What a glowing spot's tooltip says: by the hexes around it, never by id. HTML. */
  markerLabel(a: Legal, choose: boolean): string {
    const t = a.target!, w = this.where(t.kind as "node" | "edge" | "tile", t.id!);
    if (!w) return esc(a.label);
    if (t.kind === "tile") {
      const steal = choose ? " (choose)" : t.victim ? `, steal from ${esc(this.pname(t.victim))}` : ", no steal";
      return `Robber to ${w}${steal}`;
    }
    return `${t.kind === "edge" ? "Road" : a.group === "city" ? "City" : "Settlement"}: ${w}`;
  }

  /** Where each build in the log happened, by log line number (the server's line says only what was built). */
  private spots = new Map<number, string>();
  private noteBuild(s: GameState) {
    const l = s.last;
    if (!l || l.target === undefined || !/^BUILD_(ROAD|SETTLEMENT|CITY)$/.test(l.type)) return;
    const line = [...s.log].reverse().find((x) => x.color === l.color && /built an? (road|settlement|city)$/.test(x.text));
    if (!line || this.spots.has(line.n)) return;
    const w = this.where(l.type === "BUILD_ROAD" ? "edge" : "node", l.target);
    if (w) this.spots.set(line.n, w);
  }

  /** A log line as HTML: builds say what they sit next to, and a robber move names the hex instead of its id. */
  logText(s: GameState, l: GameState["log"][number]): string {
    const spot = this.spots.get(l.n);
    return esc(l.text).replace(/\btile (\d+)/, (m, id) => tileWhere(s.board, id) || m) + (spot ? ` <span class="nextto">next to</span>${spot}` : "");
  }

  swallowPick = false;

  onPick(key: string, x: number, y: number) {
    if (this.swallowPick) { this.swallowPick = false; return; }
    if (!this.canAct()) return;
    const opts = this.legal().filter((a) => a.target && `${a.target.kind}:${a.target.id}` === key);
    if (opts.length === 1) { void this.submit(opts[0].index); return; }
    if (opts.length > 1) {
      this.openPopover({ x, y }, "Robber: steal from", opts.map((a) => ({
        label: a.target?.victim ? `Steal from ${this.pname(a.target.victim)}` : "Don't steal",
        testid: `victim-${a.target?.victim || "none"}`,
        onSelect: () => void this.submit(a.index),
      })), null);
    }
  }

  // ------------------------------------------------------------------ popovers / tooltip
  openPopover(at: { x: number; y: number } | HTMLElement, title: string, items: MenuItem[], anchor: HTMLElement | null) {
    this.closePopover();
    this.tooltip(null, 0, 0);
    const pop = $("popover");
    pop.innerHTML = `<div class="pop-title">${esc(title)}</div>` + items.map((it, i) =>
      `<button class="pop-item" data-pop="${i}" ${it.testid ? `data-testid="${esc(it.testid)}"` : ""} ${it.disabled ? "disabled" : ""}>${esc(it.label)}</button>`).join("");
    pop.hidden = false;
    this.popItems = items;
    this.popAnchor = anchor;
    anchor?.classList.add("open");
    anchor?.setAttribute("aria-expanded", "true");
    this.placePopover(at);
    (pop.querySelector("button:not([disabled])") as HTMLButtonElement | null)?.focus({ preventScroll: true });
  }
  popItems: MenuItem[] = [];

  /** Puts the popover above an anchor element (or just below a point), inside the window. */
  placePopover(at: { x: number; y: number } | HTMLElement) {
    const pop = $("popover");
    const r = at instanceof HTMLElement ? at.getBoundingClientRect() : { left: at.x, top: at.y, width: 0, height: 0 };
    const pr = pop.getBoundingClientRect();
    let left = r.left + r.width / 2 - pr.width / 2;
    let top = at instanceof HTMLElement ? r.top - pr.height - 10 : r.top + 12;
    left = Math.max(8, Math.min(left, innerWidth - pr.width - 8));
    if (top + pr.height > innerHeight - 8) top = innerHeight - pr.height - 8;
    top = Math.max(8, top);
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  closePopover() {
    const pop = $("popover");
    if (pop.hidden && !this.popAnchor) return;
    const hadFocus = pop.contains(document.activeElement);
    pop.hidden = true;
    pop.innerHTML = "";
    this.popItems = [];
    this.pick = null;
    this.popAnchor?.classList.remove("open");
    this.popAnchor?.setAttribute("aria-expanded", "false");
    if (hadFocus) this.popAnchor?.focus({ preventScroll: true }); // keyboard users land back on the menu's button
    this.popAnchor = null;
  }

  // ------------------------------------------------------------------ dev card pickers (Spec UX1)
  pick: DevPick | null = null;

  /** Year of plenty / Monopoly, colonist.io style: pick the cards, then Take sends exactly the matching legal action. */
  openPicker(kind: PickKind, anchor: HTMLElement) {
    const options = pickOptions(this.legal("play_dev"), kind);
    if (!this.canAct() || !options.length) return;
    this.closePopover();
    this.tooltip(null, 0, 0);
    this.pick = new DevPick(kind, options);
    this.popAnchor = anchor;
    anchor.classList.add("open");
    anchor.setAttribute("aria-expanded", "true");
    $("popover").hidden = false;
    this.renderPicker();
  }

  /** Draws the open picker; ``focus`` (a selector) keeps a keyboard user's place, else the first enabled button. */
  renderPicker(focus?: string) {
    const p = this.pick, s = this.state;
    if (!p || !s) return;
    const yop = p.kind === "yop", pre = yop ? "yop" : "mono";
    const choice = p.choice();
    const title = !yop ? "Monopoly: take every card of one resource"
      : p.size === 2 ? "Year of plenty: take 2 cards from the bank" : "Year of plenty: the bank has 1 card left";
    const cards = RES.map((r) => {
      const ok = p.canPick(r);
      const label = `${ok ? "Pick" : "Can't pick"} ${r}` + (yop ? ` (bank has ${s.bank[r] ?? 0})` : "");
      return resCard(r, 0, `data-pick="card" data-r="${r}" data-testid="${pre}-card-${r}" ${ok ? "" : "disabled"}`, label);
    }).join("");
    const slots = p.slots.map((r, i) => r
      ? `<button class="rcard res-${r} pick-slot" data-pick="slot" data-i="${i}" data-r="${r}" data-testid="${pre}-slot-${i}" aria-label="${r}: click to put it back" title="Put back"><span class="rico" aria-hidden="true">${resIcon(r)}</span></button>`
      : `<span class="pick-slot empty" data-r="" data-testid="${pre}-slot-${i}" role="img" aria-label="Empty slot ${i + 1}"></span>`).join("");
    const take = yop ? "Take" : choice ? `Take all ${choice.res[0]}` : "Take all";
    const pop = $("popover");
    pop.innerHTML = `<div class="pop-title">${esc(title)}</div>
      <div class="picker" data-testid="${pre}-picker" role="group" aria-label="${yop ? "Year of plenty" : "Monopoly"}">
        <div class="pick-row"><div class="pick-cards" role="group" aria-label="Resources">${cards}</div>
          <span class="pick-arrow" aria-hidden="true">▸</span><div class="pick-slots" role="group" aria-label="Your pick">${slots}</div></div>
        <div class="pick-actions"><button class="ghost" data-pick="cancel" data-testid="${pre}-cancel">Cancel</button>
          <button class="primary" data-pick="take" data-testid="${pre}-take" ${choice ? "" : "disabled"}>${esc(take)}</button></div>
      </div>`;
    this.placePopover(this.popAnchor ?? { x: innerWidth / 2, y: innerHeight / 2 });
    const want = focus ? pop.querySelector<HTMLElement>(`button${focus}:not([disabled])`) : null; // an emptied slot is no button
    (want ?? pop.querySelector<HTMLElement>("button:not([disabled])"))?.focus({ preventScroll: true });
  }

  onPickerClick(btn: HTMLButtonElement) {
    const p = this.pick;
    if (!p) return;
    const pre = p.kind === "yop" ? "yop" : "mono";
    switch (btn.dataset.pick) {
      case "card": {
        const r = btn.dataset.r!;
        if (p.pick(r)) this.renderPicker(p.choice() ? `[data-testid="${pre}-take"]` : `[data-testid="${pre}-card-${r}"]`);
        break;
      }
      case "slot": {
        if (p.unpick(Number(btn.dataset.i))) this.renderPicker(); // focus goes back to the cards
        break;
      }
      case "cancel": this.closePopover(); break;
      case "take": {
        const c = p.choice();
        if (!c || !this.canAct()) return;
        this.closePopover();
        void this.submit(c.index);
        break;
      }
    }
  }

  tooltip(label: string | null, x: number, y: number) {
    const tt = $("tooltip");
    if (!label) { tt.hidden = true; return; }
    tt.innerHTML = label; // built from the board and escaped names (markerLabel)
    tt.hidden = false;
    tt.style.left = `${Math.min(x + 14, innerWidth - 220)}px`;
    tt.style.top = `${y + 14}px`;
  }

  onOutside(e: PointerEvent) {
    const t = e.target as Node;
    this.swallowPick = false;
    if (!$("popover").hidden && !$("popover").contains(t) && !(this.popAnchor && this.popAnchor.contains(t))) {
      this.closePopover();
      this.swallowPick = true; // the click that dismisses a menu must not also act on the board
    }
    if (!$("stage").contains(t)) this.tooltip(null, 0, 0);
    if (this.modalOpen === "setup" && this.setupDismissable) {
      const box = document.querySelector(".modal-box");
      if (box && !box.contains(t)) this.closeModal();
    }
  }

  onKey(e: KeyboardEvent) {
    if (e.key !== "Escape") return;
    this.tooltip(null, 0, 0);
    this.scene.clearHover();
    if (!$("popover").hidden) { this.closePopover(); return; }
    if (this.trade.building) { this.trade.close(); return; }
    if (this.modalOpen === "setup" && this.setupDismissable) { this.closeModal(); return; }
  }

  // ------------------------------------------------------------------ action bar
  onBarClick(e: Event) {
    const btn = (e.target as HTMLElement).closest("button") as HTMLButtonElement | null;
    if (!btn || btn.disabled) return;
    const pi = btn.dataset.pop;
    if (pi !== undefined) { const it = this.popItems[Number(pi)]; this.closePopover(); it?.onSelect(); return; }
    if (btn.dataset.pick) { this.onPickerClick(btn); return; } // UX1: Year of plenty / Monopoly picker
    if (btn.dataset.t) { this.trade.handle(btn); return; } // trade window (bank row, offer, column)
    const act = btn.dataset.act;
    if (!act) return;
    if (act === "new") { this.openSetup(true); return; }
    if (act === "card") { if (this.canAct()) this.trade.addGive(btn.dataset.res!); return; }
    if (btn === this.popAnchor) { this.closePopover(); return; } // toggle
    const one = (g: string) => { const a = this.legal(g)[0]; if (a) void this.submit(a.index); };
    switch (act) {
      case "roll": one("roll"); break;
      case "end": one("end"); break;
      case "buy": one("buy_dev"); break;
      case "discard": { const a = this.legal("discard").find((x) => x.target?.id === btn.dataset.res); if (a) void this.submit(a.index); break; }
      case "dev": {
        const d = DEV_PLAYS.find((x) => x.card === btn.dataset.card);
        if (!d || !this.canAct()) return;
        if (d.pick) { this.openPicker(d.pick, btn); break; }
        const a = this.legal("play_dev").find((x) => x.type === d.type);
        if (a) void this.submit(a.index);
        break;
      }
      case "trade": this.trade.open(); break;
    }
  }

  // ------------------------------------------------------------------ modals
  openSetup(dismissable: boolean) {
    this.closePopover();
    this.modalOpen = "setup";
    this.setupDismissable = dismissable && !!this.state && !this.state.done;
    $("modal-root").innerHTML = `<div class="modal" data-testid="setup-modal"><div class="modal-box">
      <h1>CATANTHROPIC</h1>
      <p>You vs three AIs. After rolling, click your cards at the bottom to trade with the bank, your ports, or the players; the bots will offer you trades too.</p>
      <label>Your seat (turn order)<select id="seat" data-testid="seat"><option value="r" selected>Random</option>${[0, 1, 2, 3].map((s) => `<option value="${s}">${["1st", "2nd", "3rd", "4th"][s]}</option>`).join("")}</select></label>
      <div class="modal-row" data-testid="opponents"><span>Opponents</span><b>3 × Catanthropic bots</b></div>
      <div class="modal-actions">${this.setupDismissable ? `<button data-modal="cancel" class="ghost">Cancel</button>` : ""}
      <button data-modal="start" data-testid="start" class="primary">Start game</button></div></div></div>`;
    this.render();
  }

  openOver() {
    if (!this.state || this.modalOpen) return;
    const s = this.state;
    this.modalOpen = "over";
    const won = s.winner === s.human;
    // visible points, and the real total in brackets when victory point cards add to it
    const rows = s.players.map((p) => `<li style="color:${PLAYER_COLORS[p.color]}">${esc(this.pname(p.color))}: ${p.vp} VP${
      p.actual_vp !== undefined && p.actual_vp !== p.vp ? ` <span class="realvp" title="Real points, with victory point cards" data-testid="real-vp-${p.color}">(${p.actual_vp})</span>` : ""}</li>`).join("");
    $("modal-root").innerHTML = `<div class="modal" data-testid="gameover"><div class="modal-box">
      <h1>${s.winner ? (won ? "You win" : `${esc(this.pname(s.winner))} wins`) : "Turn limit reached"}</h1>
      <ul class="final">${rows}</ul>
      <div class="modal-actions"><button data-modal="again" data-testid="new-game" class="primary">New game</button></div></div></div>`;
    this.render();
  }

  closeModal() {
    $("modal-root").innerHTML = "";
    this.modalOpen = null;
    this.render();
    if (this.state?.done) this.openOver(); // the game may have ended while the dialog was open
  }

  async onModalClick(e: Event) {
    const btn = (e.target as HTMLElement).closest("button") as HTMLButtonElement | null;
    if (!btn || btn.disabled) return;
    const m = btn.dataset.modal;
    if (m === "cancel") this.closeModal();
    else if (m === "again") { this.modalOpen = null; this.openSetup(false); } // straight to setup, no game-over flash
    else if (m === "start") {
      if (this.busy) return;
      this.busy = true;
      btn.disabled = true;
      const sv = ($("seat") as HTMLSelectElement).value;
      const seat = sv === "r" ? crypto.getRandomValues(new Uint32Array(1))[0] % 4 : Number(sv);
      const opp = [OPP, OPP, OPP];
      try {
        const s = await api.newGame(seat, opp, TEST_SEED);
        this.aiLoop = 0;
        this.busy = false;
        $("modal-root").innerHTML = "";
        this.modalOpen = null;
        this.state = null;
        this.setState(s);
      } catch (err) {
        this.busy = false;
        btn.disabled = false;
        this.toast(err instanceof ApiError ? err.message : "Could not start a game");
      }
    }
  }

  async tradeSend(body: Record<string, unknown>) {
    if (!this.state || this.busy) return;
    this.busy = true;
    this.render();
    try {
      const s = await api.trade(this.state.id, this.state.version, body);
      this.busy = false;
      this.setState(s);
    } catch (e) {
      this.busy = false;
      await this.recover(e);
    }
  }

  /** Runs the trade window's bank offer as consecutive bank/port trades at your best rate. */
  async bankTrade(plan: { give: string; get: string }[]) {
    for (const u of plan) {
      const a = this.legal("trade").filter((x) => x.target?.give === u.give && x.target?.get === u.get)
        .sort((x, y) => x.target!.n! - y.target!.n!)[0];
      if (!a) { this.toast("The bank can't make that trade"); this.render(); return; }
      const v = this.state!.version;
      await this.submit(a.index);
      if (this.state?.version === v) return; // failed; recover() already reported it
    }
  }

  toastTimer = 0;
  toast(msg: string) {
    const t = $("toast");
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => { t.hidden = true; }, 3000);
  }

  // ------------------------------------------------------------------ render
  pname(c: string) {
    const s = this.state;
    if (!s) return c;
    if (c === s.human) return "You";
    return `${c[0]}${c.slice(1).toLowerCase()}`;
  }

  banner(): string {
    const s = this.state!;
    if (s.done) return s.winner ? `Game over: ${this.pname(s.winner)} won` : "Game over";
    if (s.awaiting !== "human") return s.current === s.human ? "Auto-move..." : `${this.pname(s.current)} is moving...`;
    if (this.busy) return "Sending...";
    if (s.threat) return `${this.pname(s.threat.offerer)} rolled a 7: pay, or the robber goes on you`; // VA6b
    if (s.trade) return s.trade.offerer !== s.human ? `${this.pname(s.trade.offerer)} offers you a trade`
      : "Pick who to trade with, or cancel";
    switch (s.prompt) {
      case "BUILD_INITIAL_SETTLEMENT": return "Your turn: place a settlement";
      case "BUILD_INITIAL_ROAD": return "Your turn: place a road next to it";
      case "DISCARD": return "A 7! Discard half your cards";
      case "MOVE_ROBBER": return "Move the robber: click a glowing tile";
      default: return this.legal("roll").length ? "Your turn: roll the dice" : "Your turn: build, trade or end turn";
    }
  }

  /** The dice of the turn owner's roll this turn, read from the public log (so a reload shows them too). */
  private turnRoll(log: GameState["log"]): number[] | null {
    for (let i = log.length - 1; i >= 0; i--) {
      if (/ ended the turn$/.test(log[i].text)) return null;
      const m = log[i].text.match(/ rolled \d+ \((\d)\+(\d)\)$/);
      if (m) return [Number(m[1]), Number(m[2])];
    }
    return null;
  }

  private diceHtml(roll: number[] | null) {
    return [0, 1].map((i) => {
      const d = roll?.[i];
      return `<span class="die${d ? "" : " blank"}" role="img" aria-label="${d ? `Die showing ${d}` : "Die not rolled yet"}">${Array.from({ length: 9 }, (_, k) => `<i class="${d && PIPS[d][k] ? "on" : ""}"></i>`).join("")}</span>`;
    }).join("");
  }

  /** One card per player in its own corner: points, hand sizes, development cards used, pieces left, awards. The player
   *  whose turn it is glows and holds the dice. */
  private playerCards(s: GameState, shown: GameState, phone: boolean): string {
    const mine = Math.max(0, shown.players.findIndex((p) => p.is_human));
    const roll = this.turnRoll(shown.log);
    const st = (icon: string, n: number, name: string, title: string, cls = "") =>
      `<span class="st${cls}" title="${title}">${uiIcon(icon)}${n}<small>${name}</small></span>`;
    return shown.players.map((p, i) => {
      const c = PLAYER_COLORS[p.color];
      const active = !s.done && p.color === turnOwner(s);
      const corner = CORNERS[(i - mine + shown.players.length) % shown.players.length];
      const used = DEV_PLAYS.filter((d) => p.devs_used?.[d.card]).map((d) =>
        `<span class="used-card" title="${DEV_NAME[d.card]} played: ${p.devs_used![d.card]}">${devIcon(d.card, 15)}${p.devs_used![d.card]}</span>`).join("");
      const badges = (p.longest_road || p.largest_army ? `<span class="awards">${p.longest_road ? `<span class="badge road" title="Longest road (${p.road_length}): +2 VP" data-testid="badge-road">${uiIcon("route", 14)}Longest road</span>` : ""}${p.largest_army ? `<span class="badge army" title="Largest army (${p.knights} knights): +2 VP" data-testid="badge-army">${uiIcon("army", 14)}Largest army</span>` : ""}</span>` : "");
      const vp = `<span class="vp" title="visible VP">${p.vp} VP${p.is_human && p.actual_vp !== undefined && p.actual_vp !== p.vp
        ? ` <span class="realvp" title="Your real points, with your hidden victory point cards" data-testid="real-vp">(${p.actual_vp})</span>` : ""}</span>`;
      const stat = (icon: string, n: number, title: string, cls = "") => `<span class="st${cls}" title="${title}">${uiIcon(icon)}${n}</span>`;
      if (phone) return `<li class="${p.color === turnOwner(s) ? "active" : ""}" data-testid="player-${p.color}"><span class="dot" style="background:${c};box-shadow:0 0 8px ${c}"></span>
        <span class="pn">${esc(this.pname(p.color))}</span>${vp}
        <span class="stats">${stat("cards", p.cards, "Resource cards")}${stat("devcard", p.dev_cards, "Development cards")}${stat("army", p.knights, "Knights played")}${stat("route", p.road_length, `Longest road: ${p.road_length} roads in a row`, p.longest_road ? " held" : "")}</span>${badges}</li>`;
      return `<li class="seat ${corner}${active ? " active" : ""}" style="--pc:${c}" data-testid="player-${p.color}"><span class="dot" style="background:${c};box-shadow:0 0 8px ${c}"></span>
        <span class="pn">${esc(this.pname(p.color))}</span>${vp}
        <span class="stats">${st("cards", p.cards, "cards", "Resource cards")}${st("devcard", p.dev_cards, "dev cards", "Development cards held")}${st("army", p.knights, "knights", "Knights played")}${st("route", p.road_length, "road", `Longest road: ${p.road_length} roads in a row`, p.longest_road ? " held" : "")}</span>
        <span class="used" data-testid="used-${p.color}"><em>Devs used</em>${used || "none"}</span>
        <span class="left" title="Pieces not yet built"><em>Left</em>${p.settlements_left} settle · ${p.cities_left} city · ${p.roads_left} road</span>${badges}
        ${active && !s.initial_phase ? `<span class="seat-dice" data-testid="dice">${this.diceHtml(roll)}</span>` : ""}</li>`;
    }).join("");
  }

  render() {
    const s = this.state;
    const can = this.canAct();
    document.body.classList.toggle("ai-turn", !!s && s.awaiting === "ai");
    document.body.classList.toggle("busy", this.busy);
    this.scene.enabled = can;
    this.scene.setMarkers(this.markerSpecs());
    if (!s) { $("turn-banner").textContent = "No game"; $("actionbar").innerHTML = ""; $("panel").innerHTML = ""; $("seats").innerHTML = ""; this.trade.render(null); return; }
    const cur = PLAYER_COLORS[turnOwner(s)] || "#fff";
    $("turn-banner").innerHTML = `<span class="dot" style="background:${cur};box-shadow:0 0 10px ${cur}"></span>${esc(this.banner())}`;
    const shown = this.held ?? s; // cards, counts, bank and log

    const b = (act: string, label: string, enabled: boolean, extra = "") =>
      `<button data-act="${act}" data-testid="btn-${act}" ${enabled && can ? "" : "disabled"} ${extra}>${label}</button>`;
    let bar = "";
    if (s.awaiting === "human" && s.prompt === "DISCARD") {
      const me = s.players.find((p) => p.is_human)!;
      bar = `<span class="bar-label">Discard:</span>` + RES.map((r) => {
        const ok = this.legal("discard").some((a) => a.target?.id === r);
        return b("discard", `${resIcon(r, 18)} ${r} (${me.hand?.[r] ?? 0})`, ok, `data-res="${r}"`).replace(`data-testid="btn-discard"`, `data-testid="btn-discard-${r}"`);
      }).join("");
    } else {
      bar = b("roll", `${uiIcon("roll", 18)} Roll`, this.legal("roll").length > 0)
        + b("buy", `${uiIcon("buy", 18)} Buy dev`, this.legal("buy_dev").length > 0)
        + b("trade", `${uiIcon("trade", 18)} Trade`, this.trade.canOpen(s))
        + b("end", `${uiIcon("end", 18)} End turn`, this.legal("end").length > 0);
    }
    const me = shown.players.find((p) => p.is_human)!;
    const trading = this.trade.sync(this.modalOpen ? null : s);
    const tradable = can && this.trade.canOpen(s);
    const cards = RES.map((r) => [r, (me.hand?.[r] ?? 0) - (trading ? this.trade.give[r] : 0)] as const).filter(([, n]) => n > 0)
      .map(([r, n]) => resCard(r, n, `data-act="card" data-res="${r}" data-testid="hand-${r}" ${tradable ? "" : "disabled"}`,
        tradable ? `Offer 1 ${r} in a trade (you have ${n})` : `${n} ${r}`)).join("");
    const devs = Object.entries(me.dev_hand || {}).filter(([, n]) => n > 0).map(([k, n]) => {
      const d = DEV_PLAYS.find((x) => x.card === k), name = DEV_NAME[k] || k;
      const face = `<span class="rico${k === "VICTORY_POINT" ? " vpword" : ""}" aria-hidden="true">${k === "VICTORY_POINT" ? "VP" : devIcon(k)}</span><b>${n}</b>`;
      if (!d) return `<span class="rcard dev${stackClass(n)}" role="img" aria-label="${name} × ${n}" title="${name}">${face}</span>`;
      const ok = can && this.legal("play_dev").some((a) => a.type === d.type);
      const tip = ok ? `Play ${name} (you have ${n})` : `${name} × ${n}: can't be played right now`;
      return `<button class="rcard dev${stackClass(n)}${ok ? " playable" : ""}" data-act="dev" data-card="${k}" data-testid="dev-${d.id}" aria-label="${tip}" title="${tip}" ${ok ? "" : "disabled"}>${face}</button>`;
    }).join("");
    const hand = `<div class="dpanel dash-hand" data-testid="hand" aria-label="Your cards">${cards}${
      devs && cards ? `<span class="dash-sep" aria-hidden="true"></span>` : ""}${devs}</div>`;
    // keep an open popover's anchor element alive: only re-render the bar when no popover is open
    const focused = document.activeElement instanceof HTMLElement && document.activeElement.closest("#actionbar") ? document.activeElement.dataset.testid : undefined;
    if ($("popover").hidden) $("actionbar").innerHTML = `<div class="dash-stack">${trading ? this.trade.panels(s) : ""}${hand}</div>`
      + (trading ? this.trade.column(s) : `<div class="dash-side">${bar}</div>`);
    if (focused) $("actionbar").querySelector<HTMLElement>(`[data-testid="${focused}"]`)?.focus({ preventScroll: true }); // keyboard users keep their place

    const phone = PHONE.matches; // phones keep their own layout: players, bank and log in the panel, dice by the banner
    const lastRoll = [...shown.log].reverse().map((l) => l.text.match(/ rolled \d+ \((\d)\+(\d)\)$/)).find(Boolean);
    $("dice").innerHTML = phone && lastRoll ? this.diceHtml([Number(lastRoll[1]), Number(lastRoll[2])]) : "";
    const players = this.playerCards(s, shown, phone);
    $("seats").innerHTML = phone ? "" : players;
    const bankCard = (cls: string, icon: string, n: number, label: string, id: string) =>
      `<span class="rcard ${cls}${stackClass(n)}${n ? "" : " out"}" role="img" aria-label="${label}: ${n} left" title="${label}: ${n} left" data-testid="bank-${id}"><span class="rico" aria-hidden="true">${icon}</span><b>${n}</b></span>`;
    const bank = RES.map((r) => bankCard(`res-${r}`, resIcon(r), shown.bank[r], r, r)).join("")
      + bankCard("devdeck", uiIcon("devcard", 24), shown.dev_deck, "development cards", "dev");
    const log = shown.log.map((l) => `<li style="--c:${PLAYER_COLORS[l.color]}">${this.logText(s, l)}</li>`).join("");
    const top = phone
      ? `<section><h2>Players <span class="muted">(first to ${s.vp_to_win} VP)</span></h2><ul class="players">${players}</ul><div class="bank muted">Bank ${RES.map((r) => `<span class="bk">${resIcon(r, 16)}${shown.bank[r]}</span>`).join(" ")} · dev deck ${shown.dev_deck}</div></section>`
      : `<section><h2>Bank</h2><div class="bank-cards" data-testid="bank">${bank}</div></section>`;
    $("panel").innerHTML = `${top}
      <section class="logsec"><h2>Log${phone ? "" : ` <span class="muted">(first to ${s.vp_to_win} VP)</span>`}</h2><ol class="log" data-testid="log">${log}</ol></section>
      <button data-act="new" data-testid="btn-new" class="ghost new-game" ${this.busy ? "disabled" : ""}>New game</button>`;
    const lg = $("panel").querySelector(".log");
    if (lg) lg.scrollTop = lg.scrollHeight;
    this.trade.render(this.modalOpen ? null : s);
  }
}

const app = new App();
initMobile();
void app.boot();
