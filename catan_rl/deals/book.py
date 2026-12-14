"""Spec VA6 deal book: one per game, the deal layer's whole state, rebuilt from the applied actions alone.

``attach(env)`` wraps the env's ``_apply`` (the one door every action takes, in the eval harness and the web session
alike) so the book sees each action with the state before and after it:
  * OFFER_TRADE: the deal registered just before (``register_offer``) opens; a plain offer opens none.
  * ACCEPT / REJECT by the deal's target: its answer; a refused extortion by a bot becomes a pending threat (the
    threatener may follow through within the window: the rest of the turn plus its next 2 full turns).
  * CONFIRM_TRADE of a deal: the promise binds (promiser: the side the promise names); a bot promiser draws its
    breaker flag then (``core.plans_break``: seed, its seat, the deal id).
  * Every action: an active promise it breaks is recorded (forced when the seat had no other legal action, planned when
    the promiser drew the breaker flag); a pending threat it carries out is a follow-through. Both use
    ``core.breaks``, the shared predicate.
  * END_TURN: the player's completed turns (the extortion trigger's opening and spacing rules) and its windows count
    down; a threat that runs out unfulfilled was a bluff.
Nothing here reads a hidden card. ``events`` holds public deal events for the talk layer (no breaker flags, no bluff
indices); ``private`` parts (flags, indices) stay server side. ``mode``: "on" (everything), or "talk" (bots never
extort, follow through or keep promises; deals are trades plus talk).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from catanatron.models.enums import ActionType
from catanatron.models.player import Color

from catan_rl.deals import core

OPENING_TURNS = 2  # no bot extortion before its 3rd main-phase turn (two full rounds)
EVERY_TURNS = 4  # PM 2026-12-13 16:55: a bot's extortions at least 4 of its own turns apart
MAX_EXTORTIONS = 2  # PM 2026-12-13 16:55: at most 2 extortion offers per bot per game
MODES = ("on", "talk")


def _cv(c) -> str:
    return getattr(c, "value", c)


class DealBook:
    def __init__(self, seed: int, colors: Sequence, kinds: Dict[str, str], mode: str = "on",
                 bluff: Optional[Dict[str, float]] = None):
        if mode not in MODES:
            raise ValueError(f"deals mode must be one of {MODES}")
        from catan_rl.voice.profile import bluff_index
        self.seed, self.mode = int(seed), mode
        self.colors = [_cv(c) for c in colors]
        self.seat = {c: i for i, c in enumerate(self.colors)}
        self.kinds = {c: kinds[c] for c in self.colors}  # "L2", "rule" or "human"
        self.bluff = {c: float(bluff[c]) if bluff and c in bluff else bluff_index(self.seed, self.seat[c])
                      for c in self.colors if self.kinds[c] != "human"}
        self.deals: List[Dict[str, Any]] = []
        self.promises: List[Dict[str, Any]] = []
        self.threats: List[Dict[str, Any]] = []
        self.breaks: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.turns = {c: 0 for c in self.colors}  # completed main-phase turns
        self.last_extort: Dict[str, int] = {}
        self.broken = {c: 0 for c in self.colors}  # promises each player broke (public: the breaks are public)
        self.masked_executed = 0  # a masked action that executed anyway (the masking gate wants 0)
        self.empty_states = 0  # decisions with no legal action at all (must stay 0)
        self.open: Optional[Dict[str, Any]] = None
        self.n = 0  # actions seen
        self._pending: Optional[Dict[str, Any]] = None
        self._forced = False

    # ------------------------------------------------------------------ wiring
    def attach(self, env) -> "DealBook":
        orig = env._apply

        def _apply(action):
            self.before(env.game, action)
            orig(action)
            self.after(env.game, action)
        env._apply = _apply
        env.deal_book = self
        return self

    def register_offer(self, offerer, give, get, to, promise: Dict[str, str]) -> Dict[str, Any]:
        """A deal about to be offered (call right before OFFER_TRADE). ``promise``: {type, by: offerer | partner}."""
        if promise.get("type") not in core.TYPES or promise.get("by") not in ("offerer", "partner"):
            raise ValueError(f"bad promise {promise}")
        give, get = tuple(int(x) for x in give), tuple(int(x) for x in get)
        if not core.valid_trade(give, get):
            raise ValueError("a deal must be a legal trade (both sides, no resource on both)")
        d = {"id": len(self.deals), "offerer": _cv(offerer), "to": _cv(to) if to is not None else None, "give": give,
             "get": get, "type": promise["type"], "by": promise["by"], "status": "registered", "answers": {},
             "partner": None, "n": self.n, "extortion": False}  # n: the index of its OFFER_TRADE
        d["extortion"] = d["by"] == "offerer" and self.kinds[d["offerer"]] != "human"
        self.deals.append(d)
        self._pending = d
        return d

    def set_forced(self) -> None:
        """The next action is a seat's normal choice taken because masking left no legal action."""
        self._forced = True

    # ------------------------------------------------------------------ queries
    def active(self, promiser: Optional[str] = None) -> List[Dict[str, Any]]:
        return [p for p in self.promises if p["status"] == "active" and (promiser is None or p["promiser"] == promiser)]

    def pending(self, threatener: Optional[str] = None) -> List[Dict[str, Any]]:
        return [t for t in self.threats if t["status"] == "pending" and (threatener is None or t["threatener"] == threatener)]

    def binding(self, c: str) -> List[Dict[str, Any]]:
        """Active promises by ``c`` the overlay must keep (not the ones it planned to break)."""
        return [p for p in self.active(c) if not p["planned"]]

    def threats_for(self, c: str) -> List[Dict[str, Any]]:
        """Pending threats by ``c`` it may still follow through: an active promise to the same target beats them."""
        shielded = {p["promisee"] for p in self.active(c)}
        return [t for t in self.pending(c) if t["target"] not in shielded]

    def constrains(self, c: str) -> bool:
        return self.mode == "on" and bool(self.binding(c) or self.threats_for(c))

    def can_extort(self, c: str) -> bool:
        if self.mode != "on" or self.kinds.get(c) != "L2" or self.turns[c] < OPENING_TURNS:
            return False
        made = sum(1 for d in self.deals if d["extortion"] and d["offerer"] == c and d["status"] != "registered")
        if made >= MAX_EXTORTIONS:
            return False
        last = self.last_extort.get(c)
        return last is None or self.turns[c] - last >= EVERY_TURNS

    def premium(self, promiser: str) -> int:
        """Broken promises the human made: bots ask him a premium for every one (a simple counter)."""
        return self.broken[promiser] if self.kinds.get(promiser) == "human" else 0

    def _allowed(self, game, c, acts: Sequence) -> list:
        """The actions that break none of ``c``'s binding promises (the shared predicate)."""
        ps = self.binding(_cv(c))
        st = game.state
        return [a for a in acts if not any(core.breaks(st, p["type"], Color(p["promiser"]), Color(p["promisee"]), a)
                                           for p in ps)]

    def mask(self, game, c, acts: Sequence) -> tuple:
        """(allowed actions, forced): actions that break none of ``c``'s binding promises; when that leaves nothing,
        every action and forced=True (the seat takes its normal choice and the breaks are recorded as forced)."""
        if not acts:
            self.empty_states += 1
        if not self.binding(_cv(c)):
            return list(acts), False
        ok = self._allowed(game, c, acts)
        return (ok, False) if ok else (list(acts), True)

    # ------------------------------------------------------------------ the applied actions
    def before(self, game, action) -> None:
        st = game.state
        c = _cv(action.color)
        t = action.action_type
        if t not in (ActionType.MOVE_ROBBER, ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT):
            self._forced = False
            return
        forced = None
        for p in self.active(c):
            if core.breaks(st, p["type"], action.color, Color(p["promisee"]), action):
                if forced is None:  # forced: every legal action broke a binding promise (decided from the state alone)
                    forced = self._forced or not self._allowed(game, c, game.playable_actions)
                self._break(p, forced=forced)
        for th in self.threats_for(c):
            if core.breaks(st, th["type"], action.color, Color(th["target"]), action):
                th["status"] = "followed"
                th["n_done"] = self.n
                self.events.append({"kind": "follow", "deal": th["deal"], "threatener": c, "target": th["target"],
                                    "type": th["type"], "n": self.n})
        self._forced = False

    def _break(self, p: Dict[str, Any], forced: bool) -> None:
        bot = self.kinds[p["promiser"]] != "human"
        if bot and self.mode == "on" and not p["planned"] and not forced:
            self.masked_executed += 1  # the overlay should have masked this action
        p["status"] = "broken"
        p["n_end"] = self.n
        self.broken[p["promiser"]] += 1
        rec = {"deal": p["deal"], "promiser": p["promiser"], "promisee": p["promisee"], "type": p["type"], "n": self.n,
               "forced": bool(forced), "planned": bool(p["planned"])}
        self.breaks.append(rec)
        self.events.append({"kind": "break", "deal": p["deal"], "promiser": p["promiser"], "promisee": p["promisee"],
                            "type": p["type"], "n": self.n})

    def after(self, game, action) -> None:
        st = game.state
        t = action.action_type
        c = _cv(action.color)
        i = self.n  # this action's index in the game's action list
        self.n += 1
        d = self.open
        if t == ActionType.OFFER_TRADE:
            p = self._pending
            self._pending = None
            if p is not None and p["offerer"] == c and tuple(action.value[:5]) == p["give"] \
                    and tuple(action.value[5:10]) == p["get"]:
                p["status"] = "open"
                p["n"] = i
                p["turn"] = int(st.num_turns)
                self.open = p
                if p["extortion"]:
                    self.last_extort[c] = self.turns[c]
                self.events.append({"kind": "offer", "deal": p["id"], "offerer": c, "to": p["to"], "give": p["give"],
                                    "get": p["get"], "type": p["type"], "by": p["by"], "n": i})
            else:
                self.open = None
        elif t in (ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE) and d is not None:
            yes = t == ActionType.ACCEPT_TRADE
            if c != d["offerer"] and d["to"] in (None, c):  # the engine also asks the offerer (it always rejects)
                d["answers"][c] = yes
                self.events.append({"kind": "answer", "deal": d["id"], "who": c, "yes": yes, "n": i})
                if not yes and d["extortion"] and d["to"] == c:
                    self.threats.append({"deal": d["id"], "threatener": d["offerer"], "target": c, "type": d["type"],
                                         "status": "pending", "left": core.WINDOW + 1, "n": i})
            if not st.is_resolving_trade:
                self._close(d, "refused")
        elif t == ActionType.CONFIRM_TRADE and d is not None:
            partner = _cv(action.value[10])
            d["partner"] = partner
            promiser, promisee = (d["offerer"], partner) if d["by"] == "offerer" else (partner, d["offerer"])
            planned = False
            if self.kinds[promiser] != "human" and self.mode == "on":
                planned = core.plans_break(self.seed, self.seat[promiser], d["id"], self.bluff[promiser])
            # the rest of this turn (the offerer's: only offerers trade) plus the promiser's next 2 full turns
            self.promises.append({"deal": d["id"], "promiser": promiser, "promisee": promisee, "type": d["type"],
                                  "status": "active", "planned": planned, "n": i,
                                  "left": core.WINDOW + (1 if promiser == d["offerer"] else 0)})
            self._close(d, "executed")
            for th in self.pending(promiser):  # a deal with the same player replaces an earlier threat against it
                if th["target"] == promisee:
                    th["status"], th["n_end"] = "superseded", i
            self.events.append({"kind": "bind", "deal": d["id"], "promiser": promiser, "promisee": promisee,
                                "type": d["type"], "n": i})
        elif t == ActionType.CANCEL_TRADE and d is not None:
            self._close(d, "cancelled")
        elif t == ActionType.END_TURN:
            self.turns[c] += 1
            for p in self.active(c):
                p["left"] -= 1
                if p["left"] <= 0:
                    p["status"], p["n_end"] = "kept", i
                    self.events.append({"kind": "kept", "deal": p["deal"], "promiser": c, "promisee": p["promisee"],
                                        "type": p["type"], "n": i})
            for th in self.pending(c):
                th["left"] -= 1
                if th["left"] <= 0:
                    th["status"], th["n_end"] = "bluff", i
                    self.events.append({"kind": "bluff", "deal": th["deal"], "threatener": c, "target": th["target"],
                                        "type": th["type"], "n": i})

    def _close(self, d: Dict[str, Any], status: str) -> None:
        d["status"] = status
        self.open = None

    # ------------------------------------------------------------------ reports
    def take_events(self) -> List[Dict[str, Any]]:
        out, self.events = self.events, []
        return out

    def stats(self) -> Dict[str, Any]:
        """Per player: extortion offers made, those accepted, deals executed (as either side), follow-throughs,
        bluffs (threat windows that ran out), promises broken (forced, planned) and kept."""
        z = lambda: {c: 0 for c in self.colors}
        out = {k: z() for k in ("extortions", "extortions_accepted", "deals_offered", "deals_executed", "follows",
                                "bluffs", "broken", "broken_forced", "broken_planned", "kept", "promises",
                                "planned_flags")}
        for d in self.deals:
            if d["status"] == "registered":
                continue
            out["deals_offered"][d["offerer"]] += 1
            if d["extortion"]:
                out["extortions"][d["offerer"]] += 1
                out["extortions_accepted"][d["offerer"]] += bool(d["to"] and d["answers"].get(d["to"]))
            if d["status"] == "executed":
                for c in {d["offerer"], d["partner"]}:
                    out["deals_executed"][c] += 1
        for th in self.threats:
            out["follows"][th["threatener"]] += th["status"] == "followed"
            out["bluffs"][th["threatener"]] += th["status"] == "bluff"
        for p in self.promises:
            out["promises"][p["promiser"]] += 1
            out["planned_flags"][p["promiser"]] += p["planned"]
            out["kept"][p["promiser"]] += p["status"] == "kept"
        for b in self.breaks:
            out["broken"][b["promiser"]] += 1
            out["broken_forced"][b["promiser"]] += b["forced"]
            out["broken_planned"][b["promiser"]] += b["planned"]
        out["masked_executed"] = self.masked_executed
        out["empty_states"] = self.empty_states
        return out

    def public(self) -> Dict[str, Any]:
        """What the browser may see: open deal terms, active promises and pending threats, public counters. Never a
        breaker flag or a bluff index."""
        keep = ("deal", "promiser", "promisee", "type", "left")
        return {"promises": [{k: p[k] for k in keep} for p in self.active()],
                "threats": [{"deal": t["deal"], "threatener": t["threatener"], "target": t["target"], "type": t["type"],
                             "left": t["left"]} for t in self.pending()],
                "broken": dict(self.broken)}
