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

``rules`` (Spec VA6b): "va6" (the above, unchanged) or "va6b", threats that mean something. Under "va6b" a bot
threatens only what it can do at once (``kind``: "seven" at its own 7, "knight" with a knight it may play now, "block"
with a blocking piece it can build now), and a refused threat is carried out at once (``now`` threats: the seat
plays ``policy.punishment``; one still pending at its threatener's END_TURN is recorded as "missed", and one whose own
knight won the game before its robber move, as "cut_short"; any other game end with one pending is a miss). A 7-time
deal lives outside the engine's trade window: the ROLL of 7 opens ``seven`` for the roller; at its robber move it may
threaten one player (``register_seven``), whose answer comes before the robber moves (``answer_seven``). Agreed: the
robber move may not hit the target (``mask``), then the agreed trade is offered as soon as trading is legal
(``agreed_trade``; the offer links to the deal through ``promise["deal"]``) and the target pays if it can; if it no
longer can, that is the target breaking the deal (an "unpaid" break, counted like a broken promise).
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
RULES = ("va6", "va6b")
KINDS = ("seven", "knight", "block")  # VA6b: what a bot's threat stands on (a 7, a playable knight, a buildable block)


def _cv(c) -> str:
    return getattr(c, "value", c)


class DealBook:
    def __init__(self, seed: int, colors: Sequence, kinds: Dict[str, str], mode: str = "on",
                 bluff: Optional[Dict[str, float]] = None, rules: str = "va6"):
        if mode not in MODES:
            raise ValueError(f"deals mode must be one of {MODES}")
        if rules not in RULES:
            raise ValueError(f"deal rules must be one of {RULES}")
        self.rules = rules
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
        self.seven: Optional[Dict[str, Any]] = None  # VA6b: the 7 its roller hasn't moved the robber for yet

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
        """A deal about to be offered (call right before OFFER_TRADE). ``promise``: {type, by: offerer | partner}, and
        under VA6b optionally ``kind`` (a bot's threat: knight or block) or ``deal`` (the trade of a deal agreed at a
        7: no new deal, the agreed one opens)."""
        if promise.get("type") not in core.TYPES or promise.get("by") not in ("offerer", "partner"):
            raise ValueError(f"bad promise {promise}")
        give, get = tuple(int(x) for x in give), tuple(int(x) for x in get)
        if not core.valid_trade(give, get):
            raise ValueError("a deal must be a legal trade (both sides, no resource on both)")
        if promise.get("deal") is not None:  # VA6b: the trade agreed at a 7
            d = self.deals[int(promise["deal"])]
            if (d.get("status") != "pending_trade" or d["offerer"] != _cv(offerer) or (d["give"], d["get"]) != (give, get)
                    or d["to"] != _cv(to)):
                raise ValueError("no agreed 7-time deal with these terms")
            self._pending = d
            return d
        kind = promise.get("kind")
        if kind is not None and (self.rules != "va6b" or kind not in ("knight", "block")):
            raise ValueError(f"bad threat kind {kind}")
        d = {"id": len(self.deals), "offerer": _cv(offerer), "to": _cv(to) if to is not None else None, "give": give,
             "get": get, "type": promise["type"], "by": promise["by"], "status": "registered", "answers": {},
             "partner": None, "n": self.n, "extortion": False}  # n: the index of its OFFER_TRADE
        d["extortion"] = d["by"] == "offerer" and self.kinds[d["offerer"]] != "human"
        if kind is not None:  # VA6b: a threat the bot can carry out at once (its answers take credibility 1)
            d["kind"], d["c"] = kind, 1.0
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
        return self.mode == "on" and bool(self.binding(c) or self.threats_for(c) or self._agreed_seven(c))

    # ------------------------------------------------------------------ VA6b: the 7-time deal
    def seven_open(self, c: str) -> bool:
        """``c`` rolled a 7, hasn't moved the robber yet, and hasn't threatened anyone for it."""
        sv = self.seven
        return self.rules == "va6b" and self.mode == "on" and sv is not None and sv["by"] == c and not sv["asked"]

    def seven_due(self, c: str) -> bool:
        """``seven_open`` and the harness hasn't looked yet (one look per 7)."""
        return self.seven_open(c) and not self.seven["checked"]

    def seven_checked(self, c: str) -> None:
        """One look per 7: the roller decided whether to threaten (live only; a replay needs no look)."""
        if self.seven is not None and self.seven["by"] == c:
            self.seven["checked"] = True

    def seven_deal(self) -> Optional[Dict[str, Any]]:
        """The deal made at the current 7 (asked, agreed or refused), until the robber moves."""
        sv = self.seven
        return self.deals[sv["deal"]] if sv is not None and sv["deal"] is not None else None

    def asked_seven(self) -> Optional[Dict[str, Any]]:
        """The 7-time deal waiting for its target's answer, if any."""
        d = self.seven_deal()
        return d if d is not None and d["status"] == "asked" else None

    def _agreed_seven(self, c: str) -> Optional[Dict[str, Any]]:
        d = self.seven_deal()
        return d if d is not None and d["status"] == "agreed" and d["offerer"] == c else None

    def agreed_trade(self, c: str) -> Optional[Dict[str, Any]]:
        """The agreed 7-time deal whose trade ``c`` offers as soon as trading is legal (its robber already moved)."""
        return next((d for d in self.deals if d.get("kind") == "seven" and d["offerer"] == c
                     and d["status"] == "pending_trade"), None)

    def register_seven(self, offerer, give, get, to) -> Dict[str, Any]:
        """``offerer`` threatens ``to`` at its own 7, before the robber moves: ``give`` for ``get`` (the bot's side),
        "or the robber goes on you"."""
        c = _cv(offerer)
        sv = self.seven
        if self.rules != "va6b" or self.mode != "on" or sv is None or sv["by"] != c or sv["asked"]:
            raise ValueError("no 7 to threaten with")
        give, get = tuple(int(x) for x in give), tuple(int(x) for x in get)
        if not core.valid_trade(give, get):
            raise ValueError("a deal must be a legal trade (both sides, no resource on both)")
        d = {"id": len(self.deals), "offerer": c, "to": _cv(to), "give": give, "get": get, "type": core.NO_ROB,
             "by": "offerer", "status": "asked", "answers": {}, "partner": None, "n": self.n, "extortion": True,
             "kind": "seven", "c": 1.0}
        self.deals.append(d)
        sv["asked"], sv["deal"] = True, d["id"]
        self.last_extort[c] = self.turns[c]
        self.events.append({"kind": "offer", "deal": d["id"], "offerer": c, "to": d["to"], "give": give, "get": get,
                            "type": core.NO_ROB, "by": "offerer", "n": self.n, "threat": "seven"})
        return d

    def answer_seven(self, yes: bool) -> Dict[str, Any]:
        """The target's answer to the 7-time threat. Refused: the threat is carried out at once (the robber move)."""
        d = self.asked_seven()
        if d is None:
            raise ValueError("no 7-time threat to answer")
        yes = bool(yes)
        d["answers"][d["to"]] = yes
        self.events.append({"kind": "answer", "deal": d["id"], "who": d["to"], "yes": yes, "n": self.n})
        if yes:
            d["status"] = "agreed"
        else:
            d["status"] = "refused"
            self.threats.append({"deal": d["id"], "threatener": d["offerer"], "target": d["to"], "type": core.NO_ROB,
                                 "status": "pending", "left": core.WINDOW + 1, "n": self.n, "now": True,
                                 "kind": "seven"})
        return d

    def _unpaid(self, d: Dict[str, Any], i: int) -> None:
        """The target of an agreed 7-time deal didn't pay when the trade came: it broke the deal."""
        d["status"] = "unpaid"
        self.open = None
        who = d["to"]
        self.broken[who] += 1
        self.breaks.append({"deal": d["id"], "promiser": who, "promisee": d["offerer"], "type": "pay", "n": i,
                            "forced": False, "planned": False})
        self.events.append({"kind": "unpaid", "deal": d["id"], "offerer": d["offerer"], "target": who, "n": i})

    def _keeps(self, c: str) -> List[tuple]:
        """(type, promisee) pairs ``c``'s moves must not break now: its binding promises, and (VA6b) the agreed 7-time
        deal's robber move."""
        out = [(p["type"], p["promisee"]) for p in self.binding(c)]
        d = self._agreed_seven(c)
        if d is not None:
            out.append((core.NO_ROB, d["to"]))
        return out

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
        ks = self._keeps(_cv(c))
        st = game.state
        return [a for a in acts if not any(core.breaks(st, typ, Color(_cv(c)), Color(who), a) for typ, who in ks)]

    def mask(self, game, c, acts: Sequence) -> tuple:
        """(allowed actions, forced): actions that break none of ``c``'s binding promises; when that leaves nothing,
        every action and forced=True (the seat takes its normal choice and the breaks are recorded as forced)."""
        if not acts:
            self.empty_states += 1
        if not self._keeps(_cv(c)):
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
        d7 = self._agreed_seven(c) if t == ActionType.MOVE_ROBBER else None
        if d7 is not None and core.breaks_no_rob(st, action.color, Color(d7["to"]), action) and not self._forced:
            self.masked_executed += 1  # VA6b: the robber hit the target of an agreed 7-time deal (the mask forbids it)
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
        if self.rules == "va6b" and game.winning_color() is not None:  # the game ended with a punishment still due
            for th in self.threats:
                if th.get("now") and th["status"] == "pending":  # cut short only by its own knight (largest army)
                    own = t == ActionType.PLAY_KNIGHT_CARD and c == th["threatener"] and th["kind"] == "knight"
                    th["status"], th["n_end"] = ("cut_short" if own else "missed"), i
        if t == ActionType.ROLL and self.rules == "va6b" and sum(st.action_records[-1].result) == 7:
            self.seven = {"by": c, "n": i, "asked": False, "checked": False, "deal": None}  # VA6b: a 7 to threaten with
        elif t == ActionType.MOVE_ROBBER and self.seven is not None and self.seven["by"] == c:
            d7 = self.seven_deal()
            if d7 is not None and d7["status"] == "agreed":
                d7["status"] = "pending_trade"  # the robber went elsewhere; the trade comes when trading is legal
            elif d7 is not None and d7["status"] == "asked":
                d7["status"] = "unanswered"
            self.seven = None
        if t == ActionType.OFFER_TRADE:
            p = self._pending
            self._pending = None
            if p is not None and p["offerer"] == c and tuple(action.value[:5]) == p["give"] \
                    and tuple(action.value[5:10]) == p["get"]:
                if p.get("status") == "pending_trade":  # VA6b: the agreed 7-time trade (no new pitch)
                    p["status"], p["trade_n"] = "open", i
                    self.open = p
                else:
                    p["status"] = "open"
                    p["n"] = i
                    p["turn"] = int(st.num_turns)
                    self.open = p
                    if p["extortion"]:
                        self.last_extort[c] = self.turns[c]
                    ev = {"kind": "offer", "deal": p["id"], "offerer": c, "to": p["to"], "give": p["give"],
                          "get": p["get"], "type": p["type"], "by": p["by"], "n": i}
                    if p.get("kind"):
                        ev["threat"] = p["kind"]
                    self.events.append(ev)
            else:
                self.open = None
        elif t in (ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE) and d is not None:
            yes = t == ActionType.ACCEPT_TRADE
            seven = d.get("kind") == "seven"
            if c != d["offerer"] and d["to"] in (None, c):  # the engine also asks the offerer (it always rejects)
                if seven:
                    d["paid"] = yes  # VA6b: the target agreed at the 7; it pays now if it can
                else:
                    d["answers"][c] = yes
                    self.events.append({"kind": "answer", "deal": d["id"], "who": c, "yes": yes, "n": i})
                    if not yes and d["extortion"] and d["to"] == c:
                        th = {"deal": d["id"], "threatener": d["offerer"], "target": c, "type": d["type"],
                              "status": "pending", "left": core.WINDOW + 1, "n": i}
                        if d.get("kind"):
                            th.update(now=True, kind=d["kind"])  # VA6b: carried out at once
                        self.threats.append(th)
            if not st.is_resolving_trade:
                if seven:
                    self._unpaid(d, i)
                else:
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
                if th.get("now"):  # VA6b: a refused threat not carried out in its own turn (the gates want none)
                    th["status"], th["n_end"] = "missed", i
                    continue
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
        bluffs (threat windows that ran out), promises broken (forced, planned) and kept. VA6b adds threats by kind
        (seven, knight, block), refused threats, those carried out at once and any missed, and agreed 7-time deals a
        target didn't pay (counted for the target)."""
        z = lambda: {c: 0 for c in self.colors}
        out = {k: z() for k in ("extortions", "extortions_accepted", "deals_offered", "deals_executed", "follows",
                                "bluffs", "broken", "broken_forced", "broken_planned", "kept", "promises",
                                "planned_flags", "threats_seven", "threats_knight", "threats_block", "threats_refused",
                                "carried_out", "missed", "cut_short", "unpaid")}
        for d in self.deals:
            if d["status"] == "registered":
                continue
            out["deals_offered"][d["offerer"]] += 1
            if d["extortion"]:
                out["extortions"][d["offerer"]] += 1
                out["extortions_accepted"][d["offerer"]] += bool(d["to"] and d["answers"].get(d["to"]))
            if d.get("kind"):
                out[f"threats_{d['kind']}"][d["offerer"]] += 1
            if d["status"] == "executed":
                for c in {d["offerer"], d["partner"]}:
                    out["deals_executed"][c] += 1
            elif d["status"] == "unpaid":
                out["unpaid"][d["to"]] += 1
        for th in self.threats:
            out["follows"][th["threatener"]] += th["status"] == "followed"
            out["bluffs"][th["threatener"]] += th["status"] == "bluff"
            if th.get("now"):
                out["threats_refused"][th["threatener"]] += 1
                out["carried_out"][th["threatener"]] += th["status"] == "followed"
                out["missed"][th["threatener"]] += th["status"] == "missed"
                out["cut_short"][th["threatener"]] += th["status"] == "cut_short"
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
