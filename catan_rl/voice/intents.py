"""Intent extraction (Specs VA0, VA2): what each bot could say something about after an applied action.

Input is the shared view only (shared.py): public state before and after the action, the public
action and the shared events. ``IntentExtractor`` keeps a little public history (drought streaks,
VP milestones, pending discards) and is stepped on EVERY applied action, including replays, so a
resumed game rebuilds the same state. All iteration is in seat order (no hash order).

Facts name players relative to the speaker: "me" (the speaker), "you" (the listener, the human seat)
and colour names ("Red") for everyone else. Every intent carries ``table`` (public stats of every
player) and the longest road / largest army holders, so the validator can check subject-tied claims.

VA2 adds the game-night moments: ``leader_callout`` (someone reaches 8 or 9 visible VP; replaces
``vp_threat``), ``blocked`` (another player's settlement takes a settlement spot the bot's roads reached, or
cuts its road), ``robber_plea`` (after a 7 or a knight, before the robber moves), ``trade_bots`` (a trade
between two bots), plus ``idle_nudge`` and ``exchange`` (a bot answering the previous line), which the
director builds through ``nudge`` and ``exchange``. Escalations are public facts too: ``again`` (robbed in two
robber moves in a row) and ``close`` (lost the game at 9 visible VP).

VA4 (table politics, talk only): with ``sig`` (colour -> the bot's own model signals, signals.py) the extractor adds
``leader_target`` (the bot's top threat builds, takes a title or reaches 7+ visible VP; no call from a bot that
thinks it is the bigger threat), ``robber_deflect`` (after someone else's 7 or knight, a bot that is not the top
threat points the robber at its top threat), ``robbed_not_leader`` (robbed or blocked while someone else is the
bigger threat), ``kingmaker`` (its own odds very low and its top threat at 8+), ``got_need`` (it gets a resource it
needs, or asked for twice in its own offers) and ``roll_plea`` (its turn starts after a drought). ``leader_callout`` and
``vp_mine`` are no longer made (a bot at 8+ stays quiet). Facts stay what the speaker and the human both know plus the
speaker's OWN beliefs; ``Intent.meta`` (never in ``to_dict``, so never in a template, validator or prompt) carries the
truth and the bluff options the director needs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from catan_rl.voice.shared import RES5, StaticBoard

# always eligible: changes of longest road / largest army that involve the speaker or you, game over, a trade
# with you, a reply to you; per intent also robberies between the speaker and you, and accepted answers to you
PRIORITY_TYPES = frozenset({"lr_mine", "lr_lost", "lr_yours", "la_mine", "la_lost", "la_yours",
                            "win_mine", "win_yours", "win_other", "trade_done", "reply"})
TYPES = ("greeting", "my_placement", "your_placement", "seven_mine", "seven_yours", "seven_other",
         "big_production", "your_production", "drought", "robber_on_me", "you_robbed_me", "robber_by_me",
         "my_city", "my_settlement", "your_city", "your_settlement", "your_road",
         "lr_mine", "lr_lost", "lr_yours", "lr_other", "la_mine", "la_lost", "la_yours", "la_other",
         "dev_bought_mine", "dev_bought_yours", "dev_played_mine", "dev_played_yours",
         "offer_mine", "answer_yours", "trade_done", "discard_mine", "discard_yours",
         "vp_threat", "vp_mine", "win_mine", "win_yours", "win_other", "reply",
         "leader_callout", "blocked", "robber_plea", "trade_bots", "idle_nudge", "exchange",
         "leader_target", "robber_deflect", "robbed_not_leader", "kingmaker", "got_need", "roll_plea")
RANK = {t: i for i, t in enumerate(("reply", "idle_nudge", "exchange", "win_mine", "win_yours", "win_other",
                                    "trade_done", "answer_yours", "kingmaker", "robbed_not_leader", "leader_target",
                                    "robber_deflect", "got_need", "roll_plea", "blocked", "leader_callout", "robber_plea",
                                    "robber_by_me", "you_robbed_me", "robber_on_me", "trade_bots", "lr_mine", "lr_lost", "lr_yours",
                                    "lr_other", "la_mine", "la_lost", "la_yours", "la_other", "vp_mine", "vp_threat",
                                    "my_city", "your_city", "my_settlement", "your_settlement", "dev_played_mine",
                                    "dev_played_yours", "seven_mine", "seven_yours", "seven_other", "big_production",
                                    "drought", "discard_mine", "discard_yours", "dev_bought_mine", "dev_bought_yours",
                                    "offer_mine", "my_placement", "your_placement", "your_production", "your_road",
                                    "greeting"))}
VP_THREAT, VP_MINE = 8, 9
VP_TARGET = 7  # VA4: a top threat reaching 7, 8 or 9 visible VP draws a gang-up call
NEAR_WIN = 8  # VA4: a bot at 8+ visible VP says only must-say lines (rate.py)
WAIT_ROLLS = 8  # VA4: "finally some ore" needs 8+ rolls (two rounds) since the bot last got ore in the open
KINGMAKER_V = 0.05  # VA4: "very low" own odds (value-head units) for a kingmaker declaration
DROUGHT_PLEA = 4  # VA4: rolls without production before a bot asks for its number
RECENT_KEEP = 8  # public events kept for reply prompts
EXCHANGE_TRIGGERS = {"robber_on_me": "robbery", "you_robbed_me": "robbery", "robber_by_me": "robbery",
                     "robber_plea": "plea", "leader_callout": "callout", "blocked": "blocked", "trade_bots": "trade",
                     "win_mine": "gameover", "win_yours": "gameover", "win_other": "gameover",
                     "leader_target": "callout", "robber_deflect": "plea"}


@dataclass(frozen=True)
class Intent:
    type: str
    speaker: str  # bot colour (engine value, e.g. "BLUE")
    listener: str  # the human's colour
    addressee: str  # "you", "all" or a player name ("Red")
    facts: Dict[str, Any]
    priority: bool
    message: Optional[str] = field(default=None)  # the human's chat line (reply only): context, never a fact source
    meta: Optional[Dict[str, Any]] = field(default=None, compare=False)  # VA4 truth / bluff data: never in to_dict

    def to_dict(self) -> Dict[str, Any]:
        d = {"type": self.type, "speaker": self.speaker, "listener": self.listener, "addressee": self.addressee,
             "facts": self.facts, "priority": self.priority}
        if self.message is not None:
            d["message"] = self.message
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Intent":
        return cls(d["type"], d["speaker"], d["listener"], d["addressee"], d["facts"], bool(d["priority"]),
                   d.get("message"))


def name_for(color: Optional[str], speaker: str, listener: str) -> Optional[str]:
    if color is None:
        return None
    if color == speaker:
        return "me"
    if color == listener:
        return "you"
    return color.title()


def table(pub: Dict[str, Any], speaker: str, listener: str) -> Dict[str, Any]:
    """Public stats of every player, named from the speaker's side, in seat order."""
    out: Dict[str, Any] = {}
    for c in pub["seat_order"]:
        p = pub["players"][c]
        out[name_for(c, speaker, listener)] = {"vp": int(p["victory_points"]), "cards": int(p["num_resources"]),
                                               "dev": int(p["num_dev_cards"]), "knights": int(p["played_dev"]["KNIGHT"]),
                                               "road": int(p["longest_road_length"])}
    return out


def holder(pub: Dict[str, Any], flag: str) -> Optional[str]:
    return next((c for c in pub["seat_order"] if pub["players"][c][flag]), None)


def colour_of(name: Optional[str], speaker: str, listener: str) -> Optional[str]:
    """Inverse of ``name_for``: a facts name back to the engine colour."""
    if name is None:
        return None
    return speaker if name == "me" else listener if name == "you" else name.upper()


def leader(pub: Dict[str, Any]) -> Tuple[str, int]:
    """The player with the most visible VP (ties: earlier in seat order) and that VP."""
    best = max(pub["seat_order"], key=lambda c: (int(pub["players"][c]["victory_points"]), -pub["seat_order"].index(c)))
    return best, int(pub["players"][best]["victory_points"])


class IntentExtractor:
    """Candidate intents for every bot after each action (before the talk-rate filter)."""

    def __init__(self, order: List[str], listener: str, board: StaticBoard):
        self.order, self.listener, self.board = list(order), listener, board
        self.bots = [c for c in self.order if c != listener]
        self.drought = {c: 0 for c in self.order}
        self.vp_flag: Dict[str, int] = {}  # colour -> highest milestone announced (8, 9)
        self.discards: Dict[str, int] = {}  # colour -> cards it must discard for the current 7 (public)
        self.last_victim: Optional[str] = None  # victim of the previous robber move (None: nobody was robbed)
        self.recent: List[Dict[str, Any]] = []  # public events (colours), newest last, for reply prompts
        self.asked = {c: [0] * 5 for c in self.order}  # VA4: offers by each player asking for each resource (public)
        # VA4: rolls since each player last got each resource in the open (production, trades, year of plenty, monopoly)
        self.waited = {c: [0] * 5 for c in self.order}

    # ------------------------------------------------------------------ helpers
    def _nm(self, c, sp):
        return name_for(c, sp, self.listener)

    def _mk(self, typ: str, sp: str, addressee: str, facts: Dict[str, Any], pub, priority: Optional[bool] = None,
            message: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Intent:
        f = dict(facts)
        f["table"] = table(pub, sp, self.listener)
        f["longest_road"] = self._nm(holder(pub, "has_road"), sp)
        f["largest_army"] = self._nm(holder(pub, "has_army"), sp)
        return Intent(typ, sp, self.listener, addressee, f, typ in PRIORITY_TYPES if priority is None else priority,
                      message, meta)

    def greetings(self, pub: Dict[str, Any]) -> List[Intent]:
        return [self._mk("greeting", sp, "all", {}, pub) for sp in self.bots]

    def reply(self, pub: Dict[str, Any], speaker: str, message: str, facts: Optional[Dict[str, Any]] = None) -> Intent:
        """A reply to your message; ``facts`` (VA5b): the plan (role, stance, the players it names and public facts)."""
        return self._mk("reply", speaker, "you", dict(facts or {}), pub, message=message)

    def nudge(self, pub: Dict[str, Any], speaker: str, level: int) -> Intent:
        return self._mk("idle_nudge", speaker, "you", {"subject": "you", "level": int(level)}, pub, priority=True)

    def exchange(self, pub: Dict[str, Any], speaker: str, prev: Intent, role: str, step: int) -> Intent:
        """``speaker`` answers ``prev`` (another bot's line at a big moment). Facts are re-named from the new
        speaker's side; only public names, numbers and the trigger kind are carried over."""
        def nm(name):
            return self._nm(colour_of(name, prev.speaker, self.listener), speaker)
        pf = prev.facts
        f: Dict[str, Any] = {"subject": nm("me"), "to": nm("me"), "trigger": EXCHANGE_TRIGGERS.get(prev.type, prev.type),
                             "role": role, "step": int(step)}
        if prev.type == "exchange":
            f["trigger"] = pf["trigger"]
        for k in ("mover", "victim", "leader", "blocker", "winner", "partner", "player"):
            if pf.get(k) is not None:
                f[k] = nm(pf[k])
        for k in ("vp", "level", "again", "close", "what"):
            if pf.get(k) is not None:
                f[k] = pf[k]
        return self._mk("exchange", speaker, f["to"], f, pub, priority=True)

    def _plea(self, sp: str, mover: str, pub: Dict[str, Any], sg=None) -> Intent:
        """A robber plea: the speaker's VP and card count (public) and, with signals, its own view of its odds (VA4:
        "I barely have any way to win" is true only when it thinks it is last, unless it is bluffing). Naming who
        is winning is ``robber_deflect``'s job (the bot's own top threat)."""
        p = pub["players"][sp]
        f: Dict[str, Any] = {"subject": "me", "mover": self._nm(mover, sp), "my_vp": int(p["victory_points"]),
                             "my_cards": int(p["num_resources"])}
        meta = self._odds_meta(f, sg)
        return self._mk("robber_plea", sp, self._nm(mover, sp) if mover != self.listener else "you", f, pub, meta=meta)

    # ------------------------------------------------------------------ VA4 (signals: the speaker's own model)
    @staticmethod
    def _odds(sg) -> Optional[str]:
        """The bot's own view of its standing: "low" (it thinks it is last), "high" (it thinks it is ahead of everyone)."""
        if sg is None or not sg.threat:
            return None
        vals = [v for _, v in sg.threat]
        return "high" if sg.own >= max(vals) else "low" if sg.own < min(vals) else None

    def _odds_meta(self, f: Dict[str, Any], sg) -> Optional[Dict[str, Any]]:
        """Adds ``odds`` to the facts; a statement about it is bluffable (meta)."""
        odds = self._odds(sg)
        if odds is None:
            return None
        f["odds"] = odds
        return {"bluff_kind": "odds", "field": "odds", "truth": odds, "alts": ["high" if odds == "low" else "low"],
                "sig": sg.to_dict()}

    def _threat_meta(self, sp: str, sg, target: str, forbid=()) -> Dict[str, Any]:
        """A threat line: the truthful target (the bot's top threat) and the bluff alternatives (its other ranked
        players, never itself or anyone in ``forbid``)."""
        alts = [c for c in sg.ranking if c != target and c not in forbid]
        return {"bluff_kind": "threat", "field": "target", "truth": target, "alts": alts, "sig": sg.to_dict()}

    @staticmethod
    def _vp(pub, c) -> int:
        return int(pub["players"][c]["victory_points"])

    def _leader_targets(self, actor: Optional[str], event: str, pub, sig) -> List[Intent]:
        """``actor`` built, took a title or reached a VP milestone: every bot whose top threat it is, and that does not
        think it is the bigger threat itself, may call for a gang-up."""
        out: List[Intent] = []
        if sig is None or actor is None:
            return out
        for sp in self.bots:
            if sp == actor:
                continue
            sg = sig(sp)
            if sg.top != actor or sg.is_top_threat():
                continue
            nm = self._nm(actor, sp)
            f = {"subject": nm, "target": nm, "actor": nm, "leader": nm, "event": event, "vp": self._vp(pub, actor),
                 "target_vp": self._vp(pub, actor)}
            out.append(self._mk("leader_target", sp, "all", f, pub, meta=self._threat_meta(sp, sg, actor)))
        return out

    def _deflects(self, mover: str, pub, sig) -> List[Intent]:
        """After ``mover``'s 7 or knight: bots that are not the top threat point the robber at their top threat."""
        out: List[Intent] = []
        if sig is None:
            return out
        for sp in self.bots:
            if sp == mover:
                continue
            sg = sig(sp)
            t = sg.top
            if t is None or t == mover or sg.is_top_threat():
                continue
            f = {"subject": self._nm(t, sp), "mover": self._nm(mover, sp), "target": self._nm(t, sp),
                 "target_vp": self._vp(pub, t), "my_vp": self._vp(pub, sp)}
            out.append(self._mk("robber_deflect", sp, "you" if mover == self.listener else self._nm(mover, sp), f, pub,
                                meta=self._threat_meta(sp, sg, t, forbid=(mover,))))
        return out

    def _not_leader(self, sp: str, who: str, what: str, pub, sig) -> Optional[Intent]:
        """``sp`` was robbed or blocked by ``who`` while its top threat is someone else who beats it."""
        if sig is None:
            return None
        sg = sig(sp)
        t = sg.top
        if t is None or t in (sp, who) or sg.odds_of(t) <= sg.own:
            return None
        f = {"subject": self._nm(who, sp), "what": what, "target": self._nm(t, sp), "target_vp": self._vp(pub, t),
             ("mover" if what == "rob" else "blocker"): self._nm(who, sp)}
        if what == "rob":
            f["victim"] = "me"
        return self._mk("robbed_not_leader", sp, "you" if who == self.listener else self._nm(who, sp), f, pub,
                        meta=self._threat_meta(sp, sg, t, forbid=(who,)))

    def _kingmakers(self, pub, sig) -> List[Intent]:
        """Bots whose own odds are very low while their top threat sits at 8+ visible VP declare for the runner-up
        (the director lets each do it once a game)."""
        out: List[Intent] = []
        if sig is None:
            return out
        for sp in self.bots:
            sg = sig(sp)
            t = sg.top
            if t is None or sg.own >= KINGMAKER_V or self._vp(pub, t) < NEAR_WIN or len(sg.ranking) < 2:
                continue
            runner = sg.ranking[1]
            f = {"subject": self._nm(t, sp), "leader": self._nm(t, sp), "runner": self._nm(runner, sp),
                 "leader_vp": self._vp(pub, t)}
            out.append(self._mk("kingmaker", sp, "you" if t == self.listener else self._nm(t, sp), f, pub,
                                meta={"truth": t, "runner": runner, "sig": sg.to_dict()}))
        return out

    def _got_need(self, sp: str, cards: Dict[str, int], via: str, pub, pre_sig, partner: Optional[str] = None
                  ) -> Optional[Intent]:
        """``sp`` got a resource it needed before (its model's top needs) or asked for in 2+ of its own offers, after
        waiting for it (``WAIT_ROLLS`` rolls without getting it in the open, so "finally" is true)."""
        if pre_sig is None:
            return None
        sg = pre_sig(sp)
        asked = self.asked[sp]
        for r in list(sg.needs) + [x for x in RES5 if x not in sg.needs]:
            if (cards.get(r) and (r in sg.needs or asked[RES5.index(r)] >= 2)
                    and self.waited[sp][RES5.index(r)] >= WAIT_ROLLS):
                f: Dict[str, Any] = {"subject": "me", "resource": r, "via": via}
                if partner is not None:
                    f["partner"] = self._nm(partner, sp)
                return self._mk("got_need", sp, "you" if partner == self.listener else "all", f, pub,
                                meta={"needs": list(sg.needs), "asked": asked[RES5.index(r)],
                                      "waited": self.waited[sp][RES5.index(r)], "sig": sg.to_dict()})
        return None

    def _got_res(self, c: str, res) -> None:
        for r in res:
            self.waited[c][RES5.index(r)] = 0

    def _answer_meta(self, f: Dict[str, Any], w: Dict[str, Any], you_vp: int) -> Dict[str, Any]:
        """VA5: the answering bot's own reason for its real decision (``w`` from the session: its own hand, signals
        and value head), and the reasons it may claim instead when it bluffs about why (never about the decision
        itself). Saying you are too close to winning needs you at 8+ visible VP (public) and as its own top threat."""
        f.update(reason=w["reason"], want_res=w["want"], spare_res=w["spare"], lack_res=w["lack"])
        r = w["reason"]
        if f["answer"] == "yes":
            alts = ["need"] if r == "good" else []  # "deal, i need ore" when it does not
        else:
            pool = (["no_need", "ripoff", "not_worth", "helps_you", "leader", "cant"] if w.get("src") == "L2"
                    else ["ripoff", "not_worth", "cant"])
            close = you_vp >= NEAR_WIN and w.get("top") == self.listener  # your visible VP (public)
            alts = [x for x in pool if x != r and (x != "leader" or close)]
        return {"bluff_kind": "reason", "field": "reason", "truth": r, "alts": alts, "why": dict(w)}

    def _remember(self, n_kind: str, **kw) -> None:
        self.recent.append({"kind": n_kind, **kw})
        del self.recent[:-RECENT_KEEP]

    # ------------------------------------------------------------------ main step
    def step(self, pre: Dict[str, Any], post: Dict[str, Any], act: Dict[str, Any], events: List[Dict[str, Any]],
             winner: Optional[str], sig=None, pre_sig=None, why=None) -> List[Intent]:
        """``sig`` / ``pre_sig``: colour -> the bot's own signals after / before this action (VA4; None while replaying
        or without signals: then no VA4 intent is made, and every tracker is still updated)."""
        out: List[Intent] = []
        targets: List[Intent] = []  # VA4 gang-up calls, at most one per bot per action (below)
        t, actor, L = act["type"], act["actor"], self.listener
        opening = pre["is_initial_build_phase"]
        if t == "OFFER_TRADE" and isinstance(act.get("get"), dict):
            for r, k in act["get"].items():
                if k:
                    self.asked[actor][RES5.index(r)] += 1
        elif t == "MARITIME_TRADE":
            self._got_res(actor, [act["get"]])
        elif t == "PLAY_YEAR_OF_PLENTY":
            self._got_res(actor, act["cards"])
        elif t == "PLAY_MONOPOLY":
            self._got_res(actor, [act["resource"]])

        if t == "BUILD_SETTLEMENT" and opening:
            y = self.board.node_yield(act["node"])
            for sp in self.bots:
                f = {"subject": self._nm(actor, sp), "building": "settlement", **y}
                if actor == sp:
                    out.append(self._mk("my_placement", sp, "all", f, post))
                elif actor == L:
                    out.append(self._mk("your_placement", sp, "you", f, post))

        elif t == "ROLL":
            dice = act["dice"]
            s = sum(dice)
            got = {e["player"]: e["cards"] for e in events if e["kind"] == "production"}
            for c in self.order:
                self.drought[c] = 0 if got.get(c) else self.drought[c] + 1
            if s == 7:
                self.discards = {c: int(n) for c, n in zip(post["seat_order"], post["discard_counts"]) if n}
            self._remember("roll", actor=actor, sum=s)
            for sp in self.bots:
                if s == 7:
                    f = {"subject": self._nm(actor, sp), "roller": self._nm(actor, sp), "dice": dice, "sum": s}
                    typ = "seven_mine" if actor == sp else "seven_yours" if actor == L else "seven_other"
                    out.append(self._mk(typ, sp, "you" if actor == L else "all", f, post))
                    if actor != sp:
                        out.append(self._plea(sp, actor, post, sig(sp) if sig else None))
                mine = got.get(sp, {})
                if sum(mine.values()) >= 3:
                    out.append(self._mk("big_production", sp, "all", {"subject": "me", "sum": s, "count": sum(mine.values()),
                                                                      "cards": mine}, post))
                need = self._got_need(sp, mine, "roll", post, pre_sig) if mine else None
                if need is not None:
                    out.append(need)
                yours = got.get(L, {})
                if sum(yours.values()) >= 4:
                    out.append(self._mk("your_production", sp, "you", {"subject": "you", "sum": s,
                                                                       "count": sum(yours.values()), "cards": yours}, post))
                if self.drought[sp] >= 3 and self.drought[sp] % 3 == 0:
                    f = {"subject": "me", "rolls": self.drought[sp]}
                    meta = self._odds_meta(f, sig(sp) if sig else None)
                    out.append(self._mk("drought", sp, "all", f, post, meta=meta))
            for c in self.order:
                self._got_res(c, [r for r, k in got.get(c, {}).items() if k])
                for i in range(5):
                    self.waited[c][i] += 1
            if s == 7:
                out += self._deflects(actor, post, sig)

        elif t == "MOVE_ROBBER":
            tile = self.board.tiles[act["coord"]]
            owners = self.board.tile_owners(act["coord"], post["buildings"])
            victim = act["victim"]
            steal = next((e for e in events if e["kind"] == "steal"), None)
            again = victim is not None and victim == self.last_victim  # robbed in two robber moves in a row
            self.last_victim = victim
            self._remember("robber", actor=actor, victim=victim, resource=tile["resource"], number=tile["number"])
            for sp in self.bots:
                f = {"subject": self._nm(actor, sp), "mover": self._nm(actor, sp), "victim": self._nm(victim, sp),
                     "tile": {"resource": tile["resource"] or "desert", "number": tile["number"]},
                     "blocked": [self._nm(c, sp) for c in owners]}
                if again and victim == sp:
                    f["again"] = True
                # a stolen card is shared only when the speaker and the listener are thief and victim
                known = steal is not None and {steal["thief"], steal["victim"]} == {sp, L}
                f["stolen"] = steal["card"] if known else None
                if actor == sp:
                    meta = None
                    if victim is not None and pre_sig is not None:  # VA4 move reason: the victim's rank, its own view
                        f["victim_rank"] = pre_sig(sp).rank(victim)
                        meta = {"top": pre_sig(sp).top, "sig": pre_sig(sp).to_dict()}
                    out.append(self._mk("robber_by_me", sp, "you" if victim == L else "all", f, post,
                                        priority=victim == L, meta=meta))
                elif victim == sp or sp in owners:
                    typ = "you_robbed_me" if actor == L else "robber_on_me"
                    meta = self._odds_meta(f, sig(sp) if sig else None) if victim == sp else None
                    out.append(self._mk(typ, sp, "you" if actor == L else self._nm(actor, sp), f, post,
                                        priority=victim == sp and actor == L, meta=meta))
                    nl = self._not_leader(sp, actor, "rob", post, sig) if victim == sp else None
                    if nl is not None:
                        out.append(nl)

        elif t in ("BUILD_CITY", "BUILD_SETTLEMENT", "BUILD_ROAD") and not opening:
            kind = {"BUILD_CITY": "city", "BUILD_SETTLEMENT": "settlement", "BUILD_ROAD": "road"}[t]
            if kind != "road":
                self._remember("build", actor=actor, building=kind)
                targets += self._leader_targets(actor, "build", post, sig)
            if kind == "settlement":
                out += self._blocked(pre, post, actor, sig)
            for sp in self.bots:
                if actor == sp and kind != "road":
                    out.append(self._mk(f"my_{kind}", sp, "all", {"subject": "me", "building": kind,
                                                                   "vp": int(post["players"][sp]["victory_points"])}, post))
                elif actor == L:
                    p = post["players"][L]
                    f = {"subject": "you", "building": kind}
                    f.update({"road": int(p["longest_road_length"])} if kind == "road" else {"vp": int(p["victory_points"])})
                    out.append(self._mk(f"your_{kind}", sp, "you", f, post))

        elif t == "BUY_DEVELOPMENT_CARD":
            for sp in self.bots:
                if actor == sp:
                    out.append(self._mk("dev_bought_mine", sp, "all",
                                        {"subject": "me", "dev": int(post["players"][sp]["num_dev_cards"])}, post))
                elif actor == L:
                    out.append(self._mk("dev_bought_yours", sp, "you",
                                        {"subject": "you", "dev": int(post["players"][L]["num_dev_cards"])}, post))

        elif t in ("PLAY_KNIGHT_CARD", "PLAY_MONOPOLY", "PLAY_YEAR_OF_PLENTY", "PLAY_ROAD_BUILDING"):
            card = {"PLAY_KNIGHT_CARD": "knight", "PLAY_MONOPOLY": "monopoly", "PLAY_YEAR_OF_PLENTY": "year of plenty",
                    "PLAY_ROAD_BUILDING": "road building"}[t]
            self._remember("dev", actor=actor, card=card)
            if card == "knight":
                out += [self._plea(sp, actor, post, sig(sp) if sig else None) for sp in self.bots if sp != actor]
                out += self._deflects(actor, post, sig)
            for sp in self.bots:
                if actor not in (sp, L):
                    continue
                f: Dict[str, Any] = {"subject": self._nm(actor, sp), "card": card}
                if card == "knight":
                    f["knights"] = int(post["players"][actor]["played_dev"]["KNIGHT"])
                elif card == "monopoly":
                    m = next((e for e in events if e["kind"] == "monopoly"), None)
                    f["resource"] = act["resource"]
                    if m is not None:
                        f["total"] = m["total"]
                        f["taken"] = {self._nm(c, sp): n for c, n in m["per_victim"].items() if n}
                elif card == "road building":
                    f["building"] = "road"
                elif card == "year of plenty":
                    y = next((e for e in events if e["kind"] == "year_of_plenty"), None)
                    f["cards"] = y["cards"] if y else {}
                typ = "dev_played_mine" if actor == sp else "dev_played_yours"
                out.append(self._mk(typ, sp, "all" if actor == sp else "you", f, post))

        elif t == "OFFER_TRADE" and actor != L and "give" in act:
            to = act.get("to")
            for sp in self.bots:
                if actor == sp:
                    f = {"subject": "me", "give": act["give"], "get": act["get"],
                         "to": self._nm(to, sp) if to else "everyone"}
                    out.append(self._mk("offer_mine", sp, "you" if to == L else "all" if to is None else self._nm(to, sp),
                                        f, post))

        elif t in ("ACCEPT_TRADE", "REJECT_TRADE") and act.get("offerer") == L and actor != L:
            yes = t == "ACCEPT_TRADE"
            f = {"subject": "me", "answer": "yes" if yes else "no", "you_give": act["give"], "you_get": act["get"],
                 "typed": bool(act.get("typed")), "to_me": act.get("to") in (None, actor)}
            w = why(actor) if why else None
            out.append(self._mk("answer_yours", actor, "you", f, post, priority=yes,
                                meta=self._answer_meta(f, w, self._vp(post, L)) if w and f["to_me"] else None))

        elif t == "CONFIRM_TRADE" and "offerer" in act:
            o, p = act["offerer"], act["partner"]
            self._remember("trade", actor=o, partner=p)
            for sp, got, other in ((o, act["get"], p), (p, act["give"], o)):  # VA4: a needed card from a trade
                need = self._got_need(sp, got, "trade", post, pre_sig, partner=other) if sp in self.bots else None
                if need is not None:
                    out.append(need)
                self._got_res(sp, [r for r, k in got.items() if k])
            if L not in (o, p):
                out.append(self._mk("trade_bots", o, self._nm(p, o), {"subject": "me", "partner": self._nm(p, o),
                                                                     "i_gave": act["give"], "i_got": act["get"]}, post))
            if L in (o, p):
                sp = p if o == L else o
                gave, got = (act["give"], act["get"]) if sp == o else (act["get"], act["give"])
                out.append(self._mk("trade_done", sp, "you", {"subject": "me", "partner": "you", "i_gave": gave,
                                                               "i_got": got}, post))

        elif t == "END_TURN":
            nxt = post["current_player"]  # VA4: a bot in a drought asks for its number before it rolls
            if (sig is not None and nxt in self.bots and not post["players"][nxt].get("has_rolled")
                    and self.drought[nxt] >= DROUGHT_PLEA and sig(nxt).number is not None):
                sg = sig(nxt)
                out.append(self._mk("roll_plea", nxt, "all", {"subject": "me", "number": sg.number,
                                                              "rolls": self.drought[nxt]}, post,
                                    meta={"bluff_kind": "need", "field": "number", "truth": sg.number,
                                          "alts": [sg.decoy] if sg.decoy is not None else [], "sig": sg.to_dict()}))

        elif t == "DISCARD_RESOURCE" and actor in self.discards:
            k = self.discards.pop(actor)
            for sp in self.bots:
                if actor == sp:
                    out.append(self._mk("discard_mine", sp, "all", {"subject": "me", "count": k}, post))
                elif actor == L:
                    out.append(self._mk("discard_yours", sp, "you", {"subject": "you", "count": k}, post))

        out += self._standings(pre, post, winner, sig, targets)
        best: Dict[str, Intent] = {}  # one gang-up call per bot: a VP milestone, else a title, else a build
        order = {"vp": 0, "title": 1, "build": 2}
        for it in targets:
            if it.speaker not in best or order[it.facts["event"]] < order[best[it.speaker].facts["event"]]:
                best[it.speaker] = it
        return out + [best[sp] for sp in self.bots if sp in best]

    def _blocked(self, pre: Dict[str, Any], post: Dict[str, Any], actor: str, sig=None) -> List[Intent]:
        """Bots whose open settlement spot (reached by their roads) ``actor``'s new settlement took, or whose
        road it cut (the bot's road length dropped)."""
        out: List[Intent] = []
        for sp in self.bots:
            if sp == actor:
                continue
            lost = set(self.board.open_spots(sp, pre["buildings"], pre["roads"])) - set(
                self.board.open_spots(sp, post["buildings"], post["roads"]))
            cut = int(post["players"][sp]["longest_road_length"]) < int(pre["players"][sp]["longest_road_length"])
            if lost or cut:
                out.append(self._mk("blocked", sp, self._nm(actor, sp), {"subject": self._nm(actor, sp),
                                    "blocker": self._nm(actor, sp), "what": "road" if cut else "spot",
                                    "building": "settlement"}, post))
                nl = self._not_leader(sp, actor, "block", post, sig)
                if nl is not None:
                    out.append(nl)
        return out

    def _standings(self, pre, post, winner, sig=None, targets: Optional[List[Intent]] = None) -> List[Intent]:
        """Longest road / largest army changes, VP milestones and game over (any action can cause them). VA4: a title
        or a 7, 8 or 9 VP milestone of a bot's top threat goes to ``targets`` (gang-up calls); a bot at 8+ makes no
        VP line of its own; kingmaker declarations come after any VP or title change."""
        out: List[Intent] = []
        targets = [] if targets is None else targets
        L = self.listener
        changed = False
        for flag, pfx, stat, key in (("has_road", "lr", "longest_road_length", "length"),
                                     ("has_army", "la", "KNIGHT", "knights")):
            h0, h1 = holder(pre, flag), holder(post, flag)
            if h0 == h1:
                continue
            changed = True
            targets += self._leader_targets(h1, "title", post, sig)
            self._remember("title", actor=h1, previous=h0, title="longest road" if pfx == "lr" else "largest army")
            for sp in self.bots:
                typ = (f"{pfx}_mine" if h1 == sp else f"{pfx}_lost" if h0 == sp else f"{pfx}_yours" if h1 == L
                       else f"{pfx}_other" if h1 is not None else None)
                if typ is None:
                    continue
                f = {"subject": self._nm(h1, sp) if h1 else self._nm(h0, sp), "holder": self._nm(h1, sp),
                     "previous": self._nm(h0, sp)}
                if pfx == "lr":
                    f["building"] = "road"
                if h1 is not None:
                    p = post["players"][h1]
                    f[key] = int(p["played_dev"]["KNIGHT"] if stat == "KNIGHT" else p[stat])
                out.append(self._mk(typ, sp, "you" if L in (h0, h1) else "all", f, post))
        for c in post["seat_order"]:
            vp = int(post["players"][c]["victory_points"])
            changed = changed or vp != int(pre["players"][c]["victory_points"])
            done = self.vp_flag.get(c, 0)
            level = next((m for m in (VP_MINE, VP_THREAT, VP_TARGET) if vp >= m), 0)
            if level > done and winner is None:
                self.vp_flag[c] = level
                self._remember("vp", actor=c, vp=vp)
                targets += self._leader_targets(c, "vp", post, sig)
        if changed and winner is None:
            out += self._kingmakers(post, sig)
        if winner is not None:
            self._remember("win", actor=winner)
            for sp in self.bots:
                typ = "win_mine" if winner == sp else "win_yours" if winner == L else "win_other"
                f = {"subject": self._nm(winner, sp), "winner": self._nm(winner, sp)}
                if winner != sp and int(post["players"][sp]["victory_points"]) >= VP_MINE:
                    f["close"] = True  # lost the game one point short
                out.append(self._mk(typ, sp, "you" if winner == L else "all", f, post))
        return out
