"""Intent extraction (Spec VA0): what each bot could say something about after an applied action.

Input is the shared view only (shared.py): public state before and after the action, the public
action and the shared events. ``IntentExtractor`` keeps a little public history (drought streaks,
VP milestones, pending discards) and is stepped on EVERY applied action, including replays, so a
resumed game rebuilds the same state. All iteration is in seat order (no hash order).

Facts name players relative to the speaker: "me" (the speaker), "you" (the listener, the human seat)
and colour names ("Red") for everyone else. Every intent carries ``table`` (public stats of every
player) and the longest road / largest army holders, so the validator can check subject-tied claims.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from catan_rl.voice.shared import StaticBoard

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
         "vp_threat", "vp_mine", "win_mine", "win_yours", "win_other", "reply")
RANK = {t: i for i, t in enumerate(("reply", "win_mine", "win_yours", "win_other", "trade_done", "answer_yours",
                                    "robber_by_me", "you_robbed_me", "robber_on_me", "lr_mine", "lr_lost", "lr_yours",
                                    "lr_other", "la_mine", "la_lost", "la_yours", "la_other", "vp_mine", "vp_threat",
                                    "my_city", "your_city", "my_settlement", "your_settlement", "dev_played_mine",
                                    "dev_played_yours", "seven_mine", "seven_yours", "seven_other", "big_production",
                                    "drought", "discard_mine", "discard_yours", "dev_bought_mine", "dev_bought_yours",
                                    "offer_mine", "my_placement", "your_placement", "your_production", "your_road",
                                    "greeting"))}
VP_THREAT, VP_MINE = 8, 9


@dataclass(frozen=True)
class Intent:
    type: str
    speaker: str  # bot colour (engine value, e.g. "BLUE")
    listener: str  # the human's colour
    addressee: str  # "you", "all" or a player name ("Red")
    facts: Dict[str, Any]
    priority: bool
    message: Optional[str] = field(default=None)  # the human's chat line (reply only): context, never a fact source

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


class IntentExtractor:
    """Candidate intents for every bot after each action (before the talk-rate filter)."""

    def __init__(self, order: List[str], listener: str, board: StaticBoard):
        self.order, self.listener, self.board = list(order), listener, board
        self.bots = [c for c in self.order if c != listener]
        self.drought = {c: 0 for c in self.order}
        self.vp_flag: Dict[str, int] = {}  # colour -> highest milestone announced (8, 9)
        self.discards: Dict[str, int] = {}  # colour -> cards it must discard for the current 7 (public)

    # ------------------------------------------------------------------ helpers
    def _nm(self, c, sp):
        return name_for(c, sp, self.listener)

    def _mk(self, typ: str, sp: str, addressee: str, facts: Dict[str, Any], pub, priority: Optional[bool] = None,
            message: Optional[str] = None) -> Intent:
        f = dict(facts)
        f["table"] = table(pub, sp, self.listener)
        f["longest_road"] = self._nm(holder(pub, "has_road"), sp)
        f["largest_army"] = self._nm(holder(pub, "has_army"), sp)
        return Intent(typ, sp, self.listener, addressee, f, typ in PRIORITY_TYPES if priority is None else priority,
                      message)

    def greetings(self, pub: Dict[str, Any]) -> List[Intent]:
        return [self._mk("greeting", sp, "all", {}, pub) for sp in self.bots]

    def reply(self, pub: Dict[str, Any], speaker: str, message: str) -> Intent:
        return self._mk("reply", speaker, "you", {}, pub, message=message)

    # ------------------------------------------------------------------ main step
    def step(self, pre: Dict[str, Any], post: Dict[str, Any], act: Dict[str, Any], events: List[Dict[str, Any]],
             winner: Optional[str]) -> List[Intent]:
        out: List[Intent] = []
        t, actor, L = act["type"], act["actor"], self.listener
        opening = pre["is_initial_build_phase"]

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
            for sp in self.bots:
                if s == 7:
                    f = {"subject": self._nm(actor, sp), "roller": self._nm(actor, sp), "dice": dice, "sum": s}
                    typ = "seven_mine" if actor == sp else "seven_yours" if actor == L else "seven_other"
                    out.append(self._mk(typ, sp, "you" if actor == L else "all", f, post))
                mine = got.get(sp, {})
                if sum(mine.values()) >= 3:
                    out.append(self._mk("big_production", sp, "all", {"subject": "me", "sum": s, "count": sum(mine.values()),
                                                                      "cards": mine}, post))
                yours = got.get(L, {})
                if sum(yours.values()) >= 4:
                    out.append(self._mk("your_production", sp, "you", {"subject": "you", "sum": s,
                                                                       "count": sum(yours.values()), "cards": yours}, post))
                if self.drought[sp] >= 3 and self.drought[sp] % 3 == 0:
                    out.append(self._mk("drought", sp, "all", {"subject": "me", "rolls": self.drought[sp]}, post))

        elif t == "MOVE_ROBBER":
            tile = self.board.tiles[act["coord"]]
            owners = self.board.tile_owners(act["coord"], post["buildings"])
            victim = act["victim"]
            steal = next((e for e in events if e["kind"] == "steal"), None)
            for sp in self.bots:
                f = {"subject": self._nm(actor, sp), "mover": self._nm(actor, sp), "victim": self._nm(victim, sp),
                     "tile": {"resource": tile["resource"] or "desert", "number": tile["number"]},
                     "blocked": [self._nm(c, sp) for c in owners]}
                # a stolen card is shared only when the speaker and the listener are thief and victim
                known = steal is not None and {steal["thief"], steal["victim"]} == {sp, L}
                f["stolen"] = steal["card"] if known else None
                if actor == sp:
                    out.append(self._mk("robber_by_me", sp, "you" if victim == L else "all", f, post,
                                        priority=victim == L))
                elif victim == sp or sp in owners:
                    typ = "you_robbed_me" if actor == L else "robber_on_me"
                    out.append(self._mk(typ, sp, "you" if actor == L else self._nm(actor, sp), f, post,
                                        priority=victim == sp and actor == L))

        elif t in ("BUILD_CITY", "BUILD_SETTLEMENT", "BUILD_ROAD") and not opening:
            kind = {"BUILD_CITY": "city", "BUILD_SETTLEMENT": "settlement", "BUILD_ROAD": "road"}[t]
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
            f = {"subject": "me", "answer": "yes" if yes else "no", "you_give": act["give"], "you_get": act["get"]}
            out.append(self._mk("answer_yours", actor, "you", f, post, priority=yes))

        elif t == "CONFIRM_TRADE" and "offerer" in act:
            o, p = act["offerer"], act["partner"]
            if L in (o, p):
                sp = p if o == L else o
                gave, got = (act["give"], act["get"]) if sp == o else (act["get"], act["give"])
                out.append(self._mk("trade_done", sp, "you", {"subject": "me", "partner": "you", "i_gave": gave,
                                                               "i_got": got}, post))

        elif t == "DISCARD_RESOURCE" and actor in self.discards:
            k = self.discards.pop(actor)
            for sp in self.bots:
                if actor == sp:
                    out.append(self._mk("discard_mine", sp, "all", {"subject": "me", "count": k}, post))
                elif actor == L:
                    out.append(self._mk("discard_yours", sp, "you", {"subject": "you", "count": k}, post))

        out += self._standings(pre, post, winner)
        return out

    def _standings(self, pre, post, winner) -> List[Intent]:
        """Longest road / largest army changes, VP milestones and game over (any action can cause them)."""
        out: List[Intent] = []
        L = self.listener
        for flag, pfx, stat, key in (("has_road", "lr", "longest_road_length", "length"),
                                     ("has_army", "la", "KNIGHT", "knights")):
            h0, h1 = holder(pre, flag), holder(post, flag)
            if h0 == h1:
                continue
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
            done = self.vp_flag.get(c, 0)
            if vp >= VP_THREAT and done < VP_THREAT:
                self.vp_flag[c] = VP_THREAT
                for sp in self.bots:
                    if sp != c:
                        out.append(self._mk("vp_threat", sp, "you" if c == L else "all",
                                            {"subject": self._nm(c, sp), "player": self._nm(c, sp), "vp": vp}, post))
            if vp >= VP_MINE and self.vp_flag.get(c, 0) < VP_MINE and c in self.bots:
                self.vp_flag[c] = VP_MINE
                out.append(self._mk("vp_mine", c, "all", {"subject": "me", "vp": vp}, post))
        if winner is not None:
            for sp in self.bots:
                typ = "win_mine" if winner == sp else "win_yours" if winner == L else "win_other"
                out.append(self._mk(typ, sp, "you" if winner == L else "all",
                                    {"subject": self._nm(winner, sp), "winner": self._nm(winner, sp)}, post))
        return out
