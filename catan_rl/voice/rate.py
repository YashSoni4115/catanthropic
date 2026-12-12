"""Talk-rate policy (Spec VA2): only big moments speak, plus exchanges; target 15-25 bot lines per game.

Every candidate intent gets a chance ``prob(intent)`` (by type and facts: being robbed beats a tile hit, being
robbed twice in a row beats being robbed), times the bot's chattiness. Robber pleas at most ``MAX_PLEAS`` bots,
greetings at most 2 of 3 bots (director); VA2's leader callouts are retired since VA4 (gang-up calls below). Optional lines respect a
per-bot ``COOLDOWN`` (actions since the bot's last line) unless the chance is 1. At most
``MAX_LINES_PER_ACTION`` event lines per action; exchanges come on top (director). Soft cap (PM decisions
2026-12-11): once a game has ``SOFT_CAP`` unprompted bot lines (event lines and exchanges; the human drives replies and
idle nudges, so they never count and are never suppressed), only game over and a robbery or a block between the human
and the speaking bot may still speak; no exchanges (director). The only state is the stored chat, so a resumed game
behaves the same; draws come from the voice RNG (seed, action, seat).

VA4: each bot decides alone what it wants to say (``plan``: its own candidates, its own stream, public state), and
``Budget`` serves the wishes in a public order, counting only lines actually served, so one bot's private signals
never shape another bot's line (the per-bot leak rule). At most one gang-up call per action (``leader_target``), robber
pleas and deflections share the ``MAX_PLEAS`` slots, silence for a bot's own opening settlements, routine trades and
dev buys (they never speak), a bot at 8+ visible VP only says must-say lines (game over; replies and idle nudges come
through their own paths), and quiet mode keeps only answers to your offers, a needed card from a trade with you, and
game over. The soft cap is 26 so a game stays within 30 unprompted lines: no action carries a game past it, past it at
most ``MAX_AFTER_CAP`` fight lines (one fewer while the game has had no exchange: the forced game-over exchange takes
it), then only game over.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from catan_rl.voice.intents import NEAR_WIN, RANK, Intent
from catan_rl.voice.profile import RATE_STREAM, VoiceProfile, voice_rng

MAX_LINES_PER_ACTION = 2
MAX_PLEAS = 2
COOLDOWN = 15  # actions between a bot's optional lines
SOFT_CAP = 26  # unprompted bot lines in a game, then only the lines in after_cap() (VA4: 28 -> 26, max 30)
MAX_AFTER_CAP = 2  # VA4: fight lines a capped game still says; then only game over (Budget: at most 30 a game)
PROMPTED = ("reply", "idle_nudge")  # lines the human drives: never counted toward the cap, never suppressed
P: Dict[str, float] = {
    "robber_plea": 0.025, "blocked": 0.75, "win_mine": 1.0, "win_yours": 1.0,
    "win_other": 1.0, "lr_mine": 0.45, "la_mine": 0.45, "lr_lost": 0.45, "la_lost": 0.45, "lr_yours": 0.25, "la_yours": 0.25,
    "lr_other": 0.06, "la_other": 0.06, "answer_yours": 0.15, "big_production": 0.04,
    "drought": 0.06, "my_city": 0.05, "my_settlement": 0.02, "your_city": 0.05, "your_settlement": 0.02, "your_road": 0.01,
    "your_production": 0.03, "dev_bought_yours": 0.04, "discard_mine": 0.06, "discard_yours": 0.03,
    "seven_mine": 0.02, "seven_yours": 0.02, "seven_other": 0.01, "your_placement": 0.05,
    # VA4 (Spec VA4 item 3); silent: my_placement, trade_bots, trade_done, dev_bought_mine, offer_mine (absent: 0)
    "robber_deflect": 0.1, "robbed_not_leader": 0.35, "kingmaker": 1.0, "got_need": 0.07, "roll_plea": 0.3,
}
LEADER_TARGET = {"vp": 0.5, "title": 0.3, "build": 0.07}  # a caller's chance (x chattiness), by what the target did
MUST_SAY = ("win_mine", "win_yours", "win_other")  # a bot at 8+ visible VP says only these (plus replies and nudges)
QUIET = ("answer_yours", "win_mine", "win_yours", "win_other")  # quiet mode (plus a needed card from your trade)


def prob(i: Intent) -> float:
    f, t = i.facts, i.type
    if t in ("robber_on_me", "you_robbed_me"):
        if f.get("victim") == "me":
            return 0.45 if f.get("again") else 0.1 if t == "robber_on_me" else 0.4
        return 0.015  # the robber only sits on one of the bot's tiles
    if t == "robber_by_me":
        return 0.2 if f.get("victim") == "you" else 0.08 if f.get("victim") else 0.0
    if t == "dev_played_yours":
        return 0.8 if (f.get("taken") or {}).get("me") else 0.06
    if t == "dev_played_mine":
        return 0.35 if f.get("card") == "monopoly" else 0.05
    if t in ("win_yours", "win_other") and f.get("close"):
        return 1.0
    if t == "answer_yours":  # VA5: only bots you asked answer; an offer you typed is answered always
        return 0.0 if not f.get("to_me", True) else 1.0 if f.get("typed") else 0.05 if f.get("answer") == "no" else 0.15
    return P.get(t, 0.0)


def must_say(i: Intent) -> bool:
    """Game over, and (VA5) the answer to an offer you typed: always said, in quiet mode, near a win and past the cap."""
    return i.type in MUST_SAY or (i.type == "answer_yours" and bool(i.facts.get("typed")) and i.facts.get("to_me", True))


def near_win(i: Intent) -> bool:
    """The speaker sits at 8+ visible VP (public, from the intent's table)."""
    return int(i.facts["table"]["me"]["vp"]) >= NEAR_WIN


def quiet_ok(i: Intent) -> bool:
    return i.type in QUIET or (i.type == "got_need" and i.facts.get("via") == "trade" and i.facts.get("partner") == "you")


def last_spoke(chat: Sequence[dict]) -> Dict[str, int]:
    """Action index of each bot's latest line (greetings at version 0 do not start a cooldown)."""
    out: Dict[str, int] = {}
    for line in chat:
        if line["kind"] == "bot" and int(line["n"]) > 0:
            out[line["color"]] = int(line["n"])
    return out


def unprompted(chat: Sequence[dict]) -> List[dict]:
    """The game's unprompted bot lines (event lines and exchanges), oldest first. Answers to an offer you typed are
    prompted (VA5): you started them."""
    return [x for x in chat if x.get("kind") == "bot" and x.get("intent") not in PROMPTED and not x.get("typed")]


def capped(chat: Sequence[dict]) -> bool:
    """The game has said ``SOFT_CAP`` unprompted bot lines (event lines and exchanges)."""
    return len(unprompted(chat)) >= SOFT_CAP


def fights_after_cap(chat: Sequence[dict]) -> int:
    """Fight lines said once the game was capped (game over and the forced game-over exchange aside)."""
    return sum(1 for x in unprompted(chat)[SOFT_CAP:] if x.get("intent") not in MUST_SAY + ("exchange",))


def after_cap(i: Intent) -> bool:
    """An event line a capped game still says (at its usual chance): game over, the human stealing from the speaking
    bot, the speaking bot stealing from the human, the human's settlement blocking the speaking bot."""
    f = i.facts
    return (i.type in ("win_mine", "win_yours", "win_other") or (i.type == "you_robbed_me" and f.get("victim") == "me")
            or (i.type == "robber_by_me" and f.get("victim") == "you") or (i.type == "blocked" and f.get("blocker") == "you"))


PLEA_TYPES = ("robber_deflect", "robber_plea")


def plan(cands: List[Intent], n: int, seed: int, seats: Dict[str, int], profiles: Dict[str, VoiceProfile],
         chat: Sequence[dict], quiet: bool = False) -> List[Intent]:
    """What each bot wants to say at action ``n``: at most one intent a bot, decided by that bot alone from its own
    candidates, its own voice-RNG stream (seed, action, seat) and public state (VA4: another bot's private signals
    never shape its line). In serving order: ``RANK``, then this action's public seat order. ``Budget`` serves them."""
    cands = [i for i in cands if must_say(i) or not near_win(i)]  # VA4: a bot at 8+ stays quiet
    if quiet:
        cands = [i for i in cands if quiet_ok(i)]
    if capped(chat):
        cands = [i for i in cands if after_cap(i) or must_say(i)]
    last = last_spoke(chat)
    order = sorted(set(seats.values()))  # every seat (0-3 in a game): one permutation an action, always drawn
    pos = {order[j]: k for k, j in enumerate(voice_rng(RATE_STREAM, seed, n, 9).permutation(len(order)).tolist())}
    wishes = []
    for c in sorted({i.speaker for i in cands}, key=lambda x: seats[x]):
        w = _wish([i for i in cands if i.speaker == c], voice_rng(RATE_STREAM, seed, n, seats[c]), profiles[c],
                  c not in last or n - last[c] >= COOLDOWN)
        if w is not None:
            wishes.append(w)
    return sorted(wishes, key=lambda i: (RANK[i.type], pos[seats[i.speaker]]))


def _wish(mine: List[Intent], rng, profile: VoiceProfile, rested: bool) -> Optional[Intent]:
    """One bot's line at this action, if any: a gang-up call (its chance by what the target did), else a robber
    deflection or plea, else its other candidates by ``RANK``. Optional lines wait out the cooldown; a must-say moment
    (chance 1) ignores chattiness and cooldown."""
    def chance(p: float) -> float:
        return min(1.0, p * profile.chattiness)
    for i in mine:  # VA5: the answer to an offer you typed comes before anything else the bot could say
        if i.type == "answer_yours" and must_say(i):
            return i
    for i in mine:  # the extractor makes at most one gang-up call a bot
        if i.type == "leader_target" and rng.random() < chance(LEADER_TARGET[i.facts["event"]]):
            return i
    for i in sorted((i for i in mine if i.type in PLEA_TYPES), key=lambda i: i.type != "robber_deflect"):
        if rested and rng.random() < chance(prob(i)):
            return i
    for i in sorted((i for i in mine if i.type != "leader_target" and i.type not in PLEA_TYPES), key=lambda i: RANK[i.type]):
        u = rng.random()
        if prob(i) >= 1.0 or (rested and u < chance(prob(i))):
            return i
    return None


class Budget:
    """What one action may still say, counted on lines actually served (VA4: a wish that does not realize takes no
    slot, so a line only one bot wanted never shapes another bot's): at most ``MAX_LINES_PER_ACTION`` lines, one gang-up
    call, ``MAX_PLEAS`` pleas and deflections, and the soft cap's room. Below the cap the room is what is left of it;
    past it, ``MAX_AFTER_CAP`` fight lines, one fewer while the game has had no exchange (the forced game-over exchange
    takes it), so a game says at most 30 unprompted lines. Game over always speaks."""

    def __init__(self, chat: Sequence[dict]):
        said = len(unprompted(chat))
        if said < SOFT_CAP:
            self.room = SOFT_CAP - said
        else:
            self.room = MAX_AFTER_CAP - fights_after_cap(chat) - (0 if any(x.get("intent") == "exchange" for x in chat) else 1)
        self.lines = self.calls = self.pleas = 0

    def admits(self, i: Intent) -> bool:
        return (self.lines < MAX_LINES_PER_ACTION and not (i.type == "leader_target" and self.calls)
                and not (i.type in PLEA_TYPES and self.pleas >= MAX_PLEAS) and (must_say(i) or self.room > 0))

    def served(self, i: Intent) -> None:
        self.lines += 1
        self.calls += i.type == "leader_target"
        self.pleas += i.type in PLEA_TYPES
        self.room -= not must_say(i)


def select(cands: List[Intent], n: int, seed: int, seats: Dict[str, int], profiles: Dict[str, VoiceProfile],
           chat: Sequence[dict], quiet: bool = False) -> List[Intent]:
    """The lines ``plan`` and ``Budget`` serve when every line realizes (tests and tools)."""
    budget, out = Budget(chat), []
    for i in plan(cands, n, seed, seats, profiles, chat, quiet):
        if budget.admits(i):
            budget.served(i)
            out.append(i)
    return out
