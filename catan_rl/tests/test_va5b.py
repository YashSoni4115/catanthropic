"""Spec VA5b gates: replies that listen (understand the message, plan the responders and stances, then phrase).

Seeds (docs/baselines.md): VA5b test-only 301200-301299: the on-topic, truth and bluff simulations 301200-301219 (leak
probes in 301200-301205, the payload check on 301200's game), no-regress 301220-301223, hash seeds 301224, quiet mode
301226, unit tests 301250-301254. The latency eval (scripts/va5b_reply_eval.py, with the model) uses 301230-301249; the
confirmation runs on fresh seeds (scripts/va5b_confirm.py) 301260-301279 and 301280-301299. The labelled
understanding set (catan_rl/voice/labels/va5b_messages.jsonl) uses no seeds; it was written and committed before any
understanding code, and the test below freezes it. Yash's two real messages are replayed in his real game (a fixture
copied read-only from his saved game). No test loads a model. Gate definitions: docs/voice.md ("VA5b gate definitions").
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from catanatron.models.enums import ActionType
from catanatron.models.player import Color

from catan_rl.tests.test_voice import _redeal, human_step
from catan_rl.voice import phrase, reply_plan, templates, understand
from catan_rl.voice import understand_labels as U
from catan_rl.voice.backends import LLMBackend, OffBackend, TemplateBackend
from catan_rl.voice.shared import public_state
from catan_rl.voice.templates import ENTRY_BY_TID
from catan_rl.web.app import create_app
from catan_rl.web.session import GameSession, seat_order

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "va5b_real_game.json"
L2 = ["L2"] * 3
SIM_SEEDS = range(301200, 301220)

LABELS_SHA256 = "7d210b4d1c09f0dd058a133fb06dd02da3f058b2514fa19f599eec02203368ec"  # the committed set, never edited
# catan_rl/voice/understand.py as frozen before its one held-out scoring (docs/voice.md): a change is post-gate and must
# be disclosed there, with this sha updated in the same commit
UNDERSTAND_SHA256 = "fdfb95f3a9f040fdf2548180bd3662cbffabfe275bc88125d524b6645fee30e7"  # VA5d post-gate change (docs/voice.md): 0 of the 209 labelled readings change


def test_labelled_set_is_frozen_and_split_50_50():
    with open(U.PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == LABELS_SHA256
    rows = U.load()
    assert len(rows) >= 160 and sum(r["kind"] == "trap" for r in rows) >= 30, len(rows)
    assert len({r["text"] for r in rows}) == len(rows) and len({r["id"] for r in rows}) == len(rows)
    real = {r["text"] for r in rows if r["real"]}
    assert real == {"get this guy orange bro", "chill Im not winning"}
    sp = U.split(rows)
    assert not {r["id"] for r in sp["dev"]} & {r["id"] for r in sp["heldout"]}
    for k in U.KINDS:
        d, h = (sum(r["kind"] == k for r in sp[s]) for s in ("dev", "heldout"))
        assert d + h == sum(r["kind"] == k for r in rows) and abs(d - h) <= 1, (k, d, h)
    for r in rows:
        lab = r["label"]
        assert lab["act"] in U.ACTS, r
        assert set(lab["targets"]) <= set(U.BOTS) | {"leader"} and U.HUMAN not in lab["targets"], r
        assert lab["addressee"] in (None,) + U.BOTS, r
        assert (r.get("context") or {}).get("focus") in (None,) + U.BOTS, r


def test_understanding_module_is_the_frozen_one():
    with open(understand.__file__, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == UNDERSTAND_SHA256


def test_va5b_understanding_rules_keep_their_recorded_numbers():
    """Regression guard (the gate itself was the one held-out scoring of the served pipeline, docs/voice.md): the
    rules alone keep at least the numbers recorded for the frozen code on both halves."""
    from catan_rl.voice import understand as R
    sp = U.split(U.load())
    read = lambda text, focus: R.read_rules(text, U.BOTS, focus)
    dev, held = U.score(read, sp["dev"]), U.score(read, sp["heldout"])
    assert dev["act"] == dev["target"] == dev["trap"] == 1.0, dev["misses"]
    assert round(held["act"] * held["n"]) >= 102 and round(held["target"] * held["target_n"]) >= 45, held["misses"]
    assert round(held["trap"] * held["trap_n"]) >= 30 and held["false_targets"] == 0.0, held["misses"]


# ---------------------------------------------------------------- helpers
def white_seat(seed: int) -> int:
    return seat_order(seed).index("WHITE")


def script(n: int = 200) -> List[Dict[str, Any]]:
    """The scripted messages: held-out messages without a pronoun context, shuffled once, cycled to ``n``."""
    rows = [r for r in U.split(U.load())["heldout"] if not r.get("context")]
    random.Random(301200).shuffle(rows)
    return [rows[k % len(rows)] for k in range(n)]


def truth_hook(s: GameSession) -> None:
    """Ground truth for every reply, read before the bots answer (test side, read only): the public state from the
    engine, and each bot's ranking from a fresh signal source (never the director's own reading)."""
    orig, s.truth = s.voice.human, []

    def hooked(n, text, pub, reply=True, sig=None):
        st = s.env.game.state
        src = s._signal_source()
        s.truth.append({"pub": public_state(st, Color(s.human)), "rank": {c: list(src.get(c).ranking) for c in s.voice.bots},
                        "robbers": robbers_of(st, s.human)})
        out = orig(n, text, pub, reply=reply, sig=sig)
        s.truth[-1]["lines"] = out[1:]
        return out
    s.voice.human = hooked


def robbers_of(st, human: str) -> set:
    """Every other player that robbed ``human`` so far in any sense "why did u rob me" can mean, from the engine's
    action records: stole from them, put the robber on a tile with one of their buildings then, played a Monopoly."""
    nodes, out, tiles = set(), set(), st.board.map.land_tiles
    for r in st.action_records:
        a, c = r.action, r.action.color.value
        if a.action_type == ActionType.BUILD_SETTLEMENT and c == human:
            nodes.add(a.value)
        elif a.action_type == ActionType.MOVE_ROBBER and c != human:
            coord, victim = a.value
            if (victim is not None and victim.value == human) or nodes & set(tiles[coord].nodes.values()):
                out.add(c)
        elif a.action_type == ActionType.PLAY_MONOPOLY and c != human:
            out.add(c)
    return out


def talk_play(seed: int, messages: List[Dict[str, Any]], backend=None, every: int = 25, hook=None, quiet: bool = False,
              max_steps: int = 5000, replier=None):
    """A full L2 game with you as white, typing the next scripted message every ``every`` actions while the game lasts.
    Returns (session, [(row, reply lines)])."""
    rng = random.Random(seed)
    s = GameSession("t", seed, white_seat(seed), L2, voice_backend=backend, replier=replier, quiet=quiet)
    if hook is not None:
        hook(s)
    said, queue, clock, k = [], list(messages), 0.0, 0
    while s.awaiting() != "over" and k < max_steps:
        k += 1
        if queue and s.version and s.version % every == 0 and (not said or said[-1][2] != s.version):
            row = queue.pop(0)
            clock += 2.0
            out = s.chat_human(row["text"], now=clock)
            said.append((row, out[1:], s.version))
            continue
        s.step_ai() if s.awaiting() == "ai" else human_step(s, rng)
    return s, [(r, lines) for r, lines, _ in said]


def named(text: str, speaker: str, human: str) -> set:
    """Engine colours a line names: colour words, you for u / ur / you, the speaker for i / im / me / my."""
    out = {n.upper() for n in phrase.names_in(text) if n != "you"}
    if "you" in phrase.names_in(text):
        out.add(human)
    if any(w in ("i", "im", "me", "my", "ive", "ill") for w in phrase._words(text)):
        out.add(speaker)
    return out


ROLE_OF = {"agree": "ack", "apology": "apology", "smalltalk": "small", "other": "other", "taunt": "comeback"}
QUESTION_ROLES = {"title", "count", "turn", "plan", "trade", "question"}  # the definition's kinds (generic: question)


def on_topic(row: Dict[str, Any], lines: List[Dict[str, Any]], human: str, pub: Dict[str, Any]) -> bool:
    """The pre-registered on-topic check (docs/voice.md): every line refers to the message (a) and names the threat it
    states (b)."""
    lab = row["label"]
    tg = [reply_plan.leader(pub, human) if t == "leader" else t.upper() for t in lab["targets"]]
    if not lines:
        return False
    for x in lines:
        nm = {n.upper() for n in phrase.names_in(x["text"]) if n != "you"} | (
            {human} if "you" in phrase.names_in(x["text"]) else set())
        if tg:
            a = bool(nm & set(tg)) or human in nm or x["color"] in tg
        elif lab["act"] == "defend":
            a = bool(nm)
        elif lab["act"] == "question":
            a = bool(nm) or x.get("plan") in QUESTION_ROLES
        else:
            a = x.get("plan") == ROLE_OF[lab["act"]]
        b = not x.get("bluffable") or x["said"] in nm
        if not (a and b):
            return False
    return True


def simulate(seeds) -> List[Tuple[GameSession, list]]:
    """The gate simulations (docs/voice.md): 10 scripted messages a game, templates, ground truth from the hook."""
    msgs = script(200)
    games, used = [], 0
    for seed in seeds:
        s, said = talk_play(seed, msgs[used:used + 10], backend=TemplateBackend(), hook=truth_hook)
        used += len(said)
        games.append((s, said))
    return games


@pytest.fixture(scope="module")
def sim():
    games = simulate(SIM_SEEDS)
    assert sum(len(said) for _, said in games) == 200
    return games


# ---------------------------------------------------------------- gates on the simulations
def on_topic_count(games) -> Tuple[int, int, list]:
    """(on-topic messages, messages, the misses) by the pre-registered check."""
    ok, n, bad = 0, 0, []
    for s, said in games:
        for (row, lines), t in zip(said, s.truth):
            n += 1
            if on_topic(row, lines, s.human, t["pub"]):
                ok += 1
            else:
                bad.append((row["text"], [(x["color"], x.get("plan"), x["text"]) for x in lines]))
    return ok, n, bad


def test_va5b_replies_are_on_topic(sim):
    """Gate: >= 95% of the 200 scripted messages get replies that refer to them and state the plan's threat."""
    ok, n, bad = on_topic_count(sim)
    print(f"\nVA5b on-topic {ok}/{n}; off: {bad[:8]}")
    assert n == 200 and ok / n >= 0.95, bad


def _who(w: str, speaker: str, human: str) -> Optional[str]:
    """The engine colour a (normalized) word names: a colour, you (u, ur, ...), the speaker (i, im, me, ...)."""
    if w in phrase.NAMES:
        return w.upper()
    return human if w in phrase.SECOND else speaker if w in phrase.FIRST else None


def _facts_true(x: Dict[str, Any], human: str, pub: Dict[str, Any], message: str = "") -> List[str]:
    """What a served line cites, checked against the public state (independent of the line's own facts). A number, a
    title or "the leader" belongs to the player named just before it (else just after): a number followed by "dev
    cards" is that player's dev-card count, by "cards" its resource cards, otherwise its visible VP (6 or more, apart
    from a count answer). Title answers name the holder of the title the message asks about, or "nobody"; turn
    answers name the current player."""
    errs: List[str] = []
    P, sp = pub["players"], x["color"]
    w = phrase._norm(x["text"])
    ments = [(k, _who(v, sp, human)) for k, v in enumerate(w) if _who(v, sp, human)]

    def subject(k):
        before = [c for j, c in ments if j < k]
        after = [c for j, c in ments if j > k]
        return before[-1] if before else after[0] if after else None
    for k, v in enumerate(w):
        if v.isdigit():
            c, nxt = subject(k), w[k + 1:k + 3]
            kind = "devs" if nxt[:1] == ["dev"] else "cards" if nxt[:1] in (["card"], ["cards"]) else "vp"
            if c is None:
                errs.append(f"number {v} with no player")
                continue
            have = {"devs": P[c]["num_dev_cards"], "cards": P[c]["num_resources"], "vp": P[c]["victory_points"]}[kind]
            if int(v) != int(have):
                errs.append(f"{kind} {v} for {c}, really {have}")
            elif kind == "vp" and int(v) < 6 and x.get("plan") != "count":
                errs.append(f"VP {v} cited below 6")
        for title, flag in ((("longest", "road"), "has_road"), (("largest", "army"), "has_army")):
            if tuple(w[k:k + 2]) == title and not (subject(k) and P[subject(k)][flag]):
                errs.append(f"{' '.join(title)} not held by {subject(k)}")
        if v == "leader":
            c, vp = subject(k), {d: int(p["victory_points"]) for d, p in P.items()}
            if c is None or any(vp[d] > vp[c] or (c == human and vp[d] == vp[c]) for d in vp if d != c):
                errs.append(f"{c} is not the leader")
    named_players = {c for _, c in ments}
    if x.get("plan") == "title":
        m = phrase._norm(message)
        flag = "has_road" if "road" in m else "has_army" if "army" in m else None
        if flag:
            holder = next((c for c in pub["seat_order"] if P[c][flag]), None)
            if (holder is None and "nobody" not in w) or (holder is not None and named_players != {holder}):
                errs.append(f"title answer names {sorted(named_players)}, holder {holder}")
    if x.get("plan") == "turn" and named_players != {pub["current_player"]}:
        errs.append(f"turn answer names {sorted(named_players)}, current {pub['current_player']}")
    return errs


def truth_errors(games) -> Tuple[int, list, list]:
    """(stating lines, false cited facts, wrong stances). A stated threat is the bot's real top threat unless the line
    is a recorded bluff (then its next-ranked player), and the line names it; a bot denies robbing you only if it
    never did."""
    false, wrong, stating = [], [], 0
    for s, said in games:
        for (row, lines), t in zip(said, s.truth):
            for x in lines:
                false += [(x["text"], e) for e in _facts_true(x, s.human, t["pub"], row["text"])]
                if x.get("stance") == "why_not_me" and x["color"] in t["robbers"]:
                    false.append((x["text"], f"{x['color']} did rob you"))
                if x.get("bluffable"):
                    stating += 1
                    rank = t["rank"][x["color"]]
                    if (x["truth"] != rank[0] or x["said"] != (rank[1] if x["bluff"] else rank[0])
                            or x["said"] not in named(x["text"], x["color"], s.human)):
                        wrong.append((x["text"], x["said"], x["truth"], x["bluff"], rank))
    return stating, false, wrong


def test_va5b_cited_facts_are_true_and_stances_follow_the_ranking(sim):
    """Gate: 0 false cited facts; a stated threat is the bot's real top threat unless the line is a recorded bluff
    (which names its next-ranked player), and every stating line names it."""
    stating, false, wrong = truth_errors(sim)
    assert stating >= 100 and not false and not wrong, (stating, false[:5], wrong[:5])


def bluff_fit(games) -> Tuple[int, float, float]:
    """(stating lines, the pooled realized bluff rate, the statement-weighted bluff index)."""
    st = [(x, s.voice.profiles[x["color"]].bluff) for s, said in games for _, lines in said for x in lines
          if x.get("bluffable") == "threat"]
    return len(st), sum(bool(x["bluff"]) for x, _ in st) / len(st), sum(b for _, b in st) / len(st)


def test_va5b_reply_bluffs_follow_the_bots_index(sim):
    n, rate, index = bluff_fit(sim)
    print(f"\nVA5b stating lines {n}, bluffs {rate:.3f}, index {index:.3f}")
    assert n >= 100 and abs(rate - index) <= 0.10


def test_va5b_claims_are_stored_and_never_reach_the_browser(sim, tmp_path):
    """Your claims about yourself are stored with the turn and your public state (for VA6); nothing of the reading,
    the plan, the stance or a bluff reaches the browser."""
    claims = [x for s, _ in sim for x in s.voice.chat if x["kind"] == "human" and x.get("claim")]
    assert claims and all({"kind", "turn", "vp", "cards", "leader"} <= set(x["claim"]) for x in claims)
    s = sim[0][0]
    s.gid = "va5bpayload"
    app = create_app(tmp_path / "s", tmp_path / "d")
    app.config["store"].put(s)
    q = app.test_client().get("/api/games/va5bpayload").get_json()
    assert all(set(x) == {"id", "n", "color", "kind", "text"} for x in q["chat"])
    blob = json.dumps({k: v for k, v in q.items() if k != "chat"})
    for w in ("reading", "claim", "stance", "bluff", "truth", "accused", "about"):
        assert f'"{w}"' not in blob, w


# ---------------------------------------------------------------- responders, real messages
def _reading(act, targets=(), addressee=None, mentions=()):
    return {"act": act, "targets": list(targets), "addressee": addressee, "mentions": list(mentions)}


class _Rng:
    """A fixed stand-in for the voice RNG: picks the first candidate, never piles on or backs."""
    def integers(self, n):
        return 0

    def random(self):
        return 0.99

    def permutation(self, n):
        import numpy as np
        return np.arange(n)


BOTS = ["RED", "BLUE", "ORANGE"]


@pytest.mark.parametrize("act,targets,addr,accusers,want", [
    ("recruit", ["ORANGE"], None, [], [("ORANGE", "pushback"), ("RED", "in_out")]),
    ("accuse", ["RED"], None, [], [("RED", "pushback"), ("BLUE", "in_out")]),
    ("recruit", ["ORANGE"], "red", [], [("RED", "in_out"), ("ORANGE", "pushback")]),
    ("accuse", ["RED"], "red", [], [("RED", "pushback"), ("BLUE", "in_out")]),
    ("recruit", ["WHITE"], None, [], [("RED", "you_lead")]),
    ("defend", [], None, ["ORANGE", "RED"], [("ORANGE", "defend"), ("RED", "defend")]),
    ("defend", [], "blue", ["ORANGE", "RED"], [("BLUE", "defend"), ("ORANGE", "defend")]),
    ("defend", ["RED"], None, ["ORANGE"], [("RED", "defend"), ("ORANGE", "defend")]),
    ("taunt", ["BLUE"], None, [], [("BLUE", "comeback")]),
    ("taunt", ["BLUE"], "orange", [], [("ORANGE", "pile_on"), ("BLUE", "comeback")]),
    ("question", [], None, [], [("RED", "who_winning")]),
    ("question", ["ORANGE"], None, [], [("ORANGE", "pushback")]),
    ("agree", [], None, [], [("ORANGE", "ack")]),
    ("apology", [], None, [], [("BLUE", "apology")]),
    ("smalltalk", [], "orange", [], [("ORANGE", "small")]),
    ("other", [], None, [], [("RED", "other")]),
])
def test_va5b_responders_per_act(act, targets, addr, accusers, want):
    """Who answers, by act (public): the target pushes back first and another bot says if it's in, the recent accusers
    answer a defence, an addressed bot always first; agree goes to the last speaker, an apology to the bot you robbed."""
    qk = "is_winning" if targets and act == "question" else "who_winning"
    steps = reply_plan.responders(_reading(act, [t.lower() for t in targets], addr), qk, "WHITE", BOTS, targets,
                                  accusers, None, "ORANGE", "BLUE", _Rng())
    assert [(st.bot, st.role) for st in steps] == want


def test_va5b_a_defence_nobody_provoked_goes_to_a_bot_that_sees_you_as_its_threat():
    steps = reply_plan.responders(_reading("defend"), "", "WHITE", BOTS, [], [], None, None, None, _Rng())
    assert [st.bot for st in steps] == BOTS and all(st.wish for st in steps)
    s = GameSession("u", 301250, white_seat(301250), L2, voice_backend=TemplateBackend(), replier=None)
    rank = {"RED": ["BLUE", "WHITE", "ORANGE"], "BLUE": ["WHITE", "RED", "ORANGE"], "ORANGE": ["RED", "BLUE", "WHITE"]}
    sig = lambda c: type("S", (), {"ranking": tuple(rank[c])})()
    s.voice._bluff_now = lambda c, reason=False: False
    out = s.voice.human(s.version, "im not winning", s._vpub, sig=sig)
    assert [(x["color"], x["stance"]) for x in out[1:]] == [("BLUE", "argue")]
    assert s.voice._accusers(s.version) == ["BLUE"]  # it argued: a later defence goes to it, as an accuser
    t = GameSession("u", 301250, white_seat(301250), L2, voice_backend=TemplateBackend(), replier=None)
    t.voice._bluff_now = lambda c, reason=False: False
    rank["BLUE"] = ["RED", "WHITE", "ORANGE"]  # nobody sees you as the threat: the first bot backs off, calmly
    out = t.voice.human(t.version, "leave me alone", t._vpub, sig=sig)
    assert [(x["color"], x["stance"]) for x in out[1:]] == [("RED", "calm")] and "my bad" not in out[1]["text"]
    # the pick follows each bot's real top threat, not what it will say: with every statement a bluff, blue (whose
    # real top threat is you) still answers, naming its second pick
    u = GameSession("u", 301250, white_seat(301250), L2, voice_backend=TemplateBackend(), replier=None)
    u.voice._bluff_now = lambda c, reason=False: True
    rank["BLUE"] = ["WHITE", "RED", "ORANGE"]
    out = u.voice.human(u.version, "im not winning", u._vpub, sig=sig)
    assert [(x["color"], x["stance"], x["said"], x["bluff"]) for x in out[1:]] == [("BLUE", "calm", "RED", True)]


def _real(msg_id: int):
    d = json.loads(FIXTURE.read_text())
    m = next(x for x in d["messages"] if x["id"] == msg_id)
    g = GameSession.from_dict({"id": "real", "seed": d["seed"], "human_seat": d["human_seat"], "opponents": d["opponents"],
                               "actions": d["actions"][:m["n"]],
                               "voice": {"profiles": d["profiles"], "chat": [x for x in d["chat"] if x["id"] < msg_id]}},
                              voice_backend=TemplateBackend())
    g.voice.replier = None
    rank = {c: list(g._signal_source().get(c).ranking) for c in g.voice.bots}
    return g, g.chat_human(m["text"], now=10.0), rank


def test_va5b_yash_real_message_get_this_guy_orange_bro():
    """His message in his real game: orange (the target) pushes back first, then one other bot says whether it's in,
    each from its own ranking (or a recorded bluff)."""
    g, out, rank = _real(5)
    assert out[0]["reading"]["act"] == "recruit" and out[0]["reading"]["targets"] == ["ORANGE"]
    assert out[0]["reading"]["addressee"] is None
    lines = out[1:]
    assert [x["color"] for x in lines][:1] == ["ORANGE"] and lines[0]["plan"] == "pushback" and len(lines) in (2, 3)
    assert lines[1]["color"] != "ORANGE" and lines[1]["plan"] == "in_out"
    for x in lines[:2]:
        said = rank[x["color"]][1] if x["bluff"] else rank[x["color"]][0]
        assert x["said"] == said and x["truth"] == rank[x["color"]][0]
    assert (lines[1]["stance"] == "in") == (lines[1]["said"] == "ORANGE")


def test_va5b_yash_real_message_chill_im_not_winning():
    """His defence after orange's gang-up call and red's "on it": those two answer, each arguing if it sees him as its
    threat, else backing off naming its threat (or a recorded bluff); his claim is stored."""
    g, out, rank = _real(11)
    assert out[0]["reading"]["act"] == "defend" and out[0]["claim"]["kind"] == "not_winning"
    lines = out[1:]
    assert {x["color"] for x in lines} == {"ORANGE", "RED"} and all(x["plan"] == "defend" for x in lines)
    for x in lines:
        said = rank[x["color"]][1] if x["bluff"] else rank[x["color"]][0]
        assert x["said"] == said and x["stance"] == ("argue" if said == g.human else "back_off")


# ---------------------------------------------------------------- leak, no-regress, determinism, quiet, phrasing
def test_va5b_reply_leak_redeal_the_other_hands(sim):
    """Gate: at 30 scripted messages, each responder keeps its own hand and everyone else's hidden cards (yours too)
    are redealt: the same responders and, whenever the lines before it are the same, the same line."""
    probes = changed = 0
    rng = random.Random(301200)
    for s, said in sim[:6]:
        for (row, lines), t in list(zip(said, s.truth))[:5]:
            if not lines:
                continue
            n = lines[0]["n"]
            k = next(i for i, x in enumerate(s.voice.chat) if x["kind"] == "human" and x["n"] == n and x["text"] == row["text"])
            base = {"id": "leak", "seed": s.seed, "human_seat": s.human_seat, "opponents": s.opponents, "actions": s.actions[:n],
                    "voice": {"profiles": {c: p.to_dict() for c, p in s.voice.profiles.items()}, "chat": s.voice.chat[:k]}}
            for c in {x["color"] for x in lines}:
                a = GameSession.from_dict(json.loads(json.dumps(base)), voice_backend=TemplateBackend())
                b = GameSession.from_dict(json.loads(json.dumps(base)), voice_backend=TemplateBackend())
                diff = _redeal(b.env.game.state, {c}, rng)
                b._vpub = public_state(b.env.game.state, Color(b.human))
                la, lb = a.chat_human(row["text"], now=5.0)[1:], b.chat_human(row["text"], now=5.0)[1:]
                wish = (a.voice.chat[-len(la) - 1].get("reading") or {}).get("act") == "defend" and not a.voice._accusers(n)
                if not wish:
                    assert [x["color"] for x in la] == [x["color"] for x in lb], (row["text"], c)
                for i, x in enumerate(la):
                    if x["color"] == c and [y["text"] for y in la[:i]] == [y["text"] for y in lb[:i]] and i < len(lb):
                        assert lb[i]["color"] == c and lb[i]["text"] == x["text"], (row["text"], c, x["text"], lb[i]["text"])
                probes += 1
                changed += bool(diff)
    assert probes >= 30 and changed >= 30, (probes, changed)


@pytest.mark.parametrize("seed", range(301220, 301224))
def test_va5b_moves_identical_with_and_without_replies(seed):
    """Gate: the same moves with no chat, with the scripted messages answered, and with the voice off."""
    msgs = script(200)
    quiet_s, _ = talk_play(seed, [], backend=TemplateBackend())
    talk_s, said = talk_play(seed, msgs[:12], backend=TemplateBackend())
    off_s, _ = talk_play(seed, msgs[:12], backend=OffBackend())
    assert quiet_s.actions == talk_s.actions == off_s.actions and said
    assert sum(len(lines) for _, lines in said) >= 10 and not any(x["kind"] == "bot" for x in off_s.voice.chat)


def test_va5b_replies_identical_across_hash_seeds():
    code = ("import json,sys;sys.path.insert(0,'.');from catan_rl.tests.test_va5b import talk_play,script;"
            "from catan_rl.voice.backends import TemplateBackend;"
            "s,said=talk_play(301224,script(200)[:10],backend=TemplateBackend());"
            "print(json.dumps({'chat':s.voice.chat,'actions':s.actions},sort_keys=True,default=str))")
    outs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=h),
                           capture_output=True, text=True, check=True).stdout for h in ("0", "4242")]
    assert outs[0] == outs[1]
    chat = json.loads(outs[0])["chat"]
    assert sum(x.get("intent") == "reply" for x in chat) >= 10 and any(x.get("bluffable") == "threat" and x.get("plan")
                                                                       for x in chat)


def test_va5b_quiet_mode_still_answers_you():
    s, said = talk_play(301226, script(200)[:8], backend=TemplateBackend(), quiet=True)
    assert said and all(lines for _, lines in said)


def test_va5b_llm_voice_serves_planned_replies_from_templates():
    calls = []
    gen = lambda prompt, seed, mt, dl: calls.append(prompt) or "sure thing"
    s = GameSession("u", 301251, white_seat(301251), L2, voice_backend=TemplateBackend(), replier=None)
    s.voice.backend = LLMBackend("unused", generator=gen, budget_s=0.2)
    out = s.chat_human("red is winning", now=5.0)
    assert len(out) >= 2 and all(x["src"] == "template" for x in out[1:]) and calls == []


@pytest.mark.parametrize("out,template,ok", [
    ("ngl red is the problem", "bet, red is the problem", True),
    ("bro ur on 6", "ur on 6 bro", True),
    ("red? nah, blue is the one ngl", "red? nah, blue is the one", True),
    ("wrong guy ngl, its blue", "wrong guy, its blue", True),
    ("lol nice try, ur the threat", "lol nice try, ur the threat here", True),
    ("red is on 8 not me tho", "red is on 8 not me", True),
    ("nah red isnt it", "bet, red is the problem", False),
    ("ur on 7 bro", "ur on 6 bro", False),
    ("blue is worse tbh", "nah blue worries me more", False),
    ("red and u lol", "u obviously", False),
    ("", "u obviously", False),
    # seen in the latency eval before the word check: agreeing with a taunt, a new claim, junk characters
    ("u so right lmao", "cheap talk lol", False),
    ("red tho? nah, blue ftw ngl", "red? nah, blue is the one", False),
    ("lol red take l\tfr", "lol red took an l", False),
    ("cheap talk lol(fr)", "cheap talk lol", False),
    # fillers piled up (seen in the second eval run); a stance word as a filler
    ("bro its blue tho tbh wrong guy ngl", "wrong guy, its blue", False),
    ("tbh bro red ngl tbh tho", "red, bet", False),
    ("yeah wrong guy, its blue", "wrong guy, its blue", False),
    # review round 1: players swapped, the speaker for another player, a word from the message ("get the leader")
    ("nah not blue, red worries me more", "nah not red, blue worries me more", False),
    ("im on 8 not red", "red is on 8 not me", False),
    ("lol nice try, ur the leader", "lol nice try, ur the threat here", False),
    ("ngl blue is the one, not red", "red? nah, blue is the one", False),  # reordered players: refused (safe side)
    ("orange is the one we're helping", "orange is the one we're watching", False),
    ("nah orange is not the real problem", "nah orange is the real problem", False),  # a second negation
    ("red is on 8, im not", "red is on 8 not me", False),
    # review round 2: a "no" or "not" moved to another player or clause
    ("nah red, not blue worries me more", "nah not red, blue worries me more", False),
    ("ur the threat? nah sorry", "nah ur the threat, sorry", False),
    ("ur not winning lol, falling for that", "lol not falling for that, ur winning", False),
    ("lol not winning, ur falling for that", "lol not falling for that, ur winning", False),
    ("blue is not on 8, me", "blue is on 8 not me", False),
])
def test_va5b_model_rephrasing_keeps_the_plan(out, template, ok):
    """A rewrite keeps the template line's words in its order (fillers aside, some maybe dropped), all of its players,
    speaker, numbers and negation words, plain characters, and adds at most one filler."""
    assert phrase.check(out, template) is ok


def test_va5b_message_reading_by_the_model_is_checked():
    """The model's JSON reading counts only with a known act and targets the message supports; the address always
    comes from the rules; it is asked only when the rules find no act but a player is named or pointed at."""
    bots = ["red", "blue", "orange"]
    r = understand.read_rules("orange kinda sus ngl", bots)
    assert r["act"] == "other" and understand.unread(r, "orange kinda sus ngl")
    assert understand.check("orange kinda sus ngl", '{"act": "accuse", "targets": ["orange"]}', r, bots, None)["act"] == "accuse"
    assert understand.check("orange kinda sus ngl", '{"act": "accuse", "targets": ["red"]}', r, bots, None) is None
    assert understand.check("orange kinda sus ngl", '{"act": "plot", "targets": []}', r, bots, None) is None
    assert understand.check("orange kinda sus ngl", "accuse orange", r, bots, None) is None
    assert understand.check("him again smh", '{"act": "taunt", "targets": ["white"]}',
                            understand.read_rules("him again smh", bots, "blue"), bots, "blue") is None
    assert not understand.unread(understand.read_rules("im hungry", bots), "im hungry")


def test_va5b_model_reading_keeps_the_reply_budget():
    """The model reads a message only inside the reply's budget: it gets the reply's deadline and gives up when the
    model is busy, so a reply never waits on another generation."""
    import threading
    import time
    from catan_rl.voice.reply import ReplyModel
    m = ReplyModel("stub", budget_s=5.0)
    m.ready.set()
    seen = []  # the deadline of every reading (rephrasings, which also take the reply's deadline, are not counted)
    m._generate = lambda msgs, seed, deadline, temp=0.0, max_tokens=0: (
        msgs[0]["content"] == understand.LLM_SYSTEM and seen.append(deadline)) or '{"act": "accuse", "targets": ["orange"]}'
    s = GameSession("u", 301252, white_seat(301252), L2, voice_backend=TemplateBackend(), replier=m)
    s._chat_signals()  # the valuer loads once per session, before any reply's clock starts
    t0 = time.monotonic()
    s.chat_human("orange kinda sus ngl", now=5.0)
    assert len(seen) == 1 and t0 < seen[0] <= t0 + 1.0  # the reply's deadline, not the model's own 5 s
    held = threading.Event()
    threading.Thread(target=lambda: (m.lock.acquire(), held.set(), time.sleep(1.5), m.lock.release()), daemon=True).start()
    held.wait(1.0)
    t0 = time.monotonic()
    s.chat_human("blue kinda sus ngl", now=9.0)
    assert time.monotonic() - t0 < 1.2 and len(seen) == 1 and m.counts.get("read_busy") == 1


# ---------------------------------------------------------------- review round 1
def _ranked(order=("WHITE", "RED", "BLUE", "ORANGE")):
    return lambda c: type("S", (), {"ranking": tuple(x for x in order if x != c)})()


def test_va5b_a_bot_denies_robbing_you_only_if_it_never_did():
    """"wasnt me" only from a bot that never robbed you this game in any sense "why did u rob me" can mean (public
    facts): it never stole from you (not just the latest or a recent robbery), never put the robber on a tile with your
    buildings (even stealing from someone else) and never played a Monopoly."""
    s = GameSession("u", 301253, white_seat(301253), L2, voice_backend=TemplateBackend(), replier=None)
    v, board = s.voice, s.voice.extractor.board
    v._bluff_now = lambda c, reason=False: False
    coord = sorted(board.tiles)[0]
    node = min(n for n, t in board.node_tiles.items() if coord in t)
    far = next(c for c in sorted(board.tiles) if c not in board.node_tiles[node])
    pub = {**s._vpub, "buildings": [(node, "WHITE", "SETTLEMENT")]}
    for n, act in ((10, {"type": "MOVE_ROBBER", "actor": "RED", "victim": "WHITE", "coord": far}),
                   (20, {"type": "MOVE_ROBBER", "actor": "BLUE", "victim": "ORANGE", "coord": coord}),
                   (25, {"type": "MOVE_ROBBER", "actor": "ORANGE", "victim": None, "coord": far})):
        v._mark(n, act, pub)
    ask = lambda n, c, what="rob me", sig=_ranked(): v.human(n, f"{c.lower()} why did u {what}", pub, sig=sig)[1]
    for n, c, deny in ((30, "RED", False), (30, "BLUE", False), (30, "ORANGE", True), (500, "RED", False)):
        out = ask(n, c)
        assert out["color"] == c and out["plan"] == "why", out
        assert (out["stance"] == "why_not_me") is deny, (n, c, out)
    v._mark(40, {"type": "PLAY_MONOPOLY", "actor": "ORANGE", "resource": "wheat"}, pub)
    out = ask(50, "ORANGE", "steal my wheat", _ranked(("RED", "WHITE", "BLUE")))  # the 3 "ur the threat" lines are used
    assert out["color"] == "ORANGE" and out["plan"] == "why" and out["stance"] != "why_not_me", out


def test_va5b_the_robbery_record_matches_the_engine_and_survives_a_replay():
    g, _ = talk_play(301254, [], backend=TemplateBackend())
    truth = robbers_of(g.env.game.state, g.human)
    r = GameSession.from_dict(json.loads(json.dumps(g.to_dict())), voice_backend=TemplateBackend())
    assert truth and g.voice.robbed_you == truth == r.voice.robbed_you, (truth, g.voice.robbed_you, r.voice.robbed_you)


def test_va5b_only_an_ally_joining_a_call_on_you_counts_as_going_after_you():
    """A bot that answered a call naming you by declining ("lol nope", the mover of a plea) did not go after you; an
    ally that joined it did (also on saved lines without a role, by their template)."""
    s = GameSession("u", 301253, white_seat(301253), L2, voice_backend=TemplateBackend(), replier=None)
    v = s.voice
    call = v._add(5, "ORANGE", "bot", "white is literally about to win", intent="leader_callout", bluffable="threat",
                  truth="WHITE", said="WHITE", bluff=False)
    v._add(5, "RED", "bot", "lol nope", intent="exchange", step=2, to_line=call["id"], role="mover")
    assert v._accusers(10) == ["ORANGE"]
    ally = next(t for t, e in sorted(ENTRY_BY_TID.items()) if e.cond == "ex:callout:ally")
    v._add(6, "BLUE", "bot", "on it", intent="exchange", step=2, to_line=call["id"], tid=ally)
    assert v._accusers(10) == ["BLUE", "ORANGE"]


def test_va5b_nobody_said_u_were_only_when_nobody_did():
    """A bot you address that did not go after you backs off calmly, but never with "nobody said u were" while
    another bot did (that bot argues right after)."""
    s = GameSession("u", 301253, white_seat(301253), L2, voice_backend=TemplateBackend(), replier=None)
    v = s.voice
    v._bluff_now = lambda c, reason=False: False
    v._add(5, "ORANGE", "bot", "white is literally about to win", intent="leader_callout", bluffable="threat",
           truth="WHITE", said="WHITE", bluff=False)
    rank = {"RED": ("BLUE", "WHITE", "ORANGE"), "ORANGE": ("WHITE", "RED", "BLUE"), "BLUE": ("WHITE", "RED", "ORANGE")}
    sig = lambda c: type("S", (), {"ranking": rank[c]})()  # red's top threat is blue; orange's and blue's is you
    out = v.human(10, "red leave me alone", s._vpub, sig=sig)
    assert [(x["color"], x["stance"]) for x in out[1:]] == [("RED", "calm"), ("ORANGE", "argue")]
    assert v.last_candidates[0].facts["nobody_accused"] is False and "nobody said" not in out[1]["text"]
    assert templates._va5b_cond("calm_none", {"stance": "calm", "nobody_accused": True}) is True
    assert templates._va5b_cond("calm_none", {"stance": "calm", "nobody_accused": False}) is False


def test_va5b_a_dev_card_question_gets_the_public_dev_count():
    s = GameSession("u", 301254, white_seat(301254), L2, voice_backend=TemplateBackend(), replier=None)
    st = s.env.game.state
    st.player_state[f"P{st.color_to_index[Color.RED]}_KNIGHT_IN_HAND"] = 2
    s._vpub = public_state(st, Color(s.human))
    assert s._vpub["players"]["RED"]["num_dev_cards"] == 2
    out = s.voice.human(s.version, "how many dev cards does red have", s._vpub, sig=_ranked())
    assert out[1]["plan"] == "count" and "2 dev cards" in out[1]["text"], out[1]
    cards = s._vpub["players"]["RED"]["num_resources"]
    out = s.voice.human(s.version, "how many cards does red have", s._vpub, sig=_ranked())
    assert out[1]["plan"] == "count" and f"{cards} cards" in out[1]["text"] and "dev" not in out[1]["text"], out[1]


def test_va5b_trimming_the_chat_keeps_the_bluff_schedule(monkeypatch):
    """Replies that stated a threat carry a step of the bot's bluff schedule: trimming a long chat drops your messages
    and plain replies first and keeps those, so the schedule never moves back."""
    import catan_rl.voice.director as D
    monkeypatch.setattr(D, "CHAT_KEEP", 12)
    s = GameSession("u", 301253, white_seat(301253), L2, voice_backend=TemplateBackend(), replier=None)
    v = s.voice
    for k in range(10):
        v._add(k, "WHITE", "human", f"message {k}")
        v._add(k, "RED", "bot", f"reply {k}", intent="reply", bluffable="threat", truth="BLUE", said="BLUE", bluff=False)
    assert v.statements("RED") == 10 and len(v.chat) <= 12 + sum(x["kind"] == "bot" and x.get("intent") != "reply"
                                                                 for x in v.chat)


def test_va5b_a_chatty_game_answers_your_first_30_messages():
    """A message every 4 actions: the first 30 all get a reply. Later ones may go unanswered once every planned line
    for them has been said this game (no sentence repeats in a game, VA2)."""
    s, said = talk_play(301253, script(40), backend=TemplateBackend(), every=4)
    assert len(said) == 40 and all(lines for _, lines in said[:30]), [r["text"] for r, lines in said[:30] if not lines]


@pytest.mark.parametrize("text,plan,message,errs", [
    ("red is on 8 not me", "pushback", "", 0),
    ("red is on 6 not me", "pushback", "", 1),  # 6 is the speaker's VP, not red's (passed the looser first check)
    ("ur on 8 bro", "defend", "", 0),
    ("red is sitting on 3", "count", "", 0),
    ("red is on 3", "pushback", "", 1),  # VP below 6 outside a count answer
    ("red has 2 dev cards", "count", "", 0),
    ("red has 2 cards", "count", "", 1),  # red holds 5 resource cards
    ("red has largest army tho", "pushback", "", 0),
    ("u have largest army and ur coming at me?", "pushback", "", 1),
    ("uh ur the leader", "you_lead", "", 1),  # a tie at the top: you don't lead
    ("red does", "title", "who has largest army", 0),
    ("nobody yet", "title", "who has largest army", 1),
    ("yeah ur up", "turn", "", 1),
])
def test_va5b_the_fact_check_ties_each_fact_to_its_player(text, plan, message, errs):
    """The truth gate's checker: a number, a title or "the leader" belongs to the player named just before it."""
    pub = {"seat_order": ["RED", "WHITE", "BLUE", "ORANGE"], "current_player": "RED",
           "players": {"RED": {"victory_points": 8, "num_resources": 5, "num_dev_cards": 2, "has_road": False, "has_army": True},
                       "WHITE": {"victory_points": 8, "num_resources": 7, "num_dev_cards": 0, "has_road": True, "has_army": False},
                       "BLUE": {"victory_points": 6, "num_resources": 4, "num_dev_cards": 1, "has_road": False, "has_army": False},
                       "ORANGE": {"victory_points": 3, "num_resources": 2, "num_dev_cards": 0, "has_road": False, "has_army": False}}}
    pub["players"]["RED"]["victory_points"] = 3 if plan == "count" and "sitting" in text else 8
    found = _facts_true({"text": text, "color": "BLUE", "plan": plan}, "WHITE", pub, message)
    assert len(found) == errs, found
