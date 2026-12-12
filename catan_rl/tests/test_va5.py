"""Spec VA5 gates: chat to trades (typed offers become pre-filled trade drafts; nothing executes from chat).

Seeds (docs/baselines.md): VA5 test-only 301100-301199. The gate games 301120-301131 (truth, reasons, bluffs, quiet
mode, the leak probes, persistence; fresh after review round 1, since 301100-301111 were the dev harness and the first
gate run), no-regress 301112-301115, hash seeds 301116, payload 301117, draft expiry 301118, failed reasons 301119,
unit tests 301110, API 301190, Playwright 301195. The labelled parser set (catan_rl/voice/labels/va5_offers.jsonl) uses
no seeds; it was written and committed before any parser code, and the test below freezes it. Its held-out half was
scored once on the frozen parser (docs/voice.md); the rules-only numbers here are the regression guard. No test loads a
model: the model reading is tested with a fake.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from catanatron.models.enums import ActionPrompt, ActionType
from catanatron.models.player import Color

from catan_rl.tests.test_voice import _live, _redeal, human_step, mk, profile, tbl
from catan_rl.trade import rules as TR
from catan_rl.trade.valuer import MARGIN
from catan_rl.voice import rate, trade_parse
from catan_rl.voice import trade_labels as T
from catan_rl.voice.backends import LLMBackend, OffBackend, TemplateBackend
from catan_rl.voice.director import REASON_CONDS
from catan_rl.voice.templates import ENTRY_BY_TID
from catan_rl.web.app import create_app
from catan_rl.web.session import RES5, GameSession

ROOT = Path(__file__).resolve().parents[2]
GAME_SEEDS = range(301120, 301132)  # the gate games (fresh after review round 1)
L2 = ["L2"] * 3
MIXED = ["L2", "value_function", "weighted_random"]
LABELS_SHA256 = "bbd7a090b8b2f314f5b4d7f348388cdf8490a665c53241a81025154eb8d98e02"  # the committed set, never edited


def test_labelled_set_is_frozen_and_split_50_50():
    with open(T.PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == LABELS_SHA256
    rows = T.load()
    n = {k: sum(r["kind"] == k for r in rows) for k in T.KINDS}
    assert n["clear"] >= 120 and n["none"] >= 50 and n["hard"] >= 30 and len(rows) >= 200, n
    assert len({r["text"] for r in rows}) == len(rows) and len({r["id"] for r in rows}) == len(rows)
    sp = T.split(rows)
    assert not {r["id"] for r in sp["dev"]} & {r["id"] for r in sp["heldout"]}
    for k in T.KINDS:
        d, h = (sum(r["kind"] == k for r in sp[s]) for s in ("dev", "heldout"))
        assert d + h == n[k] and abs(d - h) <= 1, (k, d, h)
    for r in rows:
        lab = r["label"]
        assert (lab is not None) == (r["kind"] == "clear") or r["kind"] == "hard", r
        if lab:
            assert set(lab["give"]) | set(lab["get"]) <= set(T.RES) and not set(lab["give"]) & set(lab["get"]), r
            assert all(v >= 1 for v in list(lab["give"].values()) + list(lab["get"].values())), r
            assert lab["to"] in (None,) + T.COLOURS, r


# ---------------------------------------------------------------- parser
def test_va5_parser_rules_only_keeps_its_recorded_numbers():
    """Regression guard (the gate itself was the one held-out scoring of the served pipeline, docs/voice.md): the
    rules alone keep at least the numbers recorded for the frozen parser on both halves."""
    sp = T.split(T.load())
    for half in ("dev", "heldout"):
        sc = T.score(trade_parse.parse_rules, sp[half])
        assert sc["clear_exact"] == 1.0 and sc["false_offers"] == 0.0, (half, sc["clear_misses"], sc["none_misses"])
        assert round(sc["hard_exact"] * sc["hard_n"]) >= 15, (half, sc["hard_misses"])


class FakeLLM:
    def __init__(self, raw: Optional[str]):
        self.raw, self.seen = raw, []

    def __call__(self, text: str) -> Optional[str]:
        self.seen.append(text)
        return self.raw


@pytest.mark.parametrize("text,raw,want", [
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": true, "give": {"wheat": 1}, "get": {"ore": 1}, "to": null}',
     {"give": {"wheat": 1}, "get": {"ore": 1}, "to": None}),
    ("i got extra wheat if anyone needs it, need ore tho", 'sure: {"offer": true, "give": {"wheat": 1}, "get": {"ore": 1}}',
     {"give": {"wheat": 1}, "get": {"ore": 1}, "to": None}),
    # a resource the line never names, a count it never says, a target it never names, a side missing, not JSON
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": true, "give": {"wheat": 1}, "get": {"brick": 1}}', None),
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": true, "give": {"wheat": 3}, "get": {"ore": 1}}', None),
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": true, "give": {"wheat": 1}, "get": {"ore": 1}, "to": "red"}', None),
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": true, "give": {"wheat": 1}, "get": {}}', None),
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": false}', None),
    ("i got extra wheat if anyone needs it, need ore tho", "wheat for ore", None),
    ("i got extra wheat if anyone needs it, need ore tho", '{"offer": true, "give": {"wheat": true}, "get": {"ore": 1}}', None),
])
def test_va5_model_reading_is_checked_like_a_rule_parse(text, raw, want):
    llm = FakeLLM(raw)
    assert trade_parse.parse_rules(text) is None and trade_parse.looks_like_offer(text)
    got = trade_parse.parse(text, llm)
    assert T.canonical(got) == T.canonical(want) and llm.seen == [text]


@pytest.mark.parametrize("text", ["red ill give u 2 wheat for an ore", "i need ore and brick so bad rn",
                                  "gave red 2 wheat for ore last turn", "u got brick?", "lol", "bank 4 wheat for an ore"])
def test_va5_model_is_asked_only_about_trade_talk_the_rules_miss(text):
    """Rule parses and lines that are not trade talk (one-sided needs, past trades, bank trades) never reach the model,
    even one that would call everything an offer."""
    llm = FakeLLM('{"offer": true, "give": {"ore": 1}, "get": {"brick": 1}, "to": null}')
    trade_parse.parse(text, llm)
    assert llm.seen == []


# ---------------------------------------------------------------- typed-offer games
COUNT = {1: ("a", "an", "1", "one"), 2: ("2", "two")}
SYN = {"wood": ("wood", "lumber", "logs"), "brick": ("brick", "clay"), "sheep": ("sheep", "wool"),
       "wheat": ("wheat", "grain", "hay"), "ore": ("ore", "rock", "stone")}
SHAPES = ("{to}ill give u {g} for {r}", "anyone got {r}? ill give {g}", "{to}{g} for {r}", "{to}wanna trade {g} for {r}",
          "need {r}, have {g}", "{to}give {g} get {r}", "{to}my {g} for ur {r}")
COND_REASON = {"yes_plain": None, "no_plain": None, "yes_need": "need", "no_need": "no_need", "no_ripoff": "ripoff",
               "no_worth": "not_worth", "no_helps": "helps_you", "no_leader": "leader", "no_leader_top": "leader",
               "no_cant": "cant"}
EXHAUSTED_AFTER = 25  # typed answers a game may say before every line for some answer can be used up


def _say(rng: random.Random, res: str, n: int) -> str:
    w, c = rng.choice(SYN[res]), rng.choice(COUNT[n])
    if c in ("a", "an"):
        c = "an" if w[0] in "aeiou" else "a"
    return f"{c} {w}"


def typed_text(rng: random.Random, give: Dict[str, int], get: Dict[str, int], to: Optional[str]) -> str:
    """The offer as a player would type it, in one of the spec's shapes, with counts and synonyms varied."""
    side = lambda d: " and ".join(_say(rng, r, n) for r, n in d.items())
    shape = rng.choice([x for x in SHAPES if to is None or "{to}" in x])
    return shape.format(to=f"{to.lower()} " if to else "", g=side(give), r=side(get))


def typed_play(seed: int, opp: List[str], backend=None, quiet: bool = False, parse: bool = True, p_offer: float = 0.6,
               max_steps: int = 5000, hook=None):
    """A full game whose scripted human types an offer on most of its turns (one a turn, from cards it holds, a
    quarter of them to one bot, a fifth giving two kinds of card), checks the draft is exactly the offer it meant, sends it with the Offer button and
    later confirms with an acceptee or cancels. ``parse`` False: chat is never parsed, the same offers go through the
    buttons (the no-regress baseline). The script never reads the chat. ``hook(session)`` runs before the first move.
    Returns (session, offers)."""
    rng, srng = random.Random(seed), random.Random(seed + 7)
    s = GameSession("t", seed, seed % 4, list(opp), voice_backend=backend, replier=None, quiet=quiet, parse_offers=parse)
    if hook is not None:
        hook(s)
    offers: List[Dict[str, Any]] = []
    k, clock, last_turn = 0, 0.0, -1
    while s.awaiting() != "over" and k < max_steps:
        k += 1
        st = s.env.game.state
        if s.awaiting() == "human" and s._main_phase(s.human) and st.num_turns != last_turn:
            last_turn = st.num_turns
            hand = TR.own_hand(st, Color(s.human))
            have = [RES5[i] for i, n in enumerate(hand) if n]
            if have and srng.random() < p_offer:
                g = srng.choice(have)
                gn = 2 if hand[RES5.index(g)] >= 2 and srng.random() < 0.4 else 1
                give = {g: gn}
                more = [x for x in have if x != g]
                if more and gn == 1 and srng.random() < 0.2:
                    give[srng.choice(more)] = 1
                r = srng.choice([x for x in RES5 if x not in give])
                rn = 2 if len(give) == 1 and gn == 1 and srng.random() < 0.15 else 1
                to = srng.choice([c for c in s._order if c != s.human]) if srng.random() < 0.25 else None
                want = {"give": give, "get": {r: rn}, "to": to}
                text = typed_text(srng, want["give"], want["get"], to)
                clock += 2.0
                s.chat_human(text, now=clock)
                d = s.offer_draft
                if parse:
                    assert d is not None and {x: d[x] for x in want} == want, (text, d, want)
                else:
                    assert d is None
                offers.append({"n": len(s.actions), "text": text, **want})
                s.offer_human(want["give"], want["get"], to)
                continue
        if s.awaiting() == "ai":
            s.step_ai()
        elif not s.payload()["legal"] and s.payload()["trade"]["stage"] != "responding":
            acc = [a.value[10].value for a in s.env.game.playable_actions if a.action_type == ActionType.CONFIRM_TRADE]
            s.confirm_human(acc[0] if acc and srng.random() < 0.5 else None)
        else:
            human_step(s, rng)
    return s, offers


def answers(s: GameSession, offers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every bot's response to every typed offer: its real decision, whether it was asked, its answer lines then and
    how many typed answers the game had said before."""
    recs = s.env.game.state.action_records
    assert len(recs) == len(s.actions)
    out = []
    for o in offers:
        j = o["n"] + 1
        while j < len(s.actions) and isinstance(s.actions[j], list) and s.actions[j][0] in ("accept", "reject"):
            c = recs[j].action.color.value
            if c != s.human:  # the offerer's own (automatic) reject
                lines = [x for x in s.voice.chat if x.get("n") == j + 1 and x["kind"] == "bot" and x["color"] == c
                         and x.get("intent") == "answer_yours"]
                before = sum(1 for x in s.voice.chat if x.get("intent") == "answer_yours" and x.get("typed") and x["n"] <= j)
                out.append({"s": s, "offer": o, "bot": c, "j": j, "lines": lines, "before": before,
                            "yes": recs[j].action.action_type == ActionType.ACCEPT_TRADE, "asked": o["to"] in (None, c),
                            "t": getattr(s, "truth", {}).get(j)})
            j += 1
    return out


def opponents(seed: int) -> List[str]:
    return L2 if seed % 3 else MIXED


def truth_hook(s: GameSession) -> None:
    """Ground truth for the answers' claims, read from the engine when a bot decides on your offer (test side and
    read only; never the session's own reasons): its own hand, whether it can accept, the near-win rule, everyone's
    visible VP and, for L2 bots, their own needs and marginal values and the value head's change for each side; for
    rule bots, their trade value."""
    orig, s.truth = s._answer_why, {}

    def hooked(c, tr, yes, can):
        out = orig(c, tr, yes, can)
        st, g = s.env.game.state, s.env.game
        me, you = Color(c), Color(tr["offerer"])
        t: Dict[str, Any] = {
            "yes": yes, "l2": s.seat_kind[c] == "L2", "you": tr["offerer"],
            "hand": dict(zip(RES5, TR.own_hand(st, me))),
            "can": any(a.action_type == ActionType.ACCEPT_TRADE for a in g.playable_actions),
            "near": TR.near_win_refusal(st, you, tr["give"], tr["get"]),
            "vp": {x.value: TR.visible_vp(st, x) for x in st.colors},
            "gets": {RES5[i]: n for i, n in enumerate(tr["give"]) if n}, "asks": {RES5[i]: n for i, n in enumerate(tr["get"]) if n}}
        if t["l2"]:
            sg = (s._sig or s._signal_source()).get(c)
            t["needs"], t["marg"] = set(sg.needs), dict(zip(RES5, sg.marginal))
            ds, dp = s._trader(c).valuer.parts(g, me, [(tuple(tr["get"]), tuple(tr["give"]))], [you])
            t["d_self"], t["d_part"] = float(ds[0, 0]), float(dp[0, 0])
        else:
            t["value"] = float(TR.trade_value(st, me, give=tr["get"], get=tr["give"]))
        s.truth[len(s.actions)] = t
        return out
    s._answer_why = hooked


def _lead(t: Dict[str, Any]) -> bool:
    return all(t["vp"][t["you"]] > v for c, v in t["vp"].items() if c != t["you"])


# what each reason claims (the slot card from the line's own facts), checked against the engine's ground truth
CLAIMS = {
    "good": lambda t, w: not (t["l2"] and set(t["gets"]) & t["needs"]),  # states nothing; "need" would have been true
    "need": lambda t, w: w["want"] in t["gets"] and w["want"] in t["needs"],
    "no_need": lambda t, w: w["spare"] in t["gets"] and t["marg"][w["spare"]] <= 0 and w["spare"] not in t["needs"],
    "cant": lambda t, w: w["lack"] in t["asks"] and t["hand"][w["lack"]] < t["asks"][w["lack"]],
    "leader": lambda t, w: t["near"],
    "ripoff": lambda t, w: t["d_self"] < 0 if t["l2"] else t["value"] < 0,
    "not_worth": lambda t, w: t["d_self"] - t["d_part"] <= MARGIN if t["l2"] else t["value"] <= 0,
    "helps_you": lambda t, w: t["d_part"] > t["d_self"],
}
SLOT = {"need": "want", "no_need": "spare", "cant": "lack"}


@pytest.fixture(scope="module")
def typed():
    return {seed: typed_play(seed, opponents(seed), backend=TemplateBackend(), hook=truth_hook) for seed in GAME_SEEDS}


@pytest.fixture(scope="module")
def rows(typed):
    return [r for s, offers in typed.values() for r in answers(s, offers)]


def test_va5_typed_offers_in_every_shape_become_the_intended_draft(typed):
    """typed_play asserts each draft; here: enough offers, all shapes, targeted and open offers, every one sent."""
    offers = [o for _, os_ in typed.values() for o in os_]
    assert len(offers) >= 100 and all(s.typed_offers == {o["n"] for o in os_} for s, os_ in typed.values())
    assert sum(o["to"] is not None for o in offers) >= 15 and sum(o["to"] is None for o in offers) >= 60
    assert sum(len(o["give"]) == 2 for o in offers) >= 10
    assert all(s.env.done for s, _ in typed.values())


def test_va5_answers_agree_with_the_real_decision(rows):
    """Gate: every asked bot's line agrees with its real accept or reject (100%, at least 30 of each); bots you did
    not ask stay silent; an asked bot answers unless every line for that answer is used up (only in long games)."""
    asked = [r for r in rows if r["asked"]]
    said = [r for r in asked if r["lines"]]
    assert sum(r["yes"] for r in said) >= 30 and sum(not r["yes"] for r in said) >= 30
    wrong = [(r["lines"][0]["text"], r["yes"]) for r in said
             if ENTRY_BY_TID[r["lines"][0]["tid"]].cond.startswith("yes_") != r["yes"]]
    assert not wrong, wrong
    assert all(len(r["lines"]) == 1 and r["lines"][0].get("typed") for r in said)
    assert not [r["lines"] for r in rows if not r["asked"] and r["lines"]]
    assert all(r["before"] >= EXHAUSTED_AFTER for r in asked if not r["lines"])
    assert len(said) >= 0.99 * len(asked)


def test_va5_stated_reasons_are_true_unless_bluffed(rows):
    """Gate: every stated reason is true of the bot's own state, read from the engine at its decision (its hand, its
    needs and marginal values, its value head for each side, the near-win rule, the public VP), unless that line is a
    bluff; a bluff only swaps the reason (the decision, the public facts and the real reason stay true). The ground
    truth also reproduces every real decision, so the claims are checked against what the bot really weighed."""
    assert {c for c, r in COND_REASON.items() if r} == REASON_CONDS and set(CLAIMS) >= set(COND_REASON.values()) - {None}
    wrong, n_stated, n_true = [], 0, collections.Counter()
    for r in rows:
        t = r["t"]
        if not r["asked"]:
            continue
        assert t is not None and t["yes"] == r["yes"]
        if t["l2"]:  # its respond(): not near-win and dV_self - dV_you above the margin, if it can pay
            assert r["yes"] == (t["can"] and not t["near"] and t["d_self"] - t["d_part"] > MARGIN), t
        else:  # a rule bot: its trade value
            assert r["yes"] == (t["can"] and not t["near"] and t["value"] > 0), t
        if not r["lines"]:
            continue
        x = r["lines"][0]
        w, cond = x["why"], ENTRY_BY_TID[x["tid"]].cond
        stated = COND_REASON[cond]
        assert CLAIMS[w["reason"]](t, w), ("the real reason is false", x["text"], w, t)
        n_true[w["reason"]] += 1
        if stated is None:
            assert not x.get("bluffable")
            continue
        n_stated += 1
        assert x.get("bluffable") == "reason" or w["reason"] == "need" == stated  # a true need has nothing to swap
        if stated in SLOT:
            assert w[SLOT[stated]] in x["text"], (x["text"], w)
        if stated == "leader":  # public facts hold even in a bluff: you are at 8+, and "the leader" leads
            ok_public = t["vp"][t["you"]] >= 8 and (cond != "no_leader_top" or _lead(t))
            if not ok_public:
                wrong.append(("public", x["text"], t["vp"]))
        if x.get("bluff"):
            if not (stated == x["said"] != x["truth"] == w["reason"]):
                wrong.append(("bluff record", x["text"], w["reason"], x["said"]))
        elif stated != w["reason"] or not CLAIMS[stated](t, w):
            wrong.append(("false", x["text"], stated, w, {k: t[k] for k in ("d_self", "d_part", "value", "near") if k in t}))
    print(f"\nVA5 stated reasons {n_stated}, true reasons {dict(n_true)}")
    assert n_stated >= 100 and not wrong, wrong[:6]


def test_va5_reason_bluffs_follow_the_bots_index(rows):
    """Gate: the realized rate of bluffed reasons is within 0.10 of the bots' bluff index, pooled over statements."""
    st = [(r["lines"][0], r["s"].voice.profiles[r["bot"]].bluff) for r in rows
          if r["lines"] and r["lines"][0].get("bluffable") == "reason"]
    rate_, index = sum(bool(x["bluff"]) for x, _ in st) / len(st), sum(b for _, b in st) / len(st)
    print(f"\nVA5 reason statements {len(st)}, bluffs {rate_:.3f}, index {index:.3f}")
    assert len(st) >= 100 and abs(rate_ - index) <= 0.10


def test_va5_quiet_mode_still_answers_typed_offers(typed):
    """Quiet mode answers your typed offers too (must-say), with the same moves."""
    for seed in list(GAME_SEEDS)[:4]:
        q, offers = typed_play(seed, opponents(seed), backend=TemplateBackend(), quiet=True)
        assert q.actions == typed[seed][0].actions
        asked = [r for r in answers(q, offers) if r["asked"]]
        assert asked and all(r["lines"] or r["before"] >= EXHAUSTED_AFTER for r in asked)
        assert all(x.get("intent") in rate.QUIET + ("got_need",) for x in q.voice.chat if x["kind"] == "bot")


# ---------------------------------------------------------------- no-regress, files, leak
@pytest.mark.parametrize("seed", range(301112, 301116))
def test_va5_moves_identical_with_and_without_the_parser(seed):
    """Gate: the same typed offers, parsed or sent with the buttons, with talk or without: identical moves."""
    opp = opponents(seed)
    typed_, offers = typed_play(seed, opp, backend=TemplateBackend())
    buttons, _ = typed_play(seed, opp, backend=TemplateBackend(), parse=False)
    off, _ = typed_play(seed, opp, backend=OffBackend())
    quiet, _ = typed_play(seed, opp, backend=TemplateBackend(), quiet=True)
    assert typed_.actions == buttons.actions == off.actions == quiet.actions
    assert offers and typed_.typed_offers and not buttons.typed_offers
    assert any(x.get("typed") for x in typed_.voice.chat) and not any(x.get("typed") for x in buttons.voice.chat)


def test_va5_valuer_rules_and_engine_files_unchanged():
    """Gate: no file the moves depend on differs from the branch base (ca82e54), tracked or new."""
    if shutil.which("git") is None or subprocess.run(["git", "cat-file", "-e", "ca82e54^{commit}"], cwd=ROOT).returncode:
        pytest.skip("git or the base commit unavailable")
    paths = ["catan_rl/trade", "catan_rl/env", "catan_rl/rl", "catan_rl/agents", "catan_rl/belief", "catan_rl/policy"]
    diff = subprocess.run(["git", "diff", "--name-only", "ca82e54", "--", *paths], cwd=ROOT, capture_output=True, text=True)
    new = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT, capture_output=True, text=True)
    assert diff.returncode == 0 and diff.stdout.strip() == "" and new.stdout.strip() == "", (diff.stdout, new.stdout)


def test_va5_answer_leak_redeal_the_other_hands(typed):
    """Gate: at a bot's answer to your typed offer, every other player's hidden cards redealt (yours included: same
    counts, dev cards and deck order too) -> the same decision, the same candidates (facts, reasons, meta) and the
    same line. The answer reads only the bot's own hand and signals and public facts."""
    rng = random.Random(GAME_SEEDS[0])
    probes = changed = 0
    for seed in (GAME_SEEDS[0], GAME_SEEDS[1], GAME_SEEDS[2]):  # two L2 tables and a mixed one (rule-bot reasons)
        s, offers = typed[seed]
        pts = [r for r in answers(s, offers) if r["asked"]]
        for r in pts[:: max(1, len(pts) // 8)][:8]:
            base = {"id": "leak", "seed": s.seed, "human_seat": s.human_seat, "opponents": s.opponents,
                    "actions": s.actions[:r["j"]], "voice": {"chat": []}, "typed_offers": sorted(s.typed_offers)}
            c = r["bot"]
            for _ in range(2):
                a, _, _ = _live(base)
                b, _, diff = _live(base, lambda st: _redeal(st, {c}, rng, devs=True))
                assert a._current() == c and a.trade["typed"]
                a.step_ai()
                b.step_ai()
                view = lambda g: json.dumps({"act": g.actions[-1], "chat": [x for x in g.voice.chat if x["color"] == c],
                                             "cands": [{**i.to_dict(), "meta": i.meta} for i in g.voice.last_candidates
                                                       if i.speaker == c]}, sort_keys=True, default=str)
                assert view(a) == view(b), (seed, r["j"], c)
                assert [x for x in a.voice.chat if x["color"] == c and x.get("why")], (seed, r["j"])
                probes += 1
                if diff:
                    changed += 1
                    break
    assert probes >= 20 and changed >= 20, (probes, changed)


# ---------------------------------------------------------------- talk rules, fallback, persistence
def _answer(typed_: bool, vp: int = 5, to_me: bool = True, reason: str = "ripoff"):
    t = tbl(me={"vp": vp, "cards": 4, "dev": 1, "knights": 1, "road": 4})
    return mk("answer_yours", {"subject": "me", "answer": "no", "you_give": {"wheat": 1}, "you_get": {"ore": 1}, "typed": typed_,
                               "to_me": to_me, "reason": reason, "want_res": "wheat", "spare_res": "wheat", "lack_res": "ore",
                               "table": t}, "you")


def test_va5_typed_answers_are_must_say():
    """An answer to an offer you typed is said in quiet mode, at 8+ VP, past the soft cap and with no room left; an
    answer to an offer you did not make to that bot never is; a button offer keeps its usual small chance."""
    full = [{"kind": "bot", "color": "BLUE", "intent": "my_city", "n": k, "text": f"x{k}"} for k in range(rate.SOFT_CAP + 4)]
    profs = {"BLUE": profile("hype", "General American", "none")}
    for quiet in (False, True):
        for chat in ([], full):
            it = _answer(True, vp=9)
            assert rate.plan([it], 500, 301110, {"BLUE": 1, "ORANGE": 0}, profs, chat, quiet=quiet) == [it]
            b = rate.Budget(chat)
            b.room = 0
            assert b.admits(it)
    assert rate.prob(_answer(False, to_me=False)) == 0.0 and rate.prob(_answer(True, to_me=False)) == 0.0
    assert rate.prob(_answer(False)) == 0.05 and not rate.must_say(_answer(False))
    assert not rate.unprompted([{"kind": "bot", "intent": "answer_yours", "typed": True}])


def test_va5_answer_falls_back_to_a_plain_no_once_every_reason_line_is_said():
    s = GameSession("f", 301110, 0, L2, voice_backend=TemplateBackend(), replier=None)
    d, bot = s.voice, s.voice.bots[0]
    it = mk("answer_yours", {**_answer(True, reason="cant").facts}, "you")
    it = it.__class__(it.type, bot, d.listener, "you", it.facts, it.priority, None)
    conds, texts = [], []
    for k in range(40):
        line = d._realize(it, 1000 + k, 0)
        if line is None:
            break
        conds.append(ENTRY_BY_TID[line["tid"]].cond)
        texts.append(line["text"])
    n_cant = conds.count("no_cant")
    assert n_cant >= 4 and conds[:n_cant] == ["no_cant"] * n_cant and set(conds[n_cant:]) == {"no_plain"}
    assert len(set(texts)) == len(texts) and line is None


def test_va5_typed_offers_persist_and_resume(typed):
    s, offers = typed[GAME_SEEDS[0]]
    d = json.loads(json.dumps(s.to_dict()))
    assert d["typed_offers"] == sorted(o["n"] for o in offers)
    r = GameSession.from_dict(d, voice_backend=TemplateBackend())
    assert r.typed_offers == s.typed_offers and r.to_dict() == s.to_dict()
    k = offers[len(offers) // 2]["n"]  # resumed mid-offer: the open trade is still the typed one
    m = GameSession.from_dict({**d, "actions": d["actions"][:k + 1]}, voice_backend=TemplateBackend())
    assert m.trade is not None and m.trade["typed"] and m.trade["offerer"] == s.human


def test_va5_api_chat_only_drafts_and_parse_changes_nothing(tmp_path, monkeypatch):
    """Gate: a typed offer through /chat is a draft only (no engine call, no trade, no bot reply, same version);
    /parse stores nothing; the offer is made only through /trade, where the bots answer it."""
    app = create_app(tmp_path / "store", tmp_path / "nodist")
    client = app.test_client()
    p = client.post("/api/games", json={"seed": 301190, "human_seat": 0, "opponents": L2}).get_json()
    gid = p["id"]
    s = app.config["store"].get(gid)
    rng = random.Random(301190)
    while not (s.awaiting() == "human" and s._main_phase(s.human) and sum(TR.own_hand(s.env.game.state, Color(s.human)))):
        s.step_ai() if s.awaiting() == "ai" else human_step(s, rng)
    app.config["store"].save(s)
    hand = TR.own_hand(s.env.game.state, Color(s.human))
    g = RES5[next(i for i, n in enumerate(hand) if n)]
    r = next(x for x in RES5 if x != g)
    bot = next(c for c in s._order if c != s.human)
    calls = []
    orig = GameSession._apply
    monkeypatch.setattr(GameSession, "_apply", lambda self, e: (calls.append(e), orig(self, e))[1])
    before = (s.version, list(s.actions), len(s.voice.chat))
    q = client.post(f"/api/games/{gid}/chat", json={"text": f"{bot.lower()} ill give u a {g} for a {r}"}).get_json()
    want = {"give": {g: 1}, "get": {r: 1}, "to": bot}
    assert {k: q["offer_draft"][k] for k in want} == want and "press Offer to send" in q["offer_draft"]["text"]
    assert calls == [] and s.trade is None and (s.version, s.actions) == before[:2]
    assert len(s.voice.chat) == before[2] + 1 and s.voice.chat[-1]["kind"] == "human"  # no bot reply to a draft
    stored = (tmp_path / "store" / f"{gid}.json").read_text()
    o = client.post(f"/api/games/{gid}/parse", json={"text": f"anyone got {r}? ill give {g}"}).get_json()["offer"]
    assert {k: o[k] for k in want} == {**want, "to": None}
    assert (tmp_path / "store" / f"{gid}.json").read_text() == stored and calls == [] and len(s.voice.chat) == before[2] + 1
    short = client.post(f"/api/games/{gid}/parse", json={"text": f"ill give 9 {g} for a {r}"}).get_json()["offer"]
    assert short["desc"] == f"9 {g} for 1 {r} to everyone" and short["text"].endswith("but you don't have those cards")
    assert client.post(f"/api/games/{gid}/parse", json={"text": "gg"}).get_json() == {"offer": None}
    assert client.post(f"/api/games/{gid}/parse", json={}).status_code == 400
    t = client.post(f"/api/games/{gid}/trade", json={"version": s.version, "kind": "offer", **want}).get_json()
    assert calls[0][0] == "offer" and t["version"] == before[0] + 1 and before[0] in s.typed_offers
    while s.awaiting() == "ai" and s.env.game.state.is_resolving_trade and s.trade is not None:
        s.step_ai()
    assert [x["color"] for x in s.voice.chat if x.get("intent") == "answer_yours" and x.get("typed")] == [bot]


# ---------------------------------------------------------------- review round 1: parser vetoes, determinism, safety
@pytest.mark.parametrize("text", ["not giving wheat for ore", "cant do wheat for ore", "can't do wheat for ore",
                                  "i wouldnt give wheat for ore", "stop offering wheat for ore", "wheat for ore lol jk",
                                  "i don't want wheat for ore", "ill give 12 wheat for ore", "five wheat for an ore",
                                  "5x wheat for ore", "0 wheat for an ore", "ill give u 10 of that wheat for an ore",
                                  "ill give five of that wheat for one ore"])
def test_va5_refusals_and_unreadable_counts_are_never_offers(text):
    """Post-gate (review round 1): refusals, take-backs and counts the parser can't read exactly are not offers, and
    never reach the model either (no labelled message changes: docs/voice.md)."""
    llm = FakeLLM('{"offer": true, "give": {"wheat": 1}, "get": {"ore": 1}, "to": null}')
    assert trade_parse.parse(text, llm) is None and llm.seen == []


@pytest.mark.parametrize("text,want", [
    ("ill give a sheep for a brick, im on 11 cards", {"give": {"sheep": 1}, "get": {"brick": 1}, "to": None}),
    ("red 2 wheat for an ore, 10 points here i come", {"give": {"wheat": 2}, "get": {"ore": 1}, "to": "red"}),
    ("ill give u 2 of that wheat for an ore", {"give": {"wheat": 2}, "get": {"ore": 1}, "to": None}),
])
def test_va5_a_number_about_something_else_is_not_a_count(text, want):
    assert T.canonical(trade_parse.parse_rules(text)) == T.canonical(want)


def test_va5_leader_lines_and_bluffs_keep_the_public_facts_true():
    """'The leader' lines need you strictly ahead in visible VP (a tie says 'too close to winning'); a bluff may claim
    the near-win refusal only when you are at 8+ visible VP and the bot's own top threat; rule bots never claim it."""
    from catan_rl.tests.test_voice import va5_answers
    from catan_rl.voice import templates
    tied, lead = [it for it in va5_answers() if it.facts["reason"] == "leader"]
    p = profile("grumpy", "General American", "none")
    assert {e.cond for e in templates.entries(tied, p.tone, p.profanity)} == {"no_leader"}
    assert {e.cond for e in templates.entries(lead, p.tone, p.profanity)} == {"no_leader", "no_leader_top"}
    ex = GameSession("u", 301110, 0, L2, voice_backend=TemplateBackend(), replier=None).voice.extractor
    you, other = ex.listener, ex.bots[0]
    l2 = {"src": "L2", "reason": "ripoff", "want": "wheat", "spare": "wheat", "lack": "ore", "top": you}
    alts = lambda w, vp, answer="no": ex._answer_meta({"answer": answer}, w, vp)["alts"]
    assert "leader" in alts(l2, 8) and "leader" not in alts(l2, 7) and "leader" not in alts({**l2, "top": other}, 9)
    assert alts(l2, 9) == ["no_need", "not_worth", "helps_you", "leader", "cant"]
    rule = {"src": "value_function", "reason": "cant", "want": "wheat", "spare": "wheat", "lack": "ore", "top": None}
    assert alts(rule, 9) == ["ripoff", "not_worth"] and alts({**rule, "reason": "ripoff"}, 9) == ["not_worth", "cant"]
    assert alts({**l2, "reason": "good"}, 9, "yes") == ["need"] and alts({**l2, "reason": "need"}, 9, "yes") == []


def test_va5_typed_games_identical_across_hash_seeds():
    """Drafts, typed offers, answers, reasons and bluffs never depend on Python's hash seed."""
    code = ("import json,sys;sys.path.insert(0,'.');from catan_rl.tests.test_va5 import typed_play,truth_hook;"
            "from catan_rl.voice.backends import TemplateBackend;"
            "s,o=typed_play(301116,['L2','L2','L2'],backend=TemplateBackend());"
            "print(json.dumps({'chat':s.voice.chat,'actions':s.actions,'typed':sorted(s.typed_offers),'offers':o},"
            "sort_keys=True,default=str))")
    outs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=h),
                           capture_output=True, text=True, check=True).stdout for h in ("0", "4242")]
    assert outs[0] == outs[1]
    chat = json.loads(outs[0])["chat"]
    assert any(x.get("typed") and x.get("bluffable") == "reason" for x in chat)
    assert any(x.get("typed") and x.get("bluff") for x in chat)


def test_va5_reasons_and_bluffs_never_reach_the_browser(tmp_path):
    """The answers' reasons, value-head numbers, bluff records and the typed flag stay on the server: the saved game
    has them, the game payload never; a chat draft carries only the offer and its text."""
    app = create_app(tmp_path / "s", tmp_path / "d")
    client = app.test_client()
    s, _ = typed_play(301117, L2, backend=TemplateBackend())
    s.gid = "va5payload"
    app.config["store"].put(s)
    saved = json.loads((tmp_path / "s" / "va5payload.json").read_text())
    assert any(x.get("why") and x.get("bluffable") == "reason" for x in saved["voice"]["chat"]), "vacuous probe"
    q = client.get("/api/games/va5payload").get_json()
    assert all(set(x) == {"id", "n", "color", "kind", "text"} for x in q["chat"])
    blob = json.dumps({k: v for k, v in q.items() if k != "chat"})
    for word in ("why", "d_self", "d_part", "bluff", "truth", "typed", "reason", "needs", "marginal"):
        assert f'"{word}"' not in blob, word
    p = client.post("/api/games", json={"seed": 301117, "human_seat": 1, "opponents": L2}).get_json()
    d = client.post(f"/api/games/{p['id']}/chat", json={"text": "ill give a wheat for an ore"}).get_json()
    assert set(d["offer_draft"]) == {"give", "get", "to", "desc", "text"}
    assert "offer_draft" not in client.post(f"/api/games/{p['id']}/parse", json={"text": "gg"}).get_json()


def _my_main_turn(s: GameSession, holding: Optional[str] = None) -> None:
    """Advance (the AI moves; you only place your opening pieces, roll, discard, move the robber and end turns) to
    your next main phase, holding ``holding`` (else any card)."""
    first = True
    while True:
        st = s.env.game.state
        hand = TR.own_hand(st, Color(s.human))
        if s.awaiting() == "human" and s._main_phase(s.human) and not first and (
                hand[RES5.index(holding)] if holding else sum(hand)):
            return
        if s.awaiting() == "ai":
            s.step_ai()
            continue
        assert s.awaiting() == "human", "game over before the probe"
        p = s.payload()
        if not p["legal"]:
            s.respond_human(False) if p["trade"]["stage"] == "responding" else s.confirm_human(None)
            continue
        if s._main_phase(s.human) and first:
            first = False
            continue
        group = next(gr for gr in ("discard", "robber", "roll", "end", "settlement", "road")  # placements first
                     if any(a["group"] == gr for a in p["legal"]))
        s.apply_human(next(a for a in p["legal"] if a["group"] == group)["index"])
        first = False


def test_va5_a_draft_only_marks_an_offer_sent_on_its_own_turn():
    """A typed draft belongs to the turn it was typed in: the same offer sent from the buttons on a later turn is a
    button offer (its answers keep their usual chances), on the same turn a typed one."""
    s = GameSession("d", 301118, 2, L2, voice_backend=TemplateBackend(), replier=None)
    _my_main_turn(s)
    hand = TR.own_hand(s.env.game.state, Color(s.human))
    g = RES5[next(i for i, n in enumerate(hand) if n)]
    r = next(x for x in RES5 if x != g)
    s.chat_human(f"ill give a {g} for a {r}", now=10.0)
    assert s.offer_draft is not None
    n = len(s.actions)
    s.offer_human({g: 1}, {r: 1})
    assert n in s.typed_offers and s.trade["typed"]
    while s.awaiting() == "ai":
        s.step_ai()
    if s.env.game.state.current_prompt == ActionPrompt.DECIDE_ACCEPTEES:
        s.confirm_human(None)
    s.chat_human(f"ill give a {g} for a {r}", now=20.0)  # typed again this turn, never sent
    end = next(a for a in s.payload()["legal"] if a["group"] == "end")
    s.apply_human(end["index"])
    _my_main_turn(s, holding=g)
    n = len(s.actions)
    s.offer_human({g: 1}, {r: 1})
    assert n not in s.typed_offers and not s.trade["typed"]


def test_va5_a_failed_reason_gives_a_plain_answer_and_the_same_moves(monkeypatch):
    """Reasons are talk only: when they fail, every bot still moves the same and answers a typed offer plainly."""
    base, _ = typed_play(301119, L2, backend=TemplateBackend())

    def boom(self, *a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(GameSession, "_answer_why", boom)
    s, _ = typed_play(301119, L2, backend=TemplateBackend())
    assert s.actions == base.actions
    ans = [x for x in s.voice.chat if x.get("intent") == "answer_yours" and x.get("typed")]
    assert ans and all(ENTRY_BY_TID[x["tid"]].cond in ("yes_plain", "no_plain") and not x.get("why") for x in ans)


def test_va5_llm_voice_answers_offers_with_templates():
    """The opt-in LLM voice never writes an answer to your offer (typed or not, with or without a reason): the
    template line, which matches the real decision, is served."""
    from catan_rl.tests.test_voice import va5_answers
    calls = []

    def gen(prompt, seed, max_tokens, deadline):
        calls.append(prompt)
        return "deal, love it"
    p = profile("grumpy", "British (London)", "mild")
    plain = mk("answer_yours", {"subject": "me", "answer": "no", "you_give": {"sheep": 1}, "you_get": {"ore": 1}}, "you")
    for k, it in enumerate(va5_answers() + [plain]):
        r = LLMBackend("unused", generator=gen, budget_s=0.2).realize(it, p, (301110, k, 1, 0))
        assert r.source == "template" and r.text == TemplateBackend().realize(it, p, (301110, k, 1, 0)).text
    assert calls == []
