"""Spec VA6 gates: deals and extortion (docs/voice.md).

Seeds (docs/baselines.md): VA6 test-only 301500-301599. Tests use 301500-301519: eval-harness games 301504-301506
(masking, legal trades, follow-throughs, bluffs and the leak probes), no-regress digests 301514-301517 (the base
commit's moves, fixtures/va6_base_moves.json), web games 301507-301509 and 301518-301519 (typed deals, bribes, gifts,
replay, payloads, quiet mode, hash seeds), API 301510. 301500-301503 and 301510-301513 also ran the dev's functional
smokes, and 301500-301519 the exposure smoke after the PM's trigger change (scripts/va6_smoke.py). The labelled deal set
(catan_rl/deals/labels/va6_deals.jsonl) uses no seeds; it was written and committed before any parser code, and its
held-out half was scored once on the frozen parser (docs/voice.md). No test loads a language model (L2's checkpoint
plays throughout).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
from catanatron.game import is_valid_trade
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color

from catan_rl.deals import agents as DA
from catan_rl.deals import core, policy, talk
from catan_rl.deals import labels as DL
from catan_rl.deals import parse as DP
from catan_rl.deals import web as DW
from catan_rl.deals.book import DealBook
from catan_rl.env import COLORS, CatanEnv
from catan_rl.env.actions import to_index
from catan_rl.eval import agents as A
from catan_rl.eval import match as M
from catan_rl.tests.test_voice import _redeal, human_step, profile
from catan_rl.trade import rules as TR
from catan_rl.voice import trade_labels as T5
from catan_rl.voice import understand_labels as U5
from catan_rl.voice.backends import TemplateBackend
from catan_rl.voice.profile import TONES, bluff_index
from catan_rl.voice.validator import validate
from catan_rl.web.app import create_app
from catan_rl.web.session import RES5, TEST_SEEDS, GameSession

ROOT = Path(__file__).resolve().parents[2]
LABELS_SHA256 = "f3eb8169c18f729cd64a74c9136205f2f0a6b732a2942fde460c43c499abb190"  # the committed set, never edited
PARSER_SHA256 = "175f4177142525bb0eb32e264d4ab586788b736a3b6fc1db79e3a40d6a19af05"  # frozen before the held-out scoring
CK = "checkpoints/ppo_FINAL.pt"
DEAL, TRADE, RESP = f"ppo_deal:{CK}", f"ppo_trade:{CK}", "value_function+resp"
L2 = ["L2"] * 3
EVAL_GAMES = [(seed, rot) for seed in (301504, 301505, 301506) for rot in range(4)]


# ---------------------------------------------------------------------------- parser gate
def test_va6_labelled_set_is_frozen_and_split():
    with open(DL.PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == LABELS_SHA256
    rows = DL.load()
    assert len(rows) >= 80 and len({r["text"] for r in rows}) == len(rows) == len({r["id"] for r in rows})
    assert {r["kind"] for r in rows} == set(DL.KINDS)
    sp = DL.split(rows)
    assert not {r["id"] for r in sp["dev"]} & {r["id"] for r in sp["heldout"]}
    held = sp["heldout"]
    deals = [r for r in held if r["kind"] in DL.DEAL_KINDS]
    assert len(held) >= 30 and len(held) - len(deals) >= 10
    for t in ("no_rob", "no_block"):
        assert sum(r["label"]["promise"]["type"] == t for r in deals) >= 8, t
    assert {r["label"]["promise"]["by"] for r in deals} == {"me", "you"}
    for r in rows:
        assert (r["label"] is not None) == (r["kind"] in DL.DEAL_KINDS), r
        if r["kind"] == "gift":
            assert r["gift"]["get"], r


def test_va6_parser_is_frozen_and_keeps_its_recorded_numbers():
    """The held-out half was scored once on this exact parser (docs/voice.md): a regression guard."""
    with open(DP.__file__, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == PARSER_SHA256
    sp = DL.split(DL.load())
    h, d = DL.score(sp["heldout"], DP.parse), DL.score(sp["dev"], DP.parse)
    assert (h["deals_ok"], h["deals"], h["false_deals"], h["nondeals"], h["gifts_ok"]) == (42, 44, 0, 18, 5)
    assert (d["deals_ok"], d["deals"], d["false_deals"], d["gifts_ok"]) == (41, 41, 0, 5)
    assert h["deal_acc"] >= 0.90


def test_va6_parser_leaves_va5_and_va5b_messages_alone():
    """The deal parser runs before VA5's offer parser and VA5b's replies: none of their labelled messages is read as a
    deal or a gift, so their held-out gates are untouched."""
    for rows in (T5.load(), U5.load()):
        assert [r["text"] for r in rows if DP.parse(r["text"]) is not None] == []


def test_va6_parser_reads_the_spec_examples():
    assert DP.parse("gimme a wheat for my sheep and i wont block u") == {
        "give": {"sheep": 1}, "get": {"wheat": 1}, "to": None, "promise": {"type": "no_block", "by": "me"}}
    assert DP.parse("2 wheat for a sheep or the robber's on you") == {
        "give": {"sheep": 1}, "get": {"wheat": 2}, "to": None, "promise": {"type": "no_rob", "by": "me"}}
    assert DP.parse("ill give u 2 wheat for a sheep if u keep the robber off me") == {
        "give": {"wheat": 2}, "get": {"sheep": 1}, "to": None, "promise": {"type": "no_rob", "by": "you"}}
    assert DP.parse("just give me a wheat") == {"gift": True, "get": {"wheat": 1}, "to": None, "threat": None}


# ---------------------------------------------------------------------------- semantics
def _mid_game(seed: int = 301504, n: int = 160) -> CatanEnv:
    """A real game after ``n`` actions (L2 vs 3 value_function, no trading), for state-level tests."""
    specs = {c: A.get(f"ppo:{CK}" if i == 0 else "value_function") for i, c in enumerate(COLORS)}
    agents = {c: s.factory(c) for c, s in specs.items()}
    env = CatanEnv(record_events=False)
    env.reset(seed, {c: None for c in COLORS})
    while len(env.game.state.action_records) < n and not env.done:
        c = env.current_player()
        ag, acts = agents[c], env.game.playable_actions
        env._apply(ag.decide(env.game, acts) if hasattr(ag, "decide") else env._resolve(ag(env, c)))
    return env


def test_va6_credibility_is_public_and_follows_the_formula():
    env = _mid_game()
    st = env.game.state
    t = st.colors[0]
    n = core.dev_count(st, t)
    played = {d: sum(int(st.player_state.get(f"P{st.color_to_index[c]}_PLAYED_{d}", 0)) for c in st.colors)
              for d in core.PLAYED}
    u, kn = 25 - sum(played.values()), 14 - played["KNIGHT"]
    p = 1.0
    for i in range(n):
        p *= (u - kn - i) / (u - i)
    want = 1 - (5 / 6) ** 2 * p
    assert core.c_rob(st, t) == pytest.approx(want)
    blocks = {x: core.c_block(st, t, x) for x in st.colors[1:]}
    # c_block: an R1(target) node already in the threatener's network, or one a single road of its own reaches
    # (the engine's own road building, on copies of the board)
    for x in st.colors[1:]:
        r1 = core.r1(st, x)
        reach = core.net(st.board, t)
        for e in st.board.buildable_edges(t):
            b2 = st.board.copy()
            b2.build_road(t, e)
            reach |= core.net(b2, t)
        assert blocks[x] == (1.0 if r1 & reach else 0.0), x
    # public only: every hand and dev-card identity redealt (same counts), and nothing changes
    rng = random.Random(1)
    for _ in range(3):
        g2 = env.game.copy()
        assert _redeal(g2.state, set(), rng)
        assert core.c_rob(g2.state, t) == pytest.approx(want)
        assert {x: core.c_block(g2.state, t, x) for x in st.colors[1:]} == blocks


def test_va6_predicates_match_the_rules():
    env = _mid_game()
    st = env.game.state
    from catanatron.models.actions import robber_possibilities
    a, b = st.colors[0], st.colors[1]
    assert TR.card_count(st, b) >= 1
    # ground truth from the engine: the tiles where a robber move may steal from b are the tiles with b's buildings
    owned = {act.value[0] for act in robber_possibilities(st, a) if act.value[1] == b} | (
        {st.board.robber_coordinate} if b in core.tile_owners(st, st.board.robber_coordinate) else set())
    assert owned
    for coord in st.board.map.land_tiles:
        move = Action(a, ActionType.MOVE_ROBBER, (coord, None))
        assert core.breaks_no_rob(st, a, b, move) == (coord in owned)
        assert core.breaks_no_rob(st, a, b, Action(a, ActionType.MOVE_ROBBER, (coord, b)))  # stealing from it
        assert not core.breaks_no_rob(st, b, a, move)  # only the promiser's own moves count
    before = core.r1(st, b)
    assert before
    for node in st.board.buildable_node_ids(a):  # a settlement on or next to an R1 node takes it (distance rule)
        b2 = st.board.copy()
        b2.build_settlement(a, node, False)
        near = {node} | set(_neighbours(node))
        assert core.breaks_no_block(st, a, b, Action(a, ActionType.BUILD_SETTLEMENT, node)) == bool(before & near)
        assert bool(before - core.r1(st, b, b2)) == bool(before & near)
    for node in [n for n, (c, _) in st.board.buildings.items() if c == a]:
        assert not core.breaks_no_block(st, a, b, Action(a, ActionType.BUILD_CITY, node))
    for e in sorted(st.board.buildable_edges(a)):  # a road shrinks R1 only by taking an edge the promisee needed
        b2 = st.board.copy()
        b2.build_road(a, e)
        lost = before - core.r1(st, b, b2)
        assert core.breaks_no_block(st, a, b, Action(a, ActionType.BUILD_ROAD, e)) == bool(lost)
        assert not core.breaks_no_block(st, a, b, Action(b, ActionType.BUILD_ROAD, e))  # another player's build


def _neighbours(n):
    from catanatron.models.board import STATIC_GRAPH
    return list(STATIC_GRAPH.neighbors(n))


def test_va6_breaker_draw_rate_matches_half_the_bluff_index():
    """Gate: pooled over 2,400 simulated deals (100 game seeds x 4 seats x 6 deals, each seat with its own bluff
    index), the planned-break rate is within 0.05 of index x 0.5. Tested on the draws, not on actual breaks."""
    flags, expect = [], []
    for seed in range(301500, 301600):
        for seat in range(4):
            b = bluff_index(seed, seat)
            for did in range(6):
                flags.append(core.plans_break(seed, seat, did, b))
                expect.append(0.5 * b)
    assert len(flags) >= 2000
    assert abs(np.mean(flags) - np.mean(expect)) <= 0.05, (np.mean(flags), np.mean(expect))
    # keyed by integers only: the same draw in any order; an index of 0 never breaks
    assert core.plans_break(301500, 2, 3, 0.9) == core.plans_break(301500, 2, 3, 0.9)
    assert not any(core.plans_break(301500, s, d, 0.0) for s in range(4) for d in range(50))
    assert all(core.plans_break(301500, s, d, 2.0) for s in range(4) for d in range(50))


# ---------------------------------------------------------------------------- eval-harness games
def eval_game(lineup, seed: int, rot: int, no_extortion: bool = False):
    """``match.play_one``'s game with the env and driver kept for inspection; ``no_extortion``: deals on, but the
    trigger never fires."""
    order = M.turn_order(seed)
    slot_of = {order[(s + rot) % 4]: s for s in range(4)}
    random.seed(seed * 4 + rot)
    specs = {c: A.get(lineup[slot_of[c]]) for c in COLORS}
    env = CatanEnv(track_viewers=[c for c, s in specs.items() if s.needs_belief], record_events=False)
    traders = {c: s.trader(c) for c, s in specs.items() if s.trader is not None}
    from catan_rl.trade.driver import TradeDriver
    cls = TradeDriver
    if any(getattr(t, "deals", False) for t in traders.values()):
        from catan_rl.deals.driver import DealDriver as cls
    driver = env.pre_decision = cls(traders)
    with pytest.MonkeyPatch.context() as mp:
        if no_extortion:
            mp.setattr(DealBook, "can_extort", lambda self, c: False)
        env.reset(seed, {c: s.factory(c) for c, s in specs.items()})
        env.play()
    return env, driver, slot_of


def _hidden_variant(game, book, keep: str, rng: random.Random):
    """The same public state with everything ``keep`` can't see changed: the other players' hands (same counts),
    their dev cards (knights included) and the deck order, the other bots' bluff indices and breaker flags."""
    g2 = game.copy()
    changed = _redeal(g2.state, {keep}, rng)
    b2 = copy.copy(book)
    b2.bluff = {c: (v if c == keep else round(rng.random(), 4)) for c, v in book.bluff.items()}
    b2.promises = [dict(p, planned=p["planned"] if p["promiser"] == keep else rng.random() < 0.5) for p in book.promises]
    return g2, b2, changed


@pytest.fixture(scope="module")
def deal_games():
    """Twelve L2-with-deals games vs 3 value_function+resp (3 seeds x 4 rotations). Every overlay mask is recorded, and at
    extortion decisions past the frequency rules, deal answers and follow-through decisions with a threat action on the
    table (the ones the bot took first) the same decision is recomputed with the decider's hidden-from-it state changed
    (the leak probes)."""
    probes: List[Dict[str, Any]] = []
    masks: List[tuple] = []
    creds: List[float] = []
    edge: List[tuple] = []
    rng = random.Random(301504)
    orig_ext, orig_resp, orig_ft, orig_mask = policy.extortion, policy.respond, policy.follow_through, DealBook.mask
    count = lambda kind, **kw: sum(p["kind"] == kind and all(p[k] == v for k, v in kw.items()) for p in probes)

    def ext(book, env, me, trader, dval):
        out = orig_ext(book, env, me, trader, dval)
        if out is not None:  # its credibility from the state it was decided in
            creds.append(core.credibility(env.game.state, out["promise"]["type"], me, Color(out["to"])))
            if len(edge) < 3:  # the same decision with every threat's credibility at 0.49, then at 0.5
                with pytest.MonkeyPatch.context() as m2:
                    m2.setattr(core, "credibility", lambda *a: 0.49)
                    lo = orig_ext(book, env, me, trader, dval)
                    m2.setattr(core, "credibility", lambda *a: 0.5)
                    hi = orig_ext(book, env, me, trader, dval)
                edge.append((lo, hi))
        key = lambda o: None if o is None else (o["to"], o["give"], o["get"], o["promise"]["type"])
        if book.can_extort(me.value) and count("extortion") < 16:  # past the frequency rules: it reads the state
            g2, b2, ch = _hidden_variant(env.game, book, me.value, rng)
            probes.append({"kind": "extortion", "changed": ch, "made": out is not None,
                           "same": key(orig_ext(b2, SimpleNamespace(game=g2), me, trader, dval)) == key(out)})
        return out

    def resp(book, env, me, deal, trader, dval):
        out = orig_resp(book, env, me, deal, trader, dval)
        if count("respond") < 16:
            g2, b2, ch = _hidden_variant(env.game, book, me.value, rng)
            probes.append({"kind": "respond", "changed": ch, "yes": out,
                           "same": orig_resp(b2, SimpleNamespace(game=g2), me, deal, trader, dval) == out})
        return out

    def ft(book, game, me, allowed, dval):
        out = orig_ft(book, game, me, allowed, dval)
        st = game.state
        live = any(core.breaks(st, t["type"], me, Color(t["target"]), a)  # a threat action is on the table
                   for t in book.threats_for(me.value) for a in allowed)
        if (out is not None and count("follow", picked=True) < 8) or (
                out is None and live and count("follow", picked=False) < 12):
            g2, b2, ch = _hidden_variant(game, book, me.value, rng)
            probes.append({"kind": "follow", "changed": ch, "picked": out is not None,
                           "same": orig_ft(b2, g2, me, allowed, dval) == out})
        return out

    def mask(self, game, c, acts):
        out = orig_mask(self, game, c, acts)
        masks.append((len(acts), len(out[0]), out[1]))
        return out

    games = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(policy, "extortion", ext)
        mp.setattr(policy, "respond", resp)
        mp.setattr(policy, "follow_through", ft)
        mp.setattr(DealBook, "mask", mask)
        for seed, rot in EVAL_GAMES:
            games.append(eval_game((DEAL, RESP, RESP, RESP), seed, rot))
    return {"games": games, "probes": probes, "masks": masks, "creds": creds, "edge": edge}


def test_va6_extortion_frequency_rules():
    """PM decision 2 (2026-12-13 16:55): not before a bot's 3rd main-phase turn, at most 2 extortion offers a game, at
    least 4 of its own turns apart; only L2 bots, only with deals on. Offers registered but never sent don't count."""
    from catan_rl.deals import book as B
    cs = [c.value for c in COLORS]
    b = DealBook(301500, cs, {cs[0]: "L2", cs[1]: "rule", cs[2]: "human", cs[3]: "L2"})
    me = cs[0]
    b.turns[me] = 1
    assert not b.can_extort(me)
    b.turns[me] = 2
    assert b.can_extort(me) and not b.can_extort(cs[1]) and not b.can_extort(cs[2])
    first = {"extortion": True, "offerer": me, "status": "refused"}
    b.deals.append(first)
    b.last_extort[me] = 2
    for t, ok in ((3, False), (5, False), (6, True)):
        b.turns[me] = t
        assert b.can_extort(me) is ok, t
    b.deals.append({"extortion": True, "offerer": me, "status": "registered"})  # never sent
    assert b.can_extort(me)
    b.deals.append({"extortion": True, "offerer": me, "status": "executed"})
    b.last_extort[me] = 6
    b.turns[me] = 40
    assert not b.can_extort(me) and b.can_extort(cs[3]) is False  # cs[3] is still in its opening
    b.turns[cs[3]] = 2
    assert b.can_extort(cs[3])
    assert (B.MAX_EXTORTIONS, B.EVERY_TURNS, policy.MIN_C) == (2, 4, 0.5)
    assert not DealBook(301500, cs, {c: "L2" for c in cs}, mode="talk").can_extort(me)


def test_va6_extortions_in_games_follow_the_pm_rules(deal_games):
    """In the eval games: every extortion was credible (c >= 0.5 in the state it was decided in), no bot made more than
    2 in a game, and a bot's extortions were at least 4 of its END_TURNs apart (from the action records)."""
    assert deal_games["creds"] and min(deal_games["creds"]) >= 0.5
    # at real extortion decisions: every threat at c = 0.49 gives no offer, at c = 0.5 an offer (MIN_C is the boundary)
    assert len(deal_games["edge"]) >= 2 and all(lo is None and hi is not None for lo, hi in deal_games["edge"])
    n = 0
    for env, drv, _ in deal_games["games"]:
        for c in {d["offerer"] for d in drv.book.deals}:
            ext = sorted((d for d in drv.book.deals
                          if d["extortion"] and d["offerer"] == c and d["status"] != "registered"), key=lambda d: d["n"])
            assert len(ext) <= 2
            for a, b in zip(ext, ext[1:]):
                assert _ends(env, c, a["n"], b["n"]) >= 4, (a, b)
            n += len(ext)
    assert n == len(deal_games["creds"]) >= 4


def test_va6_every_deal_is_a_legal_trade(deal_games):
    deals = [d for _, drv, _ in deal_games["games"] for d in drv.book.deals]
    assert len(deals) >= 10
    for d in deals:
        assert is_valid_trade(tuple(d["give"]) + tuple(d["get"])), d
        assert d["extortion"] and d["type"] in core.TYPES and d["to"] is not None


def test_va6_masking_never_executes_a_masked_action_and_never_empties(deal_games):
    """Gate: no masked action ever executes (the book checks every executed action against every binding promise
    with the shared predicate); the overlay never leaves zero legal actions; a bot breaks a promise only when it
    planned to or had to (forced breaks are recorded; their own test is below)."""
    books = [drv.book for _, drv, _ in deal_games["games"]]
    assert sum(len(b.promises) for b in books) >= 2  # promises were made and the overlay ran
    assert all(b.masked_executed == 0 for b in books)
    assert deal_games["masks"] and all(n_ok > 0 for _, n_ok, _ in deal_games["masks"])
    for b in books:
        for br in b.breaks:
            assert br["forced"] or br["planned"], br


def test_va6_refusals_lead_to_follow_throughs_and_bluffs(deal_games):
    """Scenarios in real games: a refused extortion that the bot carried out (its threat action came after the refusal,
    within the window), and one it never carried out (a bluff)."""
    ths = [(env, t) for env, drv, _ in deal_games["games"] for t in drv.book.threats]
    followed = [(env, t) for env, t in ths if t["status"] == "followed"]
    assert followed and any(t["status"] == "bluff" for _, t in ths)
    for env, t in followed:
        recs = env.game.state.action_records
        assert t["n"] < t["n_done"] < len(recs)
        a = recs[t["n_done"]].action
        assert a.color.value == t["threatener"] and a.action_type in (
            ActionType.MOVE_ROBBER, ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT)


def _ends(env, color: str, lo: int, hi: int) -> int:
    """END_TURNs by ``color`` in the game's actions lo+1..hi."""
    return sum(1 for r in env.game.state.action_records[lo + 1: hi + 1]
               if r.action.action_type == ActionType.END_TURN and r.action.color.value == color)


def test_va6_windows_end_where_the_spec_says(deal_games, web_games):
    """Read from the action records: a promise made on the promiser's own turn ends at its 3rd END_TURN after the
    trade (the rest of that turn plus 2 full turns), one made on your turn (a bribe) at its 2nd; a threat runs out at
    the threatener's 3rd; a follow-through falls inside the window."""
    n = {"own": 0, "yours": 0, "bluff": 0, "follow": 0}
    for env, drv, _ in deal_games["games"]:
        b = drv.book
        for p in b.promises:
            if p["status"] == "kept":
                assert _ends(env, p["promiser"], p["n"], p["n_end"]) == 3, p
                n["own"] += 1
        for t in b.threats:
            if t["status"] == "bluff":
                assert _ends(env, t["threatener"], t["n"], t["n_end"]) == 3, t
                n["bluff"] += 1
            elif t["status"] == "followed":
                assert _ends(env, t["threatener"], t["n"], t["n_done"]) < 3, t
                n["follow"] += 1
    for s, _ in web_games.values():
        for p in s._book.promises:
            d = s._book.deals[p["deal"]]
            if p["status"] == "kept":
                assert _ends(s.env, p["promiser"], p["n"], p["n_end"]) == (3 if p["promiser"] == d["offerer"] else 2), p
                n["own" if p["promiser"] == d["offerer"] else "yours"] += 1
    assert all(v >= 2 for v in n.values()), n


def test_va6_threat_loss_uses_one_hand_and_never_a_negative_card():
    """L(target) for a robbery: the target's hand (or its public estimate) before the robber moves is the hand one card
    is stolen from; no row ever holds a negative card."""
    from catan_rl.trade.valuer import OWN
    env = _mid_game()
    st = env.game.state
    dv = DA.DealSeat(st.colors[0], CK).dval
    seen: List[list] = []
    orig = dv.values
    dv.values = lambda rows: (seen.append([np.array(r) for r in rows]), orig(rows))[1]
    checked = 0
    for t in st.colors:
        for x in st.colors:
            if t == x:
                continue
            for public in (True, False):
                seen.clear()
                dv.loss(env.game, core.NO_ROB, t, x, viewer=t if public else x, public=public)
                if not seen:
                    continue
                rows = seen[-1]
                h0 = rows[0][OWN]
                for r in rows[1:]:
                    assert (r[OWN] >= 0).all()
                    assert sorted((h0 - r[OWN]).tolist()) == ([0.0] * 5 if h0.sum() == 0 else [0.0] * 4 + [1.0])
                checked += 1
    assert checked >= 12


def test_va6_leak_decisions_ignore_what_the_decider_cant_see(deal_games):
    """Gate: with the public history fixed, changing the other players' hands, dev cards (knights included), the
    deck, the other bots' bluff indices and breaker flags never changes a bot's extortion, its answer to a deal or its
    follow-through choice."""
    pr = deal_games["probes"]
    for kind in ("extortion", "respond", "follow"):
        rows = [p for p in pr if p["kind"] == kind]
        assert len(rows) >= 4 and any(p["changed"] for p in rows), kind
        assert all(p["same"] for p in rows), kind
    # probed only past the frequency rules (decisions that read the state), at least one made
    assert any(p["made"] for p in pr if p["kind"] == "extortion")
    assert {p["yes"] for p in pr if p["kind"] == "respond"} == {True, False}
    assert any(p["picked"] for p in pr if p["kind"] == "follow")  # a follow-through the bot took


def test_va6_leak_declined_follow_through():
    """Leak gate, the branch the eval games never reached (their follow-through decisions with a threat action on the
    table were all taken): a pending no_rob threat whose best robber move the bot declines (more than 0.02 below its
    best move, the real value head) stays declined with the hidden state changed (other hands, dev cards, deck, the
    other bots' bluff indices and breaker flags). Robber decisions from mid-game test positions, each other player as
    the target."""
    rng = random.Random(301519)
    declined = 0
    for seed in (301504, 301505, 301506):
        env, book, me, _, _ = _robber_state(seed)
        st, acts = env.game.state, list(env.game.playable_actions)
        dval = DA.DealSeat(me, CK).dval
        for x in [c for c in st.colors if c != me]:
            book.threats[:] = [{"deal": 0, "threatener": me.value, "target": x.value, "type": core.NO_ROB,
                                "status": "pending", "left": 3, "n": 0}]
            if not any(core.breaks_no_rob(st, me, x, a) for a in acts) or policy.follow_through(
                    book, env.game, me, acts, dval) is not None:
                continue
            declined += 1
            v = np.asarray(dval.robber_values(env.game, me, acts))
            for _ in range(3):
                g2, b2, ch = _hidden_variant(env.game, book, me.value, rng)
                assert ch and policy.follow_through(b2, g2, me, acts, dval) is None
                assert np.array_equal(np.asarray(dval.robber_values(g2, me, acts)), v)  # not just the same decision
    assert declined >= 2


def test_va6_deals_on_without_an_extortion_is_plain_l2():
    """The overlay, driver and trader are transparent until a deal happens: no extortion, the same moves as ppo_trade."""
    rec = lambda e: [(r.action.color, r.action.action_type, str(r.action.value)) for r in e.game.state.action_records]
    for seed, rot in ((301505, 0), (301506, 1)):
        a, _, _ = eval_game((DEAL, RESP, RESP, RESP), seed, rot, no_extortion=True)
        b, _, _ = eval_game((TRADE, RESP, RESP, RESP), seed, rot)
        assert rec(a) == rec(b)


def test_va6_deals_off_moves_match_the_base_commit():
    """Gate: with deals off, eval games and web games (with deal-like chat) move exactly as on the base commit 342bac5
    (digests from ``scripts/va6_base_moves.py`` run on an export of that commit)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("va6_base_moves", ROOT / "scripts" / "va6_base_moves.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    want = json.loads((ROOT / "catan_rl/tests/fixtures/va6_base_moves.json").read_text())
    got = {f"eval:{s}:{r}": B.eval_game(s, r) for s, r in B.EVAL}
    got.update({f"web:{s}": B.web_game(s) for s in B.WEB})
    assert got == want


# ---------------------------------------------------------------------------- scenarios (units)
class _Vals:
    """A stand-in value head for the follow-through rule: robber moves on ``hot`` tiles are worth ``v_hit``."""

    def __init__(self, hot, v_hit, v_other):
        self.hot, self.v_hit, self.v_other = hot, v_hit, v_other

    def robber_values(self, game, me, acts):
        return [self.v_hit if a.value[0] in self.hot else self.v_other for a in acts]


def _robber_state(seed: int = 301504):
    """A mid-game state with the current player to move the robber, and a pending no_rob threat against the next."""
    from catanatron.models.actions import generate_playable_actions
    env = _mid_game(seed)
    st = env.game.state
    me, x = st.colors[st.current_player_index], st.colors[(st.current_player_index + 1) % 4]
    st.current_prompt = ActionPrompt.MOVE_ROBBER
    env.game.playable_actions = generate_playable_actions(st)
    cs = [c.value for c in st.colors]
    book = DealBook(seed, cs, {c: "L2" for c in cs})
    book.threats.append({"deal": 0, "threatener": me.value, "target": x.value, "type": core.NO_ROB, "status": "pending",
                         "left": 3, "n": 0})
    hot = {a.value[0] for a in env.game.playable_actions if core.breaks_no_rob(st, me, x, a)}
    return env, book, me, x, hot


def test_va6_follow_through_rule():
    """After a refusal the bot takes the threat action when it is within 0.02 of its best robber move; otherwise the
    threat was a bluff. An active promise to the same target beats the follow-through."""
    env, book, me, x, hot = _robber_state()
    acts = list(env.game.playable_actions)
    assert hot
    pick = policy.follow_through(book, env.game, me, acts, _Vals(hot, 0.50, 0.515))
    assert pick is not None and core.breaks_no_rob(env.game.state, me, x, pick)
    assert policy.follow_through(book, env.game, me, acts, _Vals(hot, 0.50, 0.525)) is None  # 0.025 worse: a bluff
    book.promises.append({"deal": 1, "promiser": me.value, "promisee": x.value, "type": core.NO_BLOCK, "status": "active",
                          "planned": False, "n": 0, "left": 2})
    assert policy.follow_through(book, env.game, me, acts, _Vals(hot, 0.50, 0.40)) is None


def test_va6_forced_break_is_recorded():
    """If masking would leave no legal action, the bot takes its normal choice and the break is recorded as forced."""
    env, book, me, x, hot = _robber_state()
    book.threats.clear()
    book.promises.append({"deal": 0, "promiser": me.value, "promisee": x.value, "type": core.NO_ROB, "status": "active",
                          "planned": False, "n": 0, "left": 2})
    seat = DA.DealSeat(me, CK)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core, "breaks", lambda *a: True)  # every robber move breaks it
        allowed, forced = book.mask(env.game, me, list(env.game.playable_actions))
        assert forced and allowed
        idx = DA.net_decide(seat, env, me, book, seat.dval)
        assert book._forced
        assert idx == DA.NetSeat.__call__(seat, env, me)  # its normal choice
        book.before(env.game, env._resolve(idx))
    assert book.breaks and book.breaks[-1]["forced"] and book.masked_executed == 0


def test_va6_forced_breaks_are_decided_from_the_state():
    """Whether a break was forced comes from the state alone (every legal action broke a binding promise), so a replay
    that never asks the seat records the same: here ``before`` runs without the seat's hint."""
    env, book, me, x, hot = _robber_state()
    book.threats.clear()
    book.promises.append({"deal": 0, "promiser": me.value, "promisee": x.value, "type": core.NO_ROB, "status": "active",
                          "planned": False, "n": 0, "left": 2})
    act = next(a for a in env.game.playable_actions if a.value[0] in hot)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core, "breaks", lambda *a: True)
        book.before(env.game, act)
    assert book.breaks[-1]["forced"] and book.masked_executed == 0
    book.promises[0]["status"] = "active"
    book.before(env.game, act)  # a move it could have avoided: not forced, and the masking gate counts it
    assert not book.breaks[-1]["forced"] and book.masked_executed == 1


def test_va6_every_deal_closes(deal_games):
    """Every deal ends refused, executed or cancelled, also when the offerer's own (forced) reject is the last answer."""
    statuses = {d["status"] for _, drv, _ in deal_games["games"] for d in drv.book.deals}
    assert statuses <= {"refused", "executed", "cancelled"} and "refused" in statuses and "executed" in statuses


# ---------------------------------------------------------------------------- web games
def deal_text(g: str, gn: int, r: str, bot: str, typ: str, by: str) -> str:
    rob = typ == core.NO_ROB
    n = gn if gn > 1 else ("an" if g[0] in "aeiou" else "a")
    one = "an" if r[0] in "aeiou" else "a"
    if by == "you":
        return f"{bot.lower()} ill give u {n} {g} for {one} {r} if u " + ("keep the robber off me" if rob else "dont block me")
    return f"{bot.lower()} gimme {one} {r} for {n} {g} " + ("or the robber's on u" if rob else "and i wont block u")


def deal_play(seed: int, opp=L2, mode: str = "on", quiet: bool = False, p_deal: float = 0.6, gift_every: int = 7,
              backend=None, max_steps: int = 6000):
    """A full web game whose scripted human types a deal on most of its turns (a bribe or an extortion, either promise
    type, to one bot), checks the draft is exactly that deal, sends it, confirms it when accepted, and now and then asks
    a bot for a gift. Returns (session, the deals it typed)."""
    rng, srng = random.Random(seed), random.Random(seed + 11)
    s = GameSession("t", seed, seed % 4, list(opp), voice_backend=backend or TemplateBackend(), replier=None,
                    quiet=quiet, deals=mode)
    bots = [c for c in s._order if c != s.human]
    typed: List[Dict[str, Any]] = []
    clock, last_turn, k, turns = 0.0, -1, 0, 0
    while s.awaiting() != "over" and k < max_steps:
        k += 1
        st = s.env.game.state
        if s.awaiting() == "human" and s._main_phase(s.human) and st.num_turns != last_turn:
            last_turn = st.num_turns
            turns += 1
            hand = TR.own_hand(st, Color(s.human))
            have = [RES5[i] for i, n in enumerate(hand) if n]
            if gift_every and turns % gift_every == 0:
                clock += 2.0
                s.chat_human(f"{srng.choice(bots).lower()} just give me a {srng.choice(RES5)}", now=clock)
                continue
            if have and srng.random() < p_deal:
                g = srng.choice(have)
                gn = 2 if hand[RES5.index(g)] >= 2 and srng.random() < 0.5 else 1
                r = srng.choice([x for x in RES5 if x != g])
                bot, typ, by = srng.choice(bots), srng.choice(core.TYPES), srng.choice(("me", "you"))
                text = deal_text(g, gn, r, bot, typ, by)
                clock += 2.0
                s.chat_human(text, now=clock)
                d = s.offer_draft
                assert d is not None and (d["give"], d["get"], d["to"], d["promise"]) == (
                    {g: gn}, {r: 1}, bot, {"type": typ, "by": by}), (text, d)
                typed.append({"n": len(s.actions), "text": text, "to": bot, "type": typ, "by": by})
                s.offer_human(d["give"], d["get"], d["to"], d["promise"])
                continue
        if s.awaiting() == "ai":
            s.step_ai()
        elif not s.payload()["legal"] and s.payload()["trade"]["stage"] != "responding":
            acc = [a.value[10].value for a in s.env.game.playable_actions if a.action_type == ActionType.CONFIRM_TRADE]
            s.confirm_human(acc[0] if acc else None)
        else:
            human_step(s, rng)
    return s, typed


@pytest.fixture(scope="module")
def web_games():
    return {seed: deal_play(seed) for seed in (301507, 301508, 301509)}


def test_va6_typed_deals_both_ways_reach_the_bots(web_games):
    """Typed deals become exact drafts (checked in ``deal_play``), go out with their promise, the bot they name answers
    with a deal line, and accepted ones bind the promise to the right side."""
    n_bound = 0
    assert sum(len(t) for _, t in web_games.values()) >= 12 and all(t for _, t in web_games.values())
    for s, typed in web_games.values():
        for t in typed:
            d = next(x for x in s._book.deals if x["n"] == t["n"])
            assert (d["to"], d["type"], d["by"]) == (t["to"], t["type"], "offerer" if t["by"] == "me" else "partner")
            assert is_valid_trade(tuple(d["give"]) + tuple(d["get"]))
            ans = [x for x in s.voice.chat if x.get("intent") == "deal_answer" and x.get("deal") == d["id"]]
            assert [x["color"] for x in ans] == [t["to"]], (t, ans)
            if d["status"] == "executed":
                n_bound += 1
                p = next(p for p in s._book.promises if p["deal"] == d["id"])
                assert p["promiser"] == (s.human if t["by"] == "me" else t["to"])
        lines = {x["intent"] for x in s.voice.chat if str(x.get("intent", "")).startswith("deal_")}
        assert {"deal_pitch", "deal_answer"} <= lines
    assert n_bound >= 2


def test_va6_leak_web_deal_moves_and_lines(web_games):
    """Gate (web side): at a bot's extortion, its answer to a deal and its follow-through, the same session with every
    other player's hidden cards (yours too: hands, dev cards with knights, the deck), the other bots' bluff indices and
    their breaker flags changed -> the same move and the same deal lines from that bot."""
    from catan_rl.tests.test_voice import _live
    rng = random.Random(301507)
    probes = {"offer": 0, "answer": 0, "follow": 0}
    changed = 0
    for s, _ in web_games.values():
        pts = [("offer", d["offerer"], d["n"]) for d in s._book.deals if d["extortion"]][:4]
        pts += [("answer", x["color"], x["n"] - 1) for x in s.voice.chat if x.get("intent") == "deal_answer"][:4]
        pts += [("follow", t["threatener"], t["n_done"]) for t in s._book.threats if t["status"] == "followed"][:4]
        for kind, c, j in pts:
            base = {"id": "leak", "seed": s.seed, "human_seat": s.human_seat, "opponents": s.opponents,
                    "actions": s.actions[:j], "voice": {"chat": []}, "deals": "on"}

            def hide(st, c=c):
                return _redeal(st, {c}, rng, devs=True)
            a, _, _ = _live(base)
            b, _, diff = _live(base, hide)
            for x in b._book.bluff:
                if x != c:
                    b._book.bluff[x] = round(rng.random(), 4)
            for p in b._book.promises:
                if p["promiser"] != c:
                    p["planned"] = not p["planned"]
            assert a._current() == c
            a.step_ai()
            b.step_ai()
            lines = lambda g: [x["text"] for x in g.voice.chat if x["color"] == c and str(x.get("intent")).startswith("deal_")]
            assert a.actions[-1] == b.actions[-1] == s.actions[j], (kind, j, c)
            assert lines(a) == lines(b), (kind, j, c)
            probes[kind] += 1
            changed += diff
    assert all(n >= 3 for n in probes.values()) and changed >= 6, (probes, changed)


def test_va6_leak_gift_answers(web_games):
    """Gate (gifts): at each gift request, the same session with every hidden card but the asked bot's redealt (yours
    too: hands, dev cards, the deck) -> the same answer line and the same counter-offer draft."""
    from catan_rl.tests.test_voice import _live
    rng = random.Random(301508)
    probes = changed = counters = 0
    for s, _ in web_games.values():
        for x in [x for x in s.voice.chat if x["kind"] == "human" and "just give me" in x["text"]][:4]:
            c = x["text"].split()[0].upper()
            base = {"id": "leak", "seed": s.seed, "human_seat": s.human_seat, "opponents": s.opponents,
                    "actions": s.actions[:x["n"]], "voice": {"chat": []}, "deals": "on"}
            a, _, _ = _live(base)
            b, _, diff = _live(base, lambda st, c=c: _redeal(st, {c}, rng, devs=True))
            la, lb = a.chat_human(x["text"], now=10.0), b.chat_human(x["text"], now=10.0)
            assert [y["text"] for y in la] == [y["text"] for y in lb] and a.offer_draft == b.offer_draft, x["text"]
            assert la[-1]["color"] == c and la[-1].get("intent") == "deal_gift"
            probes += 1
            changed += diff
            counters += a.offer_draft is not None
    assert probes >= 6 and changed >= 4, (probes, changed)


def test_va6_bribes_are_kept_unless_planned(web_games):
    """Scenario: a bribe accepted and kept. Every promise a bot made you held for its window unless the bot drew the
    breaker flag (or every legal action broke it); the overlay never let a masked action through."""
    kept = 0
    for s, _ in web_games.values():
        assert s._book.masked_executed == 0
        for p in s._book.promises:
            if p["promiser"] != s.human and p["promisee"] == s.human:
                assert p["status"] in ("kept", "active") or p["planned"] or any(
                    b["deal"] == p["deal"] and b["forced"] for b in s._book.breaks), p
                kept += p["status"] == "kept"
    assert kept >= 1


def test_va6_broken_promises_are_called_out_and_raise_your_premium():
    """Scenario: you break a promise. Holding a no_rob promise to a bot, you move the robber onto its building: the book
    records the break with the shared predicate (not forced: other robber moves were legal), that bot calls it out and
    your premium goes up by one. Since the PM's trigger change the fixture web games have no break of yours, so this
    one is set up: the active promise is added to the book directly, in the form an executed deal adds it (that deals
    bind it is tested on the typed deals), and the robber prompt is forced as in ``_robber_state``."""
    from catanatron.models.actions import generate_playable_actions
    s = GameSession("t", 301518, 2, L2, voice_backend=TemplateBackend(), replier=None, deals="on")
    rng = random.Random(301518)
    while not (s.awaiting() == "human" and s._main_phase(s.human)):
        if s.awaiting() == "ai":
            s.step_ai()
        else:
            human_step(s, rng)
    b, st, me = s._book, s.env.game.state, Color(s.human)
    vic = next(c for c in s._order if c != s.human)
    deal = len(b.deals)
    b.promises.append({"deal": deal, "promiser": s.human, "promisee": vic, "type": core.NO_ROB, "status": "active",
                       "planned": False, "n": len(s.actions), "left": 3})
    assert b.premium(s.human) == 0
    st.current_prompt = ActionPrompt.MOVE_ROBBER
    s.env.game.playable_actions = generate_playable_actions(st)
    hit = sorted(to_index(a) for a in s.env.game.playable_actions if core.breaks(st, core.NO_ROB, me, Color(vic), a))
    assert hit and len(hit) < len(s.env.legal_actions())
    s.apply_human(hit[0])
    assert [(x["promiser"], x["promisee"], x["forced"]) for x in b.breaks] == [(s.human, vic, False)]
    assert b.premium(s.human) == b.broken[s.human] == 1 and b.masked_executed == 0
    said = [x for x in s.voice.chat if x.get("intent") == "deal_broken"]
    assert len(said) == 1 and said[0]["color"] == vic and said[0]["deal"] == deal


def test_va6_gift_requests_get_an_answer(web_games):
    """Scenario: asking a bot for a gift. That bot says gifts aren't legal trades, or offers a counter."""
    seen = 0
    for s, _ in web_games.values():
        for k, x in enumerate(s.voice.chat):
            if x["kind"] == "human" and "just give me" in x["text"]:
                ans = s.voice.chat[k + 1] if k + 1 < len(s.voice.chat) else None
                assert ans is not None and ans.get("intent") == "deal_gift"
                assert ans["color"] == x["text"].split()[0].upper()
                seen += 1
    assert seen >= 3


def test_va6_counter_offers_are_legal_trades_the_bot_takes():
    s, _ = deal_play(301518, p_deal=0.0, gift_every=0, max_steps=400)
    st = s.env.game.state
    found = 0
    for bot in [c for c in s._order if c != s.human]:
        for r in RES5:
            c = DW.counter(s, bot, {"gift": True, "get": {r: 1}, "to": bot})
            if c is None:
                continue
            give, get = tuple(c["give"].get(x, 0) for x in RES5), tuple(c["get"].get(x, 0) for x in RES5)
            assert is_valid_trade(give + get)
            assert TR.own_hand(st, Color(bot))[RES5.index(r)] >= 1  # it gives what it holds
            assert s._trader(bot).respond(s.env, Color(s.human), give, get)  # and it would take its own counter
            found += 1
    assert found >= 1


def test_va6_payload_never_shows_flags_or_bluff_indices(web_games):
    s, _ = web_games[301507]
    g = GameSession.from_dict(s.to_dict(), voice_backend=TemplateBackend())
    assert g.actions == s.actions and g._book.stats() == s._book.stats()  # a saved game rebuilds its deal book
    for p in (s.payload(), g.payload()):
        text = json.dumps(p)
        assert "planned" not in text and "bluff" not in text and "masked" not in text
        assert set(p["deals"]) == {"promises", "threats", "broken"}
        for row in p["deals"]["promises"]:
            assert set(row) == {"deal", "promiser", "promisee", "type", "left"}


def test_va6_breaker_flags_ignore_chat_and_quiet_mode():
    """The breaker draw depends only on (seed, bot, deal id): the same game in quiet mode makes the same deals, with the
    same flags and the same moves."""
    a, _ = deal_play(301519, max_steps=1500)
    b, _ = deal_play(301519, quiet=True, max_steps=1500)
    assert a.actions == b.actions
    assert a._book.promises and [(p["deal"], p["planned"]) for p in a._book.promises] == [
        (p["deal"], p["planned"]) for p in b._book.promises]


def test_va6_talk_mode_is_trades_and_talk_only():
    """FAIL-mode switch: no bot extortion, no follow-through, no masking; your typed deals still go out as trades with the
    promise as talk, and bots judge the trade part only."""
    s, typed = deal_play(301509, mode="talk", max_steps=2500)
    assert typed and not any(d["extortion"] for d in s._book.deals)
    assert not s._book.threats and not any(p["planned"] for p in s._book.promises)
    assert s._book.masked_executed == 0


def test_va6_deal_lines_pass_the_validator():
    """Content: every deal line, for every tone and swearing level, with every accent marker, passes the validator."""
    from catan_rl.voice.shared import public_state
    s = GameSession("t", 301510, 0, L2, voice_backend=TemplateBackend(), replier=None, deals="on")
    sp = next(c for c in s._order if c != s.human)
    other = next(c for c in s._order if c not in (s.human, sp))
    pub = public_state(s.env.game.state, Color(s.human))
    facts = []
    for typ in core.TYPES:
        for tg in ("you", other.title()):
            facts.append(("deal_pitch", {"line": "pitch", "subject": "me", "target": tg, "type": typ,
                                         "get": {"wheat": 2}, "give": {"sheep": 1}}))
            facts.append(("deal_follow", {"line": "follow", "subject": "me", "target": tg, "type": typ,
                                          "get": {"ore": 2}}))
            for ans in ("yes", "no"):
                for role in ("threatened", "bribed"):
                    for bb in (False, True):
                        facts.append(("deal_answer", {"line": "answer", "subject": "me", "offerer": tg, "type": typ,
                                                      "answer": ans, "role": role, "bluff_block": bb,
                                                      "offer_give": {"wood": 2}, "offer_get": {"ore": 1}}))
            for vic, br in (("me", tg), ("you", other.title())):
                facts.append(("deal_broken", {"line": "broken", "subject": br, "breaker": br, "victim": vic, "type": typ}))
        facts.append(("deal_gift", {"line": "gift", "subject": "me", "counter": True, "threat": typ,
                                    "you_get": {"ore": 1}, "you_give": {"brick": 2}}))
    facts.append(("deal_gift", {"line": "gift", "subject": "me", "counter": True, "threat": None,
                                "you_get": {"ore": 1}, "you_give": {"brick": 2}}))
    facts.append(("deal_gift", {"line": "gift", "subject": "me", "counter": False, "threat": None,
                                "you_get": {"wheat": 1}}))
    for tg in ("you", other.title()):  # VA6b: pitches that name their leverage, and the unpaid call-out
        for threat, extra in (("seven", {"sum": 7, "roller": "me"}), ("knight", {"leverage": "knight"})):
            facts.append(("deal_pitch", {"line": "pitch", "subject": "me", "target": tg, "type": core.NO_ROB,
                                         "threat": threat, **extra, "get": {"wheat": 2}, "give": {"sheep": 1}}))
        facts.append(("deal_unpaid", {"line": "unpaid", "subject": "me", "target": tg, "get": {"ore": 2},
                                      "give": {"brick": 1}}))
    for typ, f in list(facts):  # the neutral fallbacks of the lines to you
        if "you" in (f.get("offerer"), f.get("target"), f.get("victim"), f.get("breaker")) or typ == "deal_gift":
            facts.append((typ, {**f, "again": True}))
    used, n, texts = set(), 0, set()
    for typ, f in facts:
        it = s.voice.extractor._mk(typ, sp, "you", f, pub, priority=True)
        used |= {(typ, e.text) for e in talk.POOLS[typ] if talk.cond_ok(e.cond, f)}
        for tone in TONES:
            for acc in ("General American", "New York", "Canadian", "British (London)"):
                for prof in ("none", "mild", "salty"):
                    for k in range(3):
                        for o in talk.options(it, profile(tone, acc, prof), np.random.default_rng(k)):
                            v = validate(o.text, it, prof)
                            assert v.ok, (o.text, v.reasons, f)
                            texts.add(o.text.lower())
                            n += 1
    assert n > 1000
    # the offered cards handed back by name: "keep ur wood", never "keep ur a wood" or "keep ur 2 wood"
    assert any("keep ur wood" in t for t in texts) and not any(re.search(r"keep ur (an?|\d+) ", t) for t in texts)
    assert used == {(typ, e.text) for typ, es in talk.POOLS.items() for e in es}  # every line is reachable


def test_va6_lines_to_you_survive_repeats():
    """Lines to you are musts: the same refused bluff threat typed 8 times gets 8 different answers (its 2 own lines,
    then the neutral fallbacks), and so do 8 identical gift requests, follow-throughs against you, promises you broke
    and promises a bot broke to you."""
    from catan_rl.voice.shared import public_state
    s = GameSession("t", 301510, 0, L2, voice_backend=TemplateBackend(), replier=None, deals="on")
    s.voice._pub = public_state(s.env.game.state, Color(s.human))
    sp = next(c for c in s._order if c != s.human)
    other = next(c for c in s._order if c not in (s.human, sp)).title()
    cases = [("deal_answer", {"line": "answer", "subject": "me", "offerer": "you", "type": core.NO_BLOCK, "answer": "no",
                              "role": "threatened", "bluff_block": True, "offer_give": {"wheat": 1},
                              "offer_get": {"ore": 1}}),
             ("deal_gift", {"line": "gift", "subject": "me", "counter": False, "threat": None, "you_get": {"wheat": 1}}),
             ("deal_follow", {"line": "follow", "subject": "me", "target": "you", "type": core.NO_BLOCK,
                              "get": {"ore": 2}}),
             ("deal_broken", {"line": "broken", "subject": "you", "breaker": "you", "victim": "me", "type": core.NO_ROB}),
             ("deal_broken", {"line": "broken", "subject": other, "breaker": other, "victim": "you",
                              "type": core.NO_BLOCK})]
    for k, (typ, f) in enumerate(cases):
        got = [talk.say(s, 100 * k + i, sp, typ, dict(f), "you", 0, must=True) for i in range(8)]
        assert all(got) and len({x["text"] for x in got}) == 8, (typ, got)
        assert sum(1 for e in talk.POOLS[typ] if talk.cond_ok(e.cond, f)) < 8  # the fallbacks were needed


def test_va6_server_default_applies_to_new_games(tmp_path, monkeypatch):
    """The web server's deals default (``create_app(deals=...)``) applies to new games that don't ask for a mode (or send
    null); a game that asks keeps its own; an app made without one (the tests' apps) still starts games with deals off."""
    monkeypatch.delenv("CATAN_DEALS", raising=False)
    c = create_app(store_dir=tmp_path / "store", dist_dir=tmp_path, deals="on").test_client()
    body = {"seed": 301510, "human_seat": 0, "opponents": L2}
    on = c.post("/api/games", json=body).get_json()
    null = c.post("/api/games", json={**body, "deals": None}).get_json()
    off = c.post("/api/games", json={**body, "deals": "off"}).get_json()
    assert on["deals"] == null["deals"] == {"promises": [], "threats": [], "broken": {x["color"]: 0 for x in on["players"]}}
    assert "deals" not in off
    lib = create_app(store_dir=tmp_path / "store2", dist_dir=tmp_path).test_client()
    assert "deals" not in lib.post("/api/games", json=body).get_json()


def test_va6_server_main_starts_games_with_deals_on(monkeypatch):
    """The PASS action: ``python -m catan_rl.web.app`` (what ``scripts/play.sh`` runs) starts new games with deals on;
    ``CATAN_DEALS`` overrides that and ``--deals`` overrides both; any other value stops it before it serves."""
    from catan_rl.web import app as W
    got: List[Any] = []
    monkeypatch.setattr(W, "start_replier", lambda: None)
    monkeypatch.setattr(W, "start_tts", lambda after=None, accents=None: None)  # VA8 (merged): no real TTS in pytest
    monkeypatch.setattr(W, "create_app", lambda store, dist, deals=None, **kw: (  # VA8c, VA6b: main passes more
        got.append(deals), SimpleNamespace(run=lambda **k: None))[1])

    def main(argv, env=None):
        monkeypatch.delenv("CATAN_DEALS", raising=False)
        if env is not None:
            monkeypatch.setenv("CATAN_DEALS", env)
        monkeypatch.setattr(sys, "argv", ["app.py", *argv])
        W.main()
        return got[-1]

    assert main([]) == "on"
    assert main([], env="off") == "off"
    assert main(["--deals", "talk"], env="off") == "talk"
    n = len(got)
    for argv, env in (([], "bogus"), ([], ""), (["--deals", "maybe"], "on")):
        with pytest.raises(SystemExit) as e:
            main(argv, env)
        assert e.value.code == 2
    assert len(got) == n  # it never got as far as making the app


def test_va6_api_deals_and_promises(tmp_path):
    app = create_app(store_dir=tmp_path / "store", dist_dir=tmp_path)
    c = app.test_client()
    assert c.post("/api/games", json={"seed": 301510, "human_seat": 0, "opponents": L2, "deals": "maybe"}).status_code == 400
    bad = c.post("/api/games", json={"seed": 5, "human_seat": 0, "opponents": L2})  # the message lists TEST_SEEDS
    msg = bad.get_json()["error"]  # (VA5c's message, one entry per range, kept at the merge of voice/deals)
    assert bad.status_code == 400 and msg.startswith("seed is test-only (") and all(
        f"{r.start}-{r.stop - 1}" in msg for r in TEST_SEEDS) and "301500-301599" in msg  # VA6's own range, literally
    p = c.post("/api/games", json={"seed": 301510, "human_seat": 0, "opponents": L2, "deals": "on"}).get_json()
    assert p["deals"] == {"promises": [], "threats": [], "broken": {x["color"]: 0 for x in p["players"]}}
    s = app.config["store"].get(p["id"])
    rng = random.Random(1)
    while not (s.awaiting() == "human" and s._main_phase(s.human) and TR.card_count(s.env.game.state, Color(s.human))):
        s.step_ai() if s.awaiting() == "ai" else human_step(s, rng)
    hand = TR.own_hand(s.env.game.state, Color(s.human))
    g = RES5[next(i for i, n in enumerate(hand) if n)]
    r = next(x for x in RES5 if x != g)
    bot = next(x for x in s._order if x != s.human)
    out = c.post(f"/api/games/{p['id']}/chat", json={"text": f"{bot.lower()} gimme a {r} for a {g} or the robber's on u"}).get_json()
    d = out["offer_draft"]
    assert d["promise"] == {"type": "no_rob", "by": "me"} and d["to"] == bot and out["version"] == s.version
    assert out["trade"] is None  # chat never sends anything
    body = {"version": s.version, "kind": "offer", "give": d["give"], "get": d["get"], "to": bot}
    assert c.post(f"/api/games/{p['id']}/trade", json={**body, "promise": {"type": "no_x", "by": "me"}}).status_code == 400
    ok = c.post(f"/api/games/{p['id']}/trade", json={**body, "promise": d["promise"]}).get_json()
    pr = ok["trade"]["promise"]
    assert (pr["promiser"], pr["promisee"], pr["type"]) == (s.human, bot, "no_rob") and "won't rob" in pr["text"]


def test_va6_deal_games_identical_across_hash_seeds():
    code = ("import json,hashlib;from catan_rl.tests.test_va6 import deal_play;"
            "s,_=deal_play(301508,max_steps=1200);"
            "print(hashlib.sha256(json.dumps([s.actions,[x['text'] for x in s.voice.chat],s._book.stats()],"
            "sort_keys=True,default=str).encode()).hexdigest())")
    outs = []
    for hs in ("1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=hs, CATAN_REPLY_MODEL="off", OMP_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(r.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


# ---------------------------------------------------------------------------- the win-rate eval script
def _fake_results(n_seeds: int, ext: int, exe: int) -> List[dict]:
    keys = ("extortions", "extortions_accepted", "deals_offered", "deals_executed", "follows", "bluffs", "broken",
            "broken_forced", "broken_planned", "kept", "promises", "planned_flags")
    out = []
    for seed in range(n_seeds):
        for rot in range(4):
            d = {k: [0, 0, 0, 0] for k in keys}
            d["extortions"] = [ext, 5, 5, 5]  # other slots never count
            d["deals_executed"] = [exe, 9, 9, 9]
            d.update(masked_executed=0, empty_states=0)
            out.append({"seed": seed, "rotation": rot, "trades": {"deals": d}, "winner": "RED", "winner_slot": 0})
    return out


def test_va6_eval_rates_read_l2_only_and_the_gate_boundary():
    from catan_rl.deals import eval as E
    r = E.deal_rates(_fake_results(2, 3, 1))
    assert r["extortions_per_game"] == 3 and r["executed_per_game"] == 1 and r["games"] == 8
    assert E.exposure(E.deal_rates(_fake_results(1, 0, 0)))["valid"] is False
    assert E.exposure({"extortions_per_game": 0.3, "executed_per_game": 0.1})["valid"] is True
    assert E.exposure({"extortions_per_game": 0.29, "executed_per_game": 5})["valid"] is False
    assert E.exposure({"extortions_per_game": 5, "executed_per_game": 0.09})["valid"] is False
    assert E.gate({"ci95": [-0.04, 0.2]}) == "PASS" and E.gate({"ci95": [-0.0401, 0.2]}) == "FAIL"


def test_va6_eval_invalid_plays_one_arm_and_keeps_no_outcome(tmp_path):
    """INVALID: only arm A is played, the summary has no win rate, and the saved results keep no winner."""
    from catan_rl.deals import eval as E
    lineups = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(E, "run_match", lambda lineup, n, base, w: (lineups.append(lineup[0]), _fake_results(n, 0, 0))[1])
        mp.setattr(E, "provenance", lambda *a: {})
        out = E.main(["--seeds", "301506-301507", "--workers", "1", "--out", str(tmp_path / "run")])
    assert lineups == [f"ppo_deal:{CK}"] and out["gate"] == "INVALID"
    assert not {"win_A", "win_B", "paired_A_minus_B"} & set(out)
    saved = (tmp_path / "run" / "A" / "results.jsonl").read_text()
    assert "winner" not in saved and "vp" not in json.loads(saved.splitlines()[0])
    assert len(out["checkpoint_sha256"]) == 64


def test_va6_eval_valid_runs_both_arms_paired(tmp_path):
    """VALID: arm A (ppo_deal, its games picking DealDriver and reporting deals) then arm B (ppo_trade, no deals), paired
    over the same seeds with the seed-clustered bootstrap; only the bootstrap CI is quoted."""
    from catan_rl.deals import eval as E
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(E, "MIN_EXTORTIONS", 0.0)
        mp.setattr(E, "MIN_EXECUTED", 0.0)
        out = E.main(["--seeds", "301506-301506", "--workers", "1", "--out", str(tmp_path / "run")])
    assert out["gate"] in ("PASS", "FAIL") and out["paired_A_minus_B"]["n_seeds"] == 1
    assert out["lineup_A"][0] == f"ppo_deal:{CK}" and out["lineup_B"][0] == f"ppo_trade:{CK}"
    assert "wilson_ci95_reference" not in out["win_A"] and "ci95" in out["win_A"]
    a = [json.loads(x) for x in (tmp_path / "run" / "A" / "results.jsonl").read_text().splitlines()]
    b = [json.loads(x) for x in (tmp_path / "run" / "B" / "results.jsonl").read_text().splitlines()]
    assert len(a) == len(b) == 4 and all("deals" in r["trades"] for r in a) and not any("deals" in r["trades"] for r in b)


def _notify_run(tmp_path: Path, name: str, job: str, quiet: bool) -> Dict[str, Any]:
    """Run scripts/notify_run.sh on ``bash -c job`` with a recording ``curl`` stub first on PATH and a fake token (nothing
    can reach Telegram); wait for the detached watcher and return the messages it would have sent and the job's log."""
    import shutil
    import time
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "curl").write_text('#!/usr/bin/env bash\nfor a in "$@"; do case "$a" in text=*) '
                               'printf "%s\\n==END==\\n" "${a#text=}" >> "$CURL_LOG";; esac; done\n')
    (stub / "curl").chmod(0o755)
    sent = tmp_path / f"{name}.sent"
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "CURL_LOG": str(sent)}
    env.pop("NOTIFY_QUIET", None)
    env.pop("TG_BOT_TOKEN", None)
    env.pop("TG_CHAT_ID", None)
    env.update({"NOTIFY_QUIET": "1"} if quiet else {"TG_BOT_TOKEN": "stub", "TG_CHAT_ID": "stub"})
    script = Path(__file__).resolve().parents[2] / "scripts" / "notify_run.sh"
    assert shutil.which("curl", path=env["PATH"]) == str(stub / "curl")
    subprocess.run(["bash", str(script), name, "--", "bash", "-c", job], cwd=tmp_path, env=env, check=True,
                   capture_output=True, timeout=30)
    want, t0 = (1 if quiet else 2), time.time()
    done = tmp_path / f"{name}.done"  # the job writes it last; quiet runs send nothing to wait for
    while time.time() - t0 < 30:
        n = sent.read_text().count("==END==") if sent.exists() else 0
        if (quiet and done.exists()) or (not quiet and n >= want):
            break
        time.sleep(0.1)
    time.sleep(0.3)  # a late extra message would show up here
    msgs = [m.strip() for m in sent.read_text().split("==END==") if m.strip()] if sent.exists() else []
    return {"sent": msgs, "log": (tmp_path / "runs" / name / "stdout.log").read_text()}


@pytest.mark.skipif(sys.platform != "darwin", reason="notify_run.sh uses macOS caffeinate")
def test_va6_notify_run_reports_failures_and_stays_quiet(tmp_path):
    """PM decision 5 (2026-12-13 16:55): a failing job sends the FAILED message with its exit code and log tail (before
    the fix ``set -e`` ended the watcher first); a good job sends finished OK; NOTIFY_QUIET=1 sends nothing and needs no
    token. Telegram is never called: ``curl`` is a stub that records what would be sent."""
    bad = _notify_run(tmp_path, "bad", f"echo boom; touch {tmp_path}/bad.done; exit 3", quiet=False)
    assert len(bad["sent"]) == 2 and bad["sent"][0].startswith("🚀 Catanthropic: bad started")
    assert bad["sent"][1].startswith("🚨 Catanthropic: bad FAILED (exit=3)") and "boom" in bad["sent"][1]
    ok = _notify_run(tmp_path, "ok", f"echo fine; touch {tmp_path}/ok.done", quiet=False)
    assert len(ok["sent"]) == 2 and ok["sent"][1].startswith("✅ Catanthropic: ok finished OK") and "fine" in ok["sent"][1]
    quiet = _notify_run(tmp_path, "quiet", f"echo hush; touch {tmp_path}/quiet.done; exit 4", quiet=True)
    assert quiet["sent"] == [] and quiet["log"].strip() == "hush"
