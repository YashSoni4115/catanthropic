"""Spec VA6b gates: threats that mean something (docs/voice.md).

Seeds (docs/baselines.md, VA6b): test-only 301930-301944. VA6-rule digests 301930-301933 (fixtures/
va6b_base_va6_moves.json, recorded on the base branch before any VA6b code); eval-harness games 301934-301936 (all 4
rotations, L2 with VA6b rules vs 3 value_function+resp, and 301936 with four such seats); web games where a bot's
threat reaches you, found with the Playwright script's own play (it declines everything): a 7-time threat you can pay
on 301931 seat 3, a knight threat on 301943 seat 2, a block threat on 301941 seat 3; unit states from 301934. No test
loads a language model (L2's checkpoint plays throughout).
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
from catanatron.game import is_valid_trade
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color

from catan_rl.deals import core, policy
from catan_rl.deals import web as DW
from catan_rl.deals.book import DealBook
from catan_rl.tests.test_va6 import CK, RESP, ROOT, TRADE, _fake_results, _hidden_variant, _mid_game, eval_game
from catan_rl.tests.test_voice import _live, _redeal
from catan_rl.trade import rules as TR
from catan_rl.voice.backends import TemplateBackend
from catan_rl.voice.shared import public_state
from catan_rl.web.app import create_app
from catan_rl.web.session import GameSession

VB, V6 = f"ppo_dealb:{CK}", f"ppo_deal:{CK}"
L2 = ["L2"] * 3
DOMESTIC = {ActionType.OFFER_TRADE, ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE, ActionType.CONFIRM_TRADE,
            ActionType.CANCEL_TRADE}
GAMES = [((VB, RESP, RESP, RESP), s, r) for s in (301934, 301935, 301936) for r in range(4)] + [((VB,) * 4, 301936, 0)]
SEVEN_YOU, KNIGHT_YOU, BLOCK_YOU = (301931, 3), (301943, 2), (301941, 3)  # 301931/2: re-found when threats began asking only for cards you plausibly hold


# ---------------------------------------------------------------------------- eval-harness games
@pytest.fixture(scope="module")
def vb_games():
    """L2 with VA6b rules vs 3 value_function+resp (3 seeds x 4 rotations) and one game of four such seats. At every
    threat the facts it stood on are recorded at that moment, and at threats, answers and punishments the same decision
    is recomputed with the decider's hidden-from-it state changed (others' hands, dev cards and the deck, other bots'
    bluff indices and breaker flags): the leak probes."""
    probes: List[Dict[str, Any]] = []
    facts: List[Dict[str, Any]] = []
    masks: List[tuple] = []
    rng = random.Random(301934)
    o_ext, o_seven, o_resp, o_pun, o_mask = (policy.extortion, policy.seven_threat, policy.respond, policy.punishment,
                                             DealBook.mask)
    count = lambda kind, **kw: sum(p["kind"] == kind and all(p.get(k) == v for k, v in kw.items()) for p in probes)
    key = lambda o: None if o is None else (o["to"], o["give"], o["get"], o["promise"]["type"], o["kind"])

    def ext(book, env, me, trader, dval):
        out = o_ext(book, env, me, trader, dval)
        g, st = env.game, env.game.state
        if out is not None:
            x = out["to"]
            facts.append({"via": "window", "kind": out["kind"], "type": out["promise"]["type"], "c": out["c"],
                          "prompt": st.current_prompt.name, "knight_now": policy.knight_now(g, me),
                          "rob_ok": policy.rob_action(book, st, me, x) is not None,
                          "block_now": bool(policy.blocking_builds(book, g, me, x))})
        if (out is not None and count("extortion", made=True) < 8) or (
                out is None and book.can_extort(me.value) and count("extortion", made=False) < 8):  # made ones first
            g2, b2, ch = _hidden_variant(g, book, me.value, rng)
            probes.append({"kind": "extortion", "changed": ch, "made": out is not None,
                           "same": key(o_ext(b2, SimpleNamespace(game=g2), me, trader, dval)) == key(out)})
        return out

    def seven(book, env, me, trader, dval):
        out = o_seven(book, env, me, trader, dval)
        st = env.game.state
        recs = st.action_records
        k = max(i for i, r in enumerate(recs) if r.action.action_type == ActionType.ROLL)
        if out is not None:
            facts.append({"via": "seven", "kind": out["kind"], "type": out["promise"]["type"], "c": out["c"],
                          "prompt": st.current_prompt.name,
                          "rolled7": recs[k].action.color == me and sum(recs[k].result) == 7,
                          "moved_since": any(r.action.action_type == ActionType.MOVE_ROBBER for r in recs[k + 1:])})
        if (out is not None and count("seven", made=True) < 8) or (out is None and count("seven", made=False) < 8):
            g2, b2, ch = _hidden_variant(env.game, book, me.value, rng)
            probes.append({"kind": "seven", "changed": ch, "made": out is not None,
                           "same": key(o_seven(b2, SimpleNamespace(game=g2), me, trader, dval)) == key(out)})
        return out

    def resp(book, env, me, deal, trader, dval):
        out = o_resp(book, env, me, deal, trader, dval)
        if count("respond") < 16:
            g2, b2, ch = _hidden_variant(env.game, book, me.value, rng)
            probes.append({"kind": "respond", "changed": ch, "yes": out, "seven": deal.get("kind") == "seven",
                           "same": o_resp(b2, SimpleNamespace(game=g2), me, deal, trader, dval) == out})
        return out

    def pun(book, game, me, dval):
        out = o_pun(book, game, me, dval)
        if out is not None and count("punish") < 16:
            g2, b2, ch = _hidden_variant(game, book, me.value, rng)
            probes.append({"kind": "punish", "changed": ch, "same": o_pun(b2, g2, me, dval) == out})
        return out

    def mask(self, game, c, acts):
        out = o_mask(self, game, c, acts)
        masks.append((len(acts), len(out[0]), out[1]))
        return out

    games = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(policy, "extortion", ext)
        mp.setattr(policy, "seven_threat", seven)
        mp.setattr(policy, "respond", resp)
        mp.setattr(policy, "punishment", pun)
        mp.setattr(DealBook, "mask", mask)
        for lineup, seed, rot in GAMES:
            games.append(eval_game(lineup, seed, rot))
    return {"games": games, "probes": probes, "facts": facts, "masks": masks}


def test_va6b_robber_threats_only_with_a_playable_knight_or_at_its_7(vb_games):
    """Gate: a robber threat is made only with a knight the bot may play now (at its trade window) or at its own 7,
    before the robber moves; credibility 1."""
    rob = [f for f in vb_games["facts"] if f["type"] == core.NO_ROB]
    assert {f["kind"] for f in rob} == {"seven", "knight"}
    for f in rob:
        assert f["c"] == 1.0
        if f["kind"] == "knight":
            assert (f["via"], f["prompt"], f["knight_now"], f["rob_ok"]) == ("window", "PLAY_TURN", True, True), f
        else:
            assert (f["via"], f["prompt"], f["rolled7"], f["moved_since"]) == ("seven", "MOVE_ROBBER", True, False), f


def test_va6b_block_threats_only_when_the_piece_can_be_built_now(vb_games):
    blk = [f for f in vb_games["facts"] if f["type"] == core.NO_BLOCK]
    assert blk and all((f["via"], f["kind"], f["block_now"], f["c"]) == ("window", "block", True, 1.0) for f in blk)


def test_va6b_refused_threats_are_carried_out_at_once(vb_games):
    """Gate: 100% of refused threats are carried out at once, read from the action records: at a 7 the robber move
    right after the answer goes on the target and steals from it; a knight threat's refusal is followed by the knight
    and that robber move; a block threat's by the blocking piece (the book's shared predicate marked it followed)."""
    n = {"seven": 0, "knight": 0, "block": 0}
    for env, drv, _ in vb_games["games"]:
        recs = env.game.state.action_records
        for th in drv.book.threats:
            assert th.get("now") and th["status"] == "followed", th
            n[th["kind"]] += 1
            me, x = th["threatener"], th["target"]
            if th["kind"] == "seven":
                a = recs[th["n"]].action
                assert th["n_done"] == th["n"] and a.color.value == me
                assert a.action_type == ActionType.MOVE_ROBBER and a.value[1] is not None and a.value[1].value == x
                continue
            k = next(i for i in range(th["n"] + 1, len(recs)) if recs[i].action.action_type not in DOMESTIC)
            a = recs[k].action
            assert a.color.value == me, th
            assert not any(recs[i].action.action_type == ActionType.OFFER_TRADE for i in range(th["n"] + 1, k))
            if th["kind"] == "knight":
                b = recs[k + 1].action
                assert a.action_type == ActionType.PLAY_KNIGHT_CARD and th["n_done"] == k + 1
                assert b.action_type == ActionType.MOVE_ROBBER and b.value[1] is not None and b.value[1].value == x
            else:
                assert a.action_type in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT) and th["n_done"] == k
        assert drv.book.stats()["missed"] == {c: 0 for c in drv.book.colors}
    assert n["seven"] >= 2 and n["knight"] >= 2 and n["block"] >= 1, n


def test_va6b_a_refused_window_threat_ends_the_window(vb_games):
    """A refused knight or block threat ends its threatener's trade window: no offer of its after the refusal, through
    the punishment, to its END_TURN (the web's knight and block scenarios check the same)."""
    seen = 0
    for env, drv, _ in vb_games["games"]:
        recs = env.game.state.action_records
        for th in drv.book.threats:
            if th["kind"] == "seven":
                continue
            end = next((i for i in range(th["n_done"], len(recs)) if recs[i].action.action_type == ActionType.END_TURN),
                       len(recs))
            assert recs[min(end, len(recs) - 1)].action.color.value == th["threatener"]
            assert not any(recs[i].action.action_type == ActionType.OFFER_TRADE for i in range(th["n"] + 1, end)), th
            seen += 1
    assert seen >= 3, seen


def test_va6b_accepted_7_deals_move_the_robber_elsewhere_and_trade(vb_games):
    """Gate: an accepted 7-time deal moves the robber off the target (the very next action), then the agreed trade is
    offered at once and goes through, and the promise binds."""
    seen = 0
    for env, drv, _ in vb_games["games"]:
        b, recs = drv.book, env.game.state.action_records
        assert b.masked_executed == 0  # the book counts a robber move onto an agreed target as a masked move
        for d in b.deals:
            if d.get("kind") != "seven" or not d["answers"].get(d["to"]):
                continue
            seen += 1
            mv, off = recs[d["n"]].action, recs[d["n"] + 1].action
            assert mv.action_type == ActionType.MOVE_ROBBER and mv.color.value == d["offerer"]
            assert mv.value[1] is None or mv.value[1].value != d["to"]
            assert d["trade_n"] == d["n"] + 1 and off.action_type == ActionType.OFFER_TRADE
            assert (tuple(off.value[:5]), tuple(off.value[5:10])) == (d["give"], d["get"])
            assert d["status"] == "executed" and d["partner"] == d["to"]
            p = next(p for p in b.promises if p["deal"] == d["id"])
            assert (p["promiser"], p["promisee"], p["type"]) == (d["offerer"], d["to"], core.NO_ROB)
    assert seen >= 2


def test_va6b_leak_decisions_ignore_what_the_decider_cant_see(vb_games):
    """Gate: with the public history fixed, changing the other players' hands, dev cards (knights included), the deck,
    the other bots' bluff indices and breaker flags never changes a threat (at the window or at a 7), an answer, or a
    punishment. A bot's own knight is its own to use."""
    pr = vb_games["probes"]
    for kind in ("extortion", "seven", "respond", "punish"):
        rows = [p for p in pr if p["kind"] == kind]
        assert len(rows) >= 4 and any(p["changed"] for p in rows), kind
        assert all(p["same"] for p in rows), kind
    assert any(p["made"] for p in pr if p["kind"] == "seven") and any(p["made"] for p in pr if p["kind"] == "extortion")
    assert any(p["seven"] for p in pr if p["kind"] == "respond")


def test_va6b_every_deal_is_legal_and_masking_never_empties(vb_games):
    deals = [d for _, drv, _ in vb_games["games"] for d in drv.book.deals]
    assert len(deals) >= 10 and all(is_valid_trade(tuple(d["give"]) + tuple(d["get"])) for d in deals)
    assert vb_games["masks"] and all(after > 0 for before, after, _ in vb_games["masks"])
    for _, drv, _ in vb_games["games"]:
        st = drv.book.stats()
        assert (st["masked_executed"], st["empty_states"], sum(st["bluffs"].values())) == (0, 0, 0)


def test_va6b_leaves_va6_rules_and_deals_off_unchanged():
    """Gate: games under VA6's rules (eval and web) move exactly as on the base branch before VA6b (digests recorded at
    10fa343); deals off is VA6's own test (test_va6_deals_off_moves_match_the_base_commit)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("va6b_base_moves", ROOT / "scripts" / "va6b_base_moves.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    want = json.loads((ROOT / "catan_rl/tests/fixtures/va6b_base_va6_moves.json").read_text())
    got = {f"eval:{name}:{s}:{r}": B.eval_game(lu, s, r) for name, lu, s, r in B.EVAL}
    got.update({f"web:{s}": B.web_game(s) for s in B.WEB})
    assert got == want


# ---------------------------------------------------------------------------- units: no threat without a legal punishment
def _window_state(seed: int = 301934):
    """A mid-game state at the current player's trade window (rolled, main phase), with a VA6b book past its opening."""
    env = _mid_game(seed)
    st = env.game.state
    me = st.colors[st.current_player_index]
    st.current_prompt = ActionPrompt.PLAY_TURN
    st.player_state[f"P{st.color_to_index[me]}_HAS_ROLLED"] = True
    env.game.playable_actions = generate_playable_actions(st)
    cs = [c.value for c in st.colors]
    book = DealBook(seed, cs, {c: "L2" for c in cs}, rules="va6b")
    book.turns = {c: 6 for c in cs}
    return env, book, me


def _set(st, color, **kv):
    k = f"P{st.color_to_index[color]}_"
    for name, v in kv.items():
        st.player_state[k + name] = v


def test_va6b_no_threat_when_the_punishment_would_be_illegal():
    """Gate: a robber threat needs a knight it may play now and a target with a card to steal on a tile the robber may
    go to without breaking one of its promises; a block threat needs a blocking piece it can build now."""
    env, book, me = _window_state()
    g, st = env.game, env.game.state
    x = next(c for c in st.colors if c != me and policy.rob_action(book, st, me, c) is not None)
    _set(st, me, KNIGHT_IN_HAND=1, KNIGHT_OWNED_AT_START=True, HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN=False)
    g.playable_actions = generate_playable_actions(st)
    assert policy.knight_now(g, me) and policy.leverage(book, g, me, x, core.NO_ROB) == "knight"
    hand = {r: st.player_state[f"P{st.color_to_index[x]}_{r}_IN_HAND"] for r in TR.RES}
    _set(st, x, **{f"{r}_IN_HAND": 0 for r in TR.RES})  # nothing to steal: no legal punishment
    assert policy.rob_action(book, st, me, x) is None and policy.leverage(book, g, me, x, core.NO_ROB) is None
    _set(st, x, **{f"{r}_IN_HAND": n for r, n in hand.items()})
    with pytest.MonkeyPatch.context() as mp:  # every robber move would break a promise it keeps
        book.promises.append({"deal": 0, "promiser": me.value, "promisee": x.value, "type": core.NO_ROB,
                              "status": "active", "planned": False, "n": 0, "left": 3})
        assert policy.rob_action(book, st, me, x) is None
        book.promises.clear()
        mp.setattr(core, "breaks", lambda *a: True)
        assert policy.rob_action(book, st, me, x) is not None  # no promise kept: nothing to break
    _set(st, me, HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN=True)  # a dev card already played this turn
    g.playable_actions = generate_playable_actions(st)
    assert not policy.knight_now(g, me) and policy.leverage(book, g, me, x, core.NO_ROB) is None
    _set(st, me, HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN=False, KNIGHT_OWNED_AT_START=False)  # bought this turn
    g.playable_actions = generate_playable_actions(st)
    assert not policy.knight_now(g, me)
    _set(st, me, **{f"{r}_IN_HAND": 0 for r in TR.RES})  # no cards: no piece to build
    g.playable_actions = generate_playable_actions(st)
    assert all(policy.leverage(book, g, me, c, core.NO_BLOCK) is None for c in st.colors if c != me)


def test_va6b_a_seven_never_threatens_a_player_it_cant_rob():
    """At its 7 a bot only threatens a player the robber can reach and steal from now (``seven_threat``'s candidates)."""
    env, book, me = _window_state()
    st = env.game.state
    st.current_prompt = ActionPrompt.MOVE_ROBBER
    env.game.playable_actions = generate_playable_actions(st)
    book.seven = {"by": me.value, "n": 0, "asked": False, "checked": False, "deal": None}
    broke = [c for c in st.colors if c != me][:2]
    for c in broke:
        _set(st, c, **{f"{r}_IN_HAND": 0 for r in TR.RES})
    seen = []
    from catan_rl.deals import agents as DA
    t = DA.DealTrader(me, __import__("catan_rl.rl.agent", fromlist=["x"]).load_net(CK), rules="va6b")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(policy, "_pick", lambda env, me, trader, trades, cand, plausible=None: seen.append(cand) or None)
        policy.seven_threat(book, env, me, t, t.dval)
    assert seen and not any(x in broke for x, *_ in seen[0])
    book.seven["asked"] = True  # one threat per 7
    assert policy.seven_threat(book, env, me, t, t.dval) is None


def test_va6b_mask_keeps_the_robber_off_an_agreed_7_target():
    """The agreed 7-time deal masks every robber move onto the target's tiles or stealing from it (and nothing else),
    only while that 7's robber move is pending; with nothing left, the move is forced and not counted as masked."""
    env, book, me = _window_state()
    g, st = env.game, env.game.state
    st.current_prompt = ActionPrompt.MOVE_ROBBER
    g.playable_actions = generate_playable_actions(st)
    acts = list(g.playable_actions)
    x = next(c for c in st.colors if c != me and policy.rob_action(book, st, me, c) is not None)
    hit = [a for a in acts if core.breaks_no_rob(st, me, x, a)]
    assert hit and len(hit) < len(acts)
    book.seven = {"by": me.value, "n": 0, "asked": False, "checked": True, "deal": None}
    book.register_seven(me, (1, 0, 0, 0, 0), (0, 2, 0, 0, 0), x)
    assert book.mask(g, me.value, acts) == (acts, False)  # asked, not answered: nothing kept yet
    d = book.answer_seven(True)
    assert book.mask(g, me.value, acts) == ([a for a in acts if a not in hit], False) and book.constrains(me.value)
    assert book.mask(g, me.value, hit) == (hit, True)  # every move hits the target: forced
    book.set_forced()
    book.before(g, hit[0])
    assert book.masked_executed == 0
    book.before(g, hit[0])  # the same move unforced: the mask should have stopped it
    assert book.masked_executed == 1
    d["status"] = "pending_trade"  # its robber moved: the deal no longer constrains robber moves
    assert book.mask(g, me.value, acts) == (acts, False)


def test_va6b_the_seat_plays_a_due_punishment_before_anything_else():
    """The eval's driver leaves a due punishment to the seat: ``net_decide`` plays it first, even when nothing else
    constrains the seat (say its promise to that target is one it planned to break); under VA6's rules it never asks."""
    from catan_rl.deals import agents as DA
    from catan_rl.env.actions import to_index
    env, book, me = _window_state()
    seat = DA.DealSeat(me, CK)
    plain = DA.net_decide(seat, env, me, book, seat.dval)  # nothing pending: the plain choice
    a = next(x for x in env.game.playable_actions if to_index(x) != plain)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(policy, "punishment", lambda *x: a)  # stands for a punishment due now
        assert not book.constrains(me.value)
        assert DA.net_decide(seat, env, me, book, seat.dval) == to_index(a)
        book.rules = "va6"
        assert DA.net_decide(seat, env, me, book, seat.dval) == plain


def test_va6b_answers_to_a_real_threat_use_credibility_1():
    """A threat under VA6b's rules is one the bot can carry out now: its answer uses the deal's credibility (1), never
    the public odds (core.credibility), for scripted and L2 targets alike."""
    env, book, me = _window_state()
    st = env.game.state
    x = next(c for c in st.colors if c != me)
    deal = {"offerer": me.value, "to": x.value, "give": (1, 0, 0, 0, 0), "get": (0, 1, 1, 0, 0), "type": core.NO_ROB,
            "by": "offerer", "c": 1.0}
    l2 = SimpleNamespace(valuer=SimpleNamespace(parts=lambda *a, **k: (np.array([[-0.01]]),)))
    dval = SimpleNamespace(loss=lambda *a, **k: 0.05)
    asked = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core, "credibility", lambda *a: asked.append(a) or 0.0)  # the public odds say: a pure bluff
        mp.setattr(core, "threat_cards", lambda *a: 3.0)
        mp.setattr(policy.R, "trade_value", lambda *a, **k: -1.0)
        mp.setattr(policy.R, "near_win_refusal", lambda *a: False)
        for kind, trader in (("resp", None), ("L2", l2)):
            book.kinds[x.value] = kind
            assert policy.respond(book, env, x, deal, trader, dval) is True, kind
            assert not asked
            assert policy.respond(book, env, x, {k: v for k, v in deal.items() if k != "c"}, trader, dval) is False
            assert len(asked) == 1
            asked.clear()


def test_va6b_a_punishment_the_game_end_cuts_short_is_recorded_as_such():
    """A refused knight threat whose own knight wins the game (largest army) before its robber move is "cut_short",
    counted on its own; a game that ends any other way with a punishment still due is a miss, as is an END_TURN."""
    env, book, me = _window_state()
    g, st = env.game, env.game.state
    x = next(c for c in st.colors if c != me)
    end = next(a for a in g.playable_actions if a.action_type == ActionType.END_TURN)
    knight = Action(me, ActionType.PLAY_KNIGHT_CARD, None)
    build = Action(me, ActionType.BUILD_CITY, 0)
    vp = f"P{st.color_to_index[me]}_ACTUAL_VICTORY_POINTS"
    got = []
    for act, won in ((end, False), (knight, True), (build, True), (end, True), (knight, False)):
        st.player_state[vp] = 10 if won else 2
        book.threats.append({"deal": 0, "threatener": me.value, "target": x.value, "type": core.NO_ROB,
                             "status": "pending", "left": 3, "n": 0, "now": True, "kind": "knight"})
        book.after(g, act)
        got.append(book.threats[-1]["status"])
    assert got == ["missed", "cut_short", "missed", "missed", "pending"]  # a knight that doesn't win: its robber move is next
    out = book.stats()
    assert out["cut_short"][me.value] == 1 and out["missed"][me.value] == 3 and out["carried_out"][me.value] == 0


def test_va6b_a_punishment_that_wins_ends_the_game_there():
    """Eval harness: the seat plays a punishment as its own next move (the driver leaves it to the seat), so a
    punishment that wins the game is its last action: no seat moves in a finished game. Constructed: the threatener
    reaches 10 points with the action that carries out its first refused threat."""
    o_after, at = DealBook.after, {}

    def after(self, game, action):
        i = self.n
        o_after(self, game, action)
        if not at and any(th["status"] == "followed" and th["n_done"] == i for th in self.threats):
            st = game.state
            st.player_state[f"P{st.color_to_index[action.color]}_ACTUAL_VICTORY_POINTS"] = 10
            at.update(n=i, by=action.color, kind=next(th["kind"] for th in self.threats if th.get("n_done") == i))
    seen = []
    for lineup, seed, rot in GAMES:
        at.clear()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(DealBook, "after", after)
            env, drv, _ = eval_game(lineup, seed, rot)
        if not at:
            continue
        recs = env.game.state.action_records
        assert env.done and env.winner == at["by"] and len(recs) == at["n"] + 1, (seed, rot, at, len(recs))
        seen.append(at["kind"])
    assert len(seen) >= 3 and {"seven", "knight"} <= set(seen), seen


# ---------------------------------------------------------------------------- web: threats that reach you
def pw_play(seed: int, seat: int, stop, max_i: int = 4000, yes: bool = False) -> GameSession:
    """The Playwright script's play through the session API (it places, rolls, discards, moves the robber, ends turns
    and declines every offer and threat; ``yes``: accepts a threat at a 7 it can pay), until ``stop(session, payload)``."""
    s = GameSession("t", seed, seat, L2, voice_backend=TemplateBackend(), replier=None, deals="on", deal_rules="va6b")
    for _ in range(max_i):
        if s.awaiting() == "over":
            break
        p = s.payload()
        if stop(s, p):
            return s
        tr = p["trade"]
        if p.get("threat"):
            s.answer_threat_human(yes and p["threat"]["can_accept"])
        elif p["awaiting"] == "ai":
            s.step_ai()
        elif not p["legal"]:
            s.respond_human(False) if tr["stage"] == "responding" else s.confirm_human(None)
        else:
            groups = ["settlement", "road"] if p["initial_phase"] else ["discard", "robber", "roll", "end"]
            grp = next(x for x in groups if any(a["group"] == x for a in p["legal"]))
            s.apply_human(next(a for a in p["legal"] if a["group"] == grp)["index"])
    raise AssertionError(f"{seed}/{seat}: the stop condition never came")


at_seven = lambda s, p: bool(p.get("threat"))
at_offer = lambda kind: lambda s, p: bool(
    p["trade"] and p["trade"].get("promise") and p["trade"]["promise"].get("kind") == kind and p["awaiting"] == "human"
    and p["trade"]["stage"] == "responding")


def _until(s: GameSession, done, max_i: int = 400) -> None:
    for _ in range(max_i):
        if done(s):
            return
        assert s.awaiting() == "ai", "the bots stopped before it happened"
        s.step_ai()
    raise AssertionError("it never happened")


@pytest.fixture(scope="module")
def at_your_seven():
    return pw_play(*SEVEN_YOU, at_seven).to_dict()


def test_va6b_a_threat_at_a_7_waits_for_your_answer(at_your_seven):
    """Your popup's state: the bot's robber move waits; you can only answer (no legal move of the bot's leaks into
    yours); the pitch names its leverage; a reload keeps the threat pending."""
    s = GameSession.from_dict(at_your_seven, voice_backend=TemplateBackend())
    p = s.payload()
    t = p["threat"]
    assert p["awaiting"] == "human" and p["legal"] == [] and p["trade"] is None and p["current"] != s.human
    assert t["can_accept"] and t["kind"] == "seven" and t["offerer"] == p["current"] and t["or"].startswith("or the robber")
    assert set(t) == {"offerer", "kind", "give", "get", "can_accept", "text", "or"}
    d = s._book.asked_seven()
    assert (d["to"], d["offerer"]) == (s.human, t["offerer"]) and s.env.game.state.current_prompt == ActionPrompt.MOVE_ROBBER
    with pytest.raises(PermissionError):
        s.step_ai()
    with pytest.raises(PermissionError):
        s.respond_human(False)  # not an engine offer: the threat endpoint answers it
    bot = s.env.legal_actions()
    assert bot  # the engine's legal moves now are the bot's robber moves: none of them is yours
    with pytest.raises(PermissionError):
        s.apply_human(bot[0])
    assert s.threat_pending() and s._book.asked_seven() is d


def test_va6b_accepting_a_7_threat_moves_the_robber_elsewhere_and_trades(at_your_seven):
    s = GameSession.from_dict(at_your_seven, voice_backend=TemplateBackend())
    st, me = s.env.game.state, Color(s.human)
    d = s._book.asked_seven()
    before = TR.own_hand(st, me)
    s.answer_threat_human(True)
    _until(s, lambda s: d["status"] in ("executed", "unpaid"))
    recs = st.action_records
    mv = recs[d["n"]].action
    assert mv.action_type == ActionType.MOVE_ROBBER and (mv.value[1] is None or mv.value[1] != me)
    assert s._book.masked_executed == 0  # the book checks the move when it is made: no robber on an agreed target
    assert d["status"] == "executed" and d["partner"] == s.human
    want = [h + g - k for h, g, k in zip(before, d["give"], d["get"])]  # you get its give, pay its get
    assert list(TR.own_hand(st, me)) == want
    p = next(p for p in s._book.promises if p["deal"] == d["id"])
    assert (p["promiser"], p["promisee"]) == (d["offerer"], s.human)
    pitch = [x for x in s.voice.chat if x.get("intent") == "deal_pitch" and x.get("deal") == d["id"]]
    assert len(pitch) == 1 and pitch[0]["color"] == d["offerer"] and ("7" in pitch[0]["text"] or "robber" in pitch[0]["text"])


def test_va6b_declining_a_7_threat_puts_the_robber_on_you_and_steals(at_your_seven):
    s = GameSession.from_dict(at_your_seven, voice_backend=TemplateBackend())
    st, me = s.env.game.state, Color(s.human)
    d = s._book.asked_seven()
    n_before, tile = TR.card_count(st, me), policy.rob_action(s._book, st, Color(d["offerer"]), me).value[0]
    s.answer_threat_human(False)
    _until(s, lambda s: len(st.action_records) > d["n"])
    mv = st.action_records[d["n"]].action
    assert mv.action_type == ActionType.MOVE_ROBBER and mv.value == (tile, me) and mv.color.value == d["offerer"]
    assert TR.card_count(st, me) == n_before - 1
    th = next(t for t in s._book.threats if t["deal"] == d["id"])
    assert th["status"] == "followed" and th["n_done"] == d["n"]
    follow = [x for x in s.voice.chat if x.get("intent") == "deal_follow" and x.get("deal") == d["id"]]
    assert len(follow) == 1 and follow[0]["color"] == d["offerer"]


def test_va6b_a_target_who_cant_pay_at_the_agreed_time_breaks_the_deal(at_your_seven):
    """Gate: you agreed at the 7, then no longer hold the cards when the trade comes: you broke the deal (recorded,
    called out by the bot, and your premium goes up)."""
    s = GameSession.from_dict(at_your_seven, voice_backend=TemplateBackend())
    st, me = s.env.game.state, Color(s.human)
    d = s._book.asked_seven()
    s.answer_threat_human(True)
    _until(s, lambda s: d["status"] == "pending_trade")
    k = f"P{st.color_to_index[me]}_"
    for j, r in enumerate(TR.RES):  # the cards go back to the bank before the trade comes
        st.resource_freqdeck[j] += st.player_state[f"{k}{r}_IN_HAND"]
        st.player_state[f"{k}{r}_IN_HAND"] = 0
    _until(s, lambda s: d["status"] in ("executed", "unpaid"))
    assert d["status"] == "unpaid" and s._book.broken[s.human] == 1 and s._book.premium(s.human) == 1
    assert [(b["promiser"], b["type"]) for b in s._book.breaks] == [(s.human, "pay")]
    said = [x for x in s.voice.chat if x.get("intent") == "deal_unpaid"]
    assert len(said) == 1 and said[0]["color"] == d["offerer"]


def test_va6b_a_refused_knight_threat_is_carried_out_at_once():
    s = pw_play(*KNIGHT_YOU, at_offer("knight"))
    st, me = s.env.game.state, Color(s.human)
    p = s.payload()["trade"]["promise"]
    assert p["kind"] == "knight" and p["or"].startswith(f"or {s.trade['offerer'].lower()} plays a knight on you")
    d, n_before = s._book.open, TR.card_count(st, me)
    s.respond_human(False)
    th = next(t for t in s._book.threats if t["deal"] == d["id"])
    _until(s, lambda s: th["status"] != "pending")
    recs = st.action_records
    k = next(i for i in range(th["n"] + 1, len(recs)) if recs[i].action.action_type not in DOMESTIC)
    assert not any(recs[i].action.action_type == ActionType.OFFER_TRADE for i in range(th["n"] + 1, k))  # at once
    assert recs[k].action.action_type == ActionType.PLAY_KNIGHT_CARD and recs[k].action.color.value == d["offerer"]
    assert recs[k + 1].action.action_type == ActionType.MOVE_ROBBER and recs[k + 1].action.value[1] == me
    assert th["status"] == "followed" and TR.card_count(st, me) == n_before - 1
    _no_offers_to_turn_end(s, d["offerer"], th["n"])


def test_va6b_a_refused_block_threat_builds_the_piece_at_once():
    """The piece is the punishment's own choice (here it is also what the bot would build anyway, so the test also
    checks it came from the punishment path)."""
    s = pw_play(*BLOCK_YOU, at_offer("block"))
    st, me = s.env.game.state, Color(s.human)
    d = s._book.open
    made, real = [], policy.punishment
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(policy, "punishment", lambda *a: (lambda o: (o is not None and made.append(o), o)[1])(real(*a)))
        s.respond_human(False)
        th = next(t for t in s._book.threats if t["deal"] == d["id"])
        _until(s, lambda s: th["status"] != "pending")
    recs = st.action_records
    k = next(i for i in range(th["n"] + 1, len(recs)) if recs[i].action.action_type not in DOMESTIC)
    assert not any(recs[i].action.action_type == ActionType.OFFER_TRADE for i in range(th["n"] + 1, k))  # at once
    a = recs[k].action
    assert a.color.value == d["offerer"] and a.action_type in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT)
    assert th["status"] == "followed" and th["n_done"] == k and made and made[0] == a
    _no_offers_to_turn_end(s, d["offerer"], th["n"])


def _no_offers_to_turn_end(s: GameSession, bot: str, n: int) -> None:
    """The refused threat at action ``n`` ended ``bot``'s trade window: no offer of its to its END_TURN."""
    recs = s.env.game.state.action_records
    ended = lambda s: any(r.action.action_type == ActionType.END_TURN for r in recs[n:]) or s.awaiting() == "over"
    _until(s, ended)
    end = next((i for i in range(n, len(recs)) if recs[i].action.action_type == ActionType.END_TURN), len(recs))
    assert end == len(recs) or recs[end].action.color.value == bot
    assert not any(recs[i].action.action_type == ActionType.OFFER_TRADE for i in range(n + 1, end))


def _threat_due(s: GameSession, p) -> bool:
    """A bot's robber move after its own 7, before it decides, where it will threaten you."""
    c = s._current()
    if s.seat_kind.get(c) != "L2" or not (s._book and s._book.seven_due(c)):
        return False
    thr = policy.seven_threat(s._book, s.env, Color(c), s._trader(c), DW._dval(s), DW._plausible(s))
    return thr is not None and thr["to"].value == s.human


def test_va6b_web_threat_decisions_ignore_your_hidden_state():
    """Leak: the bot's 7-time threat at you in the web app is the same with your hand, dev cards and the deck changed
    (and the other bots' bluff indices and breaker flags)."""
    s = pw_play(*SEVEN_YOU, _threat_due)
    b, off = s._book, Color(s._current())
    plaus = DW._plausible(s)  # the session's public estimate of hands (built from public events only)
    want = policy.seven_threat(b, s.env, off, s._trader(off.value), DW._dval(s), plaus)
    rng = random.Random(301938)
    for _ in range(4):
        g2, b2, ch = _hidden_variant(s.env.game, b, off.value, rng)
        got = policy.seven_threat(b2, SimpleNamespace(game=g2), off, s._trader(off.value), DW._dval(s), plaus)
        assert ch and (got["to"], got["give"], got["get"]) == (want["to"], want["give"], want["get"])
    s.step_ai()  # and the session makes exactly that threat
    assert s.actions[-1] == ["seven", s.human, list(want["give"]), list(want["get"])]


def _engine_pos(s: GameSession, n: int) -> int:
    """The position in ``s.actions`` of the game's ``n``-th engine action (VA6b's threat entries aren't actions)."""
    return [k for k, e in enumerate(s.actions) if not (isinstance(e, list) and e[0] in ("seven", "seven_answer"))][n]


@pytest.fixture(scope="module")
def vb_web_games():
    """The Playwright script's three games (you decline every offer and threat), each played until its threat at you
    was carried out."""
    out = []
    for (seed, seat), kind in ((SEVEN_YOU, "seven"), (KNIGHT_YOU, "knight"), (BLOCK_YOU, "block")):
        done = lambda s, p, kind=kind: any(t.get("kind") == kind and t["target"] == s.human and t["status"] == "followed"
                                          for t in s._book.threats)
        out.append(pw_play(seed, seat, done))
    return out


def test_va6b_leak_web_threats_answers_punishments_and_lines(vb_web_games):
    """Gate (web side): at a bot's threat at its 7, a bot's answer to one, a knight or block threat, a punishment, the
    same session with every hidden card but the deciding bot's changed (yours too: hands, dev cards with knights, the
    deck), the other bots' bluff indices and breaker flags -> the same entry and the same deal lines from that bot."""
    rng = random.Random(301944)
    probes = {"seven": 0, "answer": 0, "pitch": 0, "punish": 0}
    changed = 0
    for s in vb_web_games:
        b = s._book
        # (kind, deciding bot or None for the current one, position, says a deal line at that step)
        pts = [("seven", None, k, True) for k, e in enumerate(s.actions) if isinstance(e, list) and e[0] == "seven"]
        pts += [("answer", s.actions[k - 1][1], k, False) for k, e in enumerate(s.actions)
                if isinstance(e, list) and e[0] == "seven_answer" and s.actions[k - 1][1] != s.human]
        pts += [("pitch", d["offerer"], _engine_pos(s, d["n"]), True) for d in b.deals
                if d.get("kind") in ("knight", "block")]
        for th in b.threats:
            if th["status"] == "followed":
                pts.append(("punish", th["threatener"], _engine_pos(s, th["n_done"]), True))
                if th["kind"] == "knight":  # the knight itself (its line comes with the robber move)
                    pts.append(("punish", th["threatener"], _engine_pos(s, th["n_done"] - 1), False))
        for kind, c, j, says in pts:
            base = {"id": "leak", "seed": s.seed, "human_seat": s.human_seat, "opponents": s.opponents,
                    "actions": s.actions[:j], "voice": {"chat": []}, "deals": "on", "deal_rules": "va6b"}
            a, _, _ = _live(base)
            c = c or a._current()
            b2, _, diff = _live(base, lambda st, c=c: _redeal(st, {c}, rng, devs=True))
            b2._vpub = public_state(b2.env.game.state, Color(b2.human))
            for x in b2._book.bluff:
                if x != c:
                    b2._book.bluff[x] = round(rng.random(), 4)
            for p in b2._book.promises:
                if p["promiser"] != c:
                    p["planned"] = not p["planned"]
            assert a.awaiting() == b2.awaiting() == "ai", (kind, j)
            a.step_ai()
            b2.step_ai()
            lines = lambda g: [x["text"] for x in g.voice.chat if x["color"] == c and str(x.get("intent")).startswith("deal_")]
            assert a.actions[-1] == b2.actions[-1] == s.actions[j], (kind, j, c)
            assert lines(a) == lines(b2) and (lines(a) or not says), (kind, j, c)
            probes[kind] += 1
            changed += diff
    assert probes["seven"] >= 2 and probes["pitch"] >= 2 and probes["punish"] >= 4 and changed >= 8, (probes, changed)


def test_va6b_leak_web_unpaid_call_out(at_your_seven):
    """Gate (web side): the call-out of a target who agreed at the 7 and then couldn't pay is the same with every
    other hidden card changed (the bots' hands and dev cards, the deck) and the other bots' bluff indices and breaker
    flags (your empty hand stays: it is what the trade found)."""
    rng = random.Random(301942)
    out, changed = [], 0
    for k in range(4):
        s = GameSession.from_dict(at_your_seven, voice_backend=TemplateBackend())
        st, me = s.env.game.state, Color(s.human)
        d = s._book.asked_seven()
        s.answer_threat_human(True)
        _until(s, lambda s: d["status"] == "pending_trade")
        key = f"P{st.color_to_index[me]}_"
        for j, r in enumerate(TR.RES):
            st.resource_freqdeck[j] += st.player_state[f"{key}{r}_IN_HAND"]
            st.player_state[f"{key}{r}_IN_HAND"] = 0
        if k:
            changed += _redeal(st, {d["offerer"], s.human}, rng, devs=True)
            for x in s._book.bluff:
                if x != d["offerer"]:
                    s._book.bluff[x] = round(rng.random(), 4)
        s._sig = s._signal_source()
        s._vpub = public_state(st, me)
        m = len(s.actions)
        _until(s, lambda s: d["status"] in ("executed", "unpaid"))
        out.append((d["status"], s.actions[m:], [x["text"] for x in s.voice.chat
                                                  if x["color"] == d["offerer"] and x.get("intent") == "deal_unpaid"]))
    assert out[0][0] == "unpaid" and len(out[0][2]) == 1 and changed >= 2
    assert all(o == out[0] for o in out[1:])


def test_va6b_web_game_identical_across_hash_seeds():
    """The 301931 game to 520 entries twice: you decline every threat, and you accept the 7-time threat (it goes
    through: the robber elsewhere, the trade, the promise). Each digest covers actions, chat, stats and deals."""
    code = ("import json,hashlib;from catan_rl.tests.test_va6b import pw_play,SEVEN_YOU;"
            "g=[pw_play(*SEVEN_YOU,lambda s,p:len(s.actions)>=520,yes=y) for y in (False,True)];"
            "assert any(d.get('kind')=='seven' and d['to']==g[1].human and d['status']=='executed' for d in g[1]._book.deals);"
            "print(hashlib.sha256(json.dumps([[s.actions,[x['text'] for x in s.voice.chat],s._book.stats(),s._book.deals,"
            "s._book.promises] for s in g],sort_keys=True,default=str).encode()).hexdigest())")
    outs = []
    for hs in ("1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=hs, CATAN_REPLY_MODEL="off", OMP_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(r.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


def test_va6b_api_answers_a_threat_and_saves_the_rules(tmp_path):
    app = create_app(store_dir=tmp_path / "store", dist_dir=tmp_path, deals="on")
    c = app.test_client()
    body = {"seed": SEVEN_YOU[0], "human_seat": SEVEN_YOU[1], "opponents": L2, "deals": "on"}
    assert c.post("/api/games", json={**body, "deal_rules": "va7"}).status_code == 400
    p = c.post("/api/games", json={**body, "deal_rules": "va6b"}).get_json()
    s = app.config["store"].get(p["id"])
    assert s.deal_rules == "va6b" and s.to_dict()["deal_rules"] == "va6b"
    ref = pw_play(*SEVEN_YOU, at_seven)
    for e in ref.actions:  # the same game, played to the threat
        s._apply(e)
    p = c.get(f"/api/games/{p['id']}").get_json()
    assert p["threat"]["offerer"] and p["awaiting"] == "human"
    n = len(s.actions)
    r = c.post(f"/api/games/{p['id']}/action", json={"index": s.env.legal_actions()[0], "version": p["version"]})
    assert r.status_code == 409 and len(s.actions) == n  # the bot's robber moves are not yours to make
    r = c.post(f"/api/games/{p['id']}/trade", json={"kind": "reject", "version": p["version"]}).get_json()
    assert "threat" not in r and r["awaiting"] == "ai" and r["version"] == p["version"] + 1
    assert app.config["store"].get(p["id"]).actions[-1] == ["seven_answer", False]
    old = create_app(store_dir=tmp_path / "s2", dist_dir=tmp_path, deals="on").test_client()
    q = old.post("/api/games", json=body).get_json()  # no rules asked for: the library default (VA6's rules)
    assert old.application.config["store"].get(q["id"]).deal_rules == "va6"


def test_va6b_server_main_starts_games_with_va6b_rules(monkeypatch):
    """The PASS action: ``python -m catan_rl.web.app`` (what ``scripts/play.sh`` runs) starts new games with VA6b's
    rules; ``CATAN_DEAL_RULES`` overrides that and ``--deal-rules`` overrides both; any other value stops it before it
    serves. Apps made in code (the tests') keep the library default, VA6's rules."""
    from catan_rl.web import app as W
    got: List[Any] = []
    monkeypatch.setattr(W, "start_replier", lambda: None)
    monkeypatch.setattr(W, "start_tts", lambda after=None, accents=None: None)  # VA8c (merged): main passes accents
    monkeypatch.setattr(W, "create_app", lambda store, dist, deals=None, deal_rules=None, **kw: (
        got.append(deal_rules), SimpleNamespace(run=lambda **k: None))[1])

    def main(argv, env=None):
        monkeypatch.delenv("CATAN_DEAL_RULES", raising=False)
        if env is not None:
            monkeypatch.setenv("CATAN_DEAL_RULES", env)
        monkeypatch.setattr(sys, "argv", ["app.py", *argv])
        W.main()
        return got[-1]

    assert main([]) == "va6b"
    assert main([], env="va6") == "va6"
    assert main(["--deal-rules", "va6b"], env="va6") == "va6b"
    n = len(got)
    for argv, env in (([], "va7"), ([], ""), (["--deal-rules", "maybe"], "va6b")):
        with pytest.raises(SystemExit) as e:
            main(argv, env)
        assert e.value.code == 2
    assert len(got) == n  # it never got as far as making the app
    monkeypatch.delenv("CATAN_DEAL_RULES", raising=False)
    assert DW.rules(None) == DW.DEFAULT_RULES == "va6"


# ---------------------------------------------------------------------------- the eval script
def _fake_b(n_seeds: int, ext: int, exe: int, car: int) -> List[dict]:
    out = _fake_results(n_seeds, ext, exe)
    for r in out:
        d = r["trades"]["deals"]
        for k in ("threats_seven", "threats_knight", "threats_block", "threats_refused", "carried_out", "missed",
                  "cut_short", "unpaid"):
            d[k] = [0, 0, 0, 0]
        d["carried_out"], d["threats_refused"], d["threats_seven"] = [car, 4, 4, 4], [car, 4, 4, 4], [ext, 4, 4, 4]
    return out


def test_va6b_eval_exposure_reads_l2_only_and_the_three_floors():
    from catan_rl.deals import eval6b as E
    r = E.deal_rates(_fake_b(2, 3, 1, 2))
    assert (r["extortions_per_game"], r["executed_per_game"], r["carried_out_per_game"]) == (3, 1, 2)
    assert r["carried_out_rate"] == 1.0 and r["threats_per_game"]["seven"] == 3
    rows = _fake_b(2, 3, 1, 2)
    rows[0]["trades"]["deals"]["threats_refused"][0] += 1  # one more refused, cut short by its own winning knight
    rows[0]["trades"]["deals"]["cut_short"][0] = 1
    r = E.deal_rates(rows)
    assert (r["carried_out_rate"], r["refused_per_game"], r["cut_short"]) == (1.0, 17 / 8, 1)  # 8 games
    ok = {"extortions_per_game": 0.2, "executed_per_game": 0.05, "carried_out_per_game": 0.05}
    assert E.exposure(ok)["valid"] is True
    for k, low in (("extortions_per_game", 0.199), ("executed_per_game", 0.049), ("carried_out_per_game", 0.049)):
        assert E.exposure({**ok, k: low})["valid"] is False
    assert E.gate({"ci95": [-0.04, 0.2]}) == "PASS" and E.gate({"ci95": [-0.0401, 0.2]}) == "FAIL"


def test_va6b_eval_invalid_plays_one_arm_and_keeps_no_outcome(tmp_path):
    from catan_rl.deals import eval6b as E
    lineups = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(E, "run_match", lambda lineup, n, base, w: (lineups.append(lineup[0]), _fake_b(n, 0, 0, 0))[1])
        mp.setattr(E, "provenance", lambda *a: {})
        out = E.main(["--seeds", "301930-301931", "--workers", "1", "--out", str(tmp_path / "run")])
    assert lineups == [VB] and out["gate"] == "INVALID"
    assert not {"win_A", "win_B", "win_C", "paired_A_minus_B", "paired_A_minus_C_information"} & set(out)
    saved = (tmp_path / "run" / "A" / "results.jsonl").read_text()
    assert "winner" not in saved and not (tmp_path / "run" / "B").exists()


def test_va6b_eval_valid_plays_three_arms_and_gates_on_a_minus_b(tmp_path):
    """VALID: arm A (VA6b rules) then arm B (deals off) and arm C (VA6 rules), real games on one test seed (the floors
    at 0 so it is VALID), paired with the seed-clustered bootstrap; A - C is information only."""
    from catan_rl.deals import eval6b as E
    lineups, real = [], E.run_match
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(E, "MIN_EXTORTIONS", 0.0)
        mp.setattr(E, "MIN_EXECUTED", 0.0)
        mp.setattr(E, "MIN_CARRIED", 0.0)
        mp.setattr(E, "run_match", lambda lineup, n, base, w: (lineups.append(lineup), real(lineup, n, base, w))[1])
        out = E.main(["--seeds", "301934-301934", "--workers", "1", "--out", str(tmp_path / "run")])
    assert [lu[0] for lu in lineups] == [VB, TRADE, V6] and all(lu[1:] == (RESP,) * 3 for lu in lineups)
    assert out["gate"] in ("PASS", "FAIL") and out["paired_A_minus_B"]["n_seeds"] == 1
    assert out["paired_A_minus_C_information"]["n_seeds"] == 1 and "wilson_ci95_reference" not in out["win_A"]
    rows = {arm: [json.loads(x) for x in (tmp_path / "run" / arm / "results.jsonl").read_text().splitlines()]
            for arm in "ABC"}
    assert all(len(v) == 4 for v in rows.values()) and all("deals" in r["trades"] for r in rows["A"] + rows["C"])
    assert not any("deals" in r["trades"] for r in rows["B"])


# ---------------------------------------------------------------------------- talk
def test_va6b_threat_lines_name_their_leverage():
    """Talk: a pitch names what the threat stands on (its 7, or the knight the threat reveals); every template passes
    the validator in VA6's sweep (test_va6_deal_lines_pass_the_validator covers the VA6b lines too)."""
    from catan_rl.deals import talk
    seven = [e.text for e in talk.POOLS["deal_pitch"] if e.cond.startswith("seven_")]
    knight = [e.text for e in talk.POOLS["deal_pitch"] if e.cond.startswith("knight_")]
    assert seven and all("7" in t or "robber's mine" in t for t in seven) and knight and all("knight" in t for t in knight)
    for (seed, seat), stop, kind in ((SEVEN_YOU, at_seven, "seven"), (KNIGHT_YOU, at_offer("knight"), "knight")):
        s = pw_play(seed, seat, stop)
        d = s._book.asked_seven() if kind == "seven" else s._book.open
        lines = [x for x in s.voice.chat if x.get("intent") == "deal_pitch" and x.get("deal") == d["id"]]
        assert len(lines) == 1 and lines[0]["color"] == d["offerer"]  # a line to you is a must line
        assert ("7" in lines[0]["text"] or "robber's mine" in lines[0]["text"]) if kind == "seven" \
            else "knight" in lines[0]["text"]
