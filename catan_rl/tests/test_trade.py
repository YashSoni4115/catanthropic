"""Spec T1 player trading: engine flow, conservation, legality, leak-freeness, determinism.
Test seeds 300500-300599 (docs/baselines.md)."""
from __future__ import annotations

import os
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from catanatron.models.enums import RESOURCES, ActionPrompt, ActionType
from catanatron.models.player import Color
from catanatron.state_functions import player_has_rolled

from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import agents as A
from catan_rl.tests.test_web import _redeal
from catan_rl.trade import rules as R
from catan_rl.trade.driver import TradeDriver
from catan_rl.trade.valuer import ValueTrader, candidates

L2 = "ppo_trade:checkpoints/ppo_FINAL.pt"
LINEUP = (L2, "weighted_random+resp", "weighted_random+resp", "weighted_random+resp")
TRADE_TYPES = {ActionType.OFFER_TRADE, ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE,
               ActionType.CONFIRM_TRADE, ActionType.CANCEL_TRADE}


def play(seed, lineup=LINEUP, hook=None, driver=True, setup=None):
    """Lineup slot i plays COLORS[i]. ``hook(env)`` runs before the driver at every decision;
    ``setup(env)`` once before the game starts."""
    specs = {c: A.get(n) for c, n in zip(COLORS, lineup)}
    env = CatanEnv(record_events=False)
    drv = TradeDriver({c: s.trader(c) for c, s in specs.items() if s.trader}) if driver else None

    def pre(e):
        if hook:
            hook(e)
        if drv:
            drv(e)
    env.pre_decision = pre
    if setup:
        setup(env)
    env.reset(seed, {c: s.factory(c) for c, s in specs.items()})
    return env, drv


def records(env):
    return [repr((r.action, r.result)) for r in env.game.state.action_records]


def test_trading_conserves_cards_and_is_legal():
    seen = {"offers": 0, "confirms": 0, "self_rejects": 0}

    def audit(env):
        orig = env._apply

        def _apply(a):
            st = env.game.state
            if a.action_type == ActionType.OFFER_TRADE:
                assert all(g <= h for g, h in zip(a.value[:5], R.own_hand(st, a.color)))
                seen["offers"] += 1
            if a.action_type in (ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE):
                offerer = st.colors[st.current_trade[10]]
                assert not (a.action_type == ActionType.ACCEPT_TRADE and a.color == offerer)
                seen["self_rejects"] += a.color == offerer
            orig(a)
            if a.action_type in TRADE_TYPES:
                for i, r in enumerate(RESOURCES):
                    held = [st.player_state[f"P{st.color_to_index[c]}_{r}_IN_HAND"] for c in st.colors]
                    assert min(held) >= 0 and sum(held) + st.resource_freqdeck[i] == 19
                seen["confirms"] += a.action_type == ActionType.CONFIRM_TRADE
        env._apply = _apply

    for seed in (300501, 300502):
        play(seed, setup=audit)
    assert seen["offers"] > 10 and seen["confirms"] > 2
    assert seen["self_rejects"] > 0, "the engine's ask-the-offerer quirk should be exercised"


def _midgame(seed=300505, turn=24):
    snap = {}

    def grab(e):
        st = e.game.state
        if ("g" not in snap and st.num_turns >= turn and st.current_color() == Color.RED
                and st.current_prompt == ActionPrompt.PLAY_TURN and player_has_rolled(st, Color.RED)):
            snap["g"] = e.game.copy()
    play(seed, hook=grab)
    return snap["g"]


def test_valuer_and_rule_use_only_public_information():
    g = _midgame()
    me = ValueTrader(Color.RED, A.get(L2).trader(Color.RED).valuer.net)
    trades = candidates(R.own_hand(g.state, Color.RED), ask_two=True) + [((0, 0, 0, 1, 0), (0, 0, 0, 0, 1))]
    others = [c for c in g.state.colors if c != Color.RED]

    def red_view(game):
        return np.concatenate(me.valuer.parts(game, Color.RED, trades, others))
    base = red_view(g)
    assert np.isfinite(base).any()
    h2 = g.copy()
    assert any(_redeal(h2.state, "RED", random.Random(300505 + k)) for k in range(5))
    np.testing.assert_array_equal(red_view(h2), base)

    offers = [((1, 0, 0, 0, 0), (0, 0, 0, 1, 0)), ((0, 0, 1, 0, 0), (0, 0, 0, 0, 1)), ((0, 1, 0, 0, 0), (1, 0, 0, 0, 0))]
    for b in others:
        bot = R.RuleTrader(b)
        ask = lambda game: [bot.respond(SimpleNamespace(game=game), Color.RED, gv, gt) for gv, gt in offers]
        before = ask(g)
        h3 = g.copy()
        assert any(_redeal(h3.state, b.value, random.Random(300510 + k)) for k in range(5))
        assert ask(h3) == before


def test_near_win_partner_is_refused():
    g = _midgame()
    st = g.state
    p = next(c for c in st.colors if c != Color.RED)
    k = f"P{st.color_to_index[p]}_"
    st.player_state[f"{k}VICTORY_POINTS"] = 8
    for r in RESOURCES:
        st.player_state[f"{k}{r}_IN_HAND"] = 3
    give, get = (0, 0, 0, 0, 1), (0, 0, 0, 1, 0)  # p offers ore for wheat
    assert R.near_win_refusal(st, p, give, get)
    env = SimpleNamespace(game=g)
    assert not ValueTrader(Color.RED, A.get(L2).trader(Color.RED).valuer.net).respond(env, p, give, get)
    other = next(c for c in st.colors if c not in (Color.RED, p))
    assert not R.RuleTrader(other).respond(env, p, give, get)
    assert R.RuleTrader(other).choose(env, [p], get, give) is None


def test_candidates_and_estimates_are_well_formed():
    rng = random.Random(300520)
    for _ in range(200):
        h = tuple(rng.randint(0, 3) for _ in range(5))
        assert all(sum(get) == 1 for _, get in candidates(h))
        for give, get in candidates(h, ask_two=True):
            assert all(g <= x for g, x in zip(give, h)) and sum(give) >= 1 and sum(get) >= 1
            assert not any(a and b for a, b in zip(give, get)) and sum(give) + sum(get) <= 3
    st = _midgame().state
    for c in st.colors:
        n = R.card_count(st, c)
        est = R.public_estimate(st, c)
        assert est is not None and sum(est) == n and min(est) >= 0
        assert R.public_estimate(st, c, (n + 1, 0, 0, 0, 0)) is None


def test_no_traders_means_identical_games():
    lineup = ("weighted_random",) * 4
    a, _ = play(300530, lineup, driver=False)
    b, drv = play(300530, lineup)
    assert records(a) == records(b) and drv.log == []
    c = CatanEnv(record_events=False).reset(300530, {x: A.get("weighted_random").factory(x) for x in COLORS})
    assert records(c) == records(a)


def test_agent_names():
    s = A.get("value_function+resp")
    assert s.peeking and s.trader is R.RuleTrader
    assert A.get(L2).trader(Color.BLUE).valuer.lam == 1.0
    assert A.get("ppo_trade_naive:checkpoints/ppo_FINAL.pt").trader(Color.BLUE).valuer.lam == 0.0
    assert A.get(f"ppo:{L2.split(':', 1)[1]}").trader is None


@pytest.mark.parametrize("seed", [300540])
def test_trading_is_hash_seed_independent(seed):
    code = ("import hashlib,sys;sys.path.insert(0,'.');from catan_rl.tests.test_trade import play,records;"
            f"e,d=play({seed});print(hashlib.sha256(repr((records(e),d.log)).encode()).hexdigest(),len(d.log))")
    outs = []
    for hs in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        outs.append(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                                   check=True).stdout.strip())
    assert outs[0] == outs[1] and int(outs[0].split()[1]) > 0
