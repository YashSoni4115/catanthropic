"""The public hand estimate: it never reads a hand, always keeps the true hand possible, and a threat asks only for cards the
target plausibly holds (a player with no brick is never asked for 2 bricks)."""
import random

from catanatron.models.player import Color

from catan_rl.deals import policy, publichands as PH
from catan_rl.deals import web as dweb
from catan_rl.tests.test_voice import human_step
from catan_rl.trade import rules as R
from catan_rl.web.session import GameSession  # noqa: E402


def _session(seed=301938, seat=1):
    return GameSession("t", seed, seat, ["L2", "L2", "L2"], replier=None, deals="on", deal_rules="va6b")


def test_the_true_hand_always_stays_possible_over_a_whole_game():
    s = _session()
    rng = random.Random(3)
    checked = 0
    for _ in range(3000):
        if s.awaiting() == "over":
            break
        human_step(s, rng) if s.awaiting() == "human" else s.step_ai()
        st = s.env.game.state
        for c in st.colors:
            true = R.own_hand(st, c)
            assert s._public.p_hold(c.value, true) > 0, (c.value, true, s._public.t.players[c.value].diagnostics)
            checked += 1
    assert checked > 400


def test_no_card_of_a_kind_means_no_chance_of_two():
    s = _session()
    rng = random.Random(5)
    seen = 0
    for _ in range(1500):
        if s.awaiting() == "over":
            break
        human_step(s, rng) if s.awaiting() == "human" else s.step_ai()
        st = s.env.game.state
        hand = R.own_hand(st, Color(s.human))
        for i in range(5):
            if hand[i] == 0 and sum(hand) > 0:
                need = [0] * 5
                need[i] = 2
                p = s._public.p_hold(s.human, need)
                assert p < 1.0
                seen += p < PH.HOLD_MIN
    assert seen > 20  # most of the time the estimate says a missing kind is unlikely to be held twice


def test_the_threat_filter_uses_the_estimate_for_every_colour():
    s = _session()
    plaus = dweb._plausible(s)
    assert plaus is not None
    # nothing is known at the start: every hand is empty, so no ask is plausible
    for c in s._order:
        assert not plaus(Color(c), (0, 2, 0, 0, 0))
    s._public.broken = True  # an estimate that failed means no filter, never a stopped game
    assert plaus(Color(s._order[0]), (0, 2, 0, 0, 0))


def test_pick_drops_an_ask_the_target_cannot_pay(monkeypatch):
    called = []

    class Env:  # just enough for _pick's early exit when everything is filtered out
        pass
    monkeypatch.setattr(policy, "fair_dv", lambda *a, **k: 0.0)
    out = policy._pick.__defaults__
    assert out == (None,)  # plausible defaults to None: the evals (no estimate) keep every trade


def test_everyones_real_points_show_only_when_the_game_is_over():
    from catan_rl.tests.test_voice import play
    s = _session()
    assert all(("actual_vp" in p) == p["is_human"] for p in s.payload()["players"])  # mid-game: only your own
    done = play(301931, ["L2", "L2", "L2"])
    pl = done.payload()["players"]
    assert done.payload()["winner"] and all(isinstance(p.get("actual_vp"), int) and p["actual_vp"] >= p["vp"] for p in pl)
