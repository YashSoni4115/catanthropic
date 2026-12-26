"""The noise tester itself: it must find a planted signal and must not find one in pure noise."""
import numpy as np

from catan_rl.eval import noise_test as N


def fake(signal: float, seeds=120, seed=0):
    """Four agents a..d; the feature has a per-agent effect of ``signal`` (a: strongest) plus noise; the winner is the best draw."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(seeds):
        for rot in range(4):
            game = f"{s}/{rot}"
            vals = {}
            for i, ag in enumerate("abcd"):
                vals[ag] = signal * (3 - i) + rng.normal(0, 1)
            win = max(vals, key=vals.get)
            for i, ag in enumerate("abcd"):
                rows.append({"seed": s, "rot": rot, "agent": ag, "slot": i, "position": (i + rot) % 4, "game": game,
                             "won": ag == win, "x": vals[ag]})
    return rows


def test_a_planted_signal_is_found():
    rows = fake(0.8)
    e = N.perm_p(rows, "x", "agent", n_perm=200)
    assert e["p"] < 0.01 and e["eta2"] > 0.2
    assert N.split_half(rows, "x") > 0.9
    d = N.boot_diff(rows, "x", "a", "d", n=100)
    assert d["ci"][0] > 0
    assert N.auc_win(rows, "x") > 0.7


def test_pure_noise_is_not_called_a_signal():
    rows = fake(0.0)
    e = N.perm_p(rows, "x", "agent", n_perm=200)
    assert e["p"] > 0.05 and e["eta2"] < 0.02
    d = N.boot_diff(rows, "x", "a", "d", n=100)
    assert d["ci"][0] < 0 < d["ci"][1]
    m = N.boot_mean(rows, "x", n=100)
    assert m["ci"][0] <= 0 <= m["ci"][1]


def test_a_game_plays_and_yields_four_rows_with_every_feature():
    rows = N.play_features((("weighted_random", "random", "weighted_random", "random"), 3, 0))
    assert len(rows) == 4 and {r["agent"] for r in rows} == {"weighted_random", "random"}
    for f in N.SKILL + N.LUCK + N.BOARD + N.DROPPED:
        assert f in rows[0]
    assert sum(r["won"] for r in rows) <= 1
