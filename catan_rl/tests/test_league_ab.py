"""Spec L1: alpha_beta category in the training league."""
import os
import random
import subprocess
import sys
import time

from catan_rl.rl.rollout import play_game, sample_lineup


def _ref_lineup(rng: random.Random, n_past: int):
    """Verbatim copy of the pre-L1 algorithm."""
    u = rng.random()
    cat = "self" if u < 0.5 else "bc" if u < 0.75 else "vf" if u < 0.9 else "past"
    if cat == "self":
        return cat, ["learner"] * 4
    k = rng.choice((1, 2, 3))
    opp = {"bc": "bc", "vf": "vf", "past": f"past:{rng.randrange(n_past)}"}[cat]
    seats = ["learner"] * k + [opp] * (4 - k)
    rng.shuffle(seats)
    return cat, seats


def test_default_unchanged():
    for i in range(2000):
        n = 1 + i % 7
        key = f"league:3:{1_000_000 + i}"
        ref = _ref_lineup(random.Random(key), n)
        assert sample_lineup(random.Random(key), n) == ref
        assert sample_lineup(random.Random(key), n, 0.0) == ref
    # shared RNG stream: the draw sequence is also identical
    a, b = random.Random(7), random.Random(7)
    for _ in range(2000):
        assert sample_lineup(a, 5, 0.0) == _ref_lineup(b, 5)


def test_ab_frequency_and_shape():
    rng = random.Random(42)
    n_ab, cats = 0, set()
    for _ in range(5000):
        cat, seats = sample_lineup(rng, 4, 0.2)
        cats.add(cat)
        assert len(seats) == 4
        if cat == "ab":
            n_ab += 1
            k = seats.count("learner")
            assert 1 <= k <= 3 and seats.count("ab") == 4 - k
        else:
            assert "ab" not in seats
    assert 0.17 <= n_ab / 5000 <= 0.23
    assert cats == {"self", "bc", "vf", "past", "ab"}


def test_ab_game_runs():
    from catan_rl.rl.net import ActorCritic
    from catan_rl.winprob.phi import load_default
    net = ActorCritic.from_bc(seed=0)
    job = {"seed": 300_300, "seats": ["learner", "ab", "ab", "ab"], "category": "ab", "params": net.params(),
           "past": {}, "dims": (net.ds, net.da, net.norm), "shaping": False, "coef": 1.0, "gamma": 1.0,
           "phi_version": load_default().version}
    t = time.perf_counter()
    g = play_game(job)
    print(f"ab game: {time.perf_counter() - t:.1f}s, {g['decisions']} decisions")
    assert g["category"] == "ab" and len(g["learner_seats"]) == 1
    assert g["trajs"] and g["trajs"][0]["category"] == "ab"


_SNIPPET = ("import random; from catan_rl.rl.rollout import sample_lineup; "
            "r = random.Random(300301); print([sample_lineup(r, 6, 0.2) for _ in range(500)])")


def test_ab_hashseed_independent():
    outs = []
    for hs in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        outs.append(subprocess.run([sys.executable, "-c", _SNIPPET], env=env, capture_output=True,
                                   text=True, check=True).stdout)
    assert outs[0] == outs[1] and "'ab'" in outs[0]
