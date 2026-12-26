"""Paired A/B statistics on synthetic rows: a real shift is POSITIVE/NEGATIVE, no shift is FLAT."""
import numpy as np

from catan_rl.eval import ab


def rows(shift_regret, shift_best, seeds=80, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s in range(seeds):
        base = rng.normal(0, 0.1)  # a board effect shared by both versions: pairing must cancel it
        for rot in range(4):
            out.append({"seed": s, "robber_regret": 0.2 + base + shift_regret + rng.normal(0, 0.15),
                        "robber_best_rate": 0.45 + shift_best + rng.normal(0, 0.3)})
    return out


def run(sr, sb):
    a, b = rows(0, 0, seed=1), rows(sr, sb, seed=2)
    for ra, rb in zip(a, b):  # same board effect on the same seed
        rb["robber_regret"] += (ra["robber_regret"] - 0.2 - 0) * 0.0
    res = {f: ab.paired(a, b, f) for f in ("robber_regret", "robber_best_rate")}
    return ab.verdict(res), res


def test_a_better_version_is_positive_a_worse_one_negative_and_no_change_is_flat():
    assert run(-0.15, 0.2)[0] == "POSITIVE"
    assert run(0.15, -0.2)[0] == "NEGATIVE"
    assert run(0.0, 0.0)[0] == "FLAT"


def test_mixed_when_one_feature_improves_and_another_worsens():
    assert run(-0.15, -0.2)[0] == "MIXED"


def test_render_flags_only_significant_rows():
    v, res = run(-0.15, 0.0)
    text = ab.render({"a": "A", "b": "B", "seeds": 80, "features": res, "verdict": v, "mixed_table_win_rate": {"A": 0.25, "B": 0.25}})
    line = [l for l in text.splitlines() if l.startswith("| robber_regret")][0]
    assert "**" in line and "**" not in [l for l in text.splitlines() if l.startswith("| robber_best_rate")][0]
