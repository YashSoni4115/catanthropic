"""Spec P1: parameterized Φ build, learning-curve subsets, truth-set split, pipeline smoke."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from catan_rl.winprob import features as F
from catan_rl.winprob.build_dataset import split_of
from catan_rl.winprob.learning_curve import subset_train_rows
from catan_rl.winprob.phi import DEFAULT_PATH, PhiModel, build

PILOT_READY = all(os.path.exists(p) for p in (DEFAULT_PATH, "runs/winprob/models/hgb_A_nobelief.pkl",
                                               "runs/winprob/eval/metrics.json", "runs/winprob/pilot/dataset.npz"))


@pytest.mark.skipif(not PILOT_READY, reason="pilot Φ artifacts missing")
def test_default_build_reproduces_pilot_phi(tmp_path):
    pilot = PhiModel.load(DEFAULT_PATH)
    assert pilot.version == "phi_v1_pilot:hgb_A_nobelief:88ddfea18f7a"
    before = open(DEFAULT_PATH, "rb").read()
    re = build(out=str(tmp_path / "phi.pkl"))  # all defaults except the output path
    assert re.version == pilot.version and re.meta == pilot.meta and re.T == pilot.T
    X = np.asarray(np.load("runs/winprob/pilot/dataset.npz")["xa"][:500])
    X = X[:, [F.names_a().index(c) for c in F.names_public()]]
    assert np.array_equal(re.predict_x(X), pilot.predict_x(X))
    assert open(DEFAULT_PATH, "rb").read() == before


def _fake_split():
    seeds = np.repeat(np.arange(310000, 310200), 3)  # ad-hoc seeds, not reserved
    return seeds, np.array([split_of(int(s)) for s in seeds])


def test_learning_curve_subset_game_level_deterministic():
    seeds, split = _fake_split()
    tr_games = np.unique(seeds[split == "train"])
    prev = set()
    for f in (0.25, 0.5, 1.0):
        a, b = subset_train_rows(seeds, split, f), subset_train_rows(seeds, split, f)
        assert np.array_equal(a, b)
        assert (split[a] == "train").all()
        games = set(seeds[a].tolist())
        # whole games only, the first k in seed order, nested across f
        assert all((seeds[split == "train"] == g).sum() == (seeds[a] == g).sum() for g in games)
        assert sorted(games) == tr_games[:len(games)].tolist() and prev <= games
        assert not games & set(seeds[split != "train"].tolist())
        prev = games
    assert prev == set(tr_games.tolist())
    # permuted row order gives the same set of rows
    p = np.random.default_rng(0).permutation(len(seeds))
    assert set(p[subset_train_rows(seeds[p], split[p], 0.5)]) == set(subset_train_rows(seeds, split, 0.5))


def test_truth_specs_only_test_split(tmp_path):
    from catan_rl.winprob.label_study import test_specs
    seeds, split = _fake_split()
    n = len(seeds)
    np.savez(tmp_path / "dataset.npz", seed=seeds, split=split, decision=np.arange(n) % 7,
             phase=np.array(["early"] * n), viewer=np.array(["RED"] * n))
    specs = test_specs(str(tmp_path))
    test_seeds = set(seeds[split == "test"].tolist())
    assert len(specs) == (split == "test").sum() and all(s.seed in test_seeds for s in specs)
    assert [s.id for s in specs] == [s.id for s in test_specs(str(tmp_path))]


def test_phi_full_pipeline_smoke(tmp_path):
    env = {**os.environ, "GAMES": "24", "SEED_BASE": "300000", "N": "2", "WORKERS": "4", "TRUTH": "6", "TRUTH_N": "4",
           "TRAIN_ONLY": "uniform,vp_only,hgb_A_nobelief", "MAX_ITER": "20", "OUT_ROOT": str(tmp_path),
           "PY": sys.executable}
    if not os.path.exists(DEFAULT_PATH):
        pytest.skip("pilot Φ missing (needed as comparison base)")
    subprocess.run(["scripts/phi_full.sh"], env=env, check=True, capture_output=True, text=True, timeout=600)
    d = np.load(tmp_path / "full" / "dataset.npz")
    t = np.load(tmp_path / "full_truth" / "truth_set.npz")
    row = {s: i for i, s in enumerate(d["state_id"])}
    assert all(d["split"][row[s]] == "test" for s in t["state_id"])
    assert set(d["seed"].tolist()) <= set(range(300000, 300024))
    lc = json.load(open(tmp_path / "full_lc" / "learning_curve.json"))
    assert list(lc["per_frac"]) == ["0.25", "0.5", "1.0"] and "truth_mae" in lc["per_frac"]["1.0"]
    cmp = json.load(open(tmp_path / "full_compare" / "compare.json"))
    assert cmp["new"].startswith("phi_v2_full:hgb_A_nobelief:") and cmp["base"].startswith("phi_v1_pilot:")
    assert len(cmp["truth_mae"]["new_minus_base"]) == 3
    # refuses to clobber an existing run
    r = subprocess.run(["scripts/phi_full.sh"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "refusing" in r.stderr
