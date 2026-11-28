"""Specs S1 (train --phi) and P2 (phi_full.sh POLICY/TRUTH_POLICY overrides)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from catan_rl.rl.net import ActorCritic
from catan_rl.winprob.phi import DEFAULT_PATH, PhiModel

V2 = "runs/winprob/phi/phi_v2_full.pkl"


def _args(out, *extra):
    return ["--out", out, "--games-per-update", "2", "--workers", "1", "--minibatch", "64", "--epochs", "1",
            "--eval-every", "0", "--shaping", "on", "--value-warmup", "0", *extra]


@pytest.mark.skipif(not os.path.exists(DEFAULT_PATH), reason="pilot Φ missing")
def test_phi_default_config_unchanged(tmp_path):
    from catan_rl.rl.train import main, parse
    assert parse(["--out", "x"]).phi is None
    main(_args(str(tmp_path), "--updates", "0"))
    cfg = json.load(open(tmp_path / "config.json"))
    assert "phi" not in cfg and "phi_path" not in cfg
    assert cfg["phi_version"] == PhiModel.load(DEFAULT_PATH).version
    assert "phi_path" not in ActorCritic.load(str(tmp_path / "ckpt_0000.pt")).meta


@pytest.mark.skipif(not os.path.exists(V2), reason="Φ v2 missing (git-ignored)")
def test_phi_v2_smoke_records_version(tmp_path):
    from catan_rl.rl.train import main
    v2 = PhiModel.load(V2).version
    assert v2 != PhiModel.load(DEFAULT_PATH).version
    main(_args(str(tmp_path), "--updates", "1", "--phi", V2))
    cfg = json.load(open(tmp_path / "config.json"))
    assert cfg["phi_version"] == v2 and cfg["phi_path"] == V2 and cfg["phi"] == V2
    for ck in ("ckpt_0000.pt", "final.pt"):
        m = ActorCritic.load(str(tmp_path / ck)).meta
        assert m["phi_version"] == v2 and m["phi_path"] == V2


@pytest.mark.skipif(not os.path.exists(V2), reason="Φ v2 missing (git-ignored)")
def test_worker_rejects_mismatched_phi_version():
    from catan_rl.rl.rollout import play_game
    job = {"dims": (1, 1, None), "shaping": True, "phi_path": V2,
           "phi_version": PhiModel.load(DEFAULT_PATH).version}  # pilot version, v2 file
    with pytest.raises(AssertionError, match="changed mid-run"):
        play_game(job)


def test_phi_full_vf_policy_smoke(tmp_path):
    if not os.path.exists(DEFAULT_PATH):
        pytest.skip("pilot Φ missing (needed as comparison base)")
    env = {**os.environ, "GAMES": "12", "SEED_BASE": "300100", "N": "2", "WORKERS": "4", "TRUTH": "3",
           "TRUTH_N": "2", "POLICY": "value_function", "TRUTH_POLICY": "value_function", "TAG": "p2_smoke",
           "TRAIN_ONLY": "uniform,vp_only,hgb_A_nobelief", "MAX_ITER": "20", "OUT_ROOT": str(tmp_path),
           "PY": sys.executable}
    subprocess.run(["scripts/phi_full.sh"], env=env, check=True, capture_output=True, text=True, timeout=900)
    d = np.load(tmp_path / "full" / "dataset.npz")
    assert set(d["seed"].tolist()) <= set(range(300100, 300112))
    t = np.load(tmp_path / "full_truth" / "truth_set.npz")
    assert str(t["policy"]) == "value_function" and int(t["n"]) == 2
    m = json.load(open(tmp_path / "full_eval" / "metrics.json"))
    from catan_rl.winprob.eval import load_data, load_truth  # SE must use truth N=2, not hardcoded 200
    dd = load_data(str(tmp_path / "full"))
    _, pt, _, _ = load_truth(str(tmp_path / "full_truth"), dd, np.where(dd["split"] == "test")[0])
    assert m["truth_reference"]["truth_label_se_rms"] == pytest.approx(float(np.sqrt((pt * (1 - pt) / 2).mean())))
    assert PhiModel.load(str(tmp_path / "phi" / "phi_p2_smoke.pkl")).version.startswith("phi_p2_smoke:")
