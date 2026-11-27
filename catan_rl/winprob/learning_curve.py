"""Learning curve: retrain one model family on the first fraction f of TRAIN games (game-level, seed order).

    python -m catan_rl.winprob.learning_curve --data runs/winprob/full --truth runs/winprob/full_truth \
        --out runs/winprob/full_lc [--model hgb_A_nobelief] [--fracs 0.25,0.5,1.0]

Val and test are fixed. Temperature is refit on val per f. Reports test CE, calibrated ECE (viewer) and
truth MAE per f with game-clustered CIs, plus paired test-CE differences between consecutive f.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from catan_rl.winprob.calibrate import apply_temperature, fit_temperature
from catan_rl.winprob.eval import cluster_mean_ci, cluster_stat_ci, ece, load_truth
from catan_rl.winprob.train import HGB, MLP, feature_sets, load_data, matrix, soft_ce


def subset_train_rows(seeds: np.ndarray, split: np.ndarray, frac: float) -> np.ndarray:
    """Row indices of the first ceil(frac * n_train_games) train games, games sorted by seed."""
    games = np.unique(seeds[split == "train"])  # sorted
    k = max(1, int(np.ceil(frac * len(games) - 1e-9)))
    keep = set(games[:k].tolist())
    return np.array([i for i in np.where(split == "train")[0] if int(seeds[i]) in keep], dtype=np.int64)


def model_class(name: str):
    kind, fs = name.split("_", 1)
    cls = {"hgb": HGB, "mlp": MLP}[kind]
    return cls, feature_sets()[fs]


def run(data: str, truth: str | None, model: str = "hgb_A_nobelief", fracs=(0.25, 0.5, 1.0), max_iter: int = 1000) -> dict:
    d = load_data(data)
    va, te = (np.where(d["split"] == s)[0] for s in ("val", "test"))
    cls, cols = model_class(model)
    sub = lambda idx: {k: v[idx] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == len(d["Q"])}
    Dv, Dt = sub(va), sub(te)
    Xv, Xt = matrix(Dv, cols), matrix(Dt, cols)
    g = Dt["seed"]
    tr_truth = load_truth(truth, d, te) if truth else None
    out = {"model": model, "fracs": list(fracs), "per_frac": {}, "consecutive_test_ce_diff": {}}
    ce_by_f = {}
    for f in fracs:
        tr = subset_train_rows(d["seed"], d["split"], f)
        t = time.perf_counter()
        kw = {"max_iter": max_iter} if cls is HGB else {}
        m = cls(cols).fit(matrix(sub(tr), cols), d["Q"][tr], Xv, Dv["Q"], **kw)
        Pv, Pt = m._predict(Xv), m._predict(Xt)
        T = fit_temperature(Pv, Dv["Q"])
        Pc = apply_temperature(Pt, T)
        ce = soft_ce(Pc, Dt["Q"])
        ce_by_f[f] = ce
        r = {"train_games": int(len(set(d["seed"][tr].tolist()))), "train_states": int(len(tr)), "T": T,
             "best": getattr(m, "best_iter", getattr(m, "best_epoch", None)), "seconds": time.perf_counter() - t,
             "test_ce_raw": cluster_mean_ci(soft_ce(Pt, Dt["Q"]), g), "test_ce": cluster_mean_ci(ce, g),
             "ece_viewer": cluster_stat_ci(lambda i: ece(Pc[i, 0], Dt["Q"][i, 0]), g)}
        if tr_truth is not None:
            ri, pt, tg, _ = tr_truth
            r["truth_mae"] = cluster_mean_ci(np.abs(Pc[ri, 0] - pt), tg)
        out["per_frac"][str(f)] = r
        print(model, f, {k: r[k] for k in ("train_games", "test_ce", "ece_viewer")}, flush=True)
    for a, b in zip(fracs, fracs[1:]):
        out["consecutive_test_ce_diff"][f"{b} - {a}"] = cluster_mean_ci(ce_by_f[b] - ce_by_f[a], g)
    out["data"] = {"test_states": int(len(te)), "test_games": int(len(set(g.tolist()))), "val_states": int(len(va))}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--truth", default=None, help="dir with truth_set.npz (test-split states)")
    p.add_argument("--model", default="hgb_A_nobelief")
    p.add_argument("--fracs", default="0.25,0.5,1.0")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = run(a.data, a.truth, a.model, tuple(float(x) for x in a.fracs.split(",")), a.max_iter)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "learning_curve.json"), "w"), indent=2)
    return res


if __name__ == "__main__":
    from catan_rl.winprob.learning_curve import main as _main
    _main()
