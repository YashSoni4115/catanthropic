"""VA1 teacher data pre-gate (docs/voice.md), on 200 teacher lines from >= 50 games (<= 4 per game, both
accent families present):
  * validator pass rate >= 0.85, refusals <= 0.05;
  * accent-family accuracy >= 0.75 on non-neutral lines: TF-IDF char 2-5 grams + logistic regression,
    5-fold cross-validation GROUPED BY GAME SEED (lines of one game share personas).

    python -m catan_rl.voice.pregate --lines DIR/pregate_lines.jsonl --out DIR/pregate.json
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np

from catan_rl.voice.profile import NEUTRAL

PASS_MIN, REFUSAL_MAX, ACCENT_MIN = 0.85, 0.05, 0.75


def text_clf(C: float = 4.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, sublinear_tf=True),
                         LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def grouped_cv_accuracy(texts: List[str], labels: List[str], groups: List[int], folds: int = 5) -> float:
    from sklearn.model_selection import GroupKFold
    y = np.array(labels)
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=folds).split(texts, y, groups):
        clf = text_clf().fit([texts[i] for i in tr], y[tr])
        pred[te] = clf.predict([texts[i] for i in te])
    return float(np.mean(pred == y))


def evaluate(rows: List[Dict]) -> Dict:
    n = len(rows)
    games = sorted({r["seed"] for r in rows})
    per_game = max(sum(1 for r in rows if r["seed"] == g) for g in games)
    fams = sorted({r["profile"]["family"] for r in rows if r["profile"]["accent_label"] != NEUTRAL})
    ok = float(np.mean([r["ok"] for r in rows]))
    refusal = float(np.mean([r["refusal"] for r in rows]))
    nn = [r for r in rows if r["profile"]["accent_label"] != NEUTRAL and r["line"]]
    acc = grouped_cv_accuracy([r["line"] for r in nn], [r["profile"]["family"] for r in nn], [r["seed"] for r in nn])
    nn_ok = [r for r in nn if r["ok"]]
    acc_ok = (grouped_cv_accuracy([r["line"] for r in nn_ok], [r["profile"]["family"] for r in nn_ok],
                                  [r["seed"] for r in nn_ok]) if len({r["seed"] for r in nn_ok}) >= 5 else None)
    design_ok = n >= 200 and len(games) >= 50 and per_game <= 4 and fams == ["UK", "US"]
    gates = {"pass_rate": ok >= PASS_MIN, "refusals": refusal <= REFUSAL_MAX, "accent_family": acc >= ACCENT_MIN}
    # informational, not gated: what the data-only trim did (teacher --trim rows keep the untrimmed verdict)
    trim_info = {"trimmed_share": float(np.mean(["untrimmed" in r for r in rows])),
                 "pass_rate_without_trim": float(np.mean([r.get("untrimmed_ok", r["ok"]) for r in rows])),
                 "refusal_rate_without_trim": float(np.mean([r.get("untrimmed_refusal", r["refusal"]) for r in rows])),
                 "policy_only_in_trimmed_tail": int(sum(
                     1 for r in rows if "untrimmed" in r and any(x.startswith("policy:") for x in r["untrimmed_reasons"])
                     and not any(x.startswith("policy:") for x in r["reasons"])))}
    reasons: Dict[str, int] = {}
    for r in rows:
        for x in r["reasons"]:
            k = x.split(":")[0] + ":" + x.split(":")[1] if x.count(":") else x
            reasons[k] = reasons.get(k, 0) + 1
    return {"lines": n, "games": len(games), "max_lines_per_game": per_game, "families": fams, "design_ok": design_ok,
            "pass_rate": ok, "refusal_rate": refusal, "accent_family_cv5_grouped": acc,
            "accent_family_cv5_grouped_ok_lines": acc_ok, "non_neutral_lines": len(nn),
            "gates": gates, "PASS": design_ok and all(gates.values()), "trim_info_ungated": trim_info,
            "fail_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--lines", required=True)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    rows = [json.loads(x) for x in open(a.lines) if x.strip()]
    res = evaluate(rows)
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
