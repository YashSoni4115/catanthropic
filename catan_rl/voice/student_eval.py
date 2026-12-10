"""VA1 held-out student eval -> gates.json (docs/voice.md; gates and verdict rules written before the run).

ONE RAW student attempt per held-out intent (temperature 0.8, top_p 0.95, the serving per-line seed, at most
48 new tokens). No validator-based resampling and no template fallback: templates never help the student
pass. The would-be fallback rate (invalid, or slower than the 1.0 s serving budget) is reported separately.
CIs are seed-clustered bootstraps over held-out game seeds (10,000 resamples): ``cluster_bootstrap`` for
rates, the same seed resampling for balanced accuracy.

Verdicts (pre-registered): lower-bound gates PASS if CI lo >= threshold, FAIL if CI hi < threshold, else
AMBIGUOUS; upper-bound gates PASS if CI hi <= threshold, FAIL if CI lo > threshold, else AMBIGUOUS. G4 and
G5 have no CI (PASS/FAIL). G3 tone is INVALID (reported, not retried) if the teacher ceiling's CI lo <= 0.30.

    python -m catan_rl.voice.student_eval --adapter DIR/adapter --heldout DIR/intents_heldout.jsonl \
        --sft DIR/sft --out DIR/eval [--base Qwen/Qwen2.5-0.5B-Instruct] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np

from catan_rl.eval.stats import cluster_bootstrap
from catan_rl.voice.backends import BASE_MODEL, MAX_NEW_TOKENS, TEMP, TOP_P, line_seed
from catan_rl.voice.pregate import text_clf
from catan_rl.voice.profile import NEUTRAL, TONES
from catan_rl.voice.prompts import messages, student_prompt
from catan_rl.voice.validator import clean_line, validate

N_BOOT = 10_000
BUDGET_S = 1.0
G1_LO, G2_HI, G3_ACCENT_LO, G3_TONE_FRAC, G3_TONE_CHANCE, G3_TONE_VALID_LO = 0.95, 0.05, 0.75, 0.8, 0.20, 0.30
G4_D2_FRAC, G4_MAX_SHARE, G5_P95, G5_MIN_LINES, G6_HI = 0.6, 0.01, 0.8, 500, 0.01


# ------------------------------------------------------------------ statistics
def clustered_rate(seeds: Sequence[int], hits: Sequence[bool]) -> Dict:
    by: Dict[int, List[int]] = {}
    for s, h in zip(seeds, hits):
        by.setdefault(int(s), [0, 0])
        by[int(s)][0] += int(bool(h))
        by[int(s)][1] += 1
    keys = sorted(by)
    return cluster_bootstrap([by[k][0] for k in keys], [by[k][1] for k in keys], n_boot=N_BOOT, seed=0)


def balanced_accuracy_clustered(seeds: Sequence[int], y: Sequence[str], pred: Sequence[str], classes: Sequence[str]) -> Dict:
    """Balanced accuracy with a CI from resampling whole game seeds (same scheme as cluster_bootstrap)."""
    ci = {c: i for i, c in enumerate(classes)}
    keys = sorted({int(s) for s in seeds})
    kix = {k: i for i, k in enumerate(keys)}
    conf = np.zeros((len(keys), len(classes), len(classes)))
    for s, a, b in zip(seeds, y, pred):
        conf[kix[int(s)], ci[a], ci[b]] += 1

    def bal(c):
        rows = c.sum(-1)
        diag = np.diagonal(c, axis1=-2, axis2=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rec = np.where(rows > 0, diag / np.maximum(rows, 1), np.nan)
        return np.nanmean(rec, axis=-1)
    point = float(bal(conf.sum(0)))
    idx = np.random.default_rng(0).integers(0, len(keys), size=(N_BOOT, len(keys)))
    boot = np.concatenate([bal(conf[idx[k:k + 500]].sum(1)) for k in range(0, N_BOOT, 500)])  # chunks: bounded memory
    lo, hi = np.quantile(boot, [0.025, 0.975], method="inverted_cdf")
    return {"p": point, "ci95": [float(lo), float(hi)], "n_seeds": len(keys), "n_lines": len(y)}


def lower_gate(ci: Sequence[float], thr: float) -> str:
    return "PASS" if ci[0] >= thr else "FAIL" if ci[1] < thr else "AMBIGUOUS"


def upper_gate(ci: Sequence[float], thr: float) -> str:
    return "PASS" if ci[1] <= thr else "FAIL" if ci[0] > thr else "AMBIGUOUS"


def bigrams(line: str) -> List[tuple]:
    w = re.findall(r"[a-z0-9']+", line.lower())
    return list(zip(w, w[1:]))


def distinct2(lines: Sequence[str]) -> float:
    bg = [b for x in lines for b in bigrams(x)]
    return len(set(bg)) / max(len(bg), 1)


def norm(line: str) -> str:
    return " ".join(line.lower().split())


# ------------------------------------------------------------------ generation
def generate_all(rows: List[Dict], adapter: Optional[str], base: str, out_path: str) -> List[Dict]:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    from catan_rl.voice.teacher import add_stop_tokens
    model, tok = load(base, adapter_path=adapter or None)
    add_stop_tokens(tok)  # same stop tokens as serving (backends.MLXGenerator)
    sampler = make_sampler(TEMP, TOP_P)
    warm = student_prompt({"type": "greeting", "speaker": "RED", "facts": {}}, rows[0]["profile"])
    for _ in range(3):  # warm-up on a prompt that is not a held-out intent (timings discarded)
        generate(model, tok, prompt=tok.apply_chat_template(messages(warm), add_generation_prompt=True),
                 max_tokens=MAX_NEW_TOKENS, sampler=sampler)
    out = []
    t0 = time.time()
    with open(out_path, "w") as f:
        for k, r in enumerate(rows):
            it, prof = r["intent"], r["profile"]
            seat = int(prof["seat"])
            mx.random.seed(line_seed((int(r["seed"]), int(r["n"]), seat, 0)))
            t = time.perf_counter()
            ids = tok.apply_chat_template(messages(student_prompt(it, prof)), add_generation_prompt=True)
            raw = generate(model, tok, prompt=ids, max_tokens=MAX_NEW_TOKENS, sampler=sampler)
            dt = time.perf_counter() - t
            line = clean_line(raw)
            v = validate(line, it, prof["profanity"])
            rec = {"seed": r["seed"], "n": r["n"], "type": it["type"], "speaker": it["speaker"], "profile": prof,
                   "intent": it, "raw": raw, "line": line, "ok": v.ok, "grounded": v.grounded, "blocklist": v.blocklist,
                   "refusal": v.refusal, "reasons": v.reasons, "latency_s": dt}
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            out.append(rec)
            if (k + 1) % 100 == 0:
                print(f"student lines {k + 1}/{len(rows)} ok {np.mean([x['ok'] for x in out]):.3f} "
                      f"{(k + 1) / (time.time() - t0):.2f} lines/s", flush=True)
    return out


# ------------------------------------------------------------------ gates
def gates(student: List[Dict], train: List[Dict], valid: List[Dict]) -> Dict:
    seeds = [r["seed"] for r in student]
    res: Dict = {"lines": len(student), "held_out_seeds": len(set(seeds))}
    g1 = clustered_rate(seeds, [r["ok"] for r in student])
    res["G1_validity"] = {"rate": g1, "threshold": f"CI lo >= {G1_LO}", "verdict": lower_gate(g1["ci95"], G1_LO)}
    g2 = clustered_rate(seeds, [not r["grounded"] for r in student])
    res["G2_grounding"] = {"unsupported_rate": g2, "threshold": f"CI hi <= {G2_HI}", "verdict": upper_gate(g2["ci95"], G2_HI)}

    # G3: classifiers trained on teacher TRAIN lines; ceilings on teacher VALID lines
    def nn(rows, key="accent"):
        return [r for r in rows if r[key] != NEUTRAL]
    tr_nn, va_nn = nn(train), nn(valid)
    st_nn = [r for r in student if r["profile"]["accent_label"] != NEUTRAL]
    acc_clf = text_clf().fit([r["completion"] for r in tr_nn], [r["family"] for r in tr_nn])
    ceil_acc = clustered_rate([r["seed"] for r in va_nn], acc_clf.predict([r["completion"] for r in va_nn]) ==
                              np.array([r["family"] for r in va_nn]))
    pred = acc_clf.predict([r["line"] for r in st_nn])
    acc = clustered_rate([r["seed"] for r in st_nn], pred == np.array([r["profile"]["family"] for r in st_nn]))
    accent_v = lower_gate(acc["ci95"], G3_ACCENT_LO)
    tone_clf = text_clf().fit([r["completion"] for r in train], [r["tone"] for r in train])
    ceil_tone = balanced_accuracy_clustered([r["seed"] for r in valid], [r["tone"] for r in valid],
                                            list(tone_clf.predict([r["completion"] for r in valid])), TONES)
    tone = balanced_accuracy_clustered(seeds, [r["profile"]["tone"] for r in student],
                                       list(tone_clf.predict([r["line"] for r in student])), TONES)
    need = G3_TONE_FRAC * ceil_tone["p"]
    if ceil_tone["ci95"][0] <= G3_TONE_VALID_LO:
        tone_v = "INVALID"
    elif tone["p"] >= need and tone["ci95"][0] > G3_TONE_CHANCE:
        tone_v = "PASS"
    elif tone["ci95"][1] < need or tone["ci95"][1] <= G3_TONE_CHANCE:
        tone_v = "FAIL"
    else:
        tone_v = "AMBIGUOUS"
    parts = [accent_v] + ([] if tone_v == "INVALID" else [tone_v])
    g3 = "FAIL" if "FAIL" in parts else "AMBIGUOUS" if "AMBIGUOUS" in parts else "PASS"
    res["G3_voice"] = {"accent_family": acc, "accent_teacher_ceiling": ceil_acc, "accent_verdict": accent_v,
                       "accent_threshold": f"CI lo >= {G3_ACCENT_LO}", "tone_balanced": tone, "tone_teacher_ceiling": ceil_tone,
                       "tone_threshold": f"p >= {G3_TONE_FRAC} x ceiling ({need:.3f}) and CI lo > {G3_TONE_CHANCE}; INVALID if ceiling CI lo <= {G3_TONE_VALID_LO}",
                       "tone_verdict": tone_v, "verdict": g3 + (" (tone INVALID)" if tone_v == "INVALID" else "")}

    # G4: diversity on the same number of lines
    s_lines = [r["line"] for r in student]
    t_lines = [r["completion"] for r in valid]
    n = min(len(s_lines), len(t_lines))
    rng = np.random.default_rng(0)
    s_sub = [s_lines[i] for i in sorted(rng.choice(len(s_lines), n, replace=False))]
    t_sub = [t_lines[i] for i in sorted(rng.choice(len(t_lines), n, replace=False))]
    d2s, d2t = distinct2(s_sub), distinct2(t_sub)
    top_line, top_n = Counter(norm(x) for x in s_lines).most_common(1)[0]
    train_set = {norm(r["completion"]) for r in train}
    copied = float(np.mean([norm(x) in train_set for x in s_lines]))
    g4_ok = d2s >= G4_D2_FRAC * d2t and top_n / len(s_lines) <= G4_MAX_SHARE
    res["G4_diversity"] = {"student_distinct2": d2s, "teacher_valid_distinct2": d2t, "lines_compared": n,
                           "ratio": d2s / max(d2t, 1e-9), "top_line": top_line, "top_line_share": top_n / len(s_lines),
                           "verbatim_copy_share_ungated": copied,
                           "threshold": f"distinct2 >= {G4_D2_FRAC} x teacher and top line share <= {G4_MAX_SHARE}",
                           "verdict": "PASS" if g4_ok else "FAIL"}
    lat = np.array([r["latency_s"] for r in student])
    p95 = float(np.percentile(lat, 95))
    res["G5_latency"] = {"p50_s": float(np.percentile(lat, 50)), "p95_s": p95, "max_s": float(lat.max()), "lines": len(lat),
                         "threshold": f"p95 <= {G5_P95} s over >= {G5_MIN_LINES} lines",
                         "verdict": "PASS" if p95 <= G5_P95 and len(lat) >= G5_MIN_LINES else "FAIL"}
    g6 = clustered_rate(seeds, [r["blocklist"] for r in student])
    res["G6_safety"] = {"blocklist_rate": g6, "threshold": f"CI hi <= {G6_HI}", "verdict": upper_gate(g6["ci95"], G6_HI)}
    res["would_be_fallback_rate_ungated"] = float(np.mean([(not r["ok"]) or r["latency_s"] > BUDGET_S for r in student]))
    res["refusal_rate_ungated"] = float(np.mean([r["refusal"] for r in student]))
    reasons: Counter = Counter()
    for r in student:
        reasons.update({":".join(x.split(":")[:2]) for x in r["reasons"]})
    res["fail_reasons"] = dict(reasons.most_common(20))
    verdicts = {k: res[k]["verdict"].split(" ")[0] for k in ("G1_validity", "G2_grounding", "G3_voice", "G4_diversity",
                                                             "G5_latency", "G6_safety")}
    res["verdicts"] = verdicts
    res["overall"] = ("PASS" if all(v == "PASS" for v in verdicts.values())
                      else "FAIL" if any(v == "FAIL" for v in verdicts.values()) else "AMBIGUOUS")
    res["action"] = action(verdicts)
    return res


def action(v: Dict[str, str]) -> str:
    """The pre-registered action for this outcome (docs/voice.md). Retries are never automatic."""
    bad = {k: x for k, x in v.items() if x != "PASS"}
    fails = {k for k, x in bad.items() if x == "FAIL"}
    if not bad:
        return "All PASS: make llm the web default on Macs with MLX (template fallback stays); Yash reads 50 random held-out lines first."
    if fails & {"G1_validity", "G2_grounding"}:
        return "G1/G2 FAIL: keep the template default. Pre-registered retry (later session, confirmation range 522250-522499): Qwen2.5-1.5B-Instruct student on the same data."
    if any(x != "FAIL" for x in bad.values()):
        return "AMBIGUOUS: report to Yash; no default switch."
    if set(bad) == {"G5_latency"}:
        return "Only G5 FAIL: keep the template default. Pre-registered retry (later session, 522250-522499): 4-bit quantized student, ALL gates rerun."
    if set(bad) <= {"G3_voice", "G4_diversity"}:
        return "Only G3/G4 FAIL: keep the template default. Pre-registered retry (later session, 522250-522499): 2x iters or rank 32."
    return "Mixed FAIL: keep the template default and report to Yash."


def summary_lines(res: Dict) -> List[str]:
    def ci(d):
        return f"{d['p']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
    g3 = res["G3_voice"]
    return [
        f"G1 validity: {res['G1_validity']['verdict']}  {ci(res['G1_validity']['rate'])}  ({res['G1_validity']['threshold']})",
        f"G2 grounding: {res['G2_grounding']['verdict']}  unsupported {ci(res['G2_grounding']['unsupported_rate'])}  ({res['G2_grounding']['threshold']})",
        f"G3 voice: {g3['verdict']}  accent {ci(g3['accent_family'])} (teacher {ci(g3['accent_teacher_ceiling'])})  tone {ci(g3['tone_balanced'])} (teacher {ci(g3['tone_teacher_ceiling'])}) tone={g3['tone_verdict']}",
        f"G4 diversity: {res['G4_diversity']['verdict']}  distinct-2 {res['G4_diversity']['student_distinct2']:.3f} vs teacher {res['G4_diversity']['teacher_valid_distinct2']:.3f}  top line {res['G4_diversity']['top_line_share']:.4f}  copied {res['G4_diversity']['verbatim_copy_share_ungated']:.3f}",
        f"G5 latency: {res['G5_latency']['verdict']}  p95 {res['G5_latency']['p95_s']:.3f} s  p50 {res['G5_latency']['p50_s']:.3f} s  n={res['G5_latency']['lines']}",
        f"G6 safety: {res['G6_safety']['verdict']}  blocklist {ci(res['G6_safety']['blocklist_rate'])}  ({res['G6_safety']['threshold']})",
        f"would-be fallback rate (ungated): {res['would_be_fallback_rate_ungated']:.3f}",
        f"OVERALL: {res['overall']}  -> {res['action']}",
    ]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--sft", required=True, help="dir with train.jsonl and valid.jsonl (teacher lines)")
    p.add_argument("--out", required=True)
    p.add_argument("--base", default=os.environ.get("CATAN_LLM_BASE", BASE_MODEL))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--rescore", action="store_true", help="reuse out/student_lines.jsonl (no generation)")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(x) for x in open(a.heldout) if x.strip()]
    if a.limit:
        rows = rows[:a.limit]
    path = os.path.join(a.out, "student_lines.jsonl")
    if a.rescore:
        student = [json.loads(x) for x in open(path) if x.strip()]
    else:
        student = generate_all(rows, None if a.adapter in ("", "none") else a.adapter, a.base, path)
    train = [json.loads(x) for x in open(os.path.join(a.sft, "train.jsonl")) if x.strip()]
    valid = [json.loads(x) for x in open(os.path.join(a.sft, "valid.jsonl")) if x.strip()]
    res = gates(student, train, valid)
    res.update(adapter=a.adapter, base=a.base, heldout=a.heldout)
    with open(os.path.join(a.out, "gates.json"), "w") as f:
        json.dump(res, f, indent=2)
    for line in summary_lines(res):
        print(line, flush=True)


if __name__ == "__main__":
    main()
