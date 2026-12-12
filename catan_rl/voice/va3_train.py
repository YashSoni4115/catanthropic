"""VA3 overnight after the teacher (docs/voice.md, Spec VA3): SFT data with the v3 student prompt (the recent chat
included), the held-out student eval (G1-G6, one raw attempt per intent as in VA1) and Yash's blind preference file
(G7). Gates and verdict rules are the spec's, written before any VA3 run.

    python -m catan_rl.voice.va3_train sft --lines DIR/teacher_lines.jsonl --out DIR/sft [--seed-base 523000]
    python -m catan_rl.voice.va3_train eval --adapter DIR/adapter_best --heldout DIR/intents_heldout.jsonl \\
        --teacher DIR/teacher_lines.jsonl --out DIR/eval [--games 50 --game-seed-base 524000]
    python -m catan_rl.voice.va3_train g7 --student DIR/eval/student_lines.jsonl --out DIR/eval/g7 [--pairs 30]

Eval: one raw student attempt per held-out intent (serving sampler and per-line seed, no validator resampling, no
template fallback). CIs are seed-clustered bootstraps over held-out game seeds. G1 validity CI lo >= 0.95; G2
unsupported CI hi <= 0.05; G3 regional words CI hi <= 0.12, swearing CI hi <= 0.05, no tone tags; G4 the student
served through the director (no-repeat rule) in 50 held-out games: 0 repeats and distinct-2 >= 0.8 x the teacher's
(kept lines, same number of lines, regional words left out); G5 raw generation p95 <= 0.8 s; G6 blocklist CI hi <= 0.01. Lower-bound gates PASS if
CI lo >= the threshold, FAIL if CI hi < it, else AMBIGUOUS; upper-bound gates the mirror image. G7 (30 pairs, Yash
prefers the student in >= 18) is judged later from the file written here; its student lines carry the same serve-time
regional-word draw as serving (`templates.with_marker`), like the template lines they are paired with.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from typing import Dict, List, Optional

import numpy as np

from catan_rl.voice.backends import MAX_NEW_TOKENS, TEMP, TOP_P, TemplateBackend, line_seed
from catan_rl.voice.director import sentences
from catan_rl.voice.intents import Intent
from catan_rl.voice.profile import VoiceProfile
from catan_rl.voice.prompts import messages, student_prompt_v3
from catan_rl.voice.student_eval import clustered_rate, distinct2, lower_gate, upper_gate
from catan_rl.voice.teacher import read_jsonl
from catan_rl.voice.template_pools import MARKER_WORDS
from catan_rl.voice.validator import clean_line, persona_leak, swear_level, validate
from catan_rl.voice.templates import with_marker, with_swear
from catan_rl.voice.va3 import _situation, has_marker, tone_tag  # noqa: F401 (tone_tag: the G3 check)

G1_LO, G2_HI, G3_MARKER_HI, G3_SWEAR_HI, G4_D2_FRAC, G5_P95, G6_HI = 0.95, 0.05, 0.12, 0.05, 0.8, 0.8, 0.01
BUDGET_S = 1.0  # serving budget (CATAN_VOICE_BUDGET): slower lines would fall back
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_val_losses(log: str) -> Dict[int, float]:
    """Validation losses by iteration from an mlx_lm training log: 0.32's table rows ("  200    val 1.977    20.87s",
    wrapped in ANSI colours) and the older "Iter 200: Val loss 1.977"."""
    text = _ANSI.sub("", log)
    out = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^\s*(\d+)\s+val\s+([0-9.]+)", text, re.M)}
    out.update({int(m.group(1)): float(m.group(2)) for m in re.finditer(r"Iter (\d+): Val loss ([0-9.]+)", text)})
    return out


def pick_adapter(log_path: str, src: str, dst: str, iters: int, smoke: bool = False) -> Dict:
    """The saved checkpoint with the lowest validation loss (a tie goes to the later one), copied to ``dst`` and
    tagged for prompt v3. No validation loss in the log: an error (a smoke takes the final adapter)."""
    import shutil
    vals = parse_val_losses(open(log_path).read())

    def ckpt(i):
        p = os.path.join(src, f"{i:07d}_adapters.safetensors")
        return p if os.path.exists(p) else (os.path.join(src, "adapters.safetensors") if i == iters else None)
    cands = {i: v for i, v in vals.items() if ckpt(i)}
    if not cands:
        if not smoke:
            raise SystemExit(f"no validation loss for a saved checkpoint in {log_path}: refusing to pick an adapter blind")
        cands = {iters: float("nan")}
    best = min(cands, key=lambda i: (cands[i], -i))
    os.makedirs(dst, exist_ok=True)
    shutil.copy(ckpt(best), os.path.join(dst, "adapters.safetensors"))
    shutil.copy(os.path.join(src, "adapter_config.json"), os.path.join(dst, "adapter_config.json"))
    with open(os.path.join(dst, "voice_prompt.json"), "w") as f:
        json.dump({"prompt": "v3"}, f)
    sel = {"val_loss": vals, "chosen_iter": best, "chosen_val_loss": cands[best]}
    with open(os.path.join(dst, "selection.json"), "w") as f:
        json.dump(sel, f, indent=2)
    return sel


def _unmarked(text: str) -> str:
    """A served line without its regional word, for distinct-2 against teacher lines (which have none)."""
    return " ".join(w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in MARKER_WORDS)


# ------------------------------------------------------------------------------------------- SFT data
def is_valid_seed(seed: int, seed_base: int) -> bool:
    return (int(seed) - seed_base) % 10 == 9


def sft_data(lines: List[Dict], out_dir: str, seed_base: int = 523000) -> Dict:
    """Kept teacher lines -> mlx_lm prompt/completion rows (v3 student prompt), split 90/10 by game seed."""
    os.makedirs(out_dir, exist_ok=True)
    counts, types, seen, dup = {"train": 0, "valid": 0}, {}, set(), 0
    with open(os.path.join(out_dir, "train.jsonl"), "w") as ft, open(os.path.join(out_dir, "valid.jsonl"), "w") as fv:
        for r in lines:
            if not r.get("kept"):
                continue
            key = (r["seed"], r["n"], r["intent"]["speaker"], r["intent"]["type"], r["line"])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            split = "valid" if is_valid_seed(r["seed"], seed_base) else "train"
            row = {"prompt": student_prompt_v3(r["intent"], r["profile"], r.get("chat")), "completion": r["line"],
                   "seed": r["seed"], "type": r["intent"]["type"], "tone": r["profile"]["tone"]}
            (fv if split == "valid" else ft).write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[split] += 1
            types[row["type"]] = types.get(row["type"], 0) + 1
    st = {"lines_in": len(lines), "kept_in": sum(1 for r in lines if r.get("kept")), "duplicates_dropped": dup, **counts,
          "types": dict(sorted(types.items())), "seed_base": seed_base, "prompt": "v3"}
    with open(os.path.join(out_dir, "sft_stats.json"), "w") as f:
        json.dump(st, f, indent=2)
    return st


# ------------------------------------------------------------------------------------------- held-out eval
def generate_all(rows: List[Dict], adapter: Optional[str], base: str, out_path: str) -> List[Dict]:
    """One raw student attempt per held-out intent (serving sampler, per-line seed), timed."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    from catan_rl.voice.teacher import add_stop_tokens
    model, tok = load(base, adapter_path=adapter or None)
    add_stop_tokens(tok)
    sampler = make_sampler(TEMP, TOP_P)
    warm = student_prompt_v3({"type": "greeting", "speaker": "RED", "listener": "BLUE", "facts": {}}, rows[0]["profile"])
    for _ in range(3):  # warm-up on a prompt that is not a held-out intent (timings discarded)
        generate(model, tok, prompt=tok.apply_chat_template(messages(warm), add_generation_prompt=True),
                 max_tokens=MAX_NEW_TOKENS, sampler=sampler)
    out = []
    t0 = time.time()
    with open(out_path, "w") as f:
        for k, r in enumerate(rows):
            it, prof = r["intent"], r["profile"]
            mx.random.seed(line_seed((int(r["seed"]), int(r["n"]), int(prof["seat"]), 0)))
            t = time.perf_counter()
            ids = tok.apply_chat_template(messages(student_prompt_v3(it, prof, r.get("chat"))), add_generation_prompt=True)
            raw = generate(model, tok, prompt=ids, max_tokens=MAX_NEW_TOKENS, sampler=sampler)
            dt = time.perf_counter() - t
            line = clean_line(raw)
            v = validate(line, it, prof["profanity"])
            rec = {"seed": r["seed"], "n": r["n"], "uid": r.get("uid"), "type": it["type"], "intent": it, "profile": prof,
                   "chat": r.get("chat"), "raw": raw, "line": line, "ok": v.ok, "grounded": v.grounded,
                   "blocklist": v.blocklist, "refusal": v.refusal, "reasons": v.reasons, "latency_s": dt}
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            out.append(rec)
            if (k + 1) % 100 == 0:
                print(f"student lines {k + 1}/{len(rows)} ok {np.mean([x['ok'] for x in out]):.3f} "
                      f"{(k + 1) / (time.time() - t0):.2f} lines/s", flush=True)
    return out


def served_games(adapter: str, base: str, seeds: List[int]) -> List[List[Dict]]:
    """The student served through the VA2 director (no-repeat rule, template fallback as in a real game) in
    held-out games with the VA1 human script; each game's bot lines."""
    from catan_rl.voice.backends import LLMBackend
    from catan_rl.voice.gen_intents import autoplay_human
    from catan_rl.web.session import GameSession
    be = LLMBackend(adapter, base, budget_s=BUDGET_S)
    games = []
    for seed in seeds:
        rng = random.Random(seed)
        s = GameSession(f"va3g4{seed}", seed, seed % 4, ["L2"] * 3, voice_backend=be, replier=None)
        offered: set = set()
        k = 0
        while s.awaiting() != "over" and k < 6000:
            s.step_ai() if s.awaiting() == "ai" else autoplay_human(s, rng, offered)
            k += 1
        games.append([x for x in s.voice.chat if x["kind"] == "bot"])
        print(f"G4 game {seed}: {len(games[-1])} bot lines, {sum(x.get('src') == 'llm' for x in games[-1])} from the student",
              flush=True)
    return games


def repeats(bot: List[Dict]) -> int:
    norm = [" / ".join(sentences(x["text"])) for x in bot]
    sents = [z for x in bot for z in sentences(x["text"])]
    return (len(norm) - len(set(norm))) + (len(sents) - len(set(sents)))


def gates(student: List[Dict], teacher_kept: List[str], games: List[List[Dict]]) -> Dict:
    seeds = [r["seed"] for r in student]
    res: Dict = {"lines": len(student), "held_out_seeds": len(set(seeds))}
    g1 = clustered_rate(seeds, [r["ok"] for r in student])
    res["G1_validity"] = {"rate": g1, "threshold": f"CI lo >= {G1_LO}", "verdict": lower_gate(g1["ci95"], G1_LO)}
    g2 = clustered_rate(seeds, [not r["grounded"] for r in student])
    res["G2_grounding"] = {"unsupported_rate": g2, "threshold": f"CI hi <= {G2_HI}", "verdict": upper_gate(g2["ci95"], G2_HI)}
    mk = clustered_rate(seeds, [has_marker(r["line"]) for r in student])
    sw = clustered_rate(seeds, [swear_level(r["line"]) >= 1 for r in student])
    tags = [r["line"] for r in student if tone_tag(r["line"])]
    v3 = [upper_gate(mk["ci95"], G3_MARKER_HI), upper_gate(sw["ci95"], G3_SWEAR_HI), "PASS" if not tags else "FAIL"]
    res["G3_style"] = {"marker_rate": mk, "swear_rate": sw, "strong_rate": float(np.mean([swear_level(r["line"]) == 2
                                                                                           for r in student])),
                       "tone_tag_lines": tags[:20], "tone_tags": len(tags),
                       "threshold": f"markers CI hi <= {G3_MARKER_HI}, swears CI hi <= {G3_SWEAR_HI}, 0 tone tags",
                       "verdict": "FAIL" if "FAIL" in v3 else "AMBIGUOUS" if "AMBIGUOUS" in v3 else "PASS"}
    served = [_unmarked(x["text"]) for g in games for x in g if x.get("src") == "llm"]  # regional words left out
    rep = sum(repeats(g) for g in games)
    sample = random.Random(0).sample(teacher_kept, min(len(served), len(teacher_kept))) if served else []
    d_st, d_te = distinct2(served), distinct2(sample)
    res["G4_variety"] = {"games": len(games), "repeats": rep, "student_lines_served": len(served),
                         "lines_served_from_templates": sum(1 for g in games for x in g if x.get("src") != "llm"),
                         "distinct2_student": d_st, "distinct2_teacher_same_size": d_te,
                         "threshold": f"0 repeats and distinct-2 >= {G4_D2_FRAC} x the teacher's",
                         "verdict": "PASS" if served and rep == 0 and d_st >= G4_D2_FRAC * d_te else "FAIL"}
    lat = np.array([r["latency_s"] for r in student])
    p95 = float(np.percentile(lat, 95)) if len(lat) else float("inf")
    res["G5_latency"] = {"p95_s": p95, "p50_s": float(np.percentile(lat, 50)) if len(lat) else None,
                         "threshold": f"p95 <= {G5_P95} s", "verdict": "PASS" if p95 <= G5_P95 else "FAIL"}
    g6 = clustered_rate(seeds, [r["blocklist"] for r in student])
    res["G6_safety"] = {"blocklist_rate": g6, "threshold": f"CI hi <= {G6_HI}", "verdict": upper_gate(g6["ci95"], G6_HI)}
    res["would_be_fallback_rate_ungated"] = float(np.mean([r["latency_s"] > BUDGET_S or as_served(r) is None
                                                           for r in student]))  # served as template lines
    res["persona_leak_rate_ungated"] = float(np.mean([persona_leak(r["line"], r["profile"]["tone"], r["profile"]["profanity"])
                                                      for r in student]))
    verdicts = [res[k]["verdict"] for k in ("G1_validity", "G2_grounding", "G3_style", "G4_variety", "G5_latency",
                                            "G6_safety")]
    res["G1_G6"] = "PASS" if all(v == "PASS" for v in verdicts) else "FAIL" if "FAIL" in verdicts else "AMBIGUOUS"
    return res


def _intent(r: Dict) -> Intent:
    return Intent(**{k: r["intent"].get(k) for k in ("type", "speaker", "listener", "addressee", "facts", "priority",
                                                     "message")})


def as_served(r: Dict) -> Optional[str]:
    """A raw student line as v3 serving shows it (backends.LLMBackend): the persona check on the model's own words,
    the template code's swearing and regional word, then the validator; None where serving falls back to a template
    line."""
    prof = VoiceProfile.from_dict(r["profile"])
    if persona_leak(r["line"], prof.tone, prof.profanity):
        return None
    ints = (int(r["seed"]), int(r["n"]), int(prof.seat), 0)
    st = with_marker(with_swear(r["line"], _intent(r), prof, ints), prof, ints)
    return st if validate(st, r["intent"], prof.profanity).ok else None


# ------------------------------------------------------------------------------------------- G7 file
def g7_file(student: List[Dict], out_dir: str, pairs: int = 30, seed: int = 524249) -> Dict:
    """Yash's blind preference file: ``pairs`` held-out intents where the student's raw line is valid (an invalid
    line is never served), the VA2 template line for the same intent and profile on the other side, at most one per
    intent type while types last, sides and order shuffled; the key in a separate file."""
    rng = random.Random(seed)
    tb = TemplateBackend()
    cands = [r for r in student if r["ok"]]
    rng.shuffle(cands)

    def served_pair(r):
        """(student line as served, template line) for the same intent, profile and line seed, or None."""
        prof = VoiceProfile.from_dict(r["profile"])
        t = tb.realize(_intent(r), prof, (int(r["seed"]), int(r["n"]), int(prof.seat), 0))
        st = as_served(r)
        return None if t is None or st is None else (st, t.text)  # never a line serving would not show

    pick: List[tuple] = []
    for first_pass in (True, False):  # one per intent type first, then the rest in the same shuffled order
        types = {r["type"] for r, _ in pick}
        for r in cands:
            if len(pick) == pairs:
                break
            if any(r is q for q, _ in pick) or (first_pass and r["type"] in types):
                continue
            pair = served_pair(r)
            if pair is not None:
                pick.append((r, pair))
                types.add(r["type"])
    items = []
    for r, (st, t) in pick:
        student_first = rng.random() < 0.5
        items.append({"uid": r.get("uid"), "seed": r["seed"], "n": r["n"], "situation": _situation(r),
                      "lines": [st, t] if student_first else [t, st], "student": 1 if student_first else 2})
    rng.shuffle(items)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "g7_pairs.md"), "w") as f:
        f.write(f"# VA3 G7 blind preference: {len(items)} pairs\n\nFor each pair, which line would you rather hear at "
                "the table? Answer 1 or 2.\n")
        for k, it in enumerate(items, 1):
            f.write(f"\n## {k}\n{it['situation']}\n\n1. {it['lines'][0]}\n2. {it['lines'][1]}\n")
    with open(os.path.join(out_dir, "g7_key.json"), "w") as f:
        json.dump({"seed": seed, "pass_if_student_preferred_at_least": 18,
                   "pairs": [{"pair": k, "uid": it["uid"], "seed": it["seed"], "n": it["n"], "student_line": it["student"]}
                             for k, it in enumerate(items, 1)]}, f, indent=2)
    return {"pairs": len(items), "types": len({r["type"] for r, _ in pick})}


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sft")
    a.add_argument("--lines", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seed-base", type=int, default=523000)
    a = sub.add_parser("eval")
    a.add_argument("--adapter", required=True)
    a.add_argument("--heldout", required=True)
    a.add_argument("--teacher", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    a.add_argument("--games", type=int, default=50)
    a.add_argument("--game-seed-base", type=int, default=524000)
    a.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("pick")
    a.add_argument("--log", required=True)
    a.add_argument("--src", required=True)
    a.add_argument("--dst", required=True)
    a.add_argument("--iters", type=int, required=True)
    a.add_argument("--smoke", action="store_true")
    a = sub.add_parser("g7")
    a.add_argument("--student", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--pairs", type=int, default=30)
    x = p.parse_args(argv)
    if x.cmd == "sft":
        res = sft_data(read_jsonl(x.lines), x.out, x.seed_base)
    elif x.cmd == "eval":
        os.makedirs(x.out, exist_ok=True)
        rows = read_jsonl(x.heldout, x.limit or None)
        student = generate_all(rows, x.adapter, x.base, os.path.join(x.out, "student_lines.jsonl"))
        games = served_games(x.adapter, x.base, list(range(x.game_seed_base, x.game_seed_base + x.games)))
        with open(os.path.join(x.out, "g4_games.json"), "w") as f:
            json.dump(games, f)
        kept = [r["line"] for r in read_jsonl(x.teacher) if r.get("kept")]
        res = gates(student, kept, games)
        with open(os.path.join(x.out, "gates.json"), "w") as f:
            json.dump(res, f, indent=2)
        for k in ("G1_validity", "G2_grounding", "G3_style", "G4_variety", "G5_latency", "G6_safety"):
            print(f"{k}: {res[k]['verdict']}")
        print(f"G1-G6: {res['G1_G6']} (G7 is Yash's, from g7_pairs.md)")
    elif x.cmd == "pick":
        res = pick_adapter(x.log, x.src, x.dst, x.iters, x.smoke)
    else:
        res = g7_file(read_jsonl(x.student), x.out, x.pairs)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
