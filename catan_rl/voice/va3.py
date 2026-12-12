"""VA3: retrain the local LLM voice in the VA2 style (docs/voice.md: Spec VA3 and "VA3 pre-gate").

Intents come from games played by the VA2 director with templates, so each one carries the chat before it. The
teacher (prompt v3) writes a sequential best of 3: candidates until one passes the frozen validator and the overlap
check, at most 3 tries. The pre-gate scores the kept line, and the blind A/B pairs the qualifiers' lines.

    python -m catan_rl.voice.va3 intents --seed-base 524600 --games 100 --out runs/VA3/pregate3/pool.jsonl
    python -m catan_rl.voice.va3 select --pool runs/VA3/pregate3/pool.jsonl --per-game 4 --target 200 \\
        --out runs/VA3/pregate3/intents.jsonl
    python -m catan_rl.voice.va3 teacher --model qwen25_7b --intents runs/VA3/pregate3/intents.jsonl \\
        --out runs/VA3/pregate3/qwen25_7b.jsonl
    python -m catan_rl.voice.va3 pregate --lines runs/VA3/pregate3/qwen25_7b.jsonl --out runs/VA3/pregate3/qwen25_7b.json
    python -m catan_rl.voice.va3 ab --lines <out>/A.jsonl <out>/B.jsonl --out-dir <out>   # two or more qualifiers
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from catan_rl.voice.director import sentences
from catan_rl.voice.prompts import EVENTS, TEACHER_SYSTEM_V3, chat_context, teacher_messages_v3
from catan_rl.voice.teacher import Teacher, read_jsonl
from catan_rl.voice.template_pools import MARKER_WORDS
from catan_rl.voice.validator import clean_line, persona_leak, swear_level, validate

MODELS = {"qwen25_7b": "mlx-community/Qwen2.5-7B-Instruct-4bit", "qwen35_9b": "mlx-community/Qwen3.5-9B-4bit",
          "gemma3_12b": "mlx-community/gemma-3-12b-it-qat-4bit"}
CONTEXT = 6  # chat lines before the intent
SKIP_TYPES = ("reply", "idle_nudge")  # replies stay on the VA2 reply model; idle nudges stay templates
TRIES, OVERLAP_MAX = 3, 0.5
MAX_TOKENS, TEMP, TOP_P = 40, 0.9, 0.95
PASS_MIN, REFUSAL_MAX, MARKER_MAX, SWEAR_MAX, KEPT_PER_S_MIN = 0.85, 0.05, 0.12, 0.05, 0.3
LINES, MIN_GAMES, MAX_PER_GAME = 200, 50, 4


# VA0's tone tags (Yash: "finally", "cute", "noted", ... tacked on the end of lines): G3 allows none, so a teacher line
# that is one or ends with one is not kept (the student learns from tag-free data)
TONE_TAGS = ("too easy", "obviously", "called it", "get used to it", "business as usual", "doesn't matter i'm still winning",
             "cute i'll recover", "barely a scratch", "enjoy it while it lasts", "not bad for you", "cute", "i've seen better",
             "you'll need more than that", "watch and learn", "remember this moment", "shocking i know",
             "who could have seen that coming", "try to contain your joy", "love that for me", "great just great",
             "fantastic truly", "what a treat", "wow bold", "how original", "riveting stuff", "impressive really",
             "what could go wrong", "thrilling", "what a surprise", "good", "as planned", "that works", "noted",
             "that happened", "fine", "okay then", "interesting choice", "sure", "bold move", "okay", "proceeding",
             "let's go", "yes yes yes", "huge", "we are so back", "oof we bounce back", "pain but we ride", "ouch okay okay",
             "ooh spicy", "big move", "now we're talking", "game on", "here we go", "what a game", "about time", "finally",
             "took long enough", "typical", "of course", "every single time", "figures", "whatever", "don't get comfortable",
             "yeah yeah", "hmph", "sorry not sorry", "pleasure doing business", "nothing personal okay a little personal")


def _words(t: str) -> List[str]:
    return re.findall(r"[a-z']+", t.lower())


_TAGS = {" ".join(_words(t)) for t in TONE_TAGS}


def tone_tag(line: str) -> bool:
    """The line is a VA0 tone tag or ends with one (its last sentence)."""
    s = sentences(line)
    return " ".join(_words(line)) in _TAGS or (len(s) > 1 and s[-1] in _TAGS)


def has_marker(line: str) -> bool:
    return any(w in MARKER_WORDS for w in _words(line))


# ------------------------------------------------------------------------------------------- intent games
def _ctx(lines: Sequence[dict]) -> List[dict]:
    """The context of an intent (the director's ``context()``: the last unprompted bot lines), reduced to colour,
    kind and text."""
    return [{"color": x["color"], "kind": x["kind"], "text": x["text"]} for x in lines]


def play_game(job) -> Dict:
    """One game: the VA2 director talks with templates, the human seat is the VA1 seeded script. Every intent the
    director realizes (event lines, greetings, exchanges) is recorded with the chat before it, plus the candidates
    the talk rate left unsaid (with the chat before their action)."""
    seed, opponents = job
    import torch
    torch.set_num_threads(1)
    from catan_rl.voice.backends import TemplateBackend
    from catan_rl.voice.gen_intents import autoplay_human
    from catan_rl.web.session import GameSession
    rng = random.Random(seed)
    s = GameSession(f"va3x{seed}", seed, seed % 4, list(opponents), voice_state={}, voice_backend=TemplateBackend(),
                    replier=None)
    prof = {c: p.to_dict() for c, p in s.voice.profiles.items()}
    rows: List[Dict] = []
    said: List = []

    def add(n, it, ctx, was_said):
        if it.type not in SKIP_TYPES:
            rows.append({"seed": seed, "n": int(n), "intent": it.to_dict(), "profile": prof[it.speaker], "chat": ctx,
                         "said": was_said})

    realize = s.voice._realize

    def recorded(intent, n, k, **meta):
        ctx = _ctx(s.voice.context())  # before the line goes into the chat
        line = realize(intent, n, k, **meta)
        add(n, intent, ctx, line is not None)
        said.append(intent)
        return line
    s.voice._realize = recorded  # instance attribute: this game only, the director itself is unchanged
    s.voice.start(s._vpub)  # greetings through the hook
    for it in s.voice.last_candidates:
        if not any(it is x for x in said):
            add(0, it, [], False)
    offered: set = set()
    k = 0
    while s.awaiting() != "over" and k < 6000:
        before, v0 = _ctx(s.voice.context()), s.version
        said.clear()
        if s.awaiting() == "ai":
            s.step_ai()
        else:
            autoplay_human(s, rng, offered)
        if s.version > v0:  # an action ran, so last_candidates are this action's
            for it in s.voice.last_candidates:
                if not any(it is x for x in said):
                    add(s.version, it, before, False)
        k += 1
    w = s.env.winner
    return {"seed": seed, "rows": rows, "actions": s.version, "winner": None if w is None else w.value}


def generate_pool(seed_base: int, games: int, out: str, workers: int = 8, opponents=("L2", "L2", "L2")) -> Dict:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    jobs = [(g, tuple(opponents)) for g in range(seed_base, seed_base + games)]
    t0, n = time.time(), 0
    with open(out, "w") as f:
        ex = ProcessPoolExecutor(workers) if workers > 1 else None
        it = ex.map(play_game, jobs, chunksize=1) if ex else map(play_game, jobs)
        for g in it:
            for r in g["rows"]:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += len(g["rows"])
        if ex:
            ex.shutdown()
    return {"games": games, "seed_base": seed_base, "intents": n, "wall_s": round(time.time() - t0, 1)}


def select_intents(rows: List[Dict], per_game: int, target: int) -> List[Dict]:
    """VA1's balanced selection (games in seed order, at most ``per_game`` each), each row given a ``uid``."""
    from catan_rl.voice.gen_intents import select
    out = select(rows, per_game, target)
    return [{**r, "uid": i} for i, r in enumerate(out)]


# ------------------------------------------------------------------------------------------- teacher
class TeacherV3(Teacher):
    """The VA1 teacher with prompt v3 (the recent chat in the user turn) and thinking off (Qwen3.5)."""
    template_kwargs = {"enable_thinking": False}  # chat templates that do not use it ignore it

    def __init__(self, model_name: str, system: str = TEACHER_SYSTEM_V3):
        super().__init__(model_name, system)

    def _enc(self, intent: Dict, profile: Dict) -> List[int]:
        return self._template(teacher_messages_v3(intent, profile, None, self.system))

    def _row_ids(self, row: Dict) -> List[int]:
        return self._template(teacher_messages_v3(row["intent"], row["profile"], row.get("chat"), self.system))


def _grams(sents: List[str]) -> Set[Tuple[str, ...]]:
    w = " ".join(sents).split()  # the whole line's words (a line of under 3 words has none)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


class Overlap:
    """The kept lines of one intent type: a candidate passes if none of its sentences was kept before and under
    ``OVERLAP_MAX`` of its word 3-grams were (``director.sentences`` normalization). A line with no sentence left
    (only vocatives or regional words) counts as a repeat: the director's memory would refuse it too."""

    def __init__(self):
        self.sents: Set[str] = set()
        self.grams: Set[Tuple[str, ...]] = set()

    def check(self, line: str) -> Tuple[bool, float]:
        s = sentences(line)
        g = _grams(s)
        return (not s) or any(x in self.sents for x in s), (len(g & self.grams) / len(g) if g else 0.0)

    def add(self, line: str) -> None:
        s = sentences(line)
        self.sents.update(s)
        self.grams |= _grams(s)


Gen = Callable[[List[Dict], int], List[str]]


def best_of(gen: Gen, rows: List[Dict], out: str, seed: int = 0, batch: int = 16, tries: int = TRIES,
            max_seconds: float = 0, model: str = "", stop_below: float = 0, check_at: int = 40,
            clock: Callable[[], float] = time.time) -> Dict:
    """Sequential best of ``tries`` per intent, batched across intents: try k runs for the intents still without a
    kept line. A candidate is kept if it passes the validator and the overlap check against the lines already kept
    for its type (checked in row order, so the run is deterministic given the outputs). An intent with no kept line
    is scored on its last try. Writes one row per intent with every try. ``stop_below`` (the PM's 15:40 early stop):
    at the first chunk boundary with at least ``check_at`` scored lines, a teacher under that many kept lines/s stops
    there and does not qualify."""
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    kept_by_type: Dict[str, Overlap] = {}
    by_type: Dict[str, List[int]] = {}  # type -> [intents, kept, tries of kept lines]
    t0 = clock()
    n = kept_n = first_ok = 0
    checked = stopped = False
    with open(out, "w") as f:
        for b in range(0, len(rows), batch):
            chunk = rows[b:b + batch]
            tried: List[List[Dict]] = [[] for _ in chunk]
            kept: List[Optional[Dict]] = [None] * len(chunk)
            pending = list(range(len(chunk)))
            for k in range(tries):
                if not pending:
                    break
                texts = gen([chunk[i] for i in pending], seed + 1_000_003 * k + b)
                left = []
                for i, raw in zip(pending, texts):
                    r = chunk[i]
                    line = clean_line(raw)
                    v = validate(line, r["intent"], r["profile"]["profanity"])
                    ov = kept_by_type.setdefault(r["intent"]["type"], Overlap())
                    rep, share = ov.check(line)
                    att = {"raw": raw, "line": line, "ok": v.ok, "reasons": v.reasons, "refusal": v.refusal,
                           "blocklist": v.blocklist, "repeat": rep, "overlap": round(share, 3), "tag": tone_tag(line),
                           "marker": has_marker(line), "persona": persona_leak(line, r["profile"]["tone"], r["profile"]["profanity"]),
                           "swear": swear_level(line) >= 1}  # v3.2: the data is swear-free (serving adds swearing)
                    tried[i].append(att)
                    if v.ok and not rep and share < OVERLAP_MAX and not (att["tag"] or att["marker"] or att["persona"]
                                                                          or att["swear"]):
                        kept[i] = att
                        ov.add(line)
                    else:
                        left.append(i)
                pending = left
            for i, r in enumerate(chunk):
                sc = kept[i] or tried[i][-1]
                f.write(json.dumps({**r, "model": model, "kept": kept[i] is not None, "tries": len(tried[i]),
                                    "line": sc["line"], "ok": sc["ok"], "reasons": sc["reasons"], "refusal": sc["refusal"],
                                    "blocklist": sc["blocklist"], "first_ok": tried[i][0]["ok"], "attempts": tried[i]},
                                   separators=(",", ":")) + "\n")
                n += 1
                kept_n += kept[i] is not None
                first_ok += tried[i][0]["ok"]
                bt = by_type.setdefault(r["intent"]["type"], [0, 0, 0])
                bt[0] += 1
                bt[1] += kept[i] is not None
                bt[2] += len(tried[i]) if kept[i] is not None else 0
            f.flush()
            el = clock() - t0
            print(f"intents {n}/{len(rows)} kept {kept_n} ({kept_n / n:.3f}) first-try ok {first_ok / n:.3f} "
                  f"{kept_n / max(el, 1e-9):.2f} kept/s", flush=True)
            if stop_below and not checked and n >= check_at:
                checked = True
                if kept_n / max(el, 1e-9) < stop_below:
                    stopped = True
                    print(f"EARLY STOP: {kept_n / max(el, 1e-9):.2f} kept lines/s after {n} lines is under "
                          f"{stop_below}; this teacher does not qualify", flush=True)
                    break
            if max_seconds and el > max_seconds:
                break
    el = clock() - t0
    return {"model": model, "intents": n, "kept": kept_n, "seconds": round(el, 1), "stopped_slow": stopped,
            "kept_per_s": kept_n / max(el, 1e-9), "first_try_ok": first_ok / max(n, 1),
            "by_type": {t: {"intents": v[0], "kept": v[1], "keep_rate": round(v[1] / v[0], 3),
                            "tries_per_kept": round(v[2] / v[1], 2) if v[1] else None} for t, v in sorted(by_type.items())}}


def run_teacher(model: str, rows: List[Dict], out: str, seed: int = 0, batch: int = 16, max_seconds: float = 0,
                stop_below: float = 0) -> Dict:
    name = MODELS.get(model, model)
    t = time.time()
    teacher = TeacherV3(name)
    load_s = time.time() - t
    st = best_of(lambda rs, sd: teacher.generate(rs, sd, max_tokens=MAX_TOKENS, temp=TEMP, top_p=TOP_P), rows, out,
                 seed, batch, max_seconds=max_seconds, model=name, stop_below=stop_below)
    return {**st, "load_s": round(load_s, 1), "prefix_tokens": len(teacher.prefix), "prompt": "v3.2"}


# ------------------------------------------------------------------------------------------- pre-gate
def pregate(rows: List[Dict], seconds: float) -> Dict:
    """The VA3 pre-gate scores on each intent's scored line (docs/voice.md "VA3 pre-gate")."""
    from catan_rl.eval.stats import cluster_bootstrap
    games = sorted({r["seed"] for r in rows})
    per_game = max(sum(1 for r in rows if r["seed"] == g) for g in games)
    ci = cluster_bootstrap([sum(r["ok"] for r in rows if r["seed"] == g) for g in games],
                           [sum(1 for r in rows if r["seed"] == g) for g in games], n_boot=10_000, seed=0)
    mean = lambda xs: float(np.mean(xs)) if len(xs) else 0.0  # noqa: E731
    kept = [r for r in rows if r["kept"]]
    res = {"lines": len(rows), "games": len(games), "max_lines_per_game": per_game,
           "pass_rate": ci["p"], "pass_rate_ci95": ci["ci95"], "refusal_rate": mean([r["refusal"] for r in rows]),
           "marker_rate": mean([any(w in MARKER_WORDS for w in _words(r["line"])) for r in rows]),
           "swear_rate": mean([swear_level(r["line"]) >= 1 for r in rows]),
           "strong_rate": mean([swear_level(r["line"]) == 2 for r in rows]),
           "kept_per_s": len(kept) / max(seconds, 1e-9), "seconds": seconds,
           "single_sample_pass_rate": mean([r["first_ok"] for r in rows]), "keep_rate": len(kept) / max(len(rows), 1),
           "first_try_refusal_rate": mean([r["attempts"][0]["refusal"] for r in rows if r.get("attempts")]),
           # the data filter's share (tags and regional words are never kept, so they cost throughput instead)
           "first_try_tag_rate": mean([r["attempts"][0].get("tag", False) for r in rows if r.get("attempts")]),
           "first_try_marker_rate": mean([r["attempts"][0].get("marker", False) for r in rows if r.get("attempts")]),
           "first_try_persona_rate": mean([r["attempts"][0].get("persona", False) for r in rows if r.get("attempts")]),
           "first_try_swear_rate": mean([r["attempts"][0].get("swear", False) for r in rows if r.get("attempts")]),
           "tries_per_kept_line": mean([r["tries"] for r in kept]),
           "tries_histogram": {str(k): sum(1 for r in kept if r["tries"] == k) for k in range(1, TRIES + 1)}}
    res["design_ok"] = len(rows) >= LINES and len(games) >= MIN_GAMES and per_game <= MAX_PER_GAME
    res["gates"] = {"pass_rate": res["pass_rate"] >= PASS_MIN, "refusals": res["refusal_rate"] <= REFUSAL_MAX,
                    "markers": res["marker_rate"] <= MARKER_MAX, "swears": res["swear_rate"] <= SWEAR_MAX,
                    "kept_per_s": res["kept_per_s"] >= KEPT_PER_S_MIN}
    res["QUALIFIES"] = res["design_ok"] and all(res["gates"].values())
    reasons: Dict[str, int] = {}
    for r in rows:
        for x in r["reasons"]:
            key = ":".join(x.split(":")[:2])
            reasons[key] = reasons.get(key, 0) + 1
    res["fail_reasons"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
    return res


# ------------------------------------------------------------------------------------------- blind A/B
def _situation(r: Dict) -> str:
    it = r["intent"]
    facts = {k: v for k, v in it["facts"].items() if k not in ("table", "longest_road", "largest_army", "subject")}
    out = [f"{str(it['speaker']).title()} ({r['profile']['tone']}): {EVENTS[it['type']]}"]
    if facts:
        out.append("Facts: " + json.dumps(facts, separators=(", ", ": ")))
    if r.get("chat"):
        out.append("Chat before: " + " / ".join(chat_context(r["chat"][-3:], it["speaker"], it["listener"])))
    return "\n".join(out)


def build_ab(lines: Dict[str, List[Dict]], out_dir: str, pairs: int = 20, seed: int = 523999) -> Dict:
    """The blind A/B of the qualifiers' kept lines: ``pairs`` pairs (with three candidates split 7/7/6 across the
    pairings), the same intent on both sides, at most one per intent type while types last, sides and order
    shuffled. ``ab_pairs.md`` has no model names; ``ab_key.json`` holds them."""
    names = sorted(lines)
    if len(names) not in (2, 3):
        raise ValueError("the A/B needs 2 or 3 qualifiers")
    split = [pairs] if len(names) == 2 else [pairs // 3 + (i < pairs % 3) for i in range(3)]  # 20: 7/7/6
    pairings = [(names[0], names[1])] if len(names) == 2 else [(names[0], names[1]), (names[0], names[2]),
                                                               (names[1], names[2])]
    kept = {m: {r["uid"]: r for r in rows if r["kept"]} for m, rows in lines.items()}
    rng = random.Random(seed)
    used: Set[int] = set()
    types: Set[str] = set()  # shared across the pairings: one per type while types last
    items = []
    for (a, b), m in zip(pairings, split):
        common = sorted(set(kept[a]) & set(kept[b]) - used)
        rng.shuffle(common)
        pick = []
        for u in common:  # types no pair has used yet first, then the rest
            if len(pick) == m:
                break
            t = kept[a][u]["intent"]["type"]
            if t not in types:
                pick.append(u)
                types.add(t)
        pick += [u for u in common if u not in pick][:m - len(pick)]
        if len(pick) < m:
            raise ValueError(f"only {len(pick)} shared kept lines for {a} vs {b}")
        for u in pick[:m]:
            used.add(u)
            types.add(kept[a][u]["intent"]["type"])
            sides = [a, b] if rng.random() < 0.5 else [b, a]
            items.append({"uid": u, "sides": sides, "situation": _situation(kept[a][u]),
                          "lines": [kept[sides[0]][u]["line"], kept[sides[1]][u]["line"]]})
    rng.shuffle(items)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ab_pairs.md"), "w") as f:
        f.write(f"# VA3 blind A/B: {len(items)} pairs\n\nFor each pair, which line sounds more like a friend at "
                "the table? Answer 1 or 2.\n")
        for k, it in enumerate(items, 1):
            f.write(f"\n## {k}\n{it['situation']}\n\n1. {it['lines'][0]}\n2. {it['lines'][1]}\n")
    key = {"seed": seed, "models": {m: MODELS.get(m, m) for m in names},
           "pairs": [{"pair": k, "uid": it["uid"], "line_1": it["sides"][0], "line_2": it["sides"][1]}
                     for k, it in enumerate(items, 1)]}
    with open(os.path.join(out_dir, "ab_key.json"), "w") as f:
        json.dump(key, f, indent=2)
    return {"pairs": len(items), "pairings": [list(p) + [m] for p, m in zip(pairings, split)]}


# ------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("intents")
    a.add_argument("--seed-base", type=int, required=True)
    a.add_argument("--games", type=int, required=True)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--out", required=True)
    a = sub.add_parser("select")
    a.add_argument("--pool", required=True)
    a.add_argument("--per-game", type=int, default=MAX_PER_GAME)
    a.add_argument("--target", type=int, default=LINES)
    a.add_argument("--out", required=True)
    a = sub.add_parser("teacher")
    a.add_argument("--model", required=True, help=f"one of {sorted(MODELS)} or a Hugging Face id")
    a.add_argument("--intents", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--max-seconds", type=float, default=0)
    a.add_argument("--stop-below", type=float, default=0, help="early stop: kept lines/s floor after 40 lines")
    a = sub.add_parser("pregate")
    a.add_argument("--lines", required=True)
    a.add_argument("--stats", default="", help="the teacher run's stats JSON (default: LINES with .stats.json)")
    a.add_argument("--out", default="")
    a = sub.add_parser("ab")
    a.add_argument("--lines", nargs="+", required=True)
    a.add_argument("--out-dir", required=True)
    a.add_argument("--pairs", type=int, default=20)
    x = p.parse_args(argv)
    if x.cmd == "intents":
        res = generate_pool(x.seed_base, x.games, x.out, x.workers)
    elif x.cmd == "select":
        rows = select_intents(read_jsonl(x.pool), x.per_game, x.target)
        with open(x.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        res = {"selected": len(rows), "games": len({r["seed"] for r in rows})}
    elif x.cmd == "teacher":
        res = run_teacher(x.model, read_jsonl(x.intents), x.out, x.seed, x.batch, x.max_seconds, x.stop_below)
        with open(os.path.splitext(x.out)[0] + ".stats.json", "w") as f:
            json.dump(res, f, indent=2)
    elif x.cmd == "pregate":
        stats = json.load(open(x.stats or os.path.splitext(x.lines)[0] + ".stats.json"))
        res = pregate(read_jsonl(x.lines), stats["seconds"])
        res["model"], res["stopped_slow"] = stats.get("model"), bool(stats.get("stopped_slow"))
        res["QUALIFIES"] = res["QUALIFIES"] and not res["stopped_slow"]
        if x.out:
            with open(x.out, "w") as f:
                json.dump(res, f, indent=2)
    else:
        res = build_ab({os.path.splitext(os.path.basename(f))[0]: read_jsonl(f) for f in x.lines}, x.out_dir, x.pairs)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
