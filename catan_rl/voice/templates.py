"""Template realizer (Spec VA2): intent + voice profile + voice RNG -> candidate lines in preference order.

``options`` renders every usable pool entry for the intent (its condition holds and every fact slot it uses is
filled) in this line's random order: entries written for the bot's tone weigh ``TONE_WEIGHT`` times a plain one,
entries for other tones are left out. One flavour draw is shared by all options of the line: at most one
regional word from the bot's accent (probability ``MARKER_P``), and for bots that swear a rare mild word in
``{dmn}`` slots (``SWEAR_P``). Entries written for swearing bots (VA4, heated moments) weigh ``SWEAR_WEIGHT`` times
more. Escalation entries (robbed in two robber moves in a row, lost one point short, the
second idle nudge) carry ``{wow}``: strong only for salty bots. The director serves the first option that passes
the validator and its no-repeat memory. VA3 student lines get the same flavour from this code at serve time: the
swearing the template line for the same intent, bot and line seed would carry (``with_swear``) and a regional word
(``with_marker``). Pools live in ``template_pools.py``; ``force`` (tests) picks the entry
and flavour instead of the RNG so the content gate can sweep every combination.
"""
from __future__ import annotations

import hashlib
import re
import string
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

from catan_rl.voice.profile import LINE_STREAM, VoiceProfile, canonical_accent, voice_rng
from catan_rl.voice.template_pools import DMN, MARKER_WORDS, MARKERS, POOLS, REPLY, REPLY_KEYS, WOW, E

MARKER_P = 0.08  # Yash: about 1 line in 10 carries a regional word (gate: <= 12%)
SWEAR_P = 0.2  # a {dmn} slot gets its mild word this often, for bots that swear
TONE_WEIGHT = 3.0
SWEAR_WEIGHT = 3.0  # VA4 (Yash: more swearing in heated moments): an entry written for swearing bots weighs this much more
VP_CITED = 6  # VA4: a threat line cites the target's VP ("he's at 8") only from this many up
LEVEL = {"none": 0, "mild": 1, "salty": 2}
_FMT = string.Formatter()

SENTIMENT = {t: "neutral" for t in POOLS}  # backends' last-resort line by sentiment (never expected)
SENTIMENT.update({t: "down" for t in ("robber_on_me", "you_robbed_me", "drought", "lr_lost", "la_lost", "discard_mine",
                                      "win_other", "blocked", "robber_plea")})
SENTIMENT.update({t: "gg" for t in ("win_yours", "win_mine")})


ENTRY_BY_TID: Dict[str, E] = {f"{typ}:{hashlib.sha1(e.text.encode()).hexdigest()[:8]}": e
                               for typ, pool in POOLS.items() for e in pool}  # VA4: which entry a served line used


class Option(NamedTuple):
    tid: str  # stable id of the core template ("type:hash of its text"), for the per-bot no-repeat rule
    text: str


def tid(typ: str, text: str) -> str:
    return f"{typ}:{hashlib.sha1(text.encode()).hexdigest()[:8]}"


def _name(n: Optional[str]) -> Optional[str]:
    """A facts name as written in a line: colours lowercase, "you" as is, the speaker ("me") never."""
    return None if n in (None, "me") else n if n == "you" else str(n).lower()


def _join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cards_text(d) -> Optional[str]:
    return _join([f"{n} {r}" for r, n in d.items()]) if isinstance(d, dict) and d else None


def _num(v) -> Optional[str]:
    return str(v) if isinstance(v, int) and not isinstance(v, bool) else None


def fact_slots(intent) -> Dict[str, Optional[str]]:
    f = intent.facts
    s: Dict[str, Optional[str]] = {}
    for k in ("roller", "mover", "victim", "holder", "previous", "player", "winner", "leader", "blocker", "partner", "to",
              "target", "actor", "runner", "threat", "current"):
        s[k] = _name(f.get(k))
    for k in ("sum", "count", "rolls", "vp", "length", "knights", "dev", "total", "my_vp", "my_cards", "leader_vp",
              "target_vp", "number", "threat_vp", "you_vp", "you_cards", "target_cards", "my_devs", "target_devs"):
        s[k] = _num(f.get(k))
    s["title"] = f.get("title") if f.get("title") in ("longest road", "largest army") else None
    tile = f.get("tile") or {}
    s["tile_res"] = tile.get("resource") if tile.get("resource") not in (None, "desert") else None
    s["tile_num"] = _num(tile.get("number"))
    s["stolen"] = f.get("stolen")
    s["building"] = f.get("building")
    s["res"] = f.get("resource")
    s["spot_res"] = _join(f["resources"]) if f.get("resources") else None
    s["spot_nums"] = _join([str(n) for n in f["numbers"]]) if f.get("numbers") else None
    s["taken_me"] = _num((f.get("taken") or {}).get("me"))
    for k in ("give", "get", "you_give", "you_get", "cards"):
        s[k] = _cards_text(f.get(k))
    for k in ("want_res", "spare_res", "lack_res"):  # VA5: cards an answer names (from the answering bot's own view)
        s[k] = f.get(k)
    s["i_gave_res"] = _join(list(f["i_gave"])) if isinstance(f.get("i_gave"), dict) and f["i_gave"] else None
    s["i_got_res"] = _join(list(f["i_got"])) if isinstance(f.get("i_got"), dict) and f["i_got"] else None
    return s


def _bot(n) -> bool:
    return n not in (None, "me", "you")


def cond_ok(cond: Optional[str], f: Dict[str, Any]) -> bool:
    if cond is None:
        return True
    if cond.startswith("ex:"):
        _, trig, role = cond.split(":")
        return f.get("trigger") == trig and f.get("role") == role
    v, ld, mv, bl = f.get("victim"), f.get("leader"), f.get("mover"), f.get("blocker")
    again, lvl = bool(f.get("again")), f.get("level")
    hit = "me" in (f.get("blocked") or [])
    return {
        "leader_bot": _bot(ld), "leader_bot8": _bot(ld) and lvl == 8, "leader_bot9": _bot(ld) and lvl == 9,
        "leader_you": ld == "you", "leader_you9": ld == "you" and lvl == 9,
        "leader_other_bot": _bot(ld) and ld != mv, "leader_other_you": ld is not None and ld != mv and mv == "you",
        "leader_you_mover_bot": ld == "you" and _bot(mv),
        "leader_mover_you": ld == "you" and mv == "you", "leader_mover_bot": _bot(ld) and ld == mv,
        "few_cards": isinstance(f.get("my_cards"), int) and f["my_cards"] <= 2,
        "low_vp": isinstance(f.get("my_vp"), int) and f["my_vp"] <= 4,
        "mover_bot": _bot(mv), "mover_you": mv == "you",
        "blocker_you": bl == "you", "blocker_bot": _bot(bl), "spot": f.get("what") == "spot", "road": f.get("what") == "road",
        "blocker_you_spot": bl == "you" and f.get("what") == "spot", "blocker_you_road": bl == "you" and f.get("what") == "road",
        "blocker_bot_spot": _bot(bl) and f.get("what") == "spot", "blocker_bot_road": _bot(bl) and f.get("what") == "road",
        "robbed": v == "me" and not again, "robbed_bot": v == "me" and not again and _bot(mv),
        "again": v == "me" and again, "again_bot": v == "me" and again and _bot(mv),
        "tile_only": hit and v != "me", "tile_only_bot": hit and v != "me" and _bot(mv),
        "stolen": bool(f.get("stolen")), "victim_bot": _bot(v), "victim_you": v == "you", "nosteal": v is None,
        "level1": lvl == 1, "level2": lvl == 2, "close": bool(f.get("close")),
        "holder": _name(f.get("holder")) is not None, "previous": _name(f.get("previous")) is not None,
        "knight": f.get("card") == "knight", "monopoly": f.get("card") == "monopoly",
        "monopoly_total": f.get("card") == "monopoly" and isinstance(f.get("total"), int),
        "monopoly_me": f.get("card") == "monopoly" and bool((f.get("taken") or {}).get("me")),
        "year": f.get("card") == "year of plenty", "roadb": f.get("card") == "road building",
        "player_you": f.get("player") == "you", "player_bot": _bot(f.get("player")),
    }.get(cond) if cond in _VA2_CONDS else _va4_cond(cond, f)


_VA2_CONDS = frozenset({
    "leader_bot", "leader_bot8", "leader_bot9", "leader_you", "leader_you9", "leader_other_bot", "leader_other_you",
    "leader_you_mover_bot", "leader_mover_you", "leader_mover_bot", "few_cards", "low_vp", "mover_bot", "mover_you",
    "blocker_you", "blocker_bot", "spot", "road", "blocker_you_spot", "blocker_you_road", "blocker_bot_spot",
    "blocker_bot_road", "robbed", "robbed_bot", "again", "again_bot", "tile_only", "tile_only_bot", "stolen",
    "victim_bot", "victim_you", "nosteal", "level1", "level2", "close", "holder", "previous", "knight", "monopoly",
    "monopoly_total", "monopoly_me", "year", "roadb", "player_you", "player_bot"})


def _you_lead(f: Dict[str, Any]) -> bool:
    """You have strictly the most visible VP at the table (public)."""
    t = f.get("table") or {}
    return "you" in t and all(int(t["you"]["vp"]) > int(v["vp"]) for k, v in t.items() if k != "you")


_VP_OF = {"pb_you_vp": ("pb_you", "you_vp"), "out_you_vp": ("out_you", "you_vp"), "argue_vp": ("argue", "you_vp"),
          "ww_you_vp": ("ww_you", "you_vp"), "why_you_vp": ("why_you", "you_vp"), "cb_you_vp": ("cb_you", "you_vp"),
          "pb_bot_vp": ("pb_bot", "threat_vp"), "out_bot_vp": ("out_bot", "threat_vp"),
          "back_off_vp": ("back_off", "threat_vp"), "ww_bot_vp": ("ww_bot", "threat_vp"), "advice_vp": ("advice", "threat_vp"),
          "calm_vp": ("calm", "threat_vp"),
          "in_vp": ("in", "target_vp"), "isw_yes_vp": ("isw_yes", "target_vp")}
_TITLE_OF = {"pb_you_title": "pb_you", "pb_bot_title": "pb_bot", "in_title": "in", "argue_title": "argue",
             "ww_bot_title": "ww_bot"}
_STANCES = frozenset({"pb_you", "pb_bot", "in", "out_you", "out_bot", "argue", "back_off", "calm", "ww_you", "ww_bot",
                      "isw_yes", "isw_no_you", "isw_no_bot", "why_you", "why_other", "why_not_me", "advice", "advice_self",
                      "cb_you", "cb"})


def _va5b_cond(cond: str, f: Dict[str, Any]) -> Optional[bool]:
    """VA5b planned replies: the stance the plan chose, a fact variant only when the fact is true and citable (VP from
    ``VP_CITED`` up, a title the named player holds, 7+ cards), and the plan's role. None: not a VA5b condition."""
    st, plan = f.get("stance"), f.get("plan")
    six = lambda k: isinstance(f.get(k), int) and not isinstance(f.get(k), bool) and f[k] >= VP_CITED
    if cond in _STANCES:
        return st == cond
    if cond in _VP_OF:
        return st == _VP_OF[cond][0] and six(_VP_OF[cond][1])
    if cond in _TITLE_OF:
        return st == _TITLE_OF[cond] and f.get("title") in ("longest road", "largest army")
    if cond == "argue_cards":
        return st == "argue" and isinstance(f.get("you_cards"), int) and f["you_cards"] >= 7
    if cond == "calm_none":  # "nobody said u were": only when no bot went after you recently
        return st == "calm" and f.get("nobody_accused") is True
    holder, target, count = f.get("holder"), f.get("target"), f.get("count_of")
    role = {"pile": plan == "pile_on", "you_lead": plan == "you_lead", "you_lead_vp": plan == "you_lead" and six("you_vp"),
            "ack": plan == "ack", "apology_ok": plan == "apology", "back": plan == "back", "unclear": plan == "unclear",
            "title_holder": plan == "title" and _bot(holder), "title_you": plan == "title" and holder == "you",
            "title_me": plan == "title" and holder == "me", "title_none": plan == "title" and holder is None,
            "count_vp": plan == "count" and count == "vp" and _bot(target) and six("target_vp"),
            "count_low": plan == "count" and count == "vp" and _bot(target) and not six("target_vp"),
            "count_self_vp": plan == "count" and count == "vp" and target == "me" and six("my_vp"),
            "count_self_low": plan == "count" and count == "vp" and target == "me" and not six("my_vp"),
            "count_cards": plan == "count" and count == "cards" and _bot(target),
            "count_self_cards": plan == "count" and count == "cards" and target == "me",
            "count_devs": plan == "count" and count == "devs" and _bot(target),
            "count_self_devs": plan == "count" and count == "devs" and target == "me",
            "turn_you": plan == "turn" and f.get("current") == "you", "turn_me": plan == "turn" and f.get("current") == "me",
            "turn_other": plan == "turn" and _bot(f.get("current")), "plan_q": plan == "plan", "trade_q": plan == "trade",
            "question_q": plan == "question"}
    return role.get(cond)


def _va4_cond(cond: str, f: Dict[str, Any]) -> bool:
    va5b = _va5b_cond(cond, f)
    if va5b is not None:
        return va5b
    """Spec VA4 conditions. Facts name players from the speaker's side; ``victim_rank`` is the victim's place in the
    robber's own threat ranking (1 = its top threat), absent when unknown (then no apology and no top-threat line)."""
    tg, ac, mv, bl, ld, ru = (f.get(k) for k in ("target", "actor", "mover", "blocker", "leader", "runner"))
    v, what, odds, rank = f.get("victim"), f.get("what"), f.get("odds"), f.get("victim_rank")
    big = isinstance(f.get("target_vp"), int) and f["target_vp"] >= VP_CITED  # "he's at 8" argues; "he's at 2" does not
    return {
        "deflect_bot_bot_vp": _bot(tg) and _bot(mv) and big,
        "rob_you_bot_vp": what == "rob" and mv == "you" and _bot(tg) and big,
        "rob_bot_bot_vp": what == "rob" and _bot(mv) and _bot(tg) and big,
        "target_actor": tg is not None and tg == ac, "target_bot": _bot(tg), "target_you": tg == "you",
        "target_bot_vp": _bot(tg) and f.get("event") == "vp", "target_you_vp": tg == "you" and f.get("event") == "vp",
        "deflect_bot_you": _bot(tg) and mv == "you", "deflect_bot_bot": _bot(tg) and _bot(mv),
        "deflect_you_bot": tg == "you" and _bot(mv),
        "rob_you_bot": what == "rob" and mv == "you" and _bot(tg), "rob_bot_bot": what == "rob" and _bot(mv) and _bot(tg),
        "rob_bot_you": what == "rob" and _bot(mv) and tg == "you",
        "block_you_bot": what == "block" and bl == "you" and _bot(tg),
        "block_bot_bot": what == "block" and _bot(bl) and _bot(tg), "block_bot_you": what == "block" and _bot(bl) and tg == "you",
        "km_bot_bot": _bot(ld) and _bot(ru), "km_you_bot": ld == "you" and _bot(ru), "km_bot_you": _bot(ld) and ru == "you",
        "odds_low": odds == "low", "odds_high": odds == "high",
        "robbed_odds_low": v == "me" and odds == "low", "robbed_odds_high": v == "me" and odds == "high",
        "sorry_victim": v is not None and isinstance(rank, int) and rank > 1,
        "sorry_bot": _bot(v) and isinstance(rank, int) and rank > 1, "sorry_you": v == "you" and isinstance(rank, int) and rank > 1,
        "top_bot": _bot(v) and rank == 1, "top_you": v == "you" and rank == 1,
        "previous_bot": _bot(f.get("previous")), "previous_you": f.get("previous") == "you",
        "sum6": f.get("sum") == 6,
        # VA5 answers to your offers: the decision is f["answer"] (the real one), the reason f["reason"] (maybe bluffed)
        "yes_plain": f.get("answer") == "yes" and f.get("reason") != "need",
        "yes_need": f.get("answer") == "yes" and f.get("reason") == "need",
        "no_plain": f.get("answer") == "no" and f.get("reason") is None,
        "no_need": f.get("answer") == "no" and f.get("reason") == "no_need",
        "no_ripoff": f.get("answer") == "no" and f.get("reason") == "ripoff",
        "no_worth": f.get("answer") == "no" and f.get("reason") == "not_worth",
        "no_helps": f.get("answer") == "no" and f.get("reason") == "helps_you",
        "no_leader": f.get("answer") == "no" and f.get("reason") == "leader",  # "too close to winning" (8+ VP)
        "no_leader_top": f.get("answer") == "no" and f.get("reason") == "leader" and _you_lead(f),  # "the leader"
        "no_cant": f.get("answer") == "no" and f.get("reason") == "cant",
    }[cond]


_NO_PLURAL = frozenset({"hi"})  # "his" is not a greeting


def _key_re(k: str) -> "re.Pattern[str]":
    return re.compile(r"(?<![a-z0-9])" + re.escape(k) + ("" if k in _NO_PLURAL else "s?") + r"(?![a-z0-9])")


_REPLY_RES = tuple((kind, tuple(_key_re(k) for k in keys)) for kind, keys in REPLY_KEYS)


def reply_kind(message: str) -> str:
    """The template reply pool for a human message: the first kind with a key as a whole word or phrase (an
    optional plural s; apostrophes ignored, so "don't" reads "dont"), else a question or other."""
    m = (message or "").lower().replace("'", "").replace("\u2019", "")
    for kind, keys in _REPLY_RES:
        if any(k.search(m) for k in keys):
            return kind
    return "question" if "?" in m else "other"


def entries(intent, tone: str, profanity: Optional[str] = None) -> List[E]:
    """Pool entries usable for this intent, tone and profanity level (condition holds, every fact slot filled)."""
    if intent.type == "reply" and (not intent.facts.get("plan") or intent.facts.get("plan") in ("small", "other")):
        return [E(t) for t in REPLY[reply_kind(intent.message or "")]]
    slots = fact_slots(intent)
    out = []
    for e in POOLS[intent.type]:
        need = {name for _, name, _, _ in _FMT.parse(e.text) if name}
        if (e.tones is None or tone in e.tones) and (e.prof is None or profanity is None or profanity in e.prof) \
                and cond_ok(e.cond, intent.facts) and all(
                slots.get(n) is not None for n in need if n in slots):
            out.append(e)
    return out


def apply_marker(text: str, marker: Optional[tuple], caps: bool = False) -> str:
    if not marker or any(w in MARKER_WORDS for w in re.findall(r"[a-z']+", text.lower())):
        return text  # at most one regional word a line (Yash's "yo target red" already has one)
    pos, word = marker
    word = word.upper() if caps else word
    if pos == "prefix":
        return f"{word} {text[:1].lower() + text[1:] if not caps else text}"
    m = re.match(r"^(.*?)([?!.]*)$", text)
    return f"{m.group(1)} {word}{m.group(2)}"


def _render(e: E, slots: Dict[str, Optional[str]], lvl: int, dmn: int, wow: int, marker, typ: str) -> Option:
    vals = {k: (v or "") for k, v in slots.items()}
    vals["dmn"] = DMN[lvl] if dmn else ""
    vals["wow"] = WOW[lvl][wow % len(WOW[lvl])]
    text = e.text.format(**vals) if "{" in e.text else e.text
    text = " ".join(text.split())
    if e.caps:
        text = text.upper()
    return Option(tid(typ, e.text), apply_marker(text, marker, e.caps))


def draw_marker(profile: VoiceProfile, rng: np.random.Generator) -> Optional[tuple]:
    """A line's regional word: at most one, with probability MARKER_P, from the bot's accent."""
    marks = MARKERS[canonical_accent(profile.accent_label)]
    return marks[int(rng.integers(len(marks)))] if rng.random() < MARKER_P else None


def with_marker(text: str, profile: VoiceProfile, seed_ints: Tuple[int, ...]) -> str:
    """A student line as served (VA3): the same regional-word draw as a template line, from the line's own
    sub-stream (the student's sampling seed is the stream's first draw, so the marker never shares it)."""
    return apply_marker(text, draw_marker(profile, voice_rng(LINE_STREAM, *seed_ints, 1)), caps=text.isupper())


def options(intent, profile: VoiceProfile, rng: Optional[np.random.Generator], force: Optional[Dict[str, int]] = None
            ) -> List[Option]:
    """Every usable entry rendered, in this line's preference order. ``force`` (tests): {"entry": i, "marker": k
    (-1 none), "dmn": 0/1, "wow": k} renders that one combination only."""
    pool = entries(intent, profile.tone, profile.profanity)
    if not pool:
        return []
    slots = fact_slots(intent)  # VA5b: planned replies cite facts too
    lvl = LEVEL[profile.profanity]
    marks = MARKERS[canonical_accent(profile.accent_label)]
    if force is not None:
        e = pool[force.get("entry", 0) % len(pool)]
        k = force.get("marker", -1)
        return [_render(e, slots, lvl, force.get("dmn", 0) if lvl else 0, force.get("wow", 0),
                        marks[k % len(marks)] if k >= 0 else None, intent.type)]
    assert rng is not None
    marker, dmn, wow, order = _draws(pool, profile, rng)
    return [_render(pool[i], slots, lvl, dmn, wow, marker, intent.type) for i in order]


def _draws(pool: List[E], profile: VoiceProfile, rng: np.random.Generator) -> Tuple[Optional[tuple], int, int, List[int]]:
    """A template line's flavour draw and entry order, in this exact sequence (template lines depend on it): the
    regional word, the mild word for bots that swear, the escalation word, then the weighted random order."""
    marker = draw_marker(profile, rng)
    dmn = int(LEVEL[profile.profanity] > 0 and rng.random() < SWEAR_P)
    wow = int(rng.integers(3))
    w = np.array([(TONE_WEIGHT if e.tones is not None else 1.0) * (SWEAR_WEIGHT if e.prof and "none" not in e.prof else 1.0)
                  for e in pool])
    keys = rng.random(len(pool)) ** (1.0 / w)  # weighted random order (Efraimidis-Spirakis)
    return marker, dmn, wow, sorted(range(len(pool)), key=lambda i: -keys[i])


def swear_flavour(intent, profile: VoiceProfile, seed_ints: Tuple[int, ...]) -> Optional[str]:
    """The swearing the template line for this intent, bot and line seed carries (PM decision 2026-12-11 16:55, for
    v3 student lines): the template line's own draw on its own stream, and its first entry decides. An escalation
    entry gives its ``{wow}`` word at the bot's level (bro / holy crap / holy shit ...), a ``{dmn}`` entry the mild
    word when drawn (``SWEAR_P``, never for clean profiles), any other entry nothing."""
    pool = entries(intent, profile.tone, profile.profanity)
    if not pool:
        return None
    _, dmn, wow, order = _draws(pool, profile, voice_rng(LINE_STREAM, *seed_ints))
    e, lvl = pool[order[0]], LEVEL[profile.profanity]
    if "{wow}" in e.text:
        return WOW[lvl][wow % len(WOW[lvl])]
    return DMN[lvl].strip() if dmn and "{dmn}" in e.text else None


def with_swear(text: str, intent, profile: VoiceProfile, seed_ints: Tuple[int, ...]) -> str:
    """A v3 student line as served: the template line's swearing (``swear_flavour``) opens it ("holy crap, ...")."""
    w = swear_flavour(intent, profile, seed_ints) if text.strip() else None
    if not w or text.lower().startswith(w):
        return text
    return f"{w.upper()}, {text}" if text.isupper() else f"{w}, {text[:1].lower() + text[1:]}"


def realize(intent, profile: VoiceProfile, rng: Optional[np.random.Generator], force: Optional[Dict[str, int]] = None) -> str:
    """The first option (no memory): what a fresh game would say."""
    opts = options(intent, profile, rng, force)
    return opts[0].text if opts else ""


def sweep_options(intent, profile: VoiceProfile) -> Iterator[Dict[str, int]]:
    """Forced combinations the content gate validates: every entry, with no marker and with each of the accent's
    markers, with and without the mild word (bots that swear), and every escalation word at the bot's level."""
    n = len(entries(intent, profile.tone, profile.profanity))
    marks = MARKERS[canonical_accent(profile.accent_label)]
    lvl = LEVEL[profile.profanity]
    for i in range(n):
        for k in range(-1, len(marks)):
            for d in range(2 if lvl else 1):
                for w in range(3):
                    yield {"entry": i, "marker": k, "dmn": d, "wow": w}
