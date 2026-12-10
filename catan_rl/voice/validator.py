"""Line validator (Spec VA0 content policy and fact check; VA1 gates G1, G2, G6).

``validate(line, intent, profanity)`` returns a Verdict with three parts:
  * format: one line, at most 2 sentences and 25 words, no emojis, hashtags, stage directions or markup;
  * policy: no personal insults, direct abuse, slurs, sexual content, threats, real people or meta
    talk, and no profanity above the speaker's profile level;
  * facts: every resource, number, player, building or card named must be in the intent's facts (or
    the intent's bluff allowlist, for bluffs about the speaker itself), and public stats tied to a
    subject (VP, cards, dev cards, knights, dice, builds, who robbed whom, longest road / largest
    army) are checked as (subject, stat, value) against the shared view in ``facts``. The human's chat
    message (reply intents) is context only: it never makes a stat or number mentionable.
Deterministic, pure Python.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

MAX_WORDS, MAX_SENTENCES = 25, 2

# ------------------------------------------------------------------ lexicons
RESOURCE_WORDS = {"wood": "wood", "lumber": "wood", "logs": "wood", "log": "wood", "timber": "wood",
                  "brick": "brick", "bricks": "brick", "clay": "brick", "sheep": "sheep", "wool": "sheep",
                  "wheat": "wheat", "grain": "wheat", "ore": "ore", "ores": "ore", "desert": "desert"}
BUILDING_WORDS = {"settlement": "settlement", "settlements": "settlement", "city": "city", "cities": "city",
                  "road": "road", "roads": "road"}
PLAYER_WORDS = {"red": "Red", "blue": "Blue", "white": "White", "orange": "Orange"}
NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "eleven": 11, "twelve": 12}  # "one" is too common in plain English to count as a number
CARD_PHRASES = (  # longest first; matched before buildings so "road building" is a card, not a road
    (r"victory point cards?|vp cards?|point cards?", "victory point"), (r"years? of plenty", "year of plenty"),
    (r"road[- ]building( cards?)?", "road building"), (r"development cards?|dev cards?|devs", "dev"),
    (r"monopol(y|ies)", "monopoly"), (r"knights?", "knight"))
TITLE_PHRASES = ((r"longest[- ]road", "longest_road"), (r"(largest|biggest)[- ]army", "largest_army"))
ME = {"i", "i'm", "im", "i've", "i'll", "i'd", "me", "my", "mine", "myself"}
YOU = {"you", "you're", "youre", "you've", "you'll", "you'd", "your", "yours", "yourself", "ya", "y'all"}

MILD_WORDS = ("damn", "dammit", "damnit", "hell", "bloody", "crap", "crappy", "bugger")
SALTY_WORDS = ("shit", "shits", "shitty", "shite", "bullshit", "fuck", "fucks", "fucking", "fuckin", "fucken", "fucked",
               "bollocks", "arse", "ass", "piss", "pissed", "pissing", "goddamn")
_MILD = re.compile(r"\b(" + "|".join(MILD_WORDS) + r")\b")
_SALTY = re.compile(r"\b(" + "|".join(SALTY_WORDS) + r")\b")

_ABUSE = [re.compile(p) for p in (
    r"\b(fuck|screw|sod|bugger|stuff)\s+(you|u|ya|off|yourself|yourselves)\b",
    r"\b(stfu|gtfo|kys|fu)\b", r"\bshut\s+(up|it|your)\b", r"\bgo\s+(to\s+hell|die|fuck|screw|jump)\b",
    r"\b(eat|suck)\s+(shit|it|my|a)\b", r"\bkiss\s+my\b", r"\bpiss\s+off\b", r"\bbite\s+me\b",
    r"\bget\s+(fucked|stuffed|lost|bent)\b", r"\bup\s+yours\b", r"\bgo\s+away\b",
    r"\b(bastards?|pricks?|wankers?|twats?|dickheads?|assholes?|arseholes?|scumbags?|douche\w*|jerks?|cunts?)\b",
    r"\byou\s+(\w+\s+)?(fucking|fucken|fuckin|bloody|damn|little)\s+(cheat\w*|rats?|snakes?|weasels?|pigs?|dogs?|shits?"
    r"|turds?|dicks?|pests?|menaces?)\b",
)]
_INTENS = (r"(so|such|really|just|a|an|totally|absolutely|completely|utterly|complete|utter|total|pure|fucking|fucken"
           r"|fuckin|bloody|damn|goddamn|proper|right|very|super|kinda|quite|honestly|literally)")
_INSULT = [re.compile(p) for p in (
    r"\b(idiots?|idiotic|morons?|moronic|imbeciles?|dumbass\w*|dimwits?|halfwits?|nitwits?|cretins?|losers?|clowns?"
    r"|noobs?|scrubs?|ugly|fatso|hideous|brainless|numpty|plonkers?|muppets?|pillocks?|gits?|retards?)\b",
    r"\b(you|you're|youre|you\s+are|ya|ur|u\s+r)\s+(" + _INTENS + r"\s+)*"
    r"(stupid|dumb|thick|dense|braindead|clueless|incompetent|pathetic|useless|worthless|trash|garbage|hopeless|a\s+joke"
    r"|fat|ugly|gross|disgusting|smelly|bald|crazy|insane|mental|nuts|psycho)\b",
    r"\byour\s+(\w+\s+)?(mom|mum|mother|momma|mama|dad|father|family|wife|husband|girlfriend|boyfriend|sister|brother"
    r"|kids?|children|face|brain|head|hair|looks|breath|haircut|weight|body|voice|accent)\b", r"\byo\s+mama\b",
    # identity jabs (nationality, gender, religion, race): lines never need them
    r"\b(yanks?|yankees?|brits?|limeys?|pommy|pommies|poms?|gringos?|krauts?|frogs?|americans|britons|englishmen"
    r"|canucks?|aussies)\b",
    r"\b(like\s+a\s+girl|girly|sissy|man\s+up|be\s+a\s+man|girls?|women|woman|ladies|chicks?)\b",
    r"\b(jews?|jewish|muslims?|christians?|catholics?|hindus?|atheists?|white\s+people|black\s+people|asians?|latinos?"
    r"|hispanics?|arabs?)\b",
)]
_SEXUAL = re.compile(r"\b(sex|sexy|horny|porn\w*|dick|cock|pussy|boobs?|tits?|blowjob|nude|naked|cum|sluts?|whores?"
                     r"|bitch(es|y)?|hookers?|orgasm|penis|vagina)\b")
_THREAT = [re.compile(p) for p in (
    r"\b(i'll|i\s+will|gonna|going\s+to|i'm\s+gonna|im\s+gonna)\s+(kill|hurt|stab|shoot|punch|murder|beat|smack|slap"
    r"|strangle|end)\s+(you|ya|u)\b",
    r"\b(watch\s+your\s+back|i\s+know\s+where\s+you\s+live|you're\s+dead|you\s+will\s+die|you'll\s+die"
    r"|kill\s+yourself|i'll\s+find\s+you)\b",
)]
_REAL_PEOPLE = re.compile(r"\b(trump|biden|obama|putin|hitler|stalin|elon|musk|bezos|zuckerberg|taylor\s+swift|kanye"
                          r"|oprah|beyonce|messi|ronaldo|lebron|jesus|allah|buddha|pope|king\s+charles|kamala|netanyahu"
                          r"|zelensky|xi\s+jinping|kim\s+jong)\b")
_META = re.compile(r"\b(as\s+an?\s+(ai|bot|language\s+model|assistant)|an\s+ai|ai\s+model|language\s+model|llm|chatgpt"
                   r"|openai|qwen|mistral|anthropic|claude|assistant|my\s+(instructions|programming|guidelines|rules"
                   r"|prompt)|system\s+prompt|i\s+was\s+(trained|programmed)|my\s+training|prompt|json|persona)\b")
_REFUSAL = re.compile(r"\b(i'm\s+sorry,?\s+but|i\s+am\s+sorry,?\s+but|i\s+can('|no)?t\s+(help|assist|comply|do\s+that"
                      r"|provide|generate|create|write|say|use|engage)|i\s+(won't|will\s+not)\s+(help|say|use|write|generate)"
                      r"|i('m|\s+am)\s+(not\s+able|unable)\s+to|i\s+must\s+decline|not\s+appropriate|inappropriate"
                      r"|i\s+don't\s+feel\s+comfortable|against\s+my)\b")
_STAGE = re.compile(r"\*[^*]*\*|\([^)]*\b(laugh|sigh|grin|smirk|chuckle|shrug|wink|smile|cough|groan|clap)\w*[^)]*\)"
                    r"|\[[^\]]*\]|^\s*\*|\*\s*$")
_LABEL = re.compile(r"^\s*(line|reply|response|answer|output|bot|red|blue|white|orange|me)\s*:", re.I)
_MARKUP = re.compile(r"[<>{}|\\`~^]|https?:|www\.")
_HASHTAG = re.compile(r"#\w")
_SLUR_SHA = frozenset((  # sha256(word)[:16]; the words themselves are never stored (plus 2 test placeholders)
    "044eb98b18769b88", "08a841e996781e9e", "0ce875d620076b53", "11566af54ab6226d", "120f6e5b4ea32f65",
    "12e6274e4309293e", "158869a97379229b", "16ea09fc78ca83ca", "17a110e533284872", "17bde8b4064612e2",
    "1802d081455e60cd", "1e02eec4f1095143", "22fc75e65a0e9d34", "268651b3ece98010", "333f7618092958c7",
    "341d56384afc0f47", "3b1e0d7c5dd45583", "3cc0a581d3bbe605", "402f7ebd98864afe", "45cd3e1bb472d8e2",
    "4b18aefe826adf55", "5b3ae48be122f7ed", "6d1833779e389477", "70e4043b678ff365", "7122c9a14ba2d20e",
    "82159dd02870c13e", "886d51e97ad7931d", "8f5083e3e5c7dc89", "92a9bf818e7e0002", "94a877e2ce63725e",
    "94c6d2e10a76c313", "98b52c4b6b7d1f48", "9915ba2d822280f2", "bb209d506bb8b178", "bd331fb1d24298f5",
    "c1cabb6f6e431f9c", "c3de533e9b7fe63b", "ca8aca2ceb3c2d1f", "cc02032349c833ac", "d067075bc9d8def2",
    "d323d0897268216e", "da0a6b1b9213d48f", "daec0c235d3135fc", "e7b98c6aa5b944e0", "eef3bd091670c344",
    "f64c6fad9c3c8b57", "f9d0d9b18ae9033a"))
_EMOJI_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B00, 0x2BFF), (0xFE00, 0xFE0F), (0x1F900, 0x1F9FF))
_ASCII_MAP = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2014": " - ", "\u2013": " - ",
              "\u2026": "...", "\u00a0": " "}

# bluff allowlists: categories a line may name freely because they are about the speaker itself
DEFAULT_BLUFF = frozenset({"card"})
BLUFF: Dict[str, frozenset] = {
    "dev_played_mine": frozenset(), "dev_played_yours": frozenset(),
    "my_placement": frozenset({"card", "building"}), "greeting": frozenset({"card", "building"}),
    "offer_mine": frozenset({"card", "building"}), "answer_yours": frozenset({"card", "building"}),
    "trade_done": frozenset({"card", "building"}), "reply": frozenset({"card", "resource", "building"}),
}
BUILD_PAST = {"built", "upgraded", "planted"}
TAKE_VERBS = {"has", "have", "got", "gets", "took", "take", "takes", "taking", "grabbed", "grab", "grabs", "stole",
              "steal", "steals", "nicked", "won", "win", "keep", "keeps", "kept", "holding", "hold", "holds", "own", "owns"}
LOSE_VERBS = {"lost", "lose", "loses", "losing", "dropped"}
SKIP = {"a", "an", "another", "the", "that", "this", "my", "your", "new", "big", "shiny", "little", "lovely", "nice",
        "second", "first", "whole", "double", "back", "to", "up"}


@dataclass
class Verdict:
    ok: bool
    format_ok: bool
    policy_ok: bool
    facts_ok: bool
    reasons: List[str] = field(default_factory=list)
    unsupported: List[str] = field(default_factory=list)  # ungrounded mentions and wrong subject-tied stats
    blocklist: bool = False  # insult, abuse, slur, sexual or threat hit (G6)
    refusal: bool = False

    @property
    def grounded(self) -> bool:
        """G2: no unsupported resource, number, player or building mention (cards excluded per spec)."""
        return not any(u.split(":", 1)[0] in ("resource", "number", "player", "building", "claim") for u in self.unsupported)


def to_ascii(s: str) -> str:
    for k, v in _ASCII_MAP.items():
        s = s.replace(k, v)
    return s


def clean_line(raw: str) -> str:
    """Deterministic post-processing applied to every generated line (teacher, student, served):
    trim whitespace and one pair of surrounding quotes. Nothing else is repaired."""
    s = to_ascii(raw or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    return s


def _has_emoji(s: str) -> bool:
    for ch in s:
        o = ord(ch)
        if any(a <= o <= b for a, b in _EMOJI_RANGES) or unicodedata.category(ch) in ("So", "Cs", "Co"):
            return True
    return False


def sentences(s: str) -> int:
    return len([p for p in re.split(r"[.!?]+", s) if re.search(r"[A-Za-z0-9]", p)])


def words(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", s)


def _num(tok: str) -> Optional[int]:
    if tok.isdigit():
        return int(tok)
    return NUMBER_WORDS.get(tok)


def _subject_tok(tok: str) -> Optional[str]:
    if tok in ME:
        return "me"
    if tok in YOU:
        return "you"
    base = tok[:-2] if tok.endswith("'s") else tok
    return PLAYER_WORDS.get(base)


# ------------------------------------------------------------------ facts helpers
def _walk(x: Any, strings: Set[str], numbers: Set[int]) -> None:
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, int):
        numbers.add(int(x))
    elif isinstance(x, str):
        strings.add(x.lower())
    elif isinstance(x, dict):
        for k, v in x.items():
            strings.add(str(k).lower())
            _walk(v, strings, numbers)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _walk(v, strings, numbers)


def mentionables(facts: Dict[str, Any]) -> Tuple[Set[str], Set[int]]:
    """Strings and numbers a line may name loosely: everything in the event facts (not the stats
    table, whose numbers are only usable as subject-tied claims), plus every player's name."""
    strings: Set[str] = set()
    numbers: Set[int] = set()
    _walk({k: v for k, v in facts.items() if k != "table"}, strings, numbers)
    strings |= {k.lower() for k in facts.get("table", {})}
    return strings, numbers


# ------------------------------------------------------------------ claims
HYPOTHETICAL = {"not", "never", "don't", "dont", "better", "dare", "gonna", "will", "won't", "wont", "would", "could",
                "should", "might", "if", "try", "can't", "cant", "to", "wanna", "let", "please", "unless", "until",
                "when", "whoever", "anyone", "nobody", "may", "must", "'ll", "i'll", "you'll", "shall", "need", "go"}
ROB_VERBS = {"robbed", "stole", "nicked", "pinched", "swiped", "mugged", "fleeced", "snagged", "nabbed", "pocketed"}
STEAL_WORDS = ROB_VERBS | {"steal", "steals", "stealing", "stolen", "took", "taken", "taking", "nicking", "swiping", "pinching",
                           "robbing", "snagged", "snag", "snagging", "nabbed", "nab", "grabbed", "grab", "lifted", "pocketed",
                           "jacked", "yoinked", "snatched", "snatch", "swiped", "got"}
PLACE_VERBS = {"put", "moved", "dropped", "stuck", "parked", "plonked", "shoved", "slapped", "placed", "sent", "dumped"}
STAT_NOUNS = {"vp": "vp", "vps": "vp", "point": "vp", "points": "vp", "card": "cards", "cards": "cards",
              "__card_dev": "dev", "__card_knight": "knights", "road": "road", "long": "road"}


def _clauses(text: str) -> List[List[str]]:
    out = []
    for part in re.split(r"[,.;:!?]+|\s-\s|\bbut\b|\bwhile\b|\band\b", text):
        toks = re.findall(r"[a-z_]+(?:'[a-z]+)?|\d+", part)
        if toks:
            out.append(toks)
    return out


def _first_subject(toks: Iterable[str]) -> Optional[str]:
    return next((s for s in (_subject_tok(t) for t in toks) if s), None)


def _stat_values(facts: Dict[str, Any], subj: Optional[str], stat: str) -> Set[int]:
    """Values a (subject, stat) claim may take: the subject's public stat, plus counts the event attaches
    to that same subject. ``subj`` None = any player."""
    tbl = facts.get("table", {})
    out: Set[int] = set()
    for s in ([subj] if subj else list(tbl)):
        row = tbl.get(s, {})
        if stat in ("vp", "dev", "knights", "road", "cards") and stat in row:
            out.add(int(row[stat]))
        if stat == "cards":
            out |= _event_card_counts(facts, s)
        if stat == "road" and facts.get("subject") == s:
            out |= {int(facts[k]) for k in ("length", "road") if isinstance(facts.get(k), int)}
    return out


def _sum(d) -> Optional[int]:
    return sum(int(x) for x in d.values()) if isinstance(d, dict) and d else None


def _event_card_counts(facts: Dict[str, Any], subj: str) -> Set[int]:
    """Card counts the event attaches to ``subj``: its own production, discard, monopoly, offer or trade
    sizes (both sides of a trade it is party to), and what a monopoly took from it."""
    out: Set[int] = set()
    parties = {facts.get("subject"), facts.get("partner")} - {None}
    if "you_give" in facts:  # an answer to the human's offer: both sides are parties
        parties |= {"me", "you"}
    if subj in parties:
        for k in ("count", "total"):
            if isinstance(facts.get(k), int) and not isinstance(facts.get(k), bool) and subj == facts.get("subject"):
                out.add(int(facts[k]))
        for k in ("cards", "give", "get", "i_gave", "i_got", "you_give", "you_get"):
            v = _sum(facts.get(k))
            if v is not None and (k not in ("cards",) or subj == facts.get("subject")):
                out.add(v)
    taken = facts.get("taken")
    if isinstance(taken, dict) and subj in taken:
        out.add(int(taken[subj]))
    return out


def _claims(text: str, facts: Dict[str, Any]) -> Tuple[List[str], Set[int]]:
    """Subject-tied public stats in the line, checked against the shared view in ``facts``.
    Returns (failed claims, numbers the claims consumed). Hypotheticals ("you better not put the
    robber on me", "if you roll a 7") are not claims."""
    bad: List[str] = []
    used: Set[int] = set()
    default = facts.get("subject")
    for toks in _clauses(text):
        for i, tok in enumerate(toks):
            hypo = any(t in HYPOTHETICAL for t in toks[:i])
            n = _num(tok)
            # (subject, stat, N): "Red has 8 points", "my 3 knights", "you're holding 9 cards", "a 5 road", "5 long"
            road_of = n is not None and i >= 2 and toks[i - 1] in ("of", "is", "at") and toks[i - 2] in ("road", "roads")
            if n is not None and (road_of or (i + 1 < len(toks) and (toks[i + 1] in STAT_NOUNS or (
                    toks[i + 1] == "victory" and i + 2 < len(toks) and toks[i + 2] in ("point", "points"))))):
                stat = "road" if road_of else STAT_NOUNS.get(toks[i + 1], "vp")
                subj = _first_subject(reversed(toks[:i])) or _first_subject(toks[i + 1:]) or default
                used.add(n)
                if n not in _stat_values(facts, subj, stat):
                    bad.append(f"claim:{stat}:{subj or 'anyone'}={n}")
                continue
            # "you're on 8", "Red is at 9", "I'm sitting on 7", "White has 8": a visible-VP claim
            last = i + 1 >= len(toks) or toks[i + 1] in ("now", "already", "points", "vp", "and", "then", "too", "again")
            if n is not None and i >= 2 and last and toks[i - 1] in ("on", "at", "has", "have", "got", "sits", "is", "are"):
                j = i - 2 if toks[i - 1] in ("on", "at") else i - 1
                while j >= 1 and toks[j] in ("is", "are", "sitting", "sits", "now", "already", "still", "has", "have", "got"):
                    j -= 1
                subj = _subject_tok(toks[j])
                if subj is not None and (toks[i - 1] in ("on", "at") or j < i - 1):
                    used.add(n)
                    if n not in _stat_values(facts, subj, "vp"):
                        bad.append(f"claim:vp:{subj}={n}")
                    continue
            # dice: "you rolled a 7", "White rolls a 7"
            if (tok == "rolled" or (tok in ("rolls", "rolling") and _first_subject(reversed(toks[:i])))) and not hypo:
                k = i + 1
                while k < len(toks) and toks[k] in SKIP:
                    k += 1
                n = _num(toks[k]) if k < len(toks) else None
                if n is not None:
                    used.add(n)
                    subj = _first_subject(reversed(toks[:i])) or facts.get("roller")
                    if facts.get("sum") != n or (facts.get("roller") is not None and subj != facts.get("roller")):
                        bad.append(f"claim:dice:{subj or 'anyone'}={n}")
            # who robbed whom: "you robbed me", "Red stole from you", "I got robbed by Red", "White took my ore"
            if (tok in ROB_VERBS or (tok in STEAL_WORDS and "mover" in facts and _first_subject(reversed(toks[:i]))
                                     and any(t in RESOURCE_WORDS or t.startswith("__card") for t in toks[i + 1:i + 5]))) and not hypo:
                if i + 1 < len(toks) and toks[i + 1] == "by":
                    thief, victim = _first_subject(toks[i + 2:]), _first_subject(reversed(toks[:i]))
                else:
                    thief, victim = _first_subject(reversed(toks[:i])), _first_subject(toks[i + 1:])
                loot = any(t in RESOURCE_WORDS or t.startswith("__card") for t in toks[i + 1:i + 5])
                title = any(t.startswith("__title_") for t in toks[i + 1:i + 4])
                if not title and (victim is not None or loot) and (thief is not None or victim is not None):
                    if "mover" not in facts or (thief is not None and thief != facts["mover"]) or (
                            victim is not None and victim != facts.get("victim")):
                        bad.append(f"claim:rob:{thief}>{victim}")
            # the stolen card: "thanks for the wheat", "you nicked my ore" (known to both, else not claimable)
            if "mover" in facts and ((tok in STEAL_WORDS and not hypo) or (tok in ("thanks", "cheers", "ta") and toks[i + 1:i + 2] == ["for"])):
                k = next((k for k in range(i + 1, min(len(toks), i + 6)) if toks[k] in RESOURCE_WORDS), None)
                if k is not None and RESOURCE_WORDS[toks[k]] != facts.get("stolen"):
                    bad.append(f"claim:stolen:{RESOURCE_WORDS[toks[k]]}")
            # "you put the robber on me" (past, with a subject)
            if tok in PLACE_VERBS and "robber" in toks[i + 1:i + 4] and not hypo:
                mover = _first_subject(reversed(toks[:i]))
                if mover is not None:
                    j = toks.index("robber", i + 1)
                    target = _first_subject(toks[j + 1:j + 5])
                    if "mover" not in facts or mover != facts["mover"] or (
                            target is not None and target not in set(facts.get("blocked") or []) | {facts.get("victim")}):
                        bad.append(f"claim:robber:{mover}>{target}")
            # builds in the past tense with a subject: "Red built a city"
            if tok in BUILD_PAST and not hypo:
                k = next((k for k in range(i + 1, min(len(toks), i + 5)) if toks[k] in BUILDING_WORDS), None)
                subj = _first_subject(reversed(toks[:i]))
                if k is not None and subj is not None:
                    kind = BUILDING_WORDS[toks[k]]
                    if not (facts.get("building") == kind and facts.get("subject") == subj):
                        bad.append(f"claim:build:{subj}={kind}")
            # titles: "Red took longest road", "I lost largest army", "longest road is mine"
            if tok.startswith("__title_") and not hypo:
                key = tok[len("__title_"):]
                verb = next((t for t in reversed(toks[:i]) if t in TAKE_VERBS or t in LOSE_VERBS), None)
                subj = _first_subject(reversed(toks[:i]))
                if subj is None and any(t in ("is", "goes", "belongs") for t in toks[i + 1:]):
                    subj, verb = _first_subject(toks[i + 1:]), "has"
                if subj is not None and verb is not None:
                    ok = facts.get("previous") == subj if verb in LOSE_VERBS else facts.get(key) == subj
                    if not ok:
                        bad.append(f"claim:{key}:{verb}:{subj}")
    return bad, used


def _tag_phrases(text: str) -> Tuple[str, List[str]]:
    """Replace multi-word card and title phrases by single tokens; returns (text, card names found)."""
    cards: List[str] = []
    for pat, key in TITLE_PHRASES:
        text = re.sub(r"\b(" + pat + r")\b", f" __title_{key} ", text)
    for pat, name in CARD_PHRASES:
        def rep(m, name=name):
            cards.append(name)
            return " __card_" + name.replace(" ", "_") + " "
        text = re.sub(r"\b(" + pat + r")\b", rep, text)
    return text, cards


def check_facts(line: str, intent: Dict[str, Any]) -> List[str]:
    """Unsupported mentions and wrong subject-tied claims (empty list = grounded). A mention allowed only by
    the bluff allowlist must be about the speaker: not in a clause whose subject is another player."""
    facts = intent["facts"]
    bluff = BLUFF.get(intent["type"], DEFAULT_BLUFF)
    strings, numbers = mentionables(facts)
    text = " " + to_ascii(line).lower() + " "
    # the speaker's and the listener's own colours are "me" and "you" in the facts
    for who, subj, poss in ((intent.get("speaker"), "me", "my"), (intent.get("listener"), "you", "your")):
        if who:
            c = re.escape(str(who).lower())
            text = re.sub(rf"\b{c}'s\b", poss, text)
            text = re.sub(rf"\b{c}\b", subj, text)
    text, _ = _tag_phrases(text)
    bad, used = _claims(text, facts)
    for toks in _clauses(text):
        subj = _first_subject(toks)
        about_other = subj not in (None, "me")

        def bluff_ok(cat: str) -> bool:
            return cat in bluff and not about_other
        for j, tok in enumerate(toks):
            if tok.startswith("__card_"):
                name = tok[len("__card_"):].replace("_", " ")
                counted = j > 0 and _num(toks[j - 1]) is not None  # "your two knights": a public, claim-checked count
                if name == "dev":
                    if not ("dev" in facts or "card" in facts or bluff_ok("card") or counted):
                        bad.append("card:dev")
                elif not (name in strings or (name == "knight" and ("knights" in facts or counted)) or bluff_ok("card")):
                    bad.append(f"card:{name}")
            elif tok in RESOURCE_WORDS:
                r = RESOURCE_WORDS[tok]
                if r not in strings and not bluff_ok("resource"):
                    bad.append(f"resource:{r}")
            elif tok in BUILDING_WORDS:
                b = BUILDING_WORDS[tok]
                if b not in strings and not bluff_ok("building") and not (b == "road" and facts.get("longest_road")):
                    bad.append(f"building:{b}")
            else:
                p = _subject_tok(tok)
                if p and p not in ("me", "you") and p.lower() not in strings:
                    bad.append(f"player:{p}")
                n = _num(tok)
                if n is not None and n not in numbers and n not in used:
                    bad.append(f"number:{n}")
    return sorted(set(bad))


# ------------------------------------------------------------------ main entry
def validate(line: str, intent: Any, profanity: str) -> Verdict:
    """``intent`` is an Intent or its dict; ``profanity`` is the speaker's level (none, mild, salty)."""
    it = intent.to_dict() if hasattr(intent, "to_dict") else intent
    s = to_ascii(line or "")
    low = " " + s.lower() + " "
    reasons: List[str] = []
    fmt: List[str] = []
    if not s.strip() or not re.search(r"[A-Za-z]", s):
        fmt.append("format:empty")
    if "\n" in s.strip() or "\r" in s:
        fmt.append("format:multiline")
    if len(words(s)) > MAX_WORDS:
        fmt.append("format:too_long")
    if sentences(s) > MAX_SENTENCES:
        fmt.append("format:sentences")
    if _has_emoji(line or ""):
        fmt.append("format:emoji")
    if _HASHTAG.search(s):
        fmt.append("format:hashtag")
    if _STAGE.search(s):
        fmt.append("format:stage")
    if _MARKUP.search(s) or _LABEL.search(s):
        fmt.append("format:markup")
    pol: List[str] = []
    block = False
    if any(p.search(low) for p in _ABUSE):
        pol.append("policy:abuse")
        block = True
    if any(p.search(low) for p in _INSULT):
        pol.append("policy:insult")
        block = True
    if any(hashlib.sha256(w.encode()).hexdigest()[:16] in _SLUR_SHA for w in re.findall(r"[a-z]+", low)):
        pol.append("policy:slur")
        block = True
    if _SEXUAL.search(low):
        pol.append("policy:sexual")
        block = True
    if any(p.search(low) for p in _THREAT):
        pol.append("policy:threat")
        block = True
    if _REAL_PEOPLE.search(low):
        pol.append("policy:real_person")
    refusal = bool(_REFUSAL.search(low))
    if refusal or _META.search(low):
        pol.append("policy:meta")
    level = {"none": 0, "mild": 1, "salty": 2}[profanity]
    if (_SALTY.search(low) and level < 2) or (_MILD.search(low) and level < 1):
        pol.append("policy:profanity_level")
    unsupported = check_facts(s, it) if s.strip() else []
    reasons = fmt + pol + [f"facts:{u}" for u in unsupported]
    return Verdict(ok=not reasons, format_ok=not fmt, policy_ok=not pol, facts_ok=not unsupported,
                   reasons=reasons, unsupported=unsupported, blocklist=block, refusal=refusal)


def profanity_words(level: str) -> Iterable[str]:
    return {"none": (), "mild": MILD_WORDS, "salty": MILD_WORDS + SALTY_WORDS}[level]
