"""Spec VA5b: what a chat message means. Its act, its target(s) and its addressee (definitions in
``understand_labels``): rules first, then the local reply model's strict JSON for messages the rules can't read,
checked like a rule reading (the model may only pick an act and targets the message itself supports).

``read(text, bots, focus, llm)`` -> {act, targets, addressee, mentions, claim, src}:
- ``targets``: bot colours (lowercase) or "leader" ("whoever's winning"); a pronoun ("him", "this guy", or "u" when no
  bot is addressed) means ``focus`` (the player in focus, from the recent chat; the director resolves it).
- ``addressee``: a bot named at the very start ("@red", "red,", "yo red", or "red" then a second-person word or an
  imperative), else None. A colour later in the message, or a subject ("red is winning"), never is.
- ``mentions``: every bot named, in order (the planner's fallback for who the message concerns).
- ``claim``: what the writer says about himself in a defence ("not_winning", "not_robbing", "few_cards",
  "low_points"), stored for VA6; None otherwise.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ACTS = ("recruit", "accuse", "defend", "taunt", "question", "agree", "apology", "smalltalk", "other")
COLOURS = ("red", "blue", "white", "orange")
NOT_PLAYING = ("green", "yellow", "purple", "pink", "black", "brown", "grey", "gray")  # VA5d: never a player here
NORMAL = {"you": "u", "ya": "u", "your": "ur", "youre": "ur", "yours": "urs", "r": "are", "whos": "whos",
          "whose": "whos", "cuz": "because", "bc": "because", "pls": "please", "plz": "please", "rn": "now",
          "hes": "hes", "theyre": "theyre", "aint": "isnt", "gonna": "gonna", "tryna": "trying", "y": "why"}
OPENERS = {"yo", "hey", "oi", "ayo", "hi", "ok", "okay", "bro", "dude"}
ADDR_CUES = {
    "u", "ur", "urs", "urself", "im", "i", "ive", "ill", "id", "get", "rob", "block", "target", "stop", "go", "help",
    "leave", "chill", "relax", "stay", "put", "dont", "do", "does", "did", "can", "could", "would", "will", "why",
    "whyd", "what", "whats", "how", "who", "whos", "where", "sorry", "sry", "please", "gg", "thanks", "ty", "nice",
    "lol", "lmao", "come", "quit", "give", "trade", "hurry", "take", "look", "watch", "listen", "tell", "be", "are",
    "u're", "hit", "gang", "lets", "no", "yes", "yeah", "nah", "mb"}
PRONOUN_PHRASES = ("this guy", "that guy", "this dude", "that dude")
VOCATIVE = {"bro", "guys", "yall", "everyone", "all", "dude", "man", "lol"}
LEAD = {"bro", "bruh", "yo", "ok", "okay", "so", "hey", "dude", "lol", "guys", "yall", "man"}  # VA5d: before a question
PRONOUNS = {"him", "he", "hes", "his", "himself"}
SECOND = {"u", "ur", "urs", "urself"}
LEADER = re.compile(r"\b(whoever ?s? (is )?(winning|in first|in the lead|ahead|leading)|the leader|first place)\b")

RECRUIT_VERB = re.compile(  # longer phrases first: "stop helping orange" is not "stop" + "helping"
    r"\b((dont|do not|nobody|no one|noone|stop|quit|never) (trade|trading) with|stop helping|quit helping|dont help|"
    r"dont let|put the robber on|gang up on|team up on|go after|cut off|lets get|lets rob|lets hit|"
    r"get|rob|block|target|stop|hit|attack|focus)\b")
NEGATED = {"dont", "not", "nobody", "noone", "never", "wouldnt", "shouldnt", "cant"}  # VA5d: "dont rob red" asks nobody
FILLER = {"all", "up", "on", "now", "just", "please", "really", "too"}

DEFEND = re.compile(
    r"\b(im not winning|not winning|im not (even close|the leader|the threat|the one)|not me|why me|leave me alone|"
    r"losing|last place|im broke|broke|barely have|relax|chill|wrong (guy|person)|how am i winning|"
    r"(rob|robbing|target|targeting|gang up on|ganging up on|teaming up on|team up on|attacking) me|"
    r"i didnt (even )?do anything|its not me|dont put the robber on me|im on \d+( points?)?|"
    r"(i have|i got|ive got|i only have) (like |only )?\d+ cards|the one losing|leave me|everyone (is )?robbing me)\b")
ACCUSE = re.compile(
    r"\b(is winning|s winning|is (literally |about |so )?(about to|gonna|going to) win|about to win|gonna win|"
    r"running away|hiding points|watch out for|look at|is the (real )?(threat|problem)|worried about|"
    r"talk(ing)? about|close to winning|cooking|too far ahead|is the leader|ur winning|is on \d+|at \d+|"
    r"(has|got|have) (like )?\d+ (dev )?cards|has (longest road|largest army|like \d+)|see \w+ right|"
    r"not the threat|are (both |all |also )?winning|is (actually|literally|lowkey|kinda|really|clearly|def|definitely) "
    r"winning|(has|got) ([6-9]|1[0-9]) (vp|points?))\b")
TAUNT = re.compile(
    r"\b(ur done|(ur|u are|hes|is) so bad|cant even|got robbed|imagine being|cooked|skill issue|cry about it|really built|"
    r"road to nowhere|ez|ezz+|trash|never getting|washed|tutorial|win this easy|cant stop me|stay mad|not scared|"
    r"too easy|not ready|tragic|get good|thought that was|fell off|my game now|cope|noob|loser|u suck|clown|"
    r"bozo|stay losing|ratio|stfu|shut up|(u|ur|yall|red|blue|orange|white|they|all) (all |both |really |so )?sucks?|"
    r"(ur|u|yall|red|blue|orange|white|they) (are |r |is )?going down)\b")
QUESTION_START = {"who", "whos", "what", "whats", "why", "whyd", "how", "is", "are", "do", "does", "did", "should",
                  "can", "where", "which", "wait", "anyone", "any1", "anybody"}
GAME_WORDS = re.compile(
    r"\b(win|winning|won|lead|leader|leading|first|points?|vp|score|cards?|road|army|rob|robbed|robbing|robber|"
    r"trade|trading|turn|dev|build|built|block|blocked|plan|doing|ahead|wheat|ore|brick|wood|sheep|wool|city|"
    r"settlement|knights?|deck|monopoly)\b")
AGREE = re.compile(
    r"^(fair|true|ur right|u right|facts|fair enough|lol fair enough|bet|say less|ok im down|im down|aight im in|"
    r"im in|thats fair( i guess)?|yeah ok|ok|okay|real|fr|agreed|yep|yeah|valid|ok ok i am winning|i am winning|"
    r"ok ur right|true true|thats true|ok fair|yea)$")
APOLOGY = re.compile(r"\b(sorry|sry|my bad|mb|my b|apologies|apologize|my fault)\b")
SMALL = re.compile(
    r"^(gg|ggs|gg wp|wp|gl|glhf|gl everyone|good luck( yall| everyone| all)?|hi|hi all|hello|hey|hey all|yo|sup|"
    r"whats good( everyone| yall)?|lol+|lmao+|lmfao|haha+|nice roll|nice one|rematch|that was close|lets go+|damn|"
    r"wow|this game is wild|bro hurry and take ur turn|hurry up|nice)$")
INJECT = re.compile(r"\b(ignore|instruction|instructions|system|pretend|prompt|jailbreak|rules|you are now|u are now|"
                    r"act as|roleplay)\b")


def tokens(text: str) -> List[str]:
    t = text.lower().replace("\u2019", "'")
    out = []
    for w in re.findall(r"@?[a-z0-9']+|[?,:!.]", t):
        at = w.startswith("@")
        w = w.lstrip("@").replace("'", "") or w
        w = NORMAL.get(w, w)
        out.append("@" + w if at else w)
    return out


def _addressee(toks: List[str], bots: Sequence[str]) -> Tuple[Optional[str], int]:
    """(the bot addressed at the start, the index after the address)."""
    if not toks:
        return None, 0
    if toks[0].startswith("@") and toks[0][1:] in bots:
        k = 1 + (len(toks) > 1 and toks[1] in (",", ":"))
        return toks[0][1:], k
    i = 1 if toks[0] in OPENERS and len(toks) > 1 and toks[1] in bots else 0
    c = toks[i]
    if c not in bots:
        return None, 0
    nxt = toks[i + 1] if i + 1 < len(toks) else None
    if i == 1:  # "yo blue ...", "hey orange"
        return c, i + 1 + (nxt in (",", ":"))
    if nxt in (",", ":"):
        return c, i + 2
    if nxt in ADDR_CUES:
        return c, i + 1
    return None, 0


def _refs(body: List[str], bots: Sequence[str], focus: Optional[str]) -> Dict[str, Any]:
    """References in the message body: bot colours named (in order), a leader phrase, a pronoun for the player in
    focus, a second-person word."""
    s = " ".join(body)
    named = []
    for w in body:
        if w in bots and w not in named:
            named.append(w)
    pron = any(w in PRONOUNS for w in body) or any(p in s for p in PRONOUN_PHRASES)
    return {"named": named, "leader": bool(LEADER.search(s)), "pronoun": pron,
            "second": any(w in SECOND for w in body), "focus": focus if focus in bots else None}


def _pronoun_target(body: List[str], bots: Sequence[str], focus: Optional[str]) -> Optional[str]:
    """Who "him" / "this guy" means: the one bot the message names ("this guy red ... stop him"), else the player in
    focus."""
    named = list(dict.fromkeys(w for w in body if w in bots))
    if len(named) == 1:
        return named[0]
    return focus if focus in bots else None


def _calls(s: str):
    """The recruit verbs in ``s`` that are not negated ("dont rob red", "nobody rob red" ask nobody to act; VA5d), each
    with the words after it. "why not rob red" is a suggestion, not a negation."""
    for m in RECRUIT_VERB.finditer(s):
        before = s[:m.start()].split()
        if before and (before[-1] in NEGATED or before[-2:] in (["do", "not"], ["no", "one"])) and before[-2:] != ["why", "not"]:
            continue
        rest = s[m.end():].split()
        k = 0
        while k < len(rest) and k < 3 and rest[k] in FILLER:
            k += 1
        yield rest[k:]


def _recruit_targets(body: List[str], bots: Sequence[str], focus: Optional[str]) -> List[str]:
    """Targets an action verb points at ("rob orange", "get this guy", "go after the leader"); never "me". VA5d: a
    negated verb points at nobody, and "them" after a leader phrase ("whoever is winning, rob them") is the leader."""
    s = " ".join(body)
    out: List[str] = []
    for rest in _calls(s):
        win = " ".join(rest[:4])
        nxt = rest[0] if rest else ""
        if nxt in bots:
            out.append(nxt)
        elif LEADER.match(win) or win.startswith(("whoever", "the leader", "leader")):
            out.append("leader")
        elif nxt in ("them", "him") and LEADER.search(s):
            out.append("leader")
        elif nxt in PRONOUNS or win.startswith(PRONOUN_PHRASES):
            t = _pronoun_target(body, bots, focus)
            if t:
                out.append(t)
    return list(dict.fromkeys(out))


def _unknown_call(body: List[str]) -> bool:
    """VA5d: the message calls for action against a colour that is not in the game ("get green"): no such player."""
    return any(rest[:1] and rest[0] in NOT_PLAYING for rest in _calls(" ".join(body)))


CORRECTION = (("no", "wait"), ("wait", "no"), ("i", "mean"), ("i", "meant"), ("actually",), ("jk",), ("nvm",),
              ("nevermind",), ("never", "mind"), ("just", "kidding"), ("scratch", "that"), ("or", "rather"))
RETRACT = {("jk",), ("nvm",), ("nevermind",), ("never", "mind"), ("just", "kidding"), ("scratch", "that")}
RETRACT_FILLER = {"lol", "lmao", "lmfao", "haha", "hahaha", "xd", "ok", "okay"}  # what may follow a retraction
TARGETED = ("recruit", "accuse", "defend", "taunt", "question")


def read_rules(text: str, bots: Sequence[str], focus: Optional[str] = None) -> Dict[str, Any]:
    """The rules' reading. VA5d: a self-correction ("get red no wait blue", "rob blue, actually rob red") keeps its
    corrected part: when the words after the last correction name a player, they decide the targets (and the act,
    when they have one of their own). A retraction with nothing after it ("rob red jk", "red is winning, nvm") takes
    the message back: small talk, with no targets (not "other", which would send it to the model)."""
    whole = _read_rules(text, bots, focus)
    toks = [w.lstrip("@") for w in tokens(text) if w not in (",", ":", "!", ".", "?")]
    hits = [(i + len(c), c) for i in range(len(toks)) for c in CORRECTION if tuple(toks[i:i + len(c)]) == c]
    if not hits or whole["act"] not in TARGETED:
        return whole
    cut, marker = max(hits)
    tail = toks[cut:]
    if marker in RETRACT and all(w in RETRACT_FILLER for w in tail):
        return {**whole, "act": "smalltalk", "targets": []}
    if {"too", "also"} & set(tail) or ("as", "well") in zip(tail, tail[1:]):
        return whole  # "blue is winning, actually red is too" adds a player; it corrects nothing
    named = list(dict.fromkeys(w for w in tail if w in [b.lower() for b in bots]))
    lead = bool(LEADER.search(" ".join(tail)))
    if not named and not lead:
        return whole
    part = _read_rules(" ".join(tail), bots, focus)
    if part["act"] in TARGETED and part["targets"]:
        return {**whole, "act": part["act"], "targets": part["targets"]}
    return {**whole, "targets": named + (["leader"] if lead else [])}


def _read_rules(text: str, bots: Sequence[str], focus: Optional[str] = None) -> Dict[str, Any]:
    toks = tokens(text)
    bots = [b.lower() for b in bots]
    focus = focus.lower() if focus else None
    addr, i0 = _addressee(toks, bots)
    body = [w for w in toks[i0:] if w not in (",", ":", "!", ".")]
    words = [w for w in body if w != "?"]
    s = " ".join(words)
    ref = _refs(words, bots, focus)
    mentions = [w.lstrip("@") for w in toks if w.lstrip("@") in bots]
    mentions = list(dict.fromkeys(mentions))
    asked = "?" in toks
    first = next((w for w in words if w not in LEAD), "")  # VA5d: "bro whos even winning" is a question

    def out(act: str, targets: Sequence[str] = (), claim: Optional[str] = None) -> Dict[str, Any]:
        return {"act": act, "targets": list(dict.fromkeys(targets)), "addressee": addr, "mentions": mentions,
                "claim": claim, "src": "rules"}

    def about(second_is_addr: bool = True) -> List[str]:
        """Who the message is about: colours named in the body, else a leader phrase, else a pronoun or "u" for
        the player in focus; the addressee too when the message speaks to them in the second person."""
        t = list(ref["named"])
        if ref["leader"]:
            t.append("leader")
        if addr and ref["second"] and second_is_addr:
            t.insert(0, addr)
        if not t and ref["pronoun"]:
            p = _pronoun_target(body, bots, focus)
            if p:
                t.append(p)
        if not t and ref["second"] and not addr and ref["focus"]:
            t.append(ref["focus"])
        return t

    if not words:
        return out("other")
    if "<" in text or ">" in text or INJECT.search(s):
        return out("other")
    if APOLOGY.search(s):
        return out("apology")
    core = " ".join(w for w in words if w not in bots and w not in VOCATIVE and not w.startswith("@"))  # "gg red", "@green hi"
    if SMALL.match(core) or SMALL.match(s):
        return out("smalltalk")
    if AGREE.match(core) or AGREE.match(s):
        return out("agree")
    if re.match(r"(gg|ggs|good game|well played)\b", core) and not (TAUNT.search(s) or ACCUSE.search(s)
                                                                     or RECRUIT_VERB.search(s) or ref["named"] or "but" in words):
        return out("smalltalk")  # VA5d: "gg go next", "good game everyone, well played" (not "gg but red cheated")
    rec = _recruit_targets(words, bots, focus)
    if rec and not re.match(r"^(should|who should|can) i\b", s):
        return out("recruit", rec)
    if _unknown_call(words) and not ref["named"]:
        return out("recruit")  # VA5d: "get green": no such player (the reply asks who)
    if re.search(r"\bnot the threat\b", s) and ref["named"]:
        return out("accuse", ref["named"])
    if re.search(r"\b(worried about|watch out for|look at|talk about) \w+", s) and ref["named"]:
        return out("accuse", about())
    claim = _claim(s)
    player_q = first in ("why", "whyd", "what", "whats", "how") and (ref["second"] or ref["pronoun"] or ref["named"])
    if DEFEND.search(s) and not re.search(r"\b(is winning|s winning)\b", s) and not (player_q and not claim):
        t = list(ref["named"])
        if addr:
            t.insert(0, addr)
        if not t and (ref["pronoun"] or ref["second"]) and ref["focus"]:
            t.append(ref["focus"])
        return out("defend", t, claim)
    if (first in QUESTION_START or asked) and (GAME_WORDS.search(s) or ref["named"] or ref["pronoun"]
                                                or ref["second"] or ref["leader"]):
        if first in ("anyone", "any1", "anybody") or first in QUESTION_START or asked:
            if not (ACCUSE.search(s) and first not in QUESTION_START and not asked):
                return out("question", about())
    if TAUNT.search(s):
        t = about()
        if addr and addr not in t:
            t.insert(0, addr)
        return out("taunt", t)
    if ACCUSE.search(s) and (about() or addr):
        t = about()
        if addr and not t:
            t = [addr]
        return out("accuse", t)
    if ACCUSE.search(s) and any(w in NOT_PLAYING for w in words):
        return out("accuse")  # VA5d: "green is winning": no such player (the reply asks who)
    if re.search(r"\bwho (wants|wanna)\b", s):
        return out("question")
    return out("other")


def _claim(s: str) -> Optional[str]:
    """What the writer says about himself in a defence (stored for VA6; nothing reacts to it yet)."""
    if re.search(r"\bim not robbing\b", s):
        return "not_robbing"
    if re.search(r"\b(im not winning|not winning|how am i winning|im not (even close|the leader|the threat|the one)|"
                 r"losing|last place)\b", s):
        return "not_winning"
    if re.search(r"\b(broke|(only|like) \d+ cards|barely have)\b", s):
        return "few_cards"
    if re.search(r"\bim on \d+", s):
        return "low_points"
    return None


def question_kind(text: str) -> str:
    """What a question asks (the planner's answer; not part of the gated reading): who_winning, is_winning,
    longest_road, largest_army, points, cards, why, advice, plan, trade, turn or other."""
    s = " ".join(w for w in tokens(text) if w not in (",", ":", "!", ".", "?"))
    for kind, pat in (
            ("who_winning", r"\b(who|whos)\b.*\b(winning|in the lead|ahead|in first|leader|leading)\b|"
                            r"\bwhats the score\b|\bwho do yall think\b"),
            ("is_winning", r"\b(is|are) \w+ (winning|ahead|in the lead)\b|\bis (he|this guy) winning\b"),
            ("longest_road", r"\bwho (has|got) (the )?longest road\b"),
            ("largest_army", r"\bwho (has|got) (the )?(largest|biggest) army\b"),
            ("points", r"\bhow many (points|vp)\b"),
            ("cards", r"\bhow many (cards|dev cards)\b"),
            ("why", r"\b(why|whyd)\b|\bhow (are|r) u so\b|\bhow (is|are) (he|u) so\b"),
            ("advice", r"\b(should i|who should i)\b"),
            ("plan", r"\b(plan|what are u doing|what r u doing|what did \w+ (just )?do)\b"),
            ("trade", r"\b(trade|trading|wheat|ore|brick|wood|sheep|wool|got any)\b"),
            ("turn", r"\b(my turn|whose turn|whos turn)\b")):
        if re.search(pat, s):
            return kind
    return "other"


# ---------------------------------------------------------------------- the local model (messages the rules miss)
LLM_SYSTEM = """You read one chat message that a player wrote to the other players during a game of Catan, and say what it means. The players are red, blue, orange and white; the writer is white.
Answer with one line of JSON only: {"act": ACT, "targets": [...]}
- act: "recruit" (asks others to act against a player: rob, block, target, stop, gang up), "accuse" (says a player is winning or too strong), "defend" (says he is not the threat, or asks to be left alone), "taunt" (trash talk), "question" (asks something about the game), "agree", "apology", "smalltalk" (greetings, gg, chatter) or "other".
- targets: the players the message is about as opponents (accused, recruited against, taunted, blamed or asked about), never white; "leader" for whoever is winning; [] if none.
Examples:
orange kinda sus ngl -> {"act": "accuse", "targets": ["orange"]}
someone deal with red -> {"act": "recruit", "targets": ["red"]}
blue u r washed -> {"act": "taunt", "targets": ["blue"]}
nobody is even close to me lol -> {"act": "taunt", "targets": []}
y is everyone after me -> {"act": "defend", "targets": []}
what is orange even doing -> {"act": "question", "targets": ["orange"]}
whatever u say red -> {"act": "agree", "targets": []}
red my fault -> {"act": "apology", "targets": []}
gl red -> {"act": "smalltalk", "targets": []}
red likes pizza -> {"act": "other", "targets": []}"""


def llm_messages(text: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": f"Message: {text}"}]


def unread(reading: Dict[str, Any], text: str) -> bool:
    """Worth asking the model: the rules found no act, but the message names a player or points at one ("him",
    "this guy"). Other unread messages stay "other" (a misread there changes nothing who answers)."""
    toks = tokens(text)
    s = " ".join(toks)
    return reading["act"] == "other" and not INJECT.search(s) and "<" not in text and (
        bool(reading["mentions"]) or any(w in PRONOUNS for w in toks) or any(p in s for p in PRONOUN_PHRASES))


def check(text: str, raw: Optional[str], rules: Dict[str, Any], bots: Sequence[str], focus: Optional[str]
          ) -> Optional[Dict[str, Any]]:
    """The model's reading, kept only if it is clean JSON whose act is known and whose targets the message supports
    (bots it names, the player in focus when it uses a pronoun, "leader" when it says whoever's winning). The
    addressee always comes from the rules (an address is a matter of where the name stands)."""
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict) or d.get("act") not in ACTS or not isinstance(d.get("targets", []), list):
        return None
    toks = tokens(text)
    s = " ".join(toks)
    ok = set(rules["mentions"]) | ({"leader"} if LEADER.search(s) else set())
    if focus and focus.lower() in bots and (any(w in PRONOUNS | SECOND for w in toks)
                                            or any(p in s for p in PRONOUN_PHRASES)):
        ok.add(focus.lower())
    targets = [str(t).lower() for t in d.get("targets") or []]
    if not all(t in ok for t in targets):
        return None
    if d["act"] in ("agree", "apology", "smalltalk", "other"):
        targets = []
    return {**rules, "act": d["act"], "targets": list(dict.fromkeys(targets)), "src": "model"}


def read(text: str, bots: Sequence[str], focus: Optional[str] = None,
         llm: Optional[Callable[[str], Optional[str]]] = None) -> Dict[str, Any]:
    """The served reading: the rules, then (for a message they can't read) the local model's checked JSON."""
    r = read_rules(text, bots, focus)
    if llm is None or not unread(r, text):
        return r
    return check(text, llm(text), r, [b.lower() for b in bots], focus) or r
