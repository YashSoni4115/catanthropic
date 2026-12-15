"""Spec VA8d: what each engine hears (docs/voice.md, Spec VA8d). A bot's served line becomes its spoken text through
``tts.speakable``; then each engine gets that text with its pronunciation overrides, inside its ``synth`` (so under
``tts.SYNTH_LOCK``, on the process's one synthesis thread):

- Kokoro (misaki G2P): the word in misaki's inline-phoneme form ``[word](/phonemes/)`` (``for_kokoro``);
- Piper (espeak): the word respelled so espeak reads it right ("cloze", "yooz", "wun"), in place (``for_piper``);
- MeloTTS: its own English front end (``melo_g2p``, installed over mlx-audio's in the sidecar): whole contractions,
  CMUdict's first reading (the one MeloTTS was trained on) with the "y" sound kept, and the overrides.

An override is either a heteronym's sense, decided from the words around it (``HETERONYMS``: every engine gets the
decided reading), or a fixed reading for one engine that gets a word wrong (``FIXED``). Pure functions of the spoken
text and the engine: the served text never changes. Every override and its reason is in docs/voice.md (VA8d).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

# In the TTS cache key: audio made before any change to this module (its tables or rules) is never served after it.
VERSION = "va8d-" + hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]
ENGINES = ("kokoro-us", "kokoro-gb", "piper", "melo")


class Say(NamedTuple):
    """One pronunciation in two notations, American as CMUdict ARPAbet with stress digits (MeloTTS's input as is,
    Kokoro's American G2P through ``misaki_us``) and British in misaki's British notation (Kokoro's British G2P as is),
    and how Piper gets it: ``piper``, a respelling that Piper's espeak reads as this in every context, or None when
    espeak reads the word itself this way in every context (a test checks both in 12 contexts: espeak has its own
    rules, e.g. "to desert" is its verb). (A raw phoneme block would cut the line where it stands: espeak reads the
    text on each side alone, so "twice in a [[row]]" ends in the letter "A".)"""
    us: str
    gb: str
    piper: Optional[str] = None


# ---------------------------------------------------------------------------------------------- notations
_ARPA_MISAKI = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "W", "AY": "I", "EH": "ɛ", "ER": "ɜɹ", "EY": "A",
                "IH": "ɪ", "IY": "i", "OW": "O", "OY": "Y", "UH": "ʊ", "UW": "u", "B": "b", "CH": "ʧ", "D": "d",
                "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ", "K": "k", "L": "l", "M": "m", "N": "n",
                "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j",
                "Z": "z", "ZH": "ʒ"}
_MISAKI_ESPEAK = (("ʤ", "dʒ"), ("ʧ", "tʃ"), ("ɛː", "eə"), ("ɪə", "iə"), ("ᵊ", "ə"), ("A", "eɪ"), ("I", "aɪ"),
                  ("Q", "əʊ"), ("O", "əʊ"), ("W", "aʊ"), ("Y", "ɔɪ"))


def misaki_us(arpa: str) -> str:
    """CMUdict ARPAbet -> misaki's American notation (stress mark just before the vowel, as misaki writes it)."""
    out = []
    for p in arpa.split():
        base, digit = (p[:-1], p[-1]) if p[-1].isdigit() else (p, "")
        ph = "ə" if (base, digit) == ("AH", "0") else "əɹ" if (base, digit) == ("ER", "0") else _ARPA_MISAKI[base]
        out.append({"1": "ˈ", "2": "ˌ"}.get(digit, "") + ph)
    return "".join(out)


def espeak_ipa(gb: str) -> str:
    """misaki's British notation -> espeak's (Piper's phonemes: en-gb-x-rp)."""
    for a, b in _MISAKI_ESPEAK:
        gb = gb.replace(a, b)
    return gb


def notation(say: Say, engine: str) -> str:
    """The reading in the engine's own notation."""
    if engine == "kokoro-us":
        return misaki_us(say.us)
    if engine == "kokoro-gb":
        return say.gb
    if engine == "piper":  # what espeak should make of it (Piper itself gets ``say.piper``, a respelling)
        return espeak_ipa(say.gb)
    if engine == "melo":
        return say.us
    raise ValueError(f"unknown engine {engine!r}")


# ---------------------------------------------------------------------------------------------- context
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[.,!?;:]+")  # a hyphenated compound is one word: no override


class Ctx(NamedTuple):
    """A word in its line: the line's tokens (words and punctuation runs), lowercased and as written, and its index."""
    low: Tuple[str, ...]
    raw: Tuple[str, ...]
    i: int

    def p(self, k: int = 1) -> str:
        """The k-th token before ("" past the start)."""
        return self.low[self.i - k] if self.i - k >= 0 else ""

    def n(self, k: int = 1) -> str:
        """The k-th token after ("" past the end)."""
        return self.low[self.i + k] if self.i + k < len(self.low) else ""


def tokens(text: str) -> Tuple[List["re.Match[str]"], Tuple[str, ...], Tuple[str, ...]]:
    ms = list(_TOKEN.finditer(text))
    return ms, tuple(m.group(0).lower() for m in ms), tuple(m.group(0) for m in ms)


_DET = frozenset("a an the my your ur his her their our its this that these those no any some every each what which "
                 "whose".split())
_SUBJ = frozenset("i you u he she we they it red blue orange white who ya y'all yall everyone nobody somebody someone "
                  "everybody".split())
_MODAL = frozenset("to will 'll would could should can can't cant cannot might must may shall gonna gotta wanna let's "
                   "lets please pls don't dont didn't didnt won't wont doesn't do does did i'll you'll we'll they'll "
                   "he'll she'll i'd we'd you'd they'd better".split())
_OBJ = frozenset("it them this that the a an my your ur his her our their me us you u him everything".split())


def _close(c: Ctx) -> str:
    degree = {"so", "too", "very", "real", "really", "pretty", "super", "kinda", "quite", "was", "is", "are", "were",
              "be", "been", "even", "that's", "it's", "its", "am", "how", "getting", "gets", "got", "this",
              "come", "came", "comes", "coming", "stay", "stays", "stayed", "seems", "looks", "sounds", "feels"}
    p = c.p(2) if c.p() == "not" else c.p()  # "do not close the trade", "red is not close": the word before "not"
    copula = p in degree or p.endswith(("'s", "'re", "'m"))  # "I'm close this time", "red's close", "they're close"
    if p in _MODAL or (c.n() in _OBJ | {"out", "up", "down", "off", "deal", "trade"} and not copula):
        return "shut"
    return "near"


def _use(c: Ctx) -> str:
    noun = _DET | {"of", "in", "for", "much", "it's", "what's", "good", "great", "better", "best", "first", "fair",
                   "full", "free", "single", "any"}
    return "noun" if c.p() in noun or c.n() == "of" else "verb"  # "make use of": the noun


def _discard(c: Ctx) -> str:
    return "noun" if c.p() in _DET or c.n() in {"pile", "phase"} else "verb"


def _row(c: Ctx) -> str:
    return "fight" if c.p() == "a" and c.p(2) in {"had", "have", "has", "having"} else "line"


def _does(c: Ctx) -> str:
    """The plural of doe only after "the", or after "these" or "those" with nothing after it that could be the verb's
    subject ("those does ran"). "how many does anyone have", "which of these does he need", "only 8 does", "what a
    six does": the verb."""
    if c.p() == "the":
        return "deer"
    after = {"", ".", ",", "!", "?", "and", "or", "in", "on", "at", "near", "by", "are", "were", "ran", "run", "graze",
             "grazing", "eat", "ate", "eating", "walked"}
    return "deer" if c.p() in {"these", "those"} and c.n() in after else "verb"


def _live(c: Ctx) -> str:
    if c.n() in {"footage", "stream", "streaming", "game", "action", "chat", "reaction", "update", "updates",
                 "commentary", "broadcast", "feed", "coverage", "wire", "show", "music", "audience"}:
        return "adj"
    if c.p() in {"go", "going", "went", "gone", "goes", "we're", "i'm", "is", "are", "be", "it's", "its", "they're",
                 "you're", "he's", "she's", "was", "were", "still", "being"} \
            and c.n() in {"", ".", "!", "?", ",", "now", "right", "again"}:
        return "adj"
    if c.p() in _SUBJ and c.p(2) in {"are", "is", "am", "was", "were", "aren't", "isn't", "wasn't", "weren't"}:
        return "adj"  # "are you live", "is it live" ("where do you live": the verb)
    return "verb"


def _record(c: Ctx) -> str:
    if c.p() in _MODAL or (c.n() in _OBJ and c.p() not in _DET | {"for", "new", "world", "track", "off", "on", "of"}):
        return "verb"
    return "noun"


def _read(c: Ctx) -> Optional[str]:
    if c.p() in {"just", "never", "ever"} and c.p(2) in {"", ".", "!", "?", ",", "and", "then", "pls", "please"}:
        return "present"  # "just read the room": an order, not "I just read it"
    if c.p() in {"have", "has", "had", "i've", "ive", "you've", "we've", "they've", "already", "was", "were", "been",
                 "is", "are", "be", "being", "get", "got", "just", "never", "ever", "well"}:
        return "past"
    if c.p() in _MODAL or c.p() in {"", ".", "!", "?", ",", "and", "then", "pls"}:
        return "present"
    if c.p() in _SUBJ:
        return "present" if c.p(2) in _MODAL else "past"
    return None


def _lead(c: Ctx) -> str:
    metal = {"pipe", "pipes", "poisoning", "paint", "pencil", "pencils", "balloon", "weight", "weights", "lined"}
    return "metal" if c.n() in metal else "guide"


def _wound(c: Ctx) -> Optional[str]:
    if c.p() in _DET | {"flesh", "deep", "old", "open", "fresh", "head", "stab", "bullet", "battle"}:
        return "injury"
    if c.n() in {"up", "around", "round", "down", "through", "back", "along"} or c.p() in {"road", "roads", "river",
                                                                                         "path", "trail"}:
        return "wind_past"
    return None


def _tear(c: Ctx) -> Optional[str]:
    if (c.p() == "a" and c.p(2) == "on") or (c.p() == "and" and c.p(2) == "wear"):
        return "rip"  # "on a tear" (a run of wins), "wear and tear"
    if c.p() in {"a", "single", "one", "shed", "the", "my", "your", "no", "of"}:
        return "cry"
    if c.p() in _MODAL or c.n() in _OBJ | {"up", "down", "apart", "off", "through", "into", "open", "out"} \
            or (c.n() == "in" and c.n(2) in {"half", "two", "pieces"}):
        return "rip"
    if c.n() in {"for", "drop", "drops", "rolls", "rolled", "rolling", "fell", "falls", "jerker"}:
        return "cry"
    return None


def _minute(c: Ctx) -> str:
    tiny = {"chance", "chances", "amount", "amounts", "detail", "details", "difference", "differences", "fraction",
            "edge", "odds", "advantage", "lead", "margin", "change", "changes", "error", "errors", "risk"}
    return "tiny" if c.n() in tiny else "time"


def _present(c: Ctx) -> str:
    if c.p() in _MODAL | {"i", "we", "they", "you", "u", "let", "me"} \
            and c.n() in {"my", "our", "your", "ur", "the", "this", "that", "it", "a", "an", "you", "u", "them", "to"}:
        return "verb"  # "I'll present my offer", "I present to you"
    return "noun"


def _object(c: Ctx) -> Optional[str]:
    if c.p() in _DET | {"an"}:
        return "noun"
    if c.n() in {"all", "to", "if", "when", "strongly"} or c.p() in _SUBJ | _MODAL:
        return "verb"
    return None


def _content(c: Ctx) -> Optional[str]:
    if c.p() in _DET | {"of", "more", "good", "great", "new", "free", "bonus", "extra", "original"}:
        return "noun"
    if c.p() in {"i'm", "am", "i", "be", "feel", "feeling", "so", "quite", "pretty", "very", "was", "is", "are",
                 "we're", "perfectly", "totally", "fully", "kinda", "less", "being", "stay", "stayed"} \
            or c.n() in {"with", "to"}:
        return "adj"
    return None


def _desert(c: Ctx) -> str:
    if c.p() in _DET:
        return "noun"  # "the desert", "back to the desert you go"
    if c.n() in {"me", "us", "him", "her", "them", "you", "u"} or (
            c.n() in {"the", "your", "ur", "my", "our", "their", "his", "her", "this", "that"}
            and c.n(2) in {"team", "alliance", "pact", "squad", "group", "party", "cause", "ship", "crew", "side"}):
        return "verb"  # "don't desert me", "desert the team"
    if c.p() in {"on", "in", "into", "near", "to", "from", "onto", "off"}:
        return "noun"  # "move the robber to desert": the tile
    if c.p() in (_MODAL - {"to"}) | _SUBJ | {"never"}:
        return "verb"
    return "noun"  # in this game, the desert tile


def _produce(c: Ctx) -> str:
    if c.p() in {"fresh", "organic", "local", "the", "of", "some", "farm"} and c.n() not in {"more", "less", "any",
                                                                                         "nothing", "anything"}:
        return "noun"
    return "verb"


def _project(c: Ctx) -> Optional[str]:
    if c.p() in _DET | {"side", "pet", "group", "big", "new", "school"}:
        return "noun"
    if c.p() in _MODAL | _SUBJ and c.n() in {"that", "this", "it", "the", "a", "confidence", "power", "strength"}:
        return "verb"
    return None


def _refuse(c: Ctx) -> str:
    if c.p() in {"the", "of", "some", "household"} and c.n() not in {"to", "it", "this", "that", "your", "ur", "my",
                                                                    "any", "every", "all"}:
        return "noun"
    return "verb"


def _dove(c: Ctx) -> Optional[str]:
    if c.p() in _DET | {"peace", "like", "mourning", "turtle"}:
        return "bird"  # "a dove in the sky"
    if c.n() in {"in", "into", "for", "on", "onto", "right", "straight", "at", "headfirst", "deep", "back", "under",
                 "off", "out", "down", "through"} or c.p() in _SUBJ | {"just", "then"}:
        return "dived"  # "white dove in": the player white
    return None


def _polish(c: Ctx) -> str:
    if c.raw[c.i][:1].isupper() and c.i > 0 and c.p() not in {".", "!", "?"}:
        return "nation"
    if c.n() in {"sausage", "sausages", "food", "people", "guy", "girl", "flag", "vodka", "language", "accent",
                 "name", "friend", "dumplings"}:
        return "nation"
    return "shine"


def _learned(c: Ctx) -> str:
    if c.p() in {"a", "very", "most", "the", "more"} and c.n() not in {"from", "that", "my", "to", "a", "the", "it",
                                                                      "how", "nothing"}:
        return "adj"
    return "past"


def _aged(c: Ctx) -> str:
    if c.p() in {"the", "an", "elderly"} and c.n() in {"", ".", ",", "!", "and", "man", "woman", "people", "person"}:
        return "old"
    return "past"


def _wind(c: Ctx) -> str:
    if c.n() in {"up", "down"} or (c.n() in _OBJ and c.n(2) in {"up", "down", "back", "around"}) \
            or (c.p() in _MODAL and c.n() in _OBJ | {"back", "around"}):
        return "turn"
    return "air"


def _bow(c: Ctx) -> str:
    if (c.n() == "and" and c.n(2) in {"arrow", "arrows"}) or c.n() in {"tie", "ties", "string", "strings", "hunting"} \
            or c.p() in {"rain", "cross", "long"}:
        return "ribbon"  # ("take a bow and go": the bend)
    return "bend"


def _one(c: Ctx) -> str:
    return "one"


class Heteronym(NamedTuple):
    senses: Dict[str, Say]
    rule: Callable[[Ctx], Optional[str]]
    why: str


# Spec VA8d's list plus "discard" (a noun and a verb in the game's own lines). Readings from CMUdict and misaki's
# lexicons (tests check every one against them); the rule decides the sense from the neighbouring words, or returns
# None when it can't tell (then the engine decides, and the audit counts an undecided occurrence as a failure).
HETERONYMS: Dict[str, Heteronym] = {
    "close": Heteronym({"near": Say("K L OW1 S", "klˈQs", "cloce"), "shut": Say("K L OW1 Z", "klˈQz", "cloze")}, _close,
                       "near (kloʊs) unless it takes an object or follows a modal (kloʊz); Kokoro said kloʊz in "
                       "\"deadass close, but\", Piper and MeloTTS kloʊs in \"close the trade\""),
    "use": Heteronym({"noun": Say("Y UW1 S", "jˈuːs", "yooce"), "verb": Say("Y UW1 Z", "jˈuːz", "yooz")}, _use,
                     "a noun after a determiner (\"no use for\"), else a verb; Piper said juːs in \"use the trade "
                     "button\""),
    "discard": Heteronym({"verb": Say("D IH0 S K AA1 R D", "dɪskˈɑːd"),
                          "noun": Say("D IH1 S K AA0 R D", "dˈɪskɑːd", "dis card")}, _discard,
                         "a verb in the game's lines (\"I gotta discard\"); a noun after a determiner"),
    "row": Heteronym({"line": Say("R OW1", "ɹˈQ"), "fight": Say("R AW1", "ɹˈW", "rau")}, _row,
                     "\"in a row\" (roʊ); \"had a row\" (raʊ, a quarrel)"),
    "does": Heteronym({"verb": Say("D AH1 Z", "dˈʌz"), "deer": Say("D OW1 Z", "dˈQz", "doze")}, _does,
                      "the verb (dʌz); the plural of doe only after \"the\", or after \"these\" or \"those\" with no "
                      "subject after it"),
    "live": Heteronym({"verb": Say("L IH1 V", "lˈɪv", "liv"), "adj": Say("L AY1 V", "lˈIv", "lyve")}, _live,
                      "the verb (lɪv), the adjective before \"footage\", \"stream\" and the like or in \"are you "
                      "live\" (laɪv); MeloTTS said laɪv in \"red will live\""),
    "record": Heteronym({"noun": Say("R EH1 K ER0 D", "ɹˈɛkɔːd", "reckord"),
                         "verb": Say("R IH0 K AO1 R D", "ɹɪkˈɔːd", "rekord")},
                        _record, "the noun (\"for the record\"), the verb with an object or after a modal"),
    "read": Heteronym({"present": Say("R IY1 D", "ɹˈiːd"), "past": Say("R EH1 D", "ɹˈɛd", "red")}, _read,
                      "past after a subject or \"have\" (rɛd), present at the start or after a modal (riːd); Piper "
                      "said riːd in \"I read that coming\", MeloTTS rɛd in \"read the room\""),
    "lead": Heteronym({"guide": Say("L IY1 D", "lˈiːd"), "metal": Say("L EH1 D", "lˈɛd", "led")}, _lead,
                      "liːd (\"in the lead\"), the metal only before \"pipe\", \"paint\" and the like; MeloTTS said "
                      "lɛd in \"lead the way\""),
    "wound": Heteronym({"injury": Say("W UW1 N D", "wˈuːnd"), "wind_past": Say("W AW1 N D", "wˈWnd", "wownd")}, _wound,
                       "the injury after a determiner (wuːnd), the past of wind before \"around\", \"up\" and the "
                       "like (waʊnd); Kokoro and Piper said wuːnd in \"my road wound around\""),
    "tear": Heteronym({"rip": Say("T EH1 R", "tˈɛː", "tare"), "cry": Say("T IH1 R", "tˈɪə", "tier")}, _tear,
                      "rip with an object or after a modal (tɛr), a teardrop after \"a\" (tɪr); Piper said tɪə in "
                      "\"tear it down\", MeloTTS tɛr in \"a tear for\""),
    "minute": Heteronym({"time": Say("M IH1 N AH0 T", "mˈɪnɪt"), "tiny": Say("M AY0 N UW1 T", "mInjˈuːt", "my newt")},
                        _minute, "the time (mɪnɪt), tiny before \"chance\", \"amount\" and the like (maɪˈnjuːt); every "
                        "engine said mɪnɪt in \"a minute chance\""),
    "present": Heteronym({"noun": Say("P R EH1 Z AH0 N T", "pɹˈɛzᵊnt", "prezzent"),
                          "verb": Say("P R IY0 Z EH1 N T", "pɹɪzˈɛnt", "prezent")},
                         _present, "the verb after a subject or modal with an object (prɪˈzɛnt), else the noun"),
    "object": Heteronym({"noun": Say("AA1 B JH EH0 K T", "ˈɒbʤɛkt"),
                         "verb": Say("AH0 B JH EH1 K T", "əbʤˈɛkt", "abjekt")},
                        _object, "the noun after a determiner, the verb after a subject or before \"to\", \"all\"; "
                        "Piper said ˈɒbdʒɛkt in \"object all you want\""),
    "content": Heteronym({"adj": Say("K AH0 N T EH1 N T", "kəntˈɛnt", "contènt"),
                          "noun": Say("K AA1 N T EH0 N T", "kˈɒntɛnt", "kontent")},
                         _content, "satisfied after \"I'm\", \"so\", \"feel\" (kənˈtɛnt), the noun after a "
                         "determiner; Piper and MeloTTS said ˈkɒntɛnt in \"I'm content\""),
    "desert": Heteronym({"noun": Say("D EH1 Z ER0 T", "dˈɛzət", "dezzert"),
                         "verb": Say("D IH0 Z ER1 T", "dɪzˈɜːt", "dessert")}, _desert,
                        "the tile after a determiner (ˈdɛzərt), the verb after a subject or modal or before \"me\", "
                        "\"the team\" and the like (dɪˈzɜrt); MeloTTS said the noun in \"don't desert me\""),
    "produce": Heteronym({"verb": Say("P R AH0 D UW1 S", "pɹədjˈuːs", "prəduce"),
                          "noun": Say("P R OW1 D UW0 S", "pɹˈɒdjuːs", "prodduce")},
                         _produce, "the verb (hexes produce), the noun after \"fresh\", \"the\"; Piper said the verb "
                         "in \"fresh produce\""),
    "project": Heteronym({"noun": Say("P R AA1 JH EH0 K T", "pɹˈɒʤɛkt", "prodject"),
                          "verb": Say("P R AH0 JH EH1 K T", "pɹəʤˈɛkt", "projèct")},
                         _project, "the noun after a determiner, the verb after a subject or modal with an object"),
    "refuse": Heteronym({"verb": Say("R IH0 F Y UW1 Z", "ɹɪfjˈuːz", "refuze"),
                         "noun": Say("R EH1 F Y UW2 S", "ɹˈɛfjuːs", "reffewce")},
                        _refuse, "the verb, the noun (rubbish) after \"the\" with no object; MeloTTS dropped its y"),
    "dove": Heteronym({"dived": Say("D OW1 V", "dˈQv", "doave"), "bird": Say("D AH1 V", "dˈʌv", "duv")}, _dove,
                      "dived before \"in\", \"into\" and the like (doʊv), the bird after a determiner (dʌv); MeloTTS "
                      "said dʌv in \"I dove in\""),
    "polish": Heteronym({"shine": Say("P AA1 L IH0 SH", "pˈɒlɪʃ", "pollish"),
                         "nation": Say("P OW1 L IH0 SH", "pˈQlɪʃ", "Polish")},
                        _polish, "shine (ˈpɑlɪʃ); Polish (ˈpoʊlɪʃ) when capitalised mid-line or before \"sausage\" "
                        "and the like; every engine said ˈpɑlɪʃ in \"polish sausage\" (Piper reads the shine as "
                        "\"pollish\": espeak says the nation for a capital P, as at the start of a line)"),
    "blessed": Heteronym({"one": Say("B L EH1 S T", "blˈɛst")}, _one,
                         "one syllable (blɛst), as in \"blessed roll\"; MeloTTS said ˈblɛsɪd"),
    "cursed": Heteronym({"one": Say("K ER1 S T", "kˈɜːst")}, _one,
                        "one syllable (kɜrst), as Yash asked; Kokoro said ˈkɜrsəd everywhere"),
    "learned": Heteronym({"past": Say("L ER1 N D", "lˈɜːnd", "lernd"),
                          "adj": Say("L ER1 N IH0 D", "lˈɜːnɪd", "learnid")}, _learned,
                         "the past (lɜrnd); the adjective (ˈlɜrnɪd) only as \"a learned ...\"; MeloTTS said ˈlɜrnɪd "
                         "in \"I learned my lesson\""),
    "aged": Heteronym({"past": Say("EY1 JH D", "ˈAʤd"), "old": Say("EY1 JH IH0 D", "ˈAʤɪd", "aijid")}, _aged,
                      "eɪdʒd (\"aged like milk\"); ˈeɪdʒɪd only as \"the aged\""),
    "beloved": Heteronym({"one": Say("B IH0 L AH1 V D", "bɪlˈʌvd")}, _one,
                         "bɪˈlʌvd (\"my beloved wheat\"); every engine said it"),
    "wind": Heteronym({"air": Say("W IH1 N D", "wˈɪnd", "wynd"), "turn": Say("W AY1 N D", "wˈInd", "wined")}, _wind,
                      "the air (wɪnd), the verb before \"up\", \"down\" (waɪnd); MeloTTS said waɪnd in "
                      "\"the wind is\""),
    "bow": Heteronym({"bend": Say("B AW1", "bˈW", "bough"), "ribbon": Say("B OW1", "bˈQ", "beau")}, _bow,
                     "bend (baʊ, \"take a bow\"), the weapon or ribbon before \"and arrow\", \"tie\" (boʊ); Kokoro "
                     "and Piper said boʊ in \"take a bow\""),
}


class Fixed(NamedTuple):
    say: Say
    engines: FrozenSet[str]
    why: str


# Words an engine gets wrong in every context: that engine reads them as given (the others are right as they are).
_K, _P, _M = frozenset({"kokoro-us", "kokoro-gb"}), frozenset({"piper"}), frozenset({"melo"})
FIXED: Dict[str, Fixed] = {
    "re": Fixed(Say("R IY1", "ɹˈiː"), _K | _M,
                "\"gg no re\": re is short for rematch, said ree (Wiktionary /ɹiː/); Kokoro and MeloTTS said reɪ"),
    "ugh": Fixed(Say("AH1 G", "ˈʌɡ"), frozenset({"kokoro-us"}),
                 "Wiktionary /ʌ(ɡ)/; Kokoro's American G2P said ʌh"),
    "yeah": Fixed(Say("Y AE1", "jˈɛə", "yair"), _P, "Wiktionary /jɛ(ə)/, /jæ/; Piper's espeak said jɛh"),
    # espeak's "one" is wɒn (Wiktionary: British dialectal); the RP and American word is wʌn, and the Piper voices are
    # a Canadian, a New York and an Australian speaker: Piper reads "wun". Numbers that read as "one" too (for_piper).
    "one": Fixed(Say("W AH1 N", "wˈʌn", "wun"), _P, "Wiktionary RP and GA /wʌn/; Piper's espeak said wɒn"),
    "one's": Fixed(Say("W AH1 N Z", "wˈʌnz", "wun's"), _P, "one plus 's (see one)"),
    "everyone": Fixed(Say("EH1 V R IY0 W AH2 N", "ˈɛvɹɪwˌʌn", "everywun"), _P, "Wiktionary /ˈɛv.ɹi.wʌn/ (see one)"),
    "anyone": Fixed(Say("EH1 N IY0 W AH2 N", "ˈɛnɪwˌʌn", "anywun"), _P, "Wiktionary /ˈɛn.i.wʌn/ (see one)"),
    "someone": Fixed(Say("S AH1 M W AH2 N", "sˈʌmwˌʌn", "somewun"), _P, "Wiktionary /ˈsʌm.wʌn/ (see one)"),
    "ones": Fixed(Say("W AH1 N Z", "wˈʌnz", "wuns"), _P, "one plus s (see one)"),
    "anyone's": Fixed(Say("EH1 N IY0 W AH2 N Z", "ˈɛnɪwˌʌnz", "anywun's"), _P, "anyone plus 's (see one)"),
    "everyone's": Fixed(Say("EH1 V R IY0 W AH2 N Z", "ˈɛvɹɪwˌʌnz", "everywun's"), _P, "everyone plus 's (see one)"),
    "someone's": Fixed(Say("S AH1 M W AH2 N Z", "sˈʌmwˌʌnz", "somewun's"), _P, "someone plus 's (see one)"),
    "white's": Fixed(Say("W AY1 T S", "wˈIts", "whites"), _P, "white plus 's is waɪts; Piper's espeak wrote waɪtz"),
    "putting": Fixed(Say("P UH1 T IH0 NG", "pˈʊtɪŋ"), _M,
                     "put plus -ing (Wiktionary /ˈpʊtɪŋ/); CMUdict's first reading, MeloTTS's, is the golf "
                     "putt ˈpʌtɪŋ"),
    "kinda": Fixed(Say("K AY1 N D AH0", "kˈIndə"), _M,
                   "kind of (Wiktionary US /ˈkaɪndə/); CMUdict's first reading, MeloTTS's, is kɪndə"),
    "haha": Fixed(Say("HH AA0 HH AA1", "hɑːhˈɑː"), _M, "ha twice (Wiktionary ha /hɑː/); MeloTTS guessed hɑhə"),
    "deadass": Fixed(Say("D EH1 D AE2 S", "dˈɛdˌæs"), _M, "dead plus ass; MeloTTS guessed dɛdəs"),
    "bruh": Fixed(Say("B R AH1", "bɹˈʌ"), _M, "Wiktionary /bɹʌ/; MeloTTS guessed bru"),
    "shoulda": Fixed(Say("SH UH1 D AH0", "ʃˈʊdə"), _M, "Wiktionary /ˈʃʊdə/; MeloTTS guessed ʃoʊldə"),
    "congrats": Fixed(Say("K AH0 N G R AE1 T S", "kənɡɹˈats"), _M,
                      "Wiktionary /kənˈɡɹæts/; MeloTTS guessed ˈkɑnɡræts"),
    "hmm": Fixed(Say("HH AH0 M", "hm"), _M, "Wiktionary /hm̩/; MeloTTS guessed hʌm (hum)"),
    "even": Fixed(Say("IY1 V AH0 N", "ˈiːvən"), _M,
                  "Wiktionary /ˈiːvən/ [ˈɪi̯vn̩]; CMUdict's reading, MeloTTS's, has a short i (ˈivɪn), which only "
                  "CMUdict gives"),
    "personal": Fixed(Say("P ER1 S AH0 N AH0 L", "pˈɜːsənəl"), _M,
                      "Wiktionary /ˈpɝ.sə.nəl/ (RP /ˈpɜː.sə.nəl/); CMUdict's reading, MeloTTS's, has short i's "
                      "(ˈpɜrsɪnɪl), which only CMUdict gives"),
}


def choice(low: Sequence[str], raw: Sequence[str], i: int, engine: str) -> Optional[Tuple[str, str, Say]]:
    """The override for token ``i`` in ``engine``: (word, sense or "fixed", reading), or None (the engine decides)."""
    w = low[i]
    h = HETERONYMS.get(w)
    if h is not None:
        sense = h.rule(Ctx(tuple(low), tuple(raw), i))
        return (w, sense, h.senses[sense]) if sense is not None else None
    f = FIXED.get(w)
    if f is not None and engine in f.engines:
        return w, "fixed", f.say
    return None


def _marked(spoken: str, engine: str, fmt: Callable[[str, str], str]) -> str:
    ms, low, raw = tokens(spoken)
    out, last = [], 0
    for i, m in enumerate(ms):
        c = choice(low, raw, i, engine)
        if c is not None:
            out += [spoken[last:m.start()], fmt(m.group(0), notation(c[2], engine))]
            last = m.end()
    return "".join(out) + spoken[last:] if out else spoken


def for_kokoro(spoken: str, british: bool) -> str:
    """Kokoro's input: each overridden word as ``[word](/phonemes/)`` (misaki keeps the word for its POS tagging)."""
    return _marked(spoken, "kokoro-gb" if british else "kokoro-us", lambda w, ps: f"[{w}](/{ps}/)")


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    """0-999 in words, as espeak's British English reads them ("21" -> "twenty one", "105" -> "one hundred and
    five")."""
    if n >= 100:
        return f"{_ONES[n // 100]} hundred" + (f" and {number_words(n % 100)}" if n % 100 else "")
    return _ONES[n] if n < 20 else _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])


def _is_number(m: "re.Match[str]", text: str) -> bool:
    """A whole number up to 999, not part of a decimal, a time or a grouped number ("2.5", "10:31", "1,000"), with no
    leading zero ("01") and no sign ("-1": espeak reads the sign only beside the digits)."""
    return bool(re.fullmatch(r"0|[1-9]\d{0,2}", m.group(0))) and not re.match(r"[.:,]\d", text[m.end():m.end() + 2]) \
        and not re.search(r"(\d[.:,]|[-+−])$", text[max(0, m.start() - 2):m.start()])


def _respelled(c: Optional[Tuple[str, str, Say]], written: str) -> Optional[str]:
    if c is None or c[2].piper is None:
        return None
    r = c[2].piper
    return r[:1].upper() + r[1:] if written[:1].isupper() else r


def for_piper(spoken: str) -> str:
    """Piper's input: each overridden word respelled so espeak reads it right (``Say.piper``), in place, so espeak
    still reads the whole line at once (its stops, pauses and weak forms stay its own). A number up to 999 whose words
    include a respelled one ("1", "21", "100": "one") is written as those words."""
    ms, low, raw = tokens(spoken)
    out, last = [], 0
    for i, m in enumerate(ms):
        if _is_number(m, spoken):
            ws = number_words(int(m.group(0))).split()
            rs = [_respelled(choice((w,), (w,), 0, "piper"), w) for w in ws]
            new = " ".join(r or w for r, w in zip(rs, ws)) if any(rs) else None
        else:
            new = _respelled(choice(low, raw, i, "piper"), m.group(0))
        if new is not None:
            out += [spoken[last:m.start()], new]
            last = m.end()
    return "".join(out) + spoken[last:] if out else spoken


def ensure_fallback(g2p: Any, british: bool) -> None:
    """misaki reads a word it doesn't know through espeak (the installed espeakng-loader) instead of dropping it:
    ``KPipeline`` sets this up when espeak loads; if it didn't, set it here, and fail loudly (the engine doesn't load)
    if it can't be, so no word is ever skipped."""
    if getattr(g2p, "fallback", None) is None:
        from misaki import espeak
        g2p.fallback = espeak.EspeakFallback(british=british)


# ---------------------------------------------------------------------------------------------- MeloTTS
class MeloWord(NamedTuple):
    word: str
    phones: List[str]
    tones: List[int]
    source: str  # "override", "cmu", "cmu+s" or "guess" (g2p-en's neural guess for a word outside CMUdict)


def _melo_arpa(low: Sequence[str], raw: Sequence[str], i: int, g: Any) -> Tuple[List[str], str]:
    c = choice(low, raw, i, "melo")
    if c is not None:
        return c[2].us.split(), "override"
    return _melo_plain(low[i], g)


def _melo_plain(w: str, g: Any) -> Tuple[List[str], str]:
    """A word without overrides: CMUdict's first reading, an 's form of one, or g2p-en's guess. A hyphenated compound
    is its parts, each read this way (no override inside a compound, as for Kokoro and Piper)."""
    if w in g.cmu:
        return list(g.cmu[w][0]), "cmu"
    if "-" in w:
        out, srcs = [], set()
        for part in (x for x in w.split("-") if x):
            ph, src = _melo_plain(part, g)
            out += ph
            srcs.add(src)
        return out, "guess" if "guess" in srcs else "cmu"
    if w.endswith("'s") and w[:-2] in g.cmu:
        base = list(g.cmu[w[:-2]][0])
        last = base[-1].rstrip("012")
        tail = ["IH0", "Z"] if last in {"S", "Z", "SH", "ZH", "CH", "JH"} else \
            ["S"] if last in {"P", "T", "K", "F", "TH"} else ["Z"]
        return base + tail, "cmu+s"
    return [p for p in g.predict(w) if p.strip()], "guess"


def melo_parts(norm_text: str) -> Tuple[List[Any], List[MeloWord]]:
    """MeloTTS's phones for a normalized line, as ``melo_g2p`` makes them: (one row per BERT piece group: a MeloWord or
    a punctuation piece, with its piece count), and the words alone (the audit)."""
    from mlx_audio.tts.models.melotts import text as T
    tok, g = T._get_tokenizer(), T._get_g2p()
    enc = tok(norm_text, add_special_tokens=False, return_offsets_mapping=True)
    pieces, offs = tok.convert_ids_to_tokens(enc["input_ids"]), enc["offset_mapping"]
    ms, low, raw = tokens(norm_text)
    spans = [(m.start(), m.end(), i) for i, m in enumerate(ms) if m.group(0)[0].isalnum()]
    rows: List[Any] = []
    words: List[MeloWord] = []
    k = 0
    while k < len(pieces):
        s = offs[k][0]
        span = next((x for x in spans if x[0] <= s < x[1]), None)
        if span is None:
            rows.append((pieces[k], 1))
            k += 1
            continue
        n = 1
        while k + n < len(pieces) and span[0] <= offs[k + n][0] < span[1]:
            n += 1
        arpa, src = _melo_arpa(low, raw, span[2], g)
        phones, tones = [], []
        for ph in arpa:
            p, t = T._refine_ph(ph)
            phones.append(p)
            tones.append(t)
        w = MeloWord(low[span[2]], phones, tones, src)
        rows.append((w, n))
        words.append(w)
        k += n
    return rows, words


def melo_g2p(norm_text: str, pad_start_end: bool = True) -> Tuple[List[str], List[int], List[int]]:
    """A drop-in for mlx-audio's MeloTTS ``text.g2p`` (phones, tones, and phones per BERT piece). What it fixes: a
    contraction is one word ("don't" was "don", "'", "t", read "don tee"); CMUdict is looked up with the right case (it
    never matched, so every word was guessed one at a time); the "y" sound is kept (it became UNK: "you", "your",
    "yes"); heteronyms get their sense from the line; and ``FIXED``'s MeloTTS readings."""
    from mlx_audio.tts.models.melotts import text as T
    rows, _ = melo_parts(norm_text)
    phones: List[str] = []
    tones: List[int] = []
    word2ph: List[int] = []
    for item, n in rows:
        if isinstance(item, MeloWord):
            phones += item.phones
            tones += item.tones
            word2ph += T._distribute_phone(len(item.phones), n)
        elif item in T.punctuation:  # as mlx-audio does: a punctuation piece is its own symbol, anything else silent
            phones.append(item)
            tones.append(0)
            word2ph.append(1)
        else:
            word2ph.append(0)
    phones = [T._post_replace_ph(p) for p in phones]
    if pad_start_end:
        phones, tones, word2ph = ["_"] + phones + ["_"], [0] + tones + [0], [1] + word2ph + [1]
    return phones, tones, word2ph


def melo_normalize(text: str) -> str:
    """mlx-audio's MeloTTS ``text_normalize``, after reading "Ns" as the number's plural (it made "6s" "sixs")."""
    from mlx_audio.tts.models.melotts import text as T
    base = getattr(T, "_va8d_text_normalize", T.text_normalize)

    def plural(m: "re.Match[str]") -> str:
        w = T._number_to_words(int(m.group(1)))
        return w + "es" if w.endswith("x") else w[:-1] + "ies" if w.endswith("y") else w + "s"

    return base(re.sub(r"\b(\d+)s\b", plural, text))


def install_melo() -> None:
    """Use ``melo_g2p`` and ``melo_normalize`` for MeloTTS's English (its ``process_text`` looks both up in the module
    at each call)."""
    from mlx_audio.tts.models.melotts import text as T
    if not hasattr(T, "_va8d_text_normalize"):
        T._va8d_text_normalize = T.text_normalize
    T.text_normalize = melo_normalize
    T.g2p = melo_g2p


# ---------------------------------------------------------------------------------------------- audited words
WORDS_RE = re.compile(r"\d+[A-Za-z]*|[A-Za-z]+(?:'[A-Za-z]+)*")  # a spoken line's words, as the audit counts them


def unaudited(spoken: str) -> List[str]:
    """The words of a spoken line that the VA8d audit never saw (``pronounce_lexicon.WORDS``), lowercased, in order."""
    from catan_rl.voice.pronounce_lexicon import WORDS
    return [w for w in (x.lower() for x in WORDS_RE.findall(spoken)) if w not in WORDS]
