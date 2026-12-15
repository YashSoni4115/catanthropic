"""Spec VA8d: the pronunciation audit's comparison (docs/voice.md, Spec VA8d, "VA8d gate definitions").

Every engine's phonemes (misaki's for Kokoro, espeak IPA for Piper, ARPAbet for MeloTTS) become broad phonemes:
consonants as such (a flap or a glottal stop counts as t), vowels by quality in the accent's set (length and stress
marks dropped, but each vowel remembers whether it was stressed). Two pronunciations match when they have the same
consonants and vowels in the same order, where a vowel pair matches if it is the same broad vowel, or if either is
unstressed and both are reduced vowels (schwa, short i, short u and their unstressed relatives). Stress placement
never matters (Spec VA8d: stress-insensitive). Function words also match their weak forms.

References: American engines (Kokoro US, MeloTTS) against CMUdict (g2p_en's copy); British engines (Kokoro GB,
Piper) against espeak en-gb (the word on its own), cross-checked with misaki's British gold lexicon; both plus the
hand table (``pronounce.HAND``), which also lists the accepted variants with their reasons.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

Ph = Tuple[str, bool]  # (broad phoneme, stressed): consonants are never stressed

# ---------------------------------------------------------------------------------------------- tokenizers
_CONS = {"b": "b", "d": "d", "f": "f", "h": "h", "j": "j", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "s": "s",
         "t": "t", "v": "v", "w": "w", "z": "z", "ɡ": "g", "g": "g", "ŋ": "ŋ", "ɹ": "r", "r": "r", "ʃ": "ʃ", "ʒ": "ʒ",
         "ð": "ð", "θ": "θ", "ʤ": "ʤ", "ʧ": "ʧ", "ɾ": "t", "ʔ": "t", "x": "k", "ɬ": "l", "ç": "h", "ɫ": "l",
         "T": "t"}  # misaki writes the American flap as T
# misaki and espeak vowels -> broad vowel (accent-neutral names; the accent sets merge some below)
_VOW = {"i": "i", "ɪ": "ɪ", "ᵻ": "ɪ", "e": "ɛ", "ɛ": "ɛ", "æ": "æ", "a": "æ", "ɑ": "ɑ", "ɒ": "ɒ", "ɔ": "ɔ", "o": "o",
        "ʊ": "ʊ", "u": "u", "ʌ": "ʌ", "ə": "ə", "ᵊ": "ə", "ɐ": "ə", "ɜ": "ɜ", "ɚ": "ɚ", "ɝ": "ɜ", "ɘ": "ə", "ɵ": "ə",
        "y": "i",
        # misaki's diphthong letters
        "A": "eɪ", "I": "aɪ", "O": "oʊ", "Q": "oʊ", "W": "aʊ", "Y": "ɔɪ"}
_IPA_MULTI = (("aɪ", "aɪ"), ("aʊ", "aʊ"), ("eɪ", "eɪ"), ("əʊ", "oʊ"), ("oʊ", "oʊ"), ("ɔɪ", "ɔɪ"), ("ɪə", "ɪə"),
              ("eə", "ɛə"), ("ɛə", "ɛə"), ("ʊə", "ʊə"), ("tʃ", "ʧ"), ("dʒ", "ʤ"))
_ARPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜ", "EY": "eɪ",
         "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
         "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "g", "HH": "h", "JH": "ʤ", "K": "k", "L": "l",
         "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "r", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v",
         "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ", "DX": "t"}
VOWELS = frozenset(set(_VOW.values()) | {"ɪə", "ɛə", "ʊə", "R"})


def tok_ipa(ps: str) -> List[Ph]:
    """misaki's or espeak's phoneme string -> broad phonemes (stress marks attach to the next vowel)."""
    out: List[Ph] = []
    stress, i = False, 0
    for a, b in (("ɛː", "ɛə"), ("eː", "ɛə")):  # one spelling for SQUARE (NEAR and CURE: see broad)
        ps = ps.replace(a, b)
    ps = re.sub(r"(?<=[iɪeɛaæɑɒɔoʊuʌəɜAIOQWY])ᵊ", "", ps)  # misaki's light schwa after a vowel ("real" ɹˈiᵊl)
    ps = ps.replace("ː", "").replace("ʲ", "").replace("̩", "").replace("͡", "")
    while i < len(ps):
        ch = ps[i]
        if ch in "ˈˌ":
            stress, i = True, i + 1
            continue
        two = ps[i:i + 2]
        hit = next((b for a, b in _IPA_MULTI if two == a), None)
        if hit is not None:
            out.append((hit, stress if hit in VOWELS else False))
            stress = stress and hit not in VOWELS
            i += 2
            continue
        if ch in _VOW:
            out.append((_VOW[ch], stress))
            stress = False
        elif ch in _CONS:
            out.append((_CONS[ch], False))
        i += 1
    return out


def tok_arpa(phones: Iterable[str]) -> List[Ph]:
    out: List[Ph] = []
    for p in phones:
        p = p.upper()
        base, digit = (p[:-1], p[-1]) if p[-1:].isdigit() else (p, "")
        if base in _ARPA:
            out.append(("ə" if p == "AH0" else _ARPA[base], digit in ("1", "2")))  # AH0 is CMU's schwa
    return out


def tok_melo(phones: Iterable[str], tones: Optional[Iterable[int]] = None) -> List[Ph]:
    """MeloTTS's phones (lowercase ARPAbet, "V" for v, "UNK" for a phone it lacks) and tones (a vowel's stress digit
    plus 1: 1 unstressed, 2 primary, 3 secondary)."""
    out: List[Ph] = []
    for p, t in zip(phones, tones if tones is not None else [0] * len(list(phones))):
        if p == "UNK":
            out.append(("UNK", False))
            continue
        b = "v" if p == "V" else _ARPA.get(p.upper())
        if b is not None:
            out.append(("ə" if (p, t) == ("ah", 1) else b, t in (2, 3)))
    return out


# ---------------------------------------------------------------------------------------------- broad forms
def _rhotic_us(seq: List[Ph]) -> List[Ph]:
    """American r-coloured vowels: ɜɹ, əɹ, ɚ and CMU's ER become one vowel R."""
    out: List[Ph] = []
    i = 0
    while i < len(seq):
        p, s = seq[i]
        if p in ("ɜ", "ə", "ʌ", "ɚ") and (p in ("ɜ", "ɚ") or (i + 1 < len(seq) and seq[i + 1][0] == "r")):
            if p in ("ə", "ʌ") or (p == "ɜ" and i + 1 < len(seq) and seq[i + 1][0] == "r"):
                if i + 1 < len(seq) and seq[i + 1][0] == "r":
                    out.append(("R", s))
                    i += 2
                    continue
            out.append(("R", s))
            i += 1
            continue
        out.append((p, s))
        i += 1
    return out


US_MERGE = {"ɒ": "ɑ", "ɔ": "ɑ", "ʌ": "ə", "ɛə": "ɛ", "ɪə": "ɪ", "ʊə": "ʊ"}  # cot-caught merged; strut = schwa
# American vowels before r: the r carries the colour (NEAR, CURE, SQUARE), FORCE is NORTH, and NORTH stays apart from
# START ("board" is not "bard"), so the cot-caught merge applies only away from r
US_BEFORE_R = {"i": "ɪ", "u": "ʊ", "oʊ": "ɔ", "ɒ": "ɔ", "eɪ": "ɛ", "ɛə": "ɛ", "ɪə": "ɪ", "ʊə": "ʊ", "ʌ": "ə"}
GB_MERGE = {"ʌ": "ə", "æ": "æ", "ɜ": "ɜ", "ɚ": "ə", "R": "ɜ"}
REDUCED = frozenset({"ə", "ɪ", "i", "ʊ", "u"})


def _notation(seq: List[Ph]) -> List[Ph]:
    """Writing differences, not pronunciation ones: a syllabic l, n or m (an unstressed schwa between a consonant and
    it: "settlement", "didn't"), ŋ before k or g ("congrats"), and the h of "wh" ("somewhere")."""
    seq = [("n" if p == "ŋ" and k + 1 < len(seq) and seq[k + 1][0] in ("k", "g") else p, s)
           for k, (p, s) in enumerate(seq)]
    out: List[Ph] = []
    for k, (p, s) in enumerate(seq):
        nxt = seq[k + 1][0] if k + 1 < len(seq) else None
        prev = out[-1][0] if out else None
        if p == "ə" and not s and nxt in ("l", "n", "m") and prev is not None and prev not in VOWELS \
                and prev not in ("w", "j", "r", "h") and (k + 2 == len(seq) or seq[k + 2][0] not in VOWELS):
            continue
        if p == "h" and nxt == "w":
            continue
        out.append((p, s))
    return out


def broad(seq: List[Ph], accent: str) -> List[Ph]:
    seq = _notation(seq)
    if accent == "us":
        seq = _rhotic_us(seq)
        return [((US_BEFORE_R if k + 1 < len(seq) and seq[k + 1][0] == "r" else US_MERGE).get(p, p), s)
                for k, (p, s) in enumerate(seq)]
    # British: NEAR and CURE as one vowel however they're written (iə, ɪə; uə, ʊə)
    merged: List[Ph] = []
    for p, s in seq:
        if p == "ə" and not s and merged and merged[-1][0] in ("i", "ɪ", "u", "ʊ"):
            merged[-1] = ("ɪə" if merged[-1][0] in ("i", "ɪ") else "ʊə", merged[-1][1])
            continue
        merged.append((p, s))
    seq = merged
    # non-rhotic, so an r after a vowel and before a consonant or the end is silent in RP
    out: List[Ph] = []
    for k, (p, s) in enumerate(seq):
        if p == "r" and k > 0 and seq[k - 1][0] in VOWELS and (k + 1 == len(seq) or seq[k + 1][0] not in VOWELS):
            continue
        out.append((GB_MERGE.get(p, p), s))
    return out


def same(a: Sequence[Ph], b: Sequence[Ph]) -> bool:
    if len(a) != len(b):
        return False
    for (p, s), (q, t) in zip(a, b):
        if p == q:
            continue
        if p in VOWELS and q in VOWELS and not s and not t and p in REDUCED and q in REDUCED:
            continue  # two unstressed weak vowels (schwa, short i, short u and their kin) are one reduced vowel
        return False
    return True


def show(seq: Sequence[Ph]) -> str:
    return "".join(("ˈ" if s else "") + p for p, s in seq)


# function words whose weak forms engines use in running speech (any vowel, a dropped h; "and" may drop its d)
FUNCTION = frozenset("a an and the of to for from at as in on by with you your yours he him his she her we us me my "
                     "them they their there that than then but or nor so do did be been is are was were am has "
                     "have had can could would should will shall must some any it its".split())


def weak_ok(word: str, a: Sequence[Ph], b: Sequence[Ph]) -> bool:
    """A function word's weak form of reading ``b``: only reduced vowels, no more vowels than ``b``, and the same
    consonants in the same order (an h may go, and "and" may lose its d)."""
    if word not in FUNCTION or any(p in VOWELS and p not in REDUCED for p, _ in a):
        return False
    if sum(p in VOWELS for p, _ in a) > sum(p in VOWELS for p, _ in b):
        return False
    trim = lambda seq: [p for p, _ in seq if p not in VOWELS and p != "h"]  # noqa: E731
    ca, cb = trim(a), trim(b)
    if ca == cb:
        return True
    return word == "and" and any(x == y + ["d"] for x, y in ((ca, cb), (cb, ca)))


# ---------------------------------------------------------------------------------------------- references
VCTK_CONFIG = ("rhasspy/piper-voices", "en/en_GB/vctk/medium/en_GB-vctk-medium.onnx.json")
# misaki's G2P reads "a" in its code, not from its lexicon (misaki/en.py, get_special_case): the article ɐ (tagged DT),
# else the letter ˈA
MISAKI_SPECIAL = {"a": ("ɐ", "ˈA")}


def vctk_phonemizer(config_path: Optional[str] = None):
    """Piper's phonemes for the game's VCTK voices (p297, p302, p326 share one phonemizer), without loading the voice
    model: ``PiperVoice.phonemize`` for an espeak voice is espeak with the voice config's espeak voice and vowel
    clusters, under Piper's espeak lock, without a final empty sentence. text -> phonemes per sentence. The config
    comes from the Hugging Face cache (offline)."""
    import piper_tts.phonemize_espeak as E
    from piper_tts.config import PhonemeType, PiperConfig
    if config_path is None:
        from huggingface_hub import hf_hub_download
        config_path = hf_hub_download(*VCTK_CONFIG, local_files_only=True)
    cfg = PiperConfig.from_dict(json.loads(Path(config_path).read_text(encoding="utf-8")))
    assert cfg.phoneme_type == PhonemeType.ESPEAK, cfg.phoneme_type
    ph = E.EspeakPhonemizer(E.ESPEAK_DATA_DIR)

    def phonemize(text: str) -> List[List[str]]:
        with E.ESPEAK_LOCK:
            out = ph.phonemize(cfg.espeak_voice, text, vowel_clusters=cfg.vowel_clusters)
        if out and not out[-1]:
            out.pop()
        return out

    phonemize.voice = cfg.espeak_voice  # type: ignore[attr-defined]
    return phonemize


def _add_s(seq: List[Ph]) -> List[Ph]:
    """An 's: ɪz after a sibilant, s after another voiceless sound, z otherwise."""
    last = seq[-1][0] if seq else ""
    if last in ("s", "z", "ʃ", "ʒ", "ʧ", "ʤ"):
        return seq + [("ɪ", False), ("z", False)]
    return seq + [("s" if last in ("p", "t", "k", "f", "θ") else "z", False)]


def _dedup(forms: Iterable[List[Ph]]) -> List[List[Ph]]:
    out: List[List[Ph]] = []
    for f in forms:
        if f and not any(f == x for x in out):
            out.append(f)
    return out


class Refs:
    """The references, loaded once: CMUdict (g2p-en's copy), misaki's American and British lexicons (gold over
    silver), and espeak's British readings of a word on its own (Piper's espeak: voice en, English (Great Britain), and
    en-gb-x-rp, Received Pronunciation; they differ in the BATH vowel)."""

    def __init__(self):
        from g2p_en import G2p
        self.cmu = G2p().cmu
        import misaki
        data = Path(misaki.__file__).parent / "data"
        load = lambda n: json.loads((data / n).read_text())  # noqa: E731
        self.mus = {**load("us_silver.json"), **load("us_gold.json")}
        self.mgb = {**load("gb_silver.json"), **load("gb_gold.json")}
        self._espeak: Dict[str, Optional[str]] = {}
        self._ph = None
        self._mlex: Dict[str, Any] = {}  # misaki's Lexicon objects (loaded on first use: misaki.en imports spaCy)

    def espeak(self, text: str, voice: str = "en-gb-x-rp") -> Optional[str]:
        key = f"{voice}|{text}"
        if key not in self._espeak:
            if self._ph is None:
                import piper_tts
                from piper_tts.phonemize_espeak import EspeakPhonemizer
                self._ph = EspeakPhonemizer(Path(piper_tts.__file__).parent / "espeak-ng-data")
            sents = self._ph.phonemize(voice, text)
            self._espeak[key] = " ".join("".join(x) for x in sents).strip() or None
        return self._espeak[key]

    @staticmethod
    def _base(word: str) -> Optional[Tuple[List[str], bool]]:
        """A number ("7" -> ["seven"], "100" -> ["one", "hundred"], "6s" -> ["sixes"]) or an 's form ("red's" ->
        ["red"] plus s)."""
        m = re.fullmatch(r"(\d+)(s?)", word)
        if m:
            from num2words import num2words
            ws = num2words(int(m.group(1))).replace("-", " ").replace(",", "").split()
            if m.group(2):
                w = ws[-1]
                ws[-1] = w + "es" if w.endswith("x") else w[:-1] + "ies" if w.endswith("y") else w + "s"
            return ws, False
        if word.endswith("'s") and len(word) > 2:
            return [word[:-2]], True
        return None

    def _lex(self, word: str, accent: str) -> List[List[Ph]]:
        """One reference's readings of a plain word: CMUdict (American) or espeak (British); misaki's lexicons below."""
        if accent == "us":
            return _dedup(broad(tok_arpa(p), "us") for p in self.cmu.get(word, []))
        return _dedup(broad(tok_ipa(e), "gb") for v in ("en", "en-gb-x-rp") for e in [self.espeak(word, v)] if e)

    def _misaki(self, word: str, accent: str) -> List[List[Ph]]:
        """misaki's readings: its lexicon's entry (every part of speech), else what its Lexicon makes of the word on its
        own (its stems: "wants" from "want"; contractions are capitalised there: "I'm")."""
        d = self.mus if accent == "us" else self.mgb
        v = MISAKI_SPECIAL.get(word) or d.get(word, d.get(word.capitalize()))
        vals = list(v.values()) if isinstance(v, dict) else list(v) if isinstance(v, tuple) else [v] if v else []
        if not vals:
            if accent not in self._mlex:
                from misaki import en
                self._mlex[accent] = (en.Lexicon(british=accent == "gb"), en.TokenContext)
            lex, ctx = self._mlex[accent]
            for w in (word, word.capitalize()):
                ps, _ = lex.get_word(w, None, None, ctx())
                if ps:
                    vals = [ps]
                    break
        return _dedup(broad(tok_ipa(x), accent) for x in vals if x)

    def known(self, word: str) -> bool:
        b = self._base(word)
        if b is not None:
            return all(self.known(x) for x in b[0])
        return word in self.cmu or word in self.mus or word in self.mgb or bool(self._misaki(word, "us"))

    def sets(self, word: str, accent: str) -> Tuple[List[List[Ph]], List[List[Ph]]]:
        """The two references' readings of a plain word: (CMUdict or espeak, misaki). espeak counts only for a word a
        lexicon knows (otherwise it would be guessing)."""
        if not self.known(word):
            return [], []
        return self._lex(word, accent), self._misaki(word, accent)


# ---------------------------------------------------------------------------------------------- the hand table
class Hand(NamedTuple):
    """Hand-checked readings: American in CMUdict ARPAbet, British in misaki's notation. ``only``: these readings and
    no reference's."""
    us: Tuple[str, ...]
    gb: Tuple[str, ...]
    why: str
    only: bool = False


HAND: Dict[str, Hand] = {
    # texting and slang words no lexicon knows (an engine guessed them: each reading checked by hand)
    "bruv": Hand(("B R AH1 V",), ("bɹˈʌv",), "Wiktionary /bɹʌv/"),
    "bruh": Hand(("B R AH1",), ("bɹˈʌ",), "Wiktionary /bɹʌ/"),
    "deadass": Hand(("D EH1 D AE2 S",), ("dˈɛdˌæs",), "dead plus ass, as the two words are said"),
    "shoulda": Hand(("SH UH1 D AH0",), ("ʃˈʊdə",), "Wiktionary /ˈʃʊdə/"),
    "fucken": Hand(("F AH1 K AH0 N",), ("fˈʌkən",), "Wiktionary /ˈfʌk(ə)n/"),
    "vibing": Hand(("V AY1 B IH0 NG",), ("vˈIbɪŋ",), "vibe (Wiktionary /vaɪb/) plus -ing"),
    "haha": Hand(("HH AA0 HH AA1", "HH AA1 HH AA0"), ("hɑːhˈɑː", "hˈɑːhɑː"), "ha twice (Wiktionary ha /hɑː/)"),
    "dev": Hand(("D EH1 V",), ("dˈɛv",), "Wiktionary /dɛv/ (a development card)"),
    "tock": Hand(("T AA1 K",), ("tˈɒk",), "Wiktionary GA /tɑk/ (\"tick tock\")"),
    "robbed": Hand(("R AA1 B D",), ("ɹˈɒbd",), "Wiktionary GA /ɹɑbd/, RP /ɹɒbd/ (misaki's British lexicon lacks it)"),
    "4": Hand(("F AO1 R",), ("fˈɔː",), "the number (misaki reads the token \"4?\" through its espeak fallback)"),
    "6": Hand(("S IH1 K S",), ("sˈɪks",), "the number (misaki reads the token \"6?\" through its espeak fallback)"),
    # words with more than one right reading (the references disagree)
    "nah": Hand(("N AE1", "N AA1"), ("nˈæ", "nˈɑː", "nˈa"), "Wiktionary [næː], [nɑː], [naː]"),
    "yeah": Hand(("Y EH1", "Y AE1"), ("jˈɛə", "jˈɛ", "jˈæ"), "Wiktionary /jɛ(ə)/, /jæ/"),
    "eh": Hand(("EY1", "EH1"), ("ˈA", "ˈɛ"), "Wiktionary /eɪ/ (Canada, England), /ɛ/"),
    "gonna": Hand(("G AH1 N AH0", "G AO1 N AH0", "G AA1 N AH0", "G AH0 N AH0"), ("ɡˈʌnə", "ɡənə", "ɡˈɒnə"),
                  "Wiktionary US /ˈɡʌnə/, /ˈɡɔnə/; RP /ɡənə/"),
    "ugh": Hand(("AH1 G", "AH1"), ("ˈʌɡ", "ˈʌ", "ˈɜː"), "Wiktionary /ʌ(ɡ)/, /əː/"),
    "hmm": Hand(("HH M", "HH M M", "HH AH0 M"), ("hm", "hmm", "həm"),
                "Wiktionary /hm̩/: a syllabic m, written m, mm or schwa plus m"),
    "congrats": Hand(("K AH0 N G R AE1 T S",), ("kənɡɹˈats",), "Wiktionary /kənˈɡɹæts/"),
    "careful": Hand(("K EH1 R F AH0 L",), ("kˈɛːfəl", "kˈɛːfʊl"),
                    "Wiktionary GA /ˈkɛɹfəl/, RP /ˈkɛːfl̩/; -ful as /fʊl/ (Wiktionary -ful)"),
    "versus": Hand(("V ER1 S AH0 S", "V ER1 S AH0 Z"), ("vˈɜːsəs", "vˈɜːsɪz"),
                   "Wiktionary RP /ˈvɜːsəs/, /ˈvɜːsɪz/; GA /ˈvɝsəs/, /ˈvɝsəz/"),
    "sorry": Hand(("S AA1 R IY0", "S AO1 R IY0"), ("sˈɒɹi",),
                  "Wiktionary GA /ˈsɑɹi/, RP /ˈsɒɹi/; Merriam-Webster also ˈsȯr-ē"),
    "even": Hand(("IY1 V AH0 N",), ("ˈiːvən",), "Wiktionary /ˈiːvən/ [ˈɪi̯vn̩]"),
    "personal": Hand(("P ER1 S AH0 N AH0 L", "P ER1 S N AH0 L"), ("pˈɜːsənəl", "pˈɜːsnəl"),
                     "Wiktionary /ˈpɝ.sə.nəl/, /ˈpɝs.nəl/ (RP /ˈpɜː.sə.nəl/)"),
    "whenever": Hand(("W EH0 N EH1 V ER0", "W AH0 N EH1 V ER0"), ("wɛnˈɛvə", "wənˈɛvə"),
                     "Wiktionary RP /wəˈnɛvə/, /wɛnˈɛvə/; GA /wəˈnɛvɚ/, /wɛnˈɛvɚ/"),
    "nobody": Hand(("N OW1 B AA2 D IY0", "N OW1 B AH0 D IY0"), ("nˈQbɒdi", "nˈQbədi"),
                   "Wiktionary UK /ˈnəʊ.bɒd.i/, /ˈnəʊ.bə.di/; US /ˈnoʊ.bɑ.di/, /ˈnoʊ.bə.di/"),
    "somebody": Hand(("S AH1 M B AA2 D IY0", "S AH1 M B AH0 D IY0"), ("sˈʌmbɒdi", "sˈʌmbədi"),
                     "Wiktionary UK /ˈsʌmˌbɒdi/, /ˈsʌmˌbədi/; US /ˈsʌmˌbɑdi/, /ˈsʌmˌbədi/"),
    "rematch": Hand(("R IY1 M AE2 CH", "R IY0 M AE1 CH"), ("ɹˈiːmaʧ", "ɹiːmˈaʧ"),
                    "Wiktionary /ˈɹiː.mætʃ/ (noun), /ɹiːˈmætʃ/ (verb)"),
    "interesting": Hand(("IH1 N T R AH0 S T IH0 NG", "IH1 N T R EH2 S T IH0 NG"),
                        ("ˈɪntɹɪstɪŋ", "ˈɪntɹɛstɪŋ", "ˈɪntɹəstɪŋ"),
                        "Wiktionary RP /ˈɪntɹəstɪŋ/, /ˈɪntɹɛstɪŋ/; US also /ˈɪntɹɪstɪŋ/"),
    "interested": Hand(("IH1 N T R AH0 S T IH0 D", "IH1 N T R EH2 S T IH0 D"),
                       ("ˈɪntɹɪstɪd", "ˈɪntɹɛstɪd", "ˈɪntɹəstɪd"),
                       "Wiktionary RP /ˈɪn.t(ə.)ɹɛs.tɪd/, /ˈɪn.t(ə.)ɹəs.tɪd/; GA /ˈɪn.tɹəs.tɪd/"),
    "why'd": Hand(("W AY1 D",), ("wˈId",), "why plus 'd, as \"why did\" is said (CMUdict W AY1 D)"),
    "really": Hand(("R IH1 L IY0", "R IY1 L IY0"), ("ɹˈɪəli",), "Wiktionary US /ˈɹɪl.i/, /ˈɹi.li/; RP /ˈɹɪə.li/"),
    "wasn't": Hand(("W AH1 Z AH0 N T", "W AA1 Z AH0 N T"), ("wˈɒzənt",),
                   "Wiktionary US /ˈwʌz.ənt/, UK /ˈwɒz.ənt/; Merriam-Webster also ˈwä-zənt"),
    "accepted": Hand(("AH0 K S EH1 P T IH0 D", "AE0 K S EH1 P T IH0 D"), ("əksˈɛptɪd", "aksˈɛptɪd"),
                     "accept (Wiktionary /əkˈsɛpt/, /ækˈsɛpt/) plus -ed"),
    "because": Hand(("B IH0 K AH1 Z", "B IH0 K AA1 Z", "B IH0 K AO1 Z", "B IH0 K AH0 Z"),
                    ("bɪkˈɒz", "bɪkˈʌz", "bɪkəz"), "Wiktionary /bɪˈkɒz/, /bɪˈkʌz/, /bɪˈkɔːz/; weak /bɪkəz/"),
    "enjoy": Hand(("EH0 N JH OY1", "IH0 N JH OY1", "AH0 N JH OY1"), ("ɛnʤˈY", "ɪnʤˈY", "ənʤˈY"),
                  "Wiktionary /ɛnˈd͡ʒɔɪ/, /ɪnˈd͡ʒɔɪ/, /ənˈd͡ʒɔɪ/"),
    "without": Hand(("W IH0 DH AW1 T", "W IH0 TH AW1 T"), ("wɪðˈWt", "wɪθˈWt"), "Wiktionary /wɪðˈaʊt/, /wɪθˈaʊt/"),
    "sure": Hand(("SH UH1 R", "SH ER1"), ("ʃˈɔː", "ʃˈʊə"), "Wiktionary UK /ʃɔː/ (pour-poor merger), /ʃʊə/"),
    "laughing": Hand(("L AE1 F IH0 NG",), ("lˈɑːfɪŋ", "lˈafɪŋ"),
                     "laugh (Wiktionary RP /lɑːf/, northern England /laf/, GA /læf/) plus -ing"),
    # function words' strong forms that only the engine's own lexicon lists (each in Wiktionary)
    "your": Hand(("Y AO1 R", "Y UH1 R", "Y ER0"), ("jˈɔː", "jˈʊə", "jə"),
                 "Wiktionary GA /joɹ/, /jʊɹ/, unstressed /jɚ/; UK /jɔː/, /jʊə/, unstressed /jə/"),
    "yours": Hand(("Y AO1 R Z", "Y UH1 R Z"), ("jˈɔːz", "jˈʊəz"), "Wiktionary GA /joɹz/, /jʊɚz/; RP /jɔːz/, /jʊəz/"),
    "was": Hand(("W AH1 Z", "W AA1 Z", "W AH0 Z"), ("wˈɒz", "wəz"),
                "Wiktionary US strong /wʌz/, /wɑz/, weak /wəz/; UK strong /wɒz/, weak /wəz/"),
    "than": Hand(("DH AE1 N", "DH AH0 N"), ("ðˈan", "ðən"), "Wiktionary stressed /ðæn/, unstressed /ðən/"),
}


def say_form(say: Any, accent: str) -> List[Ph]:
    """A pronounce.Say (or a hand reading pair) in broad phonemes for the accent."""
    return broad(tok_arpa(say.us.split()), "us") if accent == "us" else broad(tok_ipa(say.gb), "gb")


def hand_forms(word: str, accent: str) -> List[List[Ph]]:
    h = HAND.get(word)
    if h is None:
        return []
    return _dedup(broad(tok_arpa(x.split()), "us") if accent == "us" else broad(tok_ipa(x), "gb")
                  for x in (h.us if accent == "us" else h.gb))


# each engine's source; a word misaki doesn't know comes from its espeak fallback, which is the British reference
# (primary) and none of the American ones
OWN = {"kokoro-us": "misaki", "kokoro-gb": "misaki", "piper": "primary", "melo": "primary",
       "kokoro-us:espeak": "espeak", "kokoro-gb:espeak": "primary"}


def accepted(word: str, accent: str, ctx: Optional[Any], refs: Refs, engine: Optional[str] = None
             ) -> Tuple[List[List[Ph]], str, Optional[str]]:
    """The accepted readings of one occurrence in ``engine`` (docs/voice.md, VA8d gate definitions): (forms, kind,
    sense). Kinds: "heteronym", "undecided" (a heteronym its rule can't place), "fixed", "hand" (hand only),
    "agreed" (the readings both references share), "single" (one reference knows the word, and it isn't the one the
    engine is built on), "own" (only the engine's own source knows it), "disputed" (no shared reading), "unknown";
    the hand table's variants are added to every kind, and are all that counts for "own", "disputed" and "unknown"."""
    from catan_rl.voice import pronounce as P
    b = Refs._base(word)
    if b is not None and word not in HAND:
        parts = [accepted(x, accent, None, refs, engine) for x in b[0]]
        bad = next((k for fs, k, _ in parts if not fs), None)
        if bad is not None:
            return [], bad, None
        combos: List[List[Ph]] = [[]]
        for fs, _, _ in parts:
            combos = [c + f for c in combos for f in fs][:32]
        return _dedup(_add_s(c) if b[1] else c for c in combos), "parts", None
    h = P.HETERONYMS.get(word)
    if h is not None:
        sense = h.rule(ctx) if ctx is not None else None
        if sense is None:
            return [], "undecided", None
        return [say_form(h.senses[sense], accent)], "heteronym", sense
    f = P.FIXED.get(word)
    if f is not None:  # its reading, and the hand table's variants (the engines it doesn't apply to say those)
        return _dedup([say_form(f.say, accent)] + hand_forms(word, accent)), "fixed", None
    hf = hand_forms(word, accent)
    if word in HAND and HAND[word].only:
        return hf, "hand", None
    prim, mis = refs.sets(word, accent)
    if prim and mis:
        both = [x for x in prim if any(same(x, y) for y in mis)] + [y for y in mis if any(same(x, y) for x in prim)]
        return (_dedup(both + hf), "agreed", None) if both else (hf, "disputed", None)
    own = OWN.get(engine or "")
    if prim and own != "primary":
        return _dedup(prim + hf), "single", None
    if mis and own != "misaki":
        return _dedup(mis + hf), "single", None
    return hf, ("own" if prim or mis else "unknown"), None


def judge(word: str, seq: List[Ph], accent: str, ctx: Optional[Any], refs: Refs, engine: Optional[str] = None
          ) -> Tuple[str, str, Optional[str]]:
    """One occurrence: (verdict, kind, sense). Verdicts: ok, weak (a function word's weak form), dropped (no phonemes,
    ❓ or UNK), undecided, mismatch, noref (nothing to compare with: needs a hand entry)."""
    if not seq or any(p == "UNK" for p, _ in seq):
        return "dropped", "", None
    forms, kind, sense = accepted(word, accent, ctx, refs, engine)
    if kind == "undecided":
        return "undecided", kind, sense
    if any(same(seq, f) for f in forms):
        return "ok", kind, sense
    if kind not in ("heteronym", "fixed") and word in FUNCTION:
        # a function word: a strong form from a reference the engine isn't built on, or a weak form of an accepted
        # reading or of such a reference's
        prim, mis = refs.sets(word, accent)
        own = OWN.get(engine or "")
        indep = mis if own == "primary" else prim if own == "misaki" else prim + mis
        if any(same(seq, f) for f in indep) or any(weak_ok(word, seq, f) for f in forms + indep):
            return "weak", kind, sense
    return ("mismatch" if forms else "noref"), kind, sense


# ---------------------------------------------------------------------------------------------- engine words
def _word_of(text: str) -> str:
    return re.sub(r"[^a-z0-9']", "", text.lower()).strip("'")


def _edit(a: Sequence[Ph], b: Sequence[Ph]) -> float:
    """Edit distance on broad phonemes (a vowel for a vowel costs half)."""
    prev = [float(j) for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [float(i)] + [0.0] * len(b)
        for j in range(1, len(b) + 1):
            x, y = a[i - 1][0], b[j - 1][0]
            sub = 0.0 if x == y else 0.5 if (x in VOWELS and y in VOWELS) else 1.0
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + sub)
        prev = cur
    return prev[-1]


def align_chunks(words: List[str], chunks: List[List[Ph]], alone: List[List[Ph]]) -> List[Tuple[List[Ph], str]]:
    """Split espeak's chunks (it joins unstressed words to their neighbours: "for the" is one chunk; a long number can
    be two) into the line's words: a DP over groups (one chunk for 1-4 words, or 2-3 chunks for one word) by edit
    distance to the words' own readings (``alone``); inside a joined chunk, the split nearest those readings."""
    n, m = len(words), len(chunks)
    INF = float("inf")
    best = [[INF] * (m + 1) for _ in range(n + 1)]
    back: List[List[Optional[Tuple[int, int]]]] = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    shapes = ((1, 1), (2, 1), (3, 1), (4, 1), (1, 2), (1, 3))
    for i in range(n + 1):
        for j in range(m + 1):
            if best[i][j] == INF:
                continue
            for a, b in shapes:
                if i + a > n or j + b > m:
                    continue
                c = best[i][j] + _edit(sum(chunks[j:j + b], []), sum(alone[i:i + a], [])) + 0.25 * (a + b - 2)
                if c < best[i + a][j + b]:
                    best[i + a][j + b], back[i + a][j + b] = c, (a, b)
    if best[n][m] == INF:
        return [([], "unaligned") for _ in words]
    groups: List[Tuple[int, int, int, int]] = []
    i, j = n, m
    while i or j:
        a, b = back[i][j]  # type: ignore[misc]
        groups.append((i - a, i, j - b, j))
        i, j = i - a, j - b
    out: List[Tuple[List[Ph], str]] = []
    for i0, i1, j0, j1 in reversed(groups):
        seq = sum(chunks[j0:j1], [])
        if i1 - i0 == 1:
            out.append((seq, "one" if j1 - j0 == 1 else "split"))
            continue
        k = i1 - i0
        cuts_best, cost_best = None, INF
        import itertools
        for cuts in itertools.combinations(range(1, len(seq)), k - 1):
            parts = [seq[x:y] for x, y in zip((0,) + cuts, cuts + (len(seq),))]
            cost = sum(_edit(p, alone[i0 + q]) for q, p in enumerate(parts))
            if cost < cost_best:
                cuts_best, cost_best = cuts, cost
        if cuts_best is None:
            out += [([], "unaligned") for _ in range(k)]
            continue
        parts = [seq[x:y] for x, y in zip((0,) + cuts_best, cuts_best + (len(seq),))]
        for q in range(1, len(parts)):  # a linking r ("for a" fɔːɹ ɐ) belongs to the word before it
            if len(parts[q]) > 1 and parts[q][0][0] == "r" and parts[q][1][0] in VOWELS \
                    and not (alone[i0 + q] and alone[i0 + q][0][0] == "r") and parts[q - 1] \
                    and parts[q - 1][-1][0] in VOWELS:
                parts[q - 1], parts[q] = parts[q - 1] + parts[q][:1], parts[q][1:]
        out += [(x, "joined") for x in parts]
    return out


def engine_words(eng: str, line: Dict[str, Any], refs: Refs) -> List[Dict[str, Any]]:
    """Each word of a G2P line with its broad phonemes: word, seq, raw, and note (misaki's rating, Piper's alignment,
    MeloTTS's source)."""
    acc = "us" if eng in ("kokoro-us", "melo") else "gb"
    out: List[Dict[str, Any]] = []
    if eng == "piper":
        from catan_rl.voice import pronounce as P
        from catan_rl.voice import speech_inventory as I
        words = [w.lower() for w in I.words(line["spoken"])]
        ms, low, raw = P.tokens(line["spoken"])
        widx = [i for i, t in enumerate(low) if t[0].isalnum()]
        alone = []
        for k, w in enumerate(words):
            c = P.choice(low, raw, widx[k], "piper") if k < len(widx) else None
            e = refs.espeak(c[2].piper if c is not None and c[2].piper else w)  # the word as Piper reads it
            alone.append(broad(tok_ipa(e or ""), "gb"))
        chunks = [tok_ipa(c) for c in line["chunks"]]
        chunks = [c for c in chunks if c]
        if len(chunks) == len(words):
            parts = [(broad(c, "gb"), "one") for c in chunks]
        else:
            parts = [(broad(s, "gb"), note) for s, note in align_chunks(words, chunks, alone)]
        return [{"word": w, "seq": s, "raw": show(s), "note": note} for w, (s, note) in zip(words, parts)]
    for tok in line["tokens"]:
        w = _word_of(tok[0])
        if not re.search(r"[a-z0-9]", w):
            continue
        if eng == "melo":
            seq = tok_melo(tok[1].split(), tok[2])
            out.append({"word": w, "seq": broad(seq, acc), "raw": tok[1], "note": tok[3]})
        else:
            out.append({"word": w, "seq": broad(tok_ipa(tok[1] or ""), acc), "raw": tok[1], "note": tok[2]})
    return out


def _contexts(spoken: str, eng_words: List[str]) -> List[Optional[Any]]:
    """Each engine word's context in the spoken line (pronounce.Ctx), matched word by word (None if unmatched)."""
    import difflib
    from catan_rl.voice import pronounce as P
    ms, low, raw = P.tokens(spoken)
    widx = [i for i, t in enumerate(low) if t[0].isalnum()]
    line_words = [low[i] for i in widx]
    out: List[Optional[Any]] = [None] * len(eng_words)
    sm = difflib.SequenceMatcher(a=line_words, b=eng_words, autojunk=False)
    for blk in sm.get_matching_blocks():
        for q in range(blk.size):
            out[blk.b + q] = P.Ctx(low, raw, widx[blk.a + q])
    return out


def guessed(eng: str, item: Dict[str, Any], refs: Refs) -> bool:
    """A word the engine's G2P had to guess: misaki's espeak fallback (rating 2 or less), MeloTTS's neural guess, or for
    Piper a word no lexicon knows (espeak's letter rules)."""
    if eng.startswith("kokoro"):
        return item["note"] is not None and item["note"] <= 2
    if eng == "melo":
        return item["note"] == "guess"
    return not refs.known(item["word"])


# ---------------------------------------------------------------------------------------------- the report
TOUR = "ngl this board looks cursed"


def compare(g2p_dir: Path, a=None) -> Dict[str, Any]:
    from catan_rl.voice import tts
    refs = Refs()
    report: Dict[str, Any] = {"engines": {}}
    tour_spoken = tts.speakable(TOUR)
    hets: Dict[Tuple[str, str, str], Counter] = defaultdict(Counter)  # (word, sense, context) -> engine -> reading
    for eng in ("kokoro-us", "kokoro-gb", "piper", "melo"):
        f = g2p_dir / f"{eng}.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        acc = "us" if eng in ("kokoro-us", "melo") else "gb"
        stats: Counter = Counter()
        bad: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        guesses: Dict[str, Dict[str, Any]] = {}
        tour = None
        for line in data["lines"]:
            items = engine_words(eng, line, refs)
            ctxs = _contexts(line["spoken"], [x["word"] for x in items])
            for it, ctx in zip(items, ctxs):
                w, seq = it["word"], it["seq"]
                stats["words"] += 1
                src = f"{eng}:espeak" if eng.startswith("kokoro") and guessed(eng, it, refs) else eng
                verdict, kind, sense = judge(w, seq, acc, ctx, refs, src)
                stats[verdict] += 1
                if verdict in ("ok", "weak") and w in HAND and any(same(seq, h) for h in hand_forms(w, acc)):
                    stats["hand"] += 1
                if guessed(eng, it, refs):
                    g = guesses.setdefault(w, {"word": w, "engine": show(seq), "count": 0, "hand": w in HAND,
                                               "verdict": verdict})
                    g["count"] += 1
                if sense is not None and ctx is not None:
                    c = " ".join(ctx.low[max(0, ctx.i - 3):ctx.i + 4])
                    hets[(w, sense, c)][eng] = show(seq)
                if verdict not in ("ok", "weak"):
                    k = (w, show(seq), verdict)
                    forms, _, _ = accepted(w, acc, ctx, refs, src)
                    row = bad.setdefault(k, {"word": w, "engine": show(seq), "raw": it["raw"], "verdict": verdict,
                                             "kind": kind, "sense": sense, "note": it["note"],
                                             "accepted": [show(x) for x in forms][:4], "count": 0, "lines": []})
                    row["count"] += 1
                    if len(row["lines"]) < 3:
                        row["lines"].append(line["spoken"])
            if line["spoken"] == tour_spoken:
                tour = {x["word"]: show(x["seq"]) for x in items}
        rows = sorted(bad.values(), key=lambda r: (-r["count"], r["word"]))
        report["engines"][eng] = {"stats": dict(stats), "failures": rows, "tour": tour,
                                  "guessed": sorted(guesses.values(), key=lambda g: -g["count"])}
        good = stats["ok"] + stats["weak"]
        print(f"{eng}: {good}/{stats['words']} accepted ({100.0 * good / max(1, stats['words']):.3f}%); "
              f"{dict(stats)}; {len(rows)} distinct failures; {len(guesses)} guessed words; tour {tour}", flush=True)
    report["heteronyms"] = [{"word": w, "sense": s, "context": c, "readings": dict(r)}
                            for (w, s, c), r in sorted(hets.items())]
    report["tour_spoken"] = tour_spoken
    out = g2p_dir / "compare.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"-> {out}")
    return report
