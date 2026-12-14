"""Spec VA6 deal talk (web app only): bot lines about deals, from the deal book's public events, as template lines.

Lines: a bot's extortion pitch (to you or to another bot), a bot's answer to a deal, a follow-through after a refused
threat, a reaction to a broken promise (the wronged bot, or a bystander when the wronged one is you), and the answer to
a request for a gift (with a counter-offer when the bot would take one). Every line is realized like a template line
(the bot's tone, accent marker and mild-word draw from the voice RNG), checked by the content validator and the
no-repeat memory, and stored in the chat. Lines that involve you are said in quiet mode and past the soft cap; an
answer, follow-through, broken-promise line or gift answer to you whose own lines were all said this game falls back
to neutral lines of its kind. Deal lines between bots are said only in full mode, under the cap, and never by a bot at
8+ visible VP. Lines state public facts only: the deal's terms, the promise, a "you're nowhere near my spots" refusal
only when the threatener really can't block (c_block = 0). Breaker flags and bluff indices never reach a line.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from catanatron.models.player import Color

from catan_rl.deals import core
from catan_rl.voice import rate
from catan_rl.voice import templates as TM
from catan_rl.voice.intents import NEAR_WIN, name_for
from catan_rl.voice.profile import LINE_STREAM, voice_rng
from catan_rl.voice.template_pools import E
from catan_rl.voice.validator import validate

RES = ("wood", "brick", "sheep", "wheat", "ore")
POOLS: Dict[str, List[E]] = {
    "deal_pitch": [
        E("{get} for {give} or the robber's on u", "rob_you"),
        E("gimme {get} for {give} and i keep the robber off u", "rob_you"),
        E("{get} for {give}, or ur getting robbed. ur call", "rob_you"),
        E("u want the robber off u? {get} for {give}", "rob_you"),
        E("{target}, {get} for {give} or the robber's on u", "rob_bot"),
        E("{target} gimme {get} for {give} and i keep the robber off u", "rob_bot"),
        E("{get} for {give} {target}, or ur getting robbed", "rob_bot"),
        E("{get} for {give} or i take ur spot", "block_you"),
        E("gimme {get} for {give} and i wont block u", "block_you"),
        E("{get} for {give} and ur spot stays open. ur call", "block_you"),
        E("{target}, {get} for {give} or i take ur spot", "block_bot"),
        E("{target} gimme {get} for {give} and i wont block u", "block_bot"),
        E("{get} for {give} {target}, or that spot is mine", "block_bot"),
        # VA6b: the leverage is real and public (its 7) or revealed by the threat itself (its knight)
        E("rolled a 7, {get} for {give} or the robber's on u", "seven_you"),
        E("7 means the robber's mine, {get} for {give} or it goes on u", "seven_you"),
        E("rolled a 7, gimme {get} for {give} and i keep the robber off u", "seven_you"),
        E("{target}, rolled a 7, {get} for {give} or the robber's on u", "seven_bot"),
        E("{target} the robber's mine this turn, {get} for {give} or it goes on u", "seven_bot"),
        E("got a knight right here, {get} for {give} or it's on u", "knight_you"),
        E("{get} for {give} or my knight is coming for u", "knight_you"),
        E("gimme {get} for {give} and this knight stays off u", "knight_you"),
        E("{target}, got a knight, {get} for {give} or it's on u", "knight_bot"),
        E("{target} {get} for {give} or my knight is coming for u", "knight_bot"),
    ],
    "deal_answer": [
        E("fine, take it. now stay off me", "yes_threat_you"),
        E("ugh fine, deal", "yes_threat_you"),
        E("fine, {offer_get} for {offer_give}. now stay off me", "yes_threat_you"),
        E("ok ok, {offer_get} for {offer_give}. dont touch me", "yes_threat_you"),
        E("fine, {offer_get} is urs. u better keep ur word", "yes_threat_you"),
        E("{offerer} fine, deal. stay off me", "yes_threat_bot"),
        E("{offerer} fine, {offer_get} for {offer_give}. stay off me", "yes_threat_bot"),
        E("ugh fine {offerer}, {offer_get} for {offer_give}", "yes_threat_bot"),
        E("nah, do ur worst", "no_threat_you"),
        E("not happening", "no_threat_you"),
        E("{offer_get} for {offer_give}? nah, do ur worst", "no_threat_you"),
        E("not giving u {offer_get} for that", "no_threat_you"),
        E("keep ur {offer_give_res}, im not scared", "no_threat_you"),
        E("{offerer} nah, do ur worst", "no_threat_bot"),
        E("{offerer} not giving u {offer_get} for that", "no_threat_bot"),
        E("not happening {offerer}, keep ur {offer_give_res}", "no_threat_bot"),
        E("ur nowhere near my spots lol", "no_bluff_you"),
        E("u cant even reach my spots, keep ur {offer_give_res}", "no_bluff_you"),
        E("{offerer} ur nowhere near my spots", "no_bluff_bot"),
        E("{offerer} u cant reach my spots, keep ur {offer_give_res}", "no_bluff_bot"),
        E("deal, i wont rob u", "yes_bribe_rob"),
        E("bet, {offer_give} for {offer_get} and i keep the robber off u", "yes_bribe_rob"),
        E("deal, {offer_give} works. ill stay off u", "yes_bribe_rob"),
        E("deal, i wont block u", "yes_bribe_block"),
        E("bet, {offer_give} for {offer_get} and ur spot is safe from me", "yes_bribe_block"),
        E("deal, {offer_give} works. i wont block u", "yes_bribe_block"),
        E("nah, pass", "no_bribe"),
        E("{offer_give} for {offer_get}? pass", "no_bribe"),
        E("nah, not for {offer_give}", "no_bribe"),
        E("keep ur {offer_give_res}, no deal", "no_bribe"),
        E("not for {offer_give} and {offer_get}, no", "no_bribe"),
        E("fine, deal", "again_yes"),
        E("ok, deal", "again_yes"),
        E("alright, deal", "again_yes"),
        E("sure, deal", "again_yes"),
        E("yeah ok, deal", "again_yes"),
        E("ok fine, deal", "again_yes"),
        E("ok, done", "again_yes"),
        E("alright, done", "again_yes"),
        E("fine, done", "again_yes"),
        E("deal then", "again_yes"),
        E("nope", "again_no"),
        E("no thanks", "again_no"),
        E("hard pass", "again_no"),
        E("lol no", "again_no"),
        E("not interested", "again_no"),
        E("nah im good", "again_no"),
        E("no deal", "again_no"),
        E("thats a no", "again_no"),
        E("not doing that", "again_no"),
        E("no chance", "again_no"),
        E("gonna pass", "again_no"),
        E("pass on that", "again_no"),
    ],
    "deal_follow": [
        E("told u", "rob_you"),
        E("shoulda took the deal", "rob_you"),
        E("warned u", "rob_you"),
        E("shoulda given me {get}", "rob_you"),
        E("told u, {get} was the deal", "rob_you"),
        E("{target} shoulda took the deal", "rob_bot"),
        E("told u {target}", "rob_bot"),
        E("{target} shoulda given me {get}", "rob_bot"),
        E("told u. shoulda taken the deal", "block_you"),
        E("warned u about that spot", "block_you"),
        E("shoulda given me {get}, that spot was urs", "block_you"),
        E("{target} shoulda taken the deal", "block_bot"),
        E("{target} shoulda given me {get}", "block_bot"),
        E("u were warned", "again"),
        E("i did warn u", "again"),
        E("see, told u so", "again"),
        E("thats on u", "again"),
        E("u had ur chance", "again"),
        E("ur call, remember", "again"),
    ],
    "deal_broken": [
        E("u said u wouldnt rob me", "rob_me_you"),
        E("wow, u promised u wouldnt rob me", "rob_me_you"),
        E("{dmn}so much for ur promise", "me_you"),
        E("we had a deal and u still came for me", "me_you"),
        E("u said u wouldnt block me", "block_me_you"),
        E("wow, u promised u wouldnt block me", "block_me_you"),
        E("{breaker} u said u wouldnt rob me", "rob_me_bot"),
        E("{breaker} we had a deal", "me_bot"),
        E("{breaker} u said u wouldnt block me", "block_me_bot"),
        E("{breaker} promised not to rob u lol", "rob_you_bot"),
        E("lol {breaker} said they wouldnt rob u", "rob_you_bot"),
        E("{breaker} promised not to block u lol", "block_you_bot"),
        E("cant trust {breaker} lol", "you_bot"),
        E("wow ok", "again_me_you"),
        E("noted", "again_me_you"),
        E("unreal", "again_me_you"),
        E("a deal is a deal", "again_me_you"),
        E("i wont forget that", "again_me_you"),
        E("thats cold", "again_me_you"),
        E("{breaker} broke the deal", "again_you_bot"),
        E("{breaker} went back on it", "again_you_bot"),
        E("classic {breaker}", "again_you_bot"),
        E("{breaker} cant be trusted", "again_you_bot"),
        E("thats on {breaker}", "again_you_bot"),
        E("{breaker} didnt keep their word", "again_you_bot"),
    ],
    "deal_unpaid": [  # VA6b: the target of a deal agreed at a 7 didn't pay when the trade came
        E("we had a deal, where's my {get}", "you"),
        E("u said yes to {get} for {give}", "you"),
        E("u agreed to {get}, pay up", "you"),
        E("{target}, we had a deal, where's my {get}", "bot"),
        E("{target} u agreed to {get} for {give}", "bot"),
        E("we had a deal", "again"),
        E("u agreed to this", "again"),
        E("pay up", "again"),
        E("thats not what we agreed", "again"),
    ],
    "deal_gift": [
        E("cant just give cards away, gotta be a trade", "plain"),
        E("game wont let me gift cards", "plain"),
        E("cant just give u {you_get}, it has to be a trade", "plain"),
        E("no free {you_get_res}, its gotta be a trade", "plain"),
        E("cant gift it, but ill give u {you_get} for {you_give}", "counter"),
        E("no gifts, but ill do {you_get} for {you_give}", "counter"),
        E("cant gift it, but ill give u {you_get} for {you_give} if u stay off me", "counter_rob"),
        E("cant gift it, but ill give u {you_get} for {you_give} if u dont block me", "counter_block"),
        E("no gifts, sorry", "again"),
        E("gotta trade for it", "again"),
        E("it has to be a trade", "again"),
        E("trades only", "again"),
        E("cant do gifts", "again"),
        E("only trades work here", "again"),
    ],
}
TYPES = tuple(POOLS)


def cards(d) -> Optional[str]:
    """"2 wheat", "a sheep", "an ore", "a wheat and a sheep" (``d``: {res: n} or a 5-vector)."""
    if not isinstance(d, dict):
        d = {r: int(n) for r, n in zip(RES, d) if n}
    parts = [(f"{n}" if n > 1 else ("an" if r[0] in "aeiou" else "a")) + f" {r}" for r, n in sorted(
        d.items(), key=lambda kv: RES.index(kv[0])) if n]
    return " and ".join(parts) if parts else None


def res_dict(vec) -> Dict[str, int]:
    return {r: int(n) for r, n in zip(RES, vec) if n}


def cond_ok(cond: Optional[str], f: Dict[str, Any]) -> bool:
    if cond is None:
        return True
    typ = "rob" if f.get("type") == core.NO_ROB else "block"
    side = lambda k: "you" if f.get(k) == "you" else "bot" if f.get(k) not in (None, "me") else "me"
    if f.get("again"):  # ``say``'s fallback for a line to you whose own lines were all said this game
        if f.get("line") == "answer":
            return cond == f"again_{f.get('answer')}"
        if f.get("line") == "follow":
            return cond == "again" and f.get("target") == "you"
        if f.get("line") == "broken":
            return cond == f"again_{side('victim')}_{side('breaker')}"
        if f.get("line") == "unpaid":
            return cond == "again" and f.get("target") == "you"
        return cond == "again" and f.get("line") == "gift"
    if f.get("line") == "pitch" and f.get("threat") in ("seven", "knight"):  # VA6b: it names its leverage
        return cond == f"{f['threat']}_{side('target')}"
    if f.get("line") == "unpaid":
        return cond == side("target")
    if f.get("line") == "pitch" or f.get("line") == "follow":
        return cond == f"{typ}_{side('target')}"
    if f.get("line") == "answer":
        to = side("offerer")
        if f.get("role") == "bribed":
            return cond == (f"yes_bribe_{typ}" if f.get("answer") == "yes" else "no_bribe")
        if f.get("answer") == "yes":
            return cond == f"yes_threat_{to}"
        return cond == (f"no_bluff_{to}" if f.get("bluff_block") else f"no_threat_{to}")
    if f.get("line") == "broken":
        v, b = side("victim"), side("breaker")
        return cond in (f"{typ}_{v}_{b}", f"{v}_{b}")
    if f.get("line") == "gift":
        if not f.get("counter"):
            return cond == "plain"
        thr = f.get("threat")
        return cond == ("counter" if thr is None else f"counter_{'rob' if thr == core.NO_ROB else 'block'}")
    return False


def slots(f: Dict[str, Any]) -> Dict[str, Optional[str]]:
    s = {k: TM._name(f.get(k)) for k in ("target", "offerer", "breaker", "victim")}
    for k in ("get", "give", "you_get", "you_give", "offer_get", "offer_give"):
        s[k] = cards(f[k]) if f.get(k) else None
    s["you_get_res"] = " and ".join(sorted(f["you_get"], key=RES.index)) if f.get("you_get") else None
    s["offer_give_res"] = " and ".join(sorted(f["offer_give"], key=RES.index)) if f.get("offer_give") else None
    return s


def options(intent, profile, rng) -> List[TM.Option]:
    """Usable lines for the intent, in this line's preference order (the template flavour draw)."""
    f = intent.facts
    sl = slots(f)
    pool = [e for e in POOLS[intent.type] if cond_ok(e.cond, f) and all(
        sl.get(n) is not None for _, n, _, _ in TM._FMT.parse(e.text) if n and n in sl)]
    if not pool:
        return []
    lvl = TM.LEVEL[profile.profanity]
    marker, dmn, wow, order = TM._draws(pool, profile, rng)
    return [TM._render(pool[i], sl, lvl, dmn, wow, marker, intent.type) for i in order]


def say(session, n: int, speaker: str, typ: str, facts: Dict[str, Any], addressee: str, slot: int,
        must: bool, **meta) -> Optional[Dict[str, Any]]:
    """One deal line by bot ``speaker`` (None when the voice is off, the line is optional and not allowed now, or every
    option is invalid or already said this game). A line to you (``must``) whose own lines were all said this game
    falls back to the neutral lines of its kind (answers, follow-throughs, broken promises, gift answers)."""
    d = session.voice
    if not session._talks() or speaker not in d.bots:
        return None
    pub = d._pub
    if not must and (d.quiet or rate.capped(d.chat) or int(pub["players"][speaker]["victory_points"]) >= NEAR_WIN):
        return None
    prof = d.profiles[speaker]
    for f in ((facts, {**facts, "again": True}) if must else (facts,)):
        intent = d.extractor._mk(typ, speaker, addressee, f, pub, priority=True)
        rng = voice_rng(LINE_STREAM, d.seed, n, d.seats[speaker], 700 + slot)
        for opt in options(intent, prof, rng):
            if validate(opt.text, intent, prof.profanity).ok and d.memory.ok(speaker, None, opt.text):
                return d._add(n, speaker, "bot", opt.text, intent=typ, src="template", tid=opt.tid, **meta)
    return None


def react(session, events: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Lines for the deal events of one applied action (live only)."""
    d, L = session.voice, session.human
    st = session.env.game.state
    out: List[Dict[str, Any]] = []
    nm = lambda c, sp: name_for(c, sp, L)
    for k, ev in enumerate(events):
        kind = ev["kind"]
        line = None
        if kind == "offer" and ev["offerer"] != L and ev["by"] == "offerer":
            sp, to = ev["offerer"], ev["to"]
            f = {"line": "pitch", "subject": "me", "target": nm(to, sp), "type": ev["type"], "get": res_dict(ev["get"]),
                 "give": res_dict(ev["give"])}
            if ev.get("threat"):  # VA6b: what the threat stands on (its 7 is public; its knight, it reveals)
                f["threat"] = ev["threat"]
                f.update({"seven": {"sum": 7, "roller": "me"}, "knight": {"leverage": "knight"}}.get(ev["threat"], {}))
            line = say(session, n, sp, "deal_pitch", f, nm(to, sp) if to != L else "you", k, must=to == L,
                       deal=ev["deal"])
        elif kind == "answer" and ev["who"] != L:
            deal = session._book.deals[ev["deal"]]
            sp, off = ev["who"], deal["offerer"]
            f = {"line": "answer", "subject": "me", "offerer": nm(off, sp), "type": deal["type"],
                 "answer": "yes" if ev["yes"] else "no", "role": "threatened" if deal["by"] == "offerer" else "bribed",
                 "offer_give": res_dict(deal["give"]), "offer_get": res_dict(deal["get"])}
            if not ev["yes"] and deal["by"] == "offerer" and deal["type"] == core.NO_BLOCK:
                f["bluff_block"] = core.c_block(st, Color(off), Color(sp)) == 0
            line = say(session, n, sp, "deal_answer", f, "you" if off == L else nm(off, sp), k, must=off == L,
                       deal=ev["deal"])
        elif kind == "follow":
            sp, tg = ev["threatener"], ev["target"]
            f = {"line": "follow", "subject": "me", "target": nm(tg, sp), "type": ev["type"],
                 "get": res_dict(session._book.deals[ev["deal"]]["get"])}
            line = say(session, n, sp, "deal_follow", f, "you" if tg == L else nm(tg, sp), k, must=tg == L,
                       deal=ev["deal"])
        elif kind == "unpaid":  # VA6b: the threatener calls out a target that agreed at the 7 and then didn't pay
            sp, tg = ev["offerer"], ev["target"]
            deal = session._book.deals[ev["deal"]]
            f = {"line": "unpaid", "subject": "me", "target": nm(tg, sp), "get": res_dict(deal["get"]),
                 "give": res_dict(deal["give"])}
            line = say(session, n, sp, "deal_unpaid", f, "you" if tg == L else nm(tg, sp), k, must=tg == L,
                       deal=ev["deal"])
        elif kind == "break":
            br, vic = ev["promiser"], ev["promisee"]
            sp = vic if vic != L else bystander(session, br, n)
            if sp is not None:
                f = {"line": "broken", "subject": nm(br, sp), "breaker": nm(br, sp), "victim": nm(vic, sp),
                     "type": ev["type"]}
                line = say(session, n, sp, "deal_broken", f, "you" if br == L else nm(br, sp), k,
                           must=L in (br, vic), deal=ev["deal"])
        if line is not None:
            out.append(line)
    return out


def bystander(session, breaker: str, n: int) -> Optional[str]:
    """A bot to call out a promise broken to you (a public voice-RNG pick among the other bots)."""
    d = session.voice
    bots = [c for c in d.bots if c != breaker]
    if not bots:
        return None
    return bots[int(voice_rng(LINE_STREAM, d.seed, n, 9, 770).integers(len(bots)))]


def gift_answer(session, n: int, gift: Dict[str, Any], counter: Optional[Dict[str, Any]], speaker: str
                ) -> Optional[Dict[str, Any]]:
    """The answer to a request for a gift: gifts aren't legal trades; with ``counter`` (from your side: {give, get,
    promise}) the bot names the trade it would take instead."""
    f: Dict[str, Any] = {"line": "gift", "subject": "me", "counter": counter is not None,
                         "threat": (gift.get("threat") or {}).get("type") if counter is not None else None,
                         "you_get": dict(gift["get"])}
    if counter is not None:
        f.update(you_get=dict(counter["get"]), you_give=dict(counter["give"]))
    return say(session, n, speaker, "deal_gift", f, "you", 0, must=True, to_human=True)


def promise_text(promise: Dict[str, str], to: Optional[str], human_name: str = "you") -> str:
    """A promise from the writer's side ({type, by: me | you}): "you won't rob red for 2 turns", "red won't block you
    for 2 turns" (``to`` None: whoever takes the deal)."""
    verb = "rob" if promise["type"] == core.NO_ROB else "block"
    other = to.lower() if to else "them"
    if promise["by"] == "me":
        return f"{human_name} won't {verb} {other} for 2 turns"
    return f"{other if to else 'they'} won't {verb} {human_name} for 2 turns"
