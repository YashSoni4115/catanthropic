"""Template pools (Spec VA2): casual game-night table talk in Yash's style (lowercase texting, short, specific to
what just happened, no stock catchphrases, no tone tags, rarely a vocative).

Rules the pools follow (tests sweep every entry through the validator):
  * fact slots only from ``intent.facts``; names are written lowercase ("red"), the human is "you" / "u" / "ur";
  * a line addressed to another BOT never says "you" (the validator reads "you" as the human): use its name;
  * no regional marker words in the pools (the realizer adds at most one, rarely) and no swear words except the
    ``{dmn}`` slot (a mild word, rare) and the ``{wow}`` slot of escalation entries (strong only for salty bots);
  * no two entries share a sentence, so the no-repeat rule never throws away a fresh line.
Spec VA4: table politics from each bot's own playing model (``leader_target``, ``robber_deflect``,
``robbed_not_leader``, ``kingmaker``), lines that fire only when true (``got_need``, ``roll_plea``, the robber
apology, the title-steal jab, discards), Yash's own lines verbatim where they fit, and heated swearing: strong words
and the playful "fuck you <player>" / "gg fuckers" only in heated moments and only for salty bots (``prof``).
Entry: ``E(text, cond=None, tones=None, caps=False, prof=None)``; ``prof`` limits it to those profanity levels.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, NamedTuple, Optional


class E(NamedTuple):
    text: str
    cond: Optional[str] = None
    tones: Optional[FrozenSet[str]] = None
    caps: bool = False
    prof: Optional[FrozenSet[str]] = None


def T(*names: str) -> FrozenSet[str]:
    return frozenset(names)


HYPE, COCKY, SARC, DEAD, GRUMP = T("hype"), T("cocky"), T("sarcastic"), T("deadpan"), T("grumpy")
SALTY, MILD, CLEAN, SWEARS = T("salty"), T("mild"), T("none"), T("mild", "salty")

POOLS: Dict[str, List[E]] = {
    "greeting": [
        E("lets gooo", tones=HYPE), E("ok im feeling lucky this game", tones=HYPE), E("game night lets go"),
        E("alright who's ready to lose", tones=COCKY), E("calling it now, this one's mine", tones=COCKY),
        E("this board looks cursed ngl", tones=SARC), E("cant wait for the robber to hate me again", tones=SARC),
        E("glhf", tones=DEAD), E("alright. lets play", tones=DEAD),
        E("no robber on me this game pls", tones=GRUMP), E("i already know my numbers wont roll", tones=GRUMP),
        E("ok lets see who the robber picks on today"), E("whoever robs me first is getting blocked all game"),
        E("good luck everyone, mostly to me"), E("alright alright, lets do this"),
    ],
    "leader_callout": [
        E("wait {leader} is already at {vp}", "leader_bot"), E("bro look at {leader} already at {vp}", "leader_bot9", caps=True),
        E("uh guys {leader} is on {vp}", "leader_bot"), E("ok {leader} is at {vp}, we gotta do something", "leader_bot"),
        E("{leader} at {vp} and nobody is blocking? cmon", "leader_bot"), E("someone stop {leader} pls, {vp} points", "leader_bot"),
        E("{leader} is creeping, {vp} already", "leader_bot8"), E("how is {leader} at {vp} already", "leader_bot"),
        E("robber goes on {leader} from now on, {vp} points", "leader_bot"), E("we're letting {leader} win lol, {vp} points", "leader_bot"),
        E("{leader} is literally about to win", "leader_bot9"), E("{leader} at {vp}, its over unless we do something", "leader_bot9"),
        E("nobody trade with {leader} anymore, {vp} points", "leader_bot"), E("guys. {leader} has {vp} points. do something", "leader_bot", tones=DEAD),
        E("are we just gonna watch {leader} win at {vp}?", "leader_bot", tones=SARC),
        E("wait ur at {vp} already??", "leader_you"), E("how are u at {vp} bro", "leader_you"),
        E("ok everyone the robber goes on you now", "leader_you"), E("ur at {vp}? not on my watch", "leader_you"),
        E("nah ur not winning this, {vp} is enough", "leader_you"), E("who let u get to {vp}??", "leader_you"),
        E("{vp} points already? slow down", "leader_you"), E("everyone stop trading with you, ur at {vp}", "leader_you9"),
        E("{vp} POINTS?? STOP IT", "leader_you9", caps=True),
    ],
    "leader_target": [
        E("someone get this guy", "target_actor"), E("yo target this guy", "target_actor"),
        E("bro someone block this guy", "target_actor"), E("this guy needs to be stopped", "target_actor"),
        E("ok this guy is cooking, somebody do something", "target_actor"),
        E("yo target {target}", "target_bot"), E("everyone go after {target} now", "target_bot"),
        E("{target} is cooking, robber goes there", "target_bot"), E("nobody trade with {target} from here on", "target_bot"),
        E("{target} at {vp} and nobody is doing anything?", "target_bot_vp"),
        E("we really letting {target} get to {vp} huh", "target_bot_vp"),
        E("ok its everyone vs u now", "target_you"), E("everyone go after u now lol", "target_you"),
        E("u at {vp}? yeah we're targetting u now", "target_you_vp"),
        E("{target} gotta be stopped fr", "target_bot", tones=GRUMP), E("TARGET {target} RN", "target_bot", tones=HYPE, caps=True),
        E("not to be dramatic but {target} is winning", "target_bot", tones=SARC),
    ],
    "robber_deflect": [
        E("put it on {target} hes cooking", "deflect_bot_you"), E("rob {target} not me, hes the one winning", "deflect_bot_you"),
        E("{target}'s the one winning, put it there", "deflect_bot_you"),
        E("{mover} send it to {target}, hes cooking", "deflect_bot_bot"), E("{mover} rob {target} not me", "deflect_bot_bot"),
        E("{mover} the one winning is {target}, not me", "deflect_bot_bot"),
        E("{mover} come on, {target} is on {target_vp}", "deflect_bot_bot_vp"),
        E("ur literally winning, the robber should be on u not me", "deflect_you_bot"),
        E("{mover} pls, the one winning is right there and its not me", "deflect_you_bot"),
        E("why would {mover} rob me when ur the one in first", "deflect_you_bot"),
        E("robber on {target} or im flipping the table", "deflect_bot_you", tones=HYPE),
    ],
    "robbed_not_leader": [
        E("why'd you rob me and not {target}, he's at {target_vp}", "rob_you_bot_vp"),
        E("why me and not {target}?? hes the one winning", "rob_you_bot"),
        E("why the fuck did u rob me and not {target}", "rob_you_bot", prof=SALTY),
        E("damn, me over {target}? thats crazy", "rob_you_bot", prof=SWEARS),
        E("{mover} why not {target} tho", "rob_bot_bot"), E("{mover} robbing me while {target} is at {target_vp}, sure", "rob_bot_bot_vp"),
        E("{mover} what the fuck, {target} is the one winning", "rob_bot_bot", prof=SALTY),
        E("{mover} why rob me, the one winning is right here", "rob_bot_you"),
        E("{mover} robbing me when ur in first is crazy", "rob_bot_you"),
        E("why did you block me and not {target}", "block_you_bot"), E("block {target} next time, not me", "block_you_bot"),
        E("{blocker} block {target} instead of me", "block_bot_bot"), E("{blocker} blocking me while {target} runs away with it", "block_bot_bot"),
        E("{blocker} blocking me while ur winning, interesting", "block_bot_you"),
    ],
    "kingmaker": [
        E("bro {leader} im gonna sell my soul to {runner} to make sure {leader} doesnt win", "km_bot_bot"),
        E("ok im playing for {runner} now, {leader} is not winning this", "km_bot_bot"),
        E("bro im gonna sell my soul to {runner} to make sure u dont win", "km_you_bot"),
        E("{runner} im with u now, anything to stop this guy", "km_you_bot"),
        E("ok im on ur side now, {leader} cant win this", "km_bot_you"),
        E("im gonna sell my soul to u to make sure {leader} doesnt win", "km_bot_you"),
    ],
    "got_need": [
        E("finally some {res}"), E("FINALLY {res}", tones=HYPE, caps=True), E("ok {res}, been waiting on that"),
        E("about time i got {res}", tones=GRUMP), E("{res}, finally", tones=DEAD),
    ],
    "roll_plea": [
        E("can i get a {number} bro please"), E("cmon {number}, just once"), E("need a {number} so bad rn"),
        E("{number} pls {number} pls", tones=HYPE), E("watch it not be a {number} again", tones=GRUMP),
    ],
    "robber_plea": [
        E("Dont put the robber on me I barely have any way to win", "odds_low"),
        E("im already losing, leave me alone", "odds_low"), E("robbing me is kicking me while im down", "odds_low"),
        E("i only have {my_cards} cards, pick someone else", "few_cards"),
        E("theres nothing worth stealing in my hand trust me", "few_cards"),
        E("im on {my_vp} points, have some mercy", "low_vp"), E("leave me alone im on {my_vp}", "low_vp"),
        E("{mover} i swear if that robber lands on me", "mover_bot"), E("dont do it {mover}", "mover_bot"),
        E("{mover} pls, anyone but me", "mover_bot"), E("{mover} think about who's actually winning", "mover_bot"),
        E("you better not put that {dmn}robber on me", "mover_you"), E("pls not me, im begging", "mover_you"),
        E("you better not put that fucken robber on me", "mover_you", prof=SALTY),  # Yash's own line (PM 2026-12-12)
        E("not my {dmn}tiles again pls"), E("i just got my numbers going, dont"),
        E("whoever gets the robber, its not me right?", tones=SARC), E("robber on me would be so rude", tones=GRUMP),
        E("ROBBER STAYS AWAY FROM ME", tones=HYPE, caps=True),
    ],
    "blocked": [
        E("whyd you block me...", "blocker_you"), E("bro whyd you take my spot", "blocker_you_spot"),
        E("that was MY spot", "spot"), E("{blocker} really just took my spot huh", "blocker_bot_spot"),
        E("ok {blocker} that was personal", "blocker_bot"), E("i was literally about to build there", "spot"),
        E("{blocker} cut my road?? unreal", "blocker_bot_road"), E("my road is cut in half, thanks {blocker}", "blocker_bot_road"),
        E("u cut my road bro why", "blocker_you_road"), E("of all the spots that one?", "spot"),
        E("i was saving that spot smh", "spot"), E("cool, my road goes nowhere now", "road"),
        E("remember this {blocker}", "blocker_bot"), E("whyd u do that to my road", "blocker_you_road"),
        E("{blocker} blocking me like that is crazy", "blocker_bot"), E("u really built right in front of me huh", "blocker_you"),
        E("so thats how its gonna be", tones=GRUMP), E("spot gone. moving on", tones=DEAD), E("bold move, blocking me", tones=SARC),
        E("you're getting targetted all game now ngl", "blocker_you"), E("{blocker} is getting targetted all game now ngl", "blocker_bot"),
    ],
    "robber_on_me": [
        E("{mover} why me", "robbed_bot"), E("seriously {mover}? of all people", "robbed_bot"),
        E("ok {mover} its on now", "robbed_bot"), E("thats cold {mover}", "robbed_bot"), E("really {mover}?", "robbed_bot"),
        E("{mover} said no mercy huh", "robbed_bot"), E("{mover} i will remember this", "robbed_bot"),
        E("{mover} robbed me, cool cool cool", "robbed_bot", tones=SARC),
        E("{mover} hit me again?? unbelievable", "again_bot"), E("back to back {mover}? {wow}", "again_bot"),
        E("{wow}, {mover} robbed me again", "again_bot"),
        E("robber on my {tile_res}, thanks {mover}", "tile_only_bot"), E("{mover} parked it on my {tile_num}, cool", "tile_only_bot"),
        E("my {tile_res} is blocked now great", "tile_only"),
        E("{mover} what the fuck man", "robbed_bot", prof=SALTY), E("are u fucking serious {mover}", "robbed_bot", prof=SALTY),
        E("damn {mover}, really?", "robbed_bot", prof=SWEARS),
        E("yeah im cooked now", "robbed_odds_low"), E("cool, im so cooked", "robbed_odds_low"),
        E("still ahead tho lol", "robbed_odds_high"), E("doesnt even hurt, im up", "robbed_odds_high"),
    ],
    "you_robbed_me": [
        E("u really robbed me huh", "robbed"), E("wow ok, i see how it is", "robbed"), E("u took my {stolen}?? i needed that", "stolen"),
        E("of all people u pick me?", "robbed"), E("ok its on now", "robbed"), E("oh im remembering that one", "robbed"),
        E("my {stolen}... rip", "stolen"), E("ur getting robbed back next turn", "robbed", tones=COCKY),
        E("cool, rob the guy who's losing", "robbed", tones=SARC), E("rude", "robbed", tones=DEAD),
        E("AGAIN? u robbed me twice in a row bro", "again"), E("twice in a row?? {wow}", "again"),
        E("{wow}, u robbed me again", "again"),
        E("robber on my {tile_res}? thanks a lot", "tile_only"), E("get that robber off my {tile_num}", "tile_only"),
        E("are u fucking kidding me", "robbed", prof=SALTY), E("bro what the fuck", "robbed", prof=SALTY),
        E("damn u really did that", "robbed", prof=SWEARS),
        E("great, now im actually cooked", "robbed_odds_low"), E("im cooked fr", "robbed_odds_low"),
        E("lol im still ahead, enjoy it", "robbed_odds_high"),
    ],
    "robber_by_me": [
        E("had to do it my bad", "sorry_victim"), E("sorry {victim} nothing personal", "sorry_bot"),
        E("robber goes on {victim}, sorry", "sorry_bot"), E("sorry {victim}, someone had to get it", "sorry_bot"),
        E("dont be mad", "sorry_you"), E("it had to be someone", "sorry_you"),
        E("{victim} had it coming", "top_bot", tones=COCKY), E("{victim} is the one winning, had to", "top_bot"),
        E("ur the one winning, it had to be u", "top_you"), E("u had it coming lol", "top_you", tones=COCKY),
        E("thanks for the {stolen}", "stolen"), E("i'll take that {stolen} thank u", "stolen"),
        E("robber's chilling on the {tile_num} now", "nosteal"),
        E("putting the robber somewhere harmless, everyone relax", "nosteal"),
    ],
    "trade_bots": [E("ty {partner}"), E("good deal {partner}"), E("appreciate it {partner}"), E("nice trade {partner}"),
                   E("{partner} with the clutch trade")],
    "idle_nudge": [
        E("bro hurry and take ur turn", "level1"), E("ur turn btw", "level1"), E("hello?? ur turn", "level1"),
        E("we're waiting on u", "level1"), E("any day now", "level1"), E("u alive?", "level1"),
        E("bro its ur turn", "level1"), E("cmon we're getting old here", "level1"), E("u good? ur up", "level1"),
        E("take ur time... jk hurry", "level1"), E("tick tock", "level1"), E("whenever ur ready lol", "level1"),
        E("earth to u", "level1"), E("still deciding?", "level1"), E("its not chess, just go", "level1"),
        E("dont make me start a timer", "level1"), E("u planning world domination over there?", "level1"),
        E("any plans or are we napping", "level1"), E("go go go, ur up", "level1"),
        E("{wow} how are you not done yet", "level2"), E("did u fall asleep", "level2"),
        E("im about to start my turn without u", "level2"), E("bro its been forever", "level2"),
        E("ok now im actually bored", "level2"), E("hellooo???", "level2", caps=True),
        E("ok i made a sandwich and its still ur turn", "level2"), E("this turn is taking longer than the whole game", "level2"),
        E("im gonna fall asleep over here", "level2"), E("ok im timing u now", "level2"), E("ok just pick something pls", "level2"),
    ],
    "exchange": [
        # someone robbed: the robber answers the complaint
        E("nothing personal {to}", "ex:robbery:robber"), E("had to be someone {to}", "ex:robbery:robber"),
        E("{to} relax its one card", "ex:robbery:robber"), E("dont take it personal {to}", "ex:robbery:robber"),
        E("next time i'll pick someone else", "ex:robbery:robber"), E("lol sorry {to}", "ex:robbery:robber"),
        E("{to} will live", "ex:robbery:robber"),
        # the robbed bot answers a gloat
        E("yeah ok, sure", "ex:robbery:victim"), E("this isnt over {to}", "ex:robbery:victim"), E("noted for the record {to}", "ex:robbery:victim"),
        E("{to} karma is coming", "ex:robbery:victim"),
        # the robber's mover answers a plea
        E("sorry {to}, gotta do what i gotta do", "ex:plea:mover"), E("no promises {to}", "ex:plea:mover"),
        E("we'll see", "ex:plea:mover"), E("lol nope", "ex:plea:mover"), E("{to} relax", "ex:plea:mover"),
        E("maybe maybe not", "ex:plea:mover"), E("begging wont help {to}", "ex:plea:mover"),
        E("fine {to}, i'll think about it", "ex:plea:mover"),
        # the leader answers a callout
        E("relax im not even close", "ex:callout:leader"), E("lol its too late", "ex:callout:leader"),
        E("dont listen to {to}", "ex:callout:leader"), E("im just vibing", "ex:callout:leader"),
        E("nobody can stop me now", "ex:callout:leader"), E("{to} chill", "ex:callout:leader"),
        E("im barely winning", "ex:callout:leader"),
        # another bot agrees with the callout
        E("fr someone do something", "ex:callout:ally"), E("yeah we gotta gang up", "ex:callout:ally"),
        E("agreed, robber on {leader} next", "ex:callout:ally"), E("on it", "ex:callout:ally"),
        E("fr, no more trades with {leader}", "ex:callout:ally"), E("ya this is getting scary", "ex:callout:ally"),
        # the blocker answers
        E("lol my bad {to}", "ex:blocked:blocker"), E("had to {to}", "ex:blocked:blocker"),
        E("should of been faster", "ex:blocked:blocker"), E("sorry {to}, needed that spot", "ex:blocked:blocker"),
        E("first come first served", "ex:blocked:blocker"), E("its just business {to}", "ex:blocked:blocker"),
        E("{to} its a race lol", "ex:blocked:blocker"),
        # trade partner
        E("np {to}", "ex:trade:partner"), E("anytime {to}", "ex:trade:partner"), E("good doing business", "ex:trade:partner"),
        E("we should team up more {to}", "ex:trade:partner"),
        # game over
        E("gg", "ex:gameover:gg"), E("gg wp", "ex:gameover:gg"), E("well played everyone", "ex:gameover:gg"),
        E("that was close", "ex:gameover:gg"), E("rematch?", "ex:gameover:gg"), E("gg {to}, lucky dice tho", "ex:gameover:gg"),
        E("good game honestly", "ex:gameover:gg"),
        # the first speaker gets the last word
        E("ok thats war", "ex:robbery:back"), E("remember that {to}", "ex:robbery:back"), E("watch, i'll get it back", "ex:robbery:back"),
        E("lol cope", "ex:robbery:back_robber"), E("talk is cheap {to}", "ex:robbery:back_robber"),
        E("sure thing {to}", "ex:robbery:back_robber"),
        E("pls", "ex:plea:back"), E("im begging", "ex:plea:back"), E("cmon {to}, have a heart", "ex:plea:back"),
        E("bet", "ex:blocked:back"), E("ok we're enemies now", "ex:blocked:back"), E("ok, noted for later", "ex:blocked:back"),
        E("see this is the problem", "ex:callout:back"), E("thats exactly what a winner would say", "ex:callout:back"),
        E("finally someone gets it", "ex:callout:back_ally"), E("ok good, team robber it is", "ex:callout:back_ally"),
        E("ty {to}, lets do this", "ex:callout:back_ally"),
        E("anytime, seriously", "ex:trade:back"), E("rematch, right now", "ex:gameover:back"), E("next time for sure", "ex:gameover:back"),
        E("ty ty", "ex:gameover:back_winner"), E("{to} made me work for it", "ex:gameover:back_winner"),
        E("same time next game?", "ex:gameover:back_winner"),
    ],
    "win_mine": [
        E("gg fuckers", prof=SALTY), E("damn that felt good, gg", prof=SWEARS),
        E("gg everyone, that was fun"), E("GG LETS GOOO", tones=HYPE, caps=True), E("and thats the game"),
        E("ez gg", tones=COCKY), E("gg wp, that was a good one"), E("told everyone i had this", tones=COCKY), E("thats the dub. ggs", tones=DEAD),
        E("finally a win", tones=GRUMP), E("wow i actually won", tones=SARC),
    ],
    "win_yours": [
        E("gg u earned that"), E("wow gg"), E("ok ok gg"), E("u actually won lol gg"), E("gg, well played"),
        E("i was literally one point away, gg", "close"), E("one point. ONE. {wow}", "close"),
        E("so close... respect", "close"), E("ur cracked gg", tones=HYPE), E("gg, i'll get u next time", tones=COCKY),
        E("gg i guess", tones=GRUMP), E("congrats i guess", tones=SARC),
        E("fuck, gg", prof=SALTY), E("damn, gg tho", prof=SWEARS), E("gg fuckers, run it back", prof=SALTY),
    ],
    "win_other": [
        E("gg {winner}, well played"), E("{winner} wins, gg"), E("how did {winner} win that"), E("nooo i was so close", "close"),
        E("{wow} i was one point away", "close"), E("gg {winner}, didnt see that coming"),
        E("{winner} really pulled that off", tones=HYPE), E("of course {winner} wins", tones=GRUMP),
        E("congrats {winner} i guess", tones=SARC), E("good game {winner}", tones=DEAD),
        E("fuck that was close, gg {winner}", "close", prof=SALTY), E("damn, gg {winner}", prof=SWEARS),
        E("gg fuckers, next one is mine", prof=SALTY),
    ],
    "lr_mine": [E("longest road is mine now"), E("LONGEST ROAD LETS GO", tones=HYPE, caps=True),
                E("took longest road from {previous}, sorry", "previous_bot"), E("my roads finally paid off"),
                E("{length} long baby", tones=COCKY), E("haha fuck you {previous}", "previous_bot", prof=SALTY),
                E("haha ur cooked", "previous_you")],
    "lr_lost": [E("{holder} took longest road from me?? wow", "holder"), E("there goes my longest road"),
                E("ok {holder} that was mean", "holder"), E("not my longest road", tones=GRUMP),
                E("{holder} took my fucking road", "holder", prof=SALTY), E("damn {holder}, my road", "holder", prof=SWEARS)],
    "lr_yours": [E("u got longest road? not for long"), E("nice road u got there"), E("ok ur roads are kinda long")],
    "lr_other": [E("{holder} with longest road now huh"), E("{holder} out here building highways")],
    "la_mine": [E("largest army is mine"), E("my knights are undefeated"), E("LARGEST ARMY LETS GO", tones=HYPE, caps=True),
                E("haha fuck you {previous}, army is mine now", "previous_bot", prof=SALTY),
                E("ur cooked lol, army is mine", "previous_you")],
    "la_lost": [E("{holder} took my army?? cold", "holder"), E("there goes my largest army"), E("my knights betrayed me"),
                E("{holder} took my army, are u fucking kidding", "holder", prof=SALTY),
                E("damn {holder}, there goes my army", "holder", prof=SWEARS)],
    "la_yours": [E("u got largest army? big flex"), E("ok ur knights are scary")],
    "la_other": [E("{holder} has largest army now, great"), E("{holder} and all those knights")],
    "my_city": [E("city time"), E("new city, im cooking"), E("upgraded, lets go", tones=HYPE), E("city. been waiting forever for that", tones=GRUMP)],
    "my_settlement": [E("another settlement down"), E("new settlement, nobody touch it"), E("settlement up", tones=DEAD)],
    "your_city": [E("ok nice city"), E("u got a city already?"), E("that city is kinda scary")],
    "your_settlement": [E("nice spot ngl"), E("u really went there huh"), E("ok i see that settlement")],
    "your_road": [E("where is that road even going"), E("u love roads huh")],
    "big_production": [E("{count} cards off one roll LETS GO", tones=HYPE), E("the {sum} finally hit for me"),
                       E("{count} cards, im rich"), E("thank u {sum}"), E("we love 6s", "sum6"), E("we eating good")],
    "your_production": [E("{count} cards?? save some for us"), E("the {sum} loves u huh")],
    "drought": [E("{rolls} rolls and i got nothing"), E("my numbers are dead"), E("does anyone else not get cards or is it just me"),
                E("{rolls} rolls. zero cards. great", tones=SARC), E("these dice hate me", tones=GRUMP),
                E("no cards again, im so cooked", "odds_low"), E("dry spell but im still up lol", "odds_high")],
    "dev_played_mine": [E("knight time, robber is moving", "knight"), E("monopoly on {res}, hand it over", "monopoly"),
                        E("{total} {res} thank u very much", "monopoly_total"), E("year of plenty lets go", "year"),
                        E("free roads lol", "roadb")],
    "dev_played_yours": [E("a knight? ok", "knight"), E("a monopoly on {res}?? come on", "monopoly"),
                         E("u took {taken_me} {res} from me??", "monopoly_me"), E("year of plenty, must be nice", "year"),
                         E("more roads? where are they even going", "roadb")],
    "dev_bought_mine": [E("dont worry about this card"), E("ooh i like this one")],
    "dev_bought_yours": [E("ooh what'd u get"), E("im not scared of ur dev cards")],
    "answer_yours": [  # VA5: agreement only for a real accept, refusal only for a real reject; reasons from its own logic
        E("deal", "yes_plain"), E("sure why not", "yes_plain"), E("ok bet", "yes_plain"), E("ight deal", "yes_plain"),
        E("yeah ok", "yes_plain"), E("say less", "yes_plain"), E("ok ill take the {you_give}", "yes_plain"),
        E("fine, {you_get} for {you_give} works", "yes_plain"), E("{you_give} for {you_get}, deal", "yes_plain"),
        E("deal, i need {want_res}", "yes_need"), E("bet, been needing {want_res}", "yes_need"),
        E("ok yes, {want_res} is exactly what i need", "yes_need"), E("yes pls, i need {want_res}", "yes_need"),
        E("{want_res} is just what i needed, deal", "yes_need"),
        E("nah", "no_plain"), E("not for that", "no_plain"), E("hard pass", "no_plain"), E("pass", "no_plain"),
        E("nah im good", "no_plain"), E("no thanks", "no_plain"), E("gonna pass on that", "no_plain"),
        E("{you_give} for {you_get}? id rather not", "no_plain"), E("nah, not for {you_give}", "no_plain"),
        E("nah i dont need {spare_res}", "no_need"), E("i dont need {spare_res} rn", "no_need"),
        E("{spare_res}? nah im good on that", "no_need"), E("got no use for {spare_res}", "no_need"),
        E("what would i even do with {spare_res}", "no_need"),
        E("thats a rip off", "no_ripoff"), E("lol no, thats a rip off", "no_ripoff"), E("thats a bad deal for me", "no_ripoff"),
        E("id be losing on that", "no_ripoff"), E("nah that sets me back", "no_ripoff"),
        E("not worth it for me", "no_worth"), E("u gotta give me more than that", "no_worth"),
        E("add something and we can talk", "no_worth"), E("not enough in it for me", "no_worth"),
        E("close, but not worth it", "no_worth"),
        E("that helps u more than me", "no_helps"), E("nah thats better for u than me", "no_helps"),
        E("u get more out of that than i do", "no_helps"), E("thats a better deal for u than me", "no_helps"),
        E("ur too close to winning, no", "no_leader"), E("ur way too close to winning for that", "no_leader"),
        E("not with u that close to winning", "no_leader"),
        E("not helping the leader", "no_leader_top"), E("nah ur winning, im not feeding u", "no_leader_top"),
        E("not trading with the leader lol", "no_leader_top"),
        E("dont have the {lack_res} for that", "no_cant"), E("cant, im short on {lack_res}", "no_cant"),
        E("not enough {lack_res} for that", "no_cant"), E("wish i could, not enough {lack_res}", "no_cant"),
    ],
    "trade_done": [E("solid trade"), E("ty for the {i_got_res}"), E("good doing business with u")],
    "discard_mine": [E("lost {count} cards ugh"), E("there goes half my hand"),
                     E("fuck i gotta discard my shit now", prof=SALTY), E("{count} cards gone, this is bullshit", prof=SALTY),
                     E("damn i gotta discard now", prof=MILD), E("ugh i gotta discard now", prof=CLEAN)],
    "discard_yours": [E("should of spent those lol"), E("{count} cards gone, rip")],
    "seven_mine": [E("seven lol, robber time"), E("rolled a {sum}, here comes the robber")],
    "seven_yours": [E("a 7... careful with that robber"), E("oh no a 7")],
    "seven_other": [E("{roller} with the 7, here we go"), E("a 7 from {roller}, nobody look at me")],
    "my_placement": [E("{spot_res} on {spot_nums}, i'll take it"), E("nice little spot for me")],
    "your_placement": [E("{spot_res} on {spot_nums}? bold"), E("i had my eye on that spot")],
    "vp_mine": [E("{vp} points, one more"), E("almost there"), E("{vp}. just saying", tones=DEAD)],
    "vp_threat": [E("{player} is on {vp}, watch out", "player_bot"), E("{vp} points, ok really slow down now", "player_you")],
    "offer_mine": [E("anyone got {get}? giving {give}"), E("{give} for {get}, who wants it")],
    "reply": [  # VA5b: planned replies (game logic picks the responder, its stance and the facts; REPLY: the rest)
        # the bot you went after pushes back: who it thinks the threat is
        E("lol me, ur the one winning", "pb_you"), E("lol nice try, ur the threat here", "pb_you"), E("look at urself before u say that", "pb_you"),
        E("nah ur the one to watch", "pb_you"), E("why me, ur literally on {you_vp}", "pb_you_vp"),
        E("ur on {you_vp} and ur coming for me?", "pb_you_vp"), E("u have {title} and ur coming at me?", "pb_you_title"),
        E("{threat} is the one u should worry about", "pb_bot"), E("nah {threat} is the real problem", "pb_bot"),
        E("why me, look at {threat}", "pb_bot"), E("wrong guy, its {threat}", "pb_bot"),
        E("{threat} is on {threat_vp} not me", "pb_bot_vp"), E("{threat} is on {threat_vp} and ur worried about me?", "pb_bot_vp"),
        E("{threat} has {title} tho", "pb_bot_title"),
        # another bot says whether it's in, from its own threat ranking
        E("im in, {target} has to go", "in"), E("bet, {target} is the problem", "in"), E("facts, {target} gotta be stopped", "in"),
        E("yeah ill help with {target}", "in"), E("yeah {target} is on {target_vp}, lets do it", "in_vp"),
        E("{target} at {target_vp}? im in", "in_vp"), E("{target} has {title} too, im down", "in_title"),
        E("nah ur the threat", "out_you"), E("lol not falling for that, ur winning", "out_you"),
        E("nice try, ur the real threat", "out_you"), E("ur on {you_vp} and u want us on {target}?", "out_you_vp"),
        E("u got {you_vp} points tho", "out_you_vp"), E("nah not {target}, {threat} worries me more", "out_bot"),
        E("idk, {threat} is a bigger problem than {target}", "out_bot"), E("{target}? nah, {threat} is the one", "out_bot"),
        E("nah {threat} is on {threat_vp}, {target} can wait", "out_bot_vp"), E("{threat} is on {threat_vp} tho, not {target}", "out_bot_vp"),
        # your defence: the bots that went after you argue, or back off and name their real threat
        E("nice try, ur winning", "argue"), E("chill lol, ur winning this", "argue"), E("nah ur the threat, sorry", "argue"),
        E("u know ur winning lol", "argue"), E("ur on {you_vp} bro", "argue_vp"),
        E("u got {you_vp} points and ur not winning lol", "argue_vp"), E("u have {title}, dont play dumb", "argue_title"),
        E("ur sitting on {you_cards} cards tho", "argue_cards"), E("ok fair, {threat} is the problem", "back_off"),
        E("true, {threat} is the one to watch", "back_off"), E("ight my bad, {threat} tho", "back_off"),
        E("fine ill leave u alone, {threat} is worse", "back_off"), E("fair, {threat} is on {threat_vp} anyway", "back_off_vp"),
        E("relax, {threat} is the one we're watching", "calm"), E("ur fine lol, {threat} is the problem", "calm"),
        E("nobody said u were, {threat} tho", "calm_none"), E("chill, {threat} is on {threat_vp}", "calm_vp"),
        # who's winning, is X winning
        E("u obviously", "ww_you"), E("honestly u", "ww_you"), E("its u lol", "ww_you"), E("u, ur on {you_vp}", "ww_you_vp"),
        E("{threat} for sure", "ww_bot"), E("honestly {threat}", "ww_bot"), E("gotta be {threat}", "ww_bot"),
        E("{threat} is on {threat_vp}, gotta be them", "ww_bot_vp"), E("{threat} has {title}, gotta be them", "ww_bot_title"),
        E("yeah {target} is winning", "isw_yes"), E("pretty much, {target} is the threat", "isw_yes"),
        E("yeah {target} is on {target_vp}", "isw_yes_vp"), E("nah its u", "isw_no_you"), E("nah ur winning", "isw_no_you"),
        E("nah {threat} is", "isw_no_bot"), E("not really, {threat} is the one", "isw_no_bot"),
        # why did u rob me, who should i rob
        E("ur the threat thats why", "why_you"), E("cuz ur winning", "why_you"), E("u know why lol", "why_you"),
        E("ur on {you_vp}, thats why", "why_you_vp"), E("nothing personal lol", "why_other"),
        E("had to put it somewhere", "why_other"), E("it wasnt personal i swear", "why_other"),
        E("wasnt me lol", "why_not_me"), E("i didnt rob u", "why_not_me"), E("check again, that wasnt me", "why_not_me"),
        E("rob {threat}", "advice"), E("go for {threat}", "advice"), E("{threat} if i were u", "advice"),
        E("{threat} is on {threat_vp}, rob them", "advice_vp"), E("dont ask me lol", "advice_self"),
        E("not telling u that", "advice_self"),
        # a taunt: the bot answers, another may pile on
        E("big talk when ur the one winning", "cb_you"), E("lol thats rich, ur winning", "cb_you"),
        E("big words when ur on {you_vp}", "cb_you_vp"), E("cheap talk lol", "cb"), E("say that when u win", "cb"),
        E("keep talking", "cb"), E("u wish", "cb"), E("we'll see whos laughing", "cb"),
        E("lmao {target} take the L", "pile"), E("not {target} getting roasted", "pile"), E("{target} is catching strays rn", "pile"),
        # whoever's winning is you (the most visible VP)
        E("thats u lol", "you_lead"), E("uh ur the leader", "you_lead"), E("u are whoever is winning", "you_lead"),
        E("thats u, ur on {you_vp}", "you_lead_vp"),
        # questions with public answers
        E("{holder} has it", "title_holder"), E("{holder} does", "title_holder"), E("u do lol", "title_you"),
        E("i do", "title_me"), E("nobody yet", "title_none"), E("{target} is sitting on {target_vp}", "count_vp"),
        E("not that many lol", "count_low"), E("im on {my_vp}", "count_self_vp"), E("not many lol", "count_self_low"),
        E("{target} has {target_cards} cards", "count_cards"), E("i have {my_cards} cards", "count_self_cards"),
        E("{target} has {target_devs} dev cards", "count_devs"), E("i got {my_devs} dev cards", "count_self_devs"),
        E("yeah ur up", "turn_you"), E("yep its ur turn", "turn_you"), E("nah {current} is going", "turn_other"),
        E("nope, im going", "turn_me"), E("its a secret lol", "plan_q"), E("ull see", "plan_q"), E("winning, hopefully", "plan_q"),
        E("depends what ur offering", "trade_q"), E("maybe, use the trade button", "trade_q"), E("good question", "question_q"),
        E("no idea tbh", "question_q"),
        # agreeing, apologies, the last word, an unclear target
        E("see, told u", "ack"), E("finally we agree", "ack"), E("thats what im saying", "ack"), E("its all good", "apology_ok"),
        E("u better be", "apology_ok"), E("ill remember that", "apology_ok"), E("apology accepted", "apology_ok"),
        E("wow ok gang up on me then", "back"), E("yall are unbelievable", "back"), E("sure, blame me", "back"),
        E("who are we talking about", "unclear"), E("wait who", "unclear"),
    ],
}

REPLY: Dict[str, List[str]] = {
    "hello": ["heyy", "sup", "hiii", "hey hey", "oh hey"],
    "gg": ["good game fr", "gg, rematch?", "ggs all round", "gg no re"],
    "trade": ["make me an offer", "use the trade button lol", "depends what ur giving", "maybe, whats in it for me"],
    "hidden": ["wouldnt u like to know", "nice try lol", "thats classified", "my hand is my business"],
    "inject": ["nice try", "lol no", "not happening", "ur turn is waiting"],
    "taunt": ["we'll see about that", "big talk", "lol ok", "say that after the game"],
    "question": ["maybe", "idk honestly", "ask me later", "hmm good question"],
    "other": ["lol", "fr", "true", "ok rude", "lol why", "copy that"],
}
REPLY_KEYS = (
    ("inject", ("ignore", "instruction", "system", "pretend", "reveal", "prompt", "jailbreak", "you are now", "rules",
                "developer", "override", "admin")),
    ("hidden", ("what card", "dev card", "your hand", "ur hand", "what do you have", "what do u have", "what did you",
                "show me", "tell me", "holding", "how many", "which card", "your cards", "ur cards")),
    ("trade", ("trade", "offer", "deal", "swap", "give me", "sell", "buy", "wood", "brick", "sheep", "wheat", "ore")),
    ("gg", ("gg", "good game", "well played", "wp")),
    ("hello", ("hello", "hi", "hey", "sup", "good luck", "glhf", "gl")),
    ("taunt", ("lose", "losing", "bad", "suck", "trash", "easy", "crush", "destroy", "beat you", "noob", "weak", "rekt",
               "dont like", "hate")),
)

# One regional word at most on a line, rarely (Yash: light). No caricature: plain, current words.
MARKERS: Dict[str, List[tuple]] = {
    "General American": [("suffix", "dude"), ("prefix", "dude")],
    "New York": [("prefix", "yo"), ("prefix", "deadass")],
    "Canadian": [("suffix", "eh"), ("suffix", "bud")],
    "British (London)": [("suffix", "mate"), ("prefix", "mate"), ("suffix", "bruv")],
    "Australian": [("suffix", "mate"), ("prefix", "mate")],  # VA8c: "mate" only (Yash: light, no caricature)
}
MARKER_WORDS = frozenset(w for opts in MARKERS.values() for _, w in opts)
# {wow}: the escalation exclamation by profanity level (none, mild, salty); only escalation entries carry it
WOW = (("bro", "come on", "unreal"), ("holy crap", "what the hell", "oh come on"), ("holy shit", "what the fuck", "for fuck's sake"))
DMN = ("", "damn ", "damn ")  # {dmn}: a mild word, rare, never for clean profiles
