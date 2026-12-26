"""Haggling: "why" about a bot's offer, and a bot questioning yours."""
import pytest

from catan_rl.tests.test_voice import play
from catan_rl.voice import haggle
from catan_rl.voice.backends import TemplateBackend


@pytest.mark.parametrize("text,lead,cards,trusted,out", [
    ("im not even winning", False, 8, True, (True, "behind")),
    ("im not winning", True, 8, True, (False, "lie_behind")),
    ("i promise i wont rob u", True, 8, True, (True, "promise")),
    ("i promise", False, 8, False, (False, "distrust")),
    ("im broke bro", False, 2, True, (True, "broke")),
    ("im broke bro", False, 9, True, (False, "lie_broke")),
    ("pls", False, 8, True, (True, "plea")),
    ("because", False, 1, True, (False, "weak")),
])
def test_judge(text, lead, cards, trusted, out):
    assert haggle.judge(text, lead, cards, trusted) == out


def test_why_and_the_pattern():
    assert haggle.asks_why("why u need this") and not haggle.asks_why("nice try")
    assert "wheat" in haggle.why({"wheat": 1}, {"ore": 1}, ("wheat",), 0)


def _to_offer(human: bool):
    """A game paused where an offer waits: the bot's to you, or yours to the bots."""
    for seed in range(300950, 300970):
        s = play(seed, ["L2"] * 3, backend=TemplateBackend(), max_steps=0)
        for _ in range(600):
            if s.env.done:
                break
            aw, tr = s.awaiting(), s.trade
            if not human and aw == "human" and tr and tr["offerer"] != s.human:
                return s
            if human and s._main_phase(s.human) and aw == "human":
                hand = s.payload()["players"][s._order.index(s.human)]["hand"]
                for give in (r for r, n in hand.items() if n):
                    for get in (r for r in hand if r != give):
                        s.challenges = True
                        s.offer_human({give: 1}, {get: 1})
                        while s.awaiting() == "ai" and s.trade:
                            s.step_ai()
                        if s.question:
                            return s
                        if s.trade:
                            s.confirm_human(None)
                        hand = None
                        break
                    break
            if s.awaiting() == "ai":
                s.step_ai()
            elif s.trade and s.env.game.state.current_prompt.name == "DECIDE_TRADE":
                s.respond_human(False)
            else:
                s.apply_human(s.env.legal_actions()[0])
    pytest.skip("no such offer in these seeds")


def test_asking_why_gets_a_reason_and_leaves_the_offer_open():
    s = _to_offer(human=False)
    bot, version = s.trade["offerer"], s.version
    out = s.chat_human("why u need this", now=10.0)
    assert out[-1]["color"] == bot and out[-1]["intent"] == "why_offer" and s.version == version and s.trade


def test_a_questioned_offer_waits_for_your_answer():
    s = _to_offer(human=True)
    bot = s.question["bot"]
    assert s.awaiting() == "human" and s.payload()["question"]["bot"] == bot
    out = s.chat_human("because", now=10.0)
    assert out[-1]["intent"] == "settle_offer" and s.question is None
    assert s.actions[-1] == ["reject"]
