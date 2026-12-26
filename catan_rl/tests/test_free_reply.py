"""Free replies: the local model writes the reply itself (a stand-in generator here: no model is loaded)."""
from catan_rl.tests.test_voice import play
from catan_rl.voice.backends import TemplateBackend
from catan_rl.voice.reply import ReplyModel


def _model(line, mode="free"):
    m = ReplyModel("fake", budget_s=5, mode=mode)
    m.ready.set()
    m.calls = []

    def gen(msgs, seed, deadline, temp=None, max_tokens=None):
        m.calls.append(msgs)
        return line
    m._generate = gen
    return m


def _reply(line, text):
    s = play(300954, ["L2"] * 3, backend=TemplateBackend(), max_steps=40)
    bot = s.voice.bots[0].lower()
    s.voice.replier = m = _model(line)
    return s.chat_human(f"{bot} {text}", now=10.0)[1], m


def test_model_writes_its_own_line_even_for_small_talk():
    out, m = _reply("not much, just watching u struggle", "whats up")
    assert out["src"] == "reply_model" and out["text"] == "not much, just watching u struggle"
    assert "whats up" in m.calls[0][1]["content"]


def test_invalid_line_falls_back_to_the_template():
    out, _ = _reply("you're an idiot", "whats up")
    assert out["src"] == "template"


def test_prompt_holds_no_hidden_state():
    _, m = _reply("we'll see about that", "ur done")
    blob = str(m.calls).lower()
    assert not any(w in blob for w in ("dev_cards", "'hand'", "deck"))
