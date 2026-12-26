"""The per-game report renders for a real game, with and without a baseline."""
import pytest

from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import agents as A
from catan_rl.eval import report as R


@pytest.fixture(scope="module")
def state():
    env = CatanEnv(track_viewers=[], record_events=False)
    env.reset(11, {c: A.get("value_function").factory(c) for c in COLORS})
    env.play()
    return env.game.state


def test_report_has_every_section(state):
    text = R.game_report(state, human="RED", baseline={})
    for h in ("## Outcome", "## Luck", "## Skill", "## Competition", "## Hex heat", "## Board and placement"):
        assert h in text
    assert "red (you)" in text and "| red |" not in text.split("## Skill")[1].split("## Competition")[0]  # the human has no bot-skill row


def test_baseline_adds_z_scores(state):
    base = {"games": 800, "dice_luck": {"mean": 0.0, "sd": 9.0, "n": 3200}, "robber_regret": {"mean": 0.2, "sd": 0.17, "n": 3000},
            "robber_best_rate": {"mean": 0.45, "sd": 0.33, "n": 3000}, "robber_on_leader_hex_rate": {"mean": 0.7, "sd": 0.37, "n": 2000}}
    text = R.game_report(state, baseline=base)
    assert "(z " in text and "Baseline (L2 playing itself, 800 games)" in text
