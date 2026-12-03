"""Spec E1: the LLM prompt is built from the per-viewer observation only (leak tests) and is
hash-seed independent. Test seeds 300400-300499 only."""
from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys

from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionType
from catanatron.players.weighted_random import WeightedRandomPlayer

from catan_rl.env import COLORS, CatanEnv
from catan_rl.env.actions import to_index
from catan_rl.llm.agent import parse_action
from catan_rl.llm.prompt import build_prompt
from catan_rl.policy.dataset import legal_actions

SEEDS = range(300400, 300412)
HIDDEN = [*RESOURCES, *DEVELOPMENT_CARDS]


def _perturb_hidden(state, viewer, rng):
    """Re-deal every opponent's hand and dev cards (same totals), fake their actual VP, and
    shuffle the dev deck: everything the viewer cannot see changes, nothing public does."""
    ps = state.player_state
    for c in state.colors:
        if c == viewer:
            continue
        k = f"P{state.color_to_index[c]}_"
        for group in (RESOURCES, DEVELOPMENT_CARDS):
            total = sum(ps[f"{k}{x}_IN_HAND"] for x in group)
            new = dict.fromkeys(group, 0)
            for _ in range(total):
                new[rng.choice(group)] += 1
            for x in group:
                ps[f"{k}{x}_IN_HAND"] = new[x]
        ps[f"{k}ACTUAL_VICTORY_POINTS"] = ps[f"{k}VICTORY_POINTS"] + rng.randint(0, 3)
    rng.shuffle(state.development_listdeck)


def _play_and_check(seed, check):
    """Play weighted_random games (dev buys, knights, steals happen); call check at each decision."""
    counts = {"checked": 0, "hidden": 0}

    def seat(color):
        bot = WeightedRandomPlayer(color)

        def act(env, c):
            game = env.game
            acts = legal_actions(game)
            check(game, c, acts, counts)
            return to_index(bot.decide(game, game.playable_actions))
        return act

    random.seed(seed)
    CatanEnv(record_events=False).reset(seed, [seat(c) for c in COLORS]).play()
    return counts


def test_prompt_invariant_to_hidden_info():
    rng = random.Random(300450)

    def check(game, c, acts, counts):
        if len(game.state.action_records) % 3:
            return
        before, _ = build_prompt(game, c, acts)
        g2 = game.copy()
        _perturb_hidden(g2.state, c, rng)
        after, _ = build_prompt(g2, c, legal_actions(game))
        assert before == after
        counts["checked"] += 1
        ps, st = game.state.player_state, game.state
        counts["hidden"] += any(ps[f"P{st.color_to_index[o]}_{d}_IN_HAND"]
                                for o in st.colors if o != c for d in DEVELOPMENT_CARDS)

    tot = {"checked": 0, "hidden": 0}
    for s in SEEDS:
        for k, v in _play_and_check(s, check).items():
            tot[k] += v
    assert tot["checked"] > 500
    assert tot["hidden"] > 50  # many states had opponents holding hidden dev cards


def test_prompt_sees_own_hand_and_dev_cards():
    """Sanity: the same perturbation applied to the VIEWER changes the prompt (so the
    invariance test is not vacuous)."""
    rng, changed = random.Random(300451), 0

    def check(game, c, acts, counts):
        nonlocal changed
        ps, k = game.state.player_state, f"P{game.state.color_to_index[c]}_"
        if sum(ps[f"{k}{r}_IN_HAND"] for r in RESOURCES) < 3:
            return
        before, _ = build_prompt(game, c, acts)
        g2 = game.copy()
        p2 = g2.state.player_state
        hand = [r for r in RESOURCES for _ in range(p2[f"{k}{r}_IN_HAND"])]
        for r in RESOURCES:
            p2[f"{k}{r}_IN_HAND"] = 0
        p2[f"{k}{RESOURCES[(RESOURCES.index(hand[0]) + 1) % 5]}_IN_HAND"] = len(hand)
        changed += build_prompt(g2, c, acts)[0] != before

    _play_and_check(300452, check)
    assert changed > 10


def test_prompt_has_no_opponent_private_strings():
    def check(game, c, acts, counts):
        text, _ = build_prompt(game, c, acts)
        for o in game.state.colors:
            if o != c:
                assert f"{o.value} (you)" not in text
        assert "ACTUAL" not in text and "IN_HAND" not in text
        assert text.count("Your hand:") == 1 and text.count("Your dev cards:") == 1
        counts["checked"] += 1

    assert _play_and_check(300453, check)["checked"] > 100


def test_actions_numbered_like_ppo_legal_list():
    def check(game, c, acts, counts):
        text, a2 = build_prompt(game, c)
        assert [to_index(a) for a in a2] == [to_index(a) for a in acts]
        assert [to_index(a) for a in acts] == sorted(to_index(a) for a in acts)
        lines = [l for l in text.splitlines() if l[:1].isdigit()]
        assert [l.split(":")[0] for l in lines] == [str(i) for i in range(len(acts))]
        counts["checked"] += 1

    assert _play_and_check(300454, check)["checked"] > 100


def test_parse_action_strict():
    assert parse_action("3", 5) == 3 and parse_action(" 0\n", 1) == 0
    for bad in ("5", "-1", "3.", "a", "", "3 4", "03x", "１"):
        assert parse_action(bad, 5) is None


SNIPPET = r"""
import hashlib, random
from catanatron.players.weighted_random import WeightedRandomPlayer
from catan_rl.env import COLORS, CatanEnv
from catan_rl.env.actions import to_index
from catan_rl.llm.prompt import build_prompt
h = hashlib.sha256()
def seat(color):
    bot = WeightedRandomPlayer(color)
    def act(env, c):
        h.update(build_prompt(env.game, c)[0].encode())
        return to_index(bot.decide(env.game, env.game.playable_actions))
    return act
for s in (300460, 300461):
    random.seed(s)
    CatanEnv(record_events=False).reset(s, [seat(c) for c in COLORS]).play()
print(h.hexdigest())
"""


def test_prompt_hashseed_independent():
    outs = []
    for hs in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        r = subprocess.run([sys.executable, "-c", SNIPPET], env=env, capture_output=True, text=True, check=True)
        outs.append(r.stdout.strip())
    assert len(outs[0]) == 64 and outs[0] == outs[1]


def test_gen_data_teacher_colour_rotates_and_labels_map():
    from catan_rl.env.actions import to_index
    from catan_rl.llm import gen_data
    from catan_rl.llm.agreement import spread_sample
    for base in (300400, 300403, 0, 7):  # any 16 consecutive seeds cover all 16 combos
        combos = {(gen_data.teacher_seat(s), gen_data.opponent_for(s, "x.pt"))
                  for s in range(base, base + 16)}
        assert len(combos) == 16
    seen = set()
    orig = gen_data.A.get

    class _Fake:  # teacher stub: weighted-random choice, deterministic per seed
        def __init__(self, name):
            self.name = name

        def factory(self, color):
            if not self.name.startswith("ppo:"):
                return orig("weighted_random").factory(color)
            bot = orig("weighted_random").factory(color)
            return lambda env, c: to_index(bot.decide(env.game, env.game.playable_actions))

    gen_data.A.get = lambda n: _Fake(n)
    try:
        for s in (300400, 300405, 300410, 300415):  # 4 colours x 4 opponents
            g = gen_data.play_game((s, "unused.pt"))
            assert g["color"] == COLORS[(s // 4) % 4].value
            assert g["opponent"] == gen_data.opponent_for(s, "unused.pt")
            seen.add(g["color"])
            assert g["rows"] and all(r["color"] == g["color"] and r["seed"] == s for r in g["rows"])
            for r in g["rows"]:
                n = len([ln for ln in r["prompt"].splitlines() if ln.split(":")[0].isdigit()])
                assert 0 <= int(r["completion"]) < max(n, 1)
    finally:
        gen_data.A.get = orig
    assert len(seen) == 4
    rows = list(range(100))
    assert spread_sample(rows, 10) == list(range(0, 100, 10))
    assert spread_sample(rows, 0) == rows
