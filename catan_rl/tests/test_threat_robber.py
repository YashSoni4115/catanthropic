"""ThreatRobber: always the max-harm robber move when one exists; everything else is the wrapped agent's, unchanged."""
import numpy as np

from catan_rl.eval import threat_robber as T
from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import ab, agents as A
from catan_rl.policy.dataset import legal_actions


class Spy:
    def __init__(self, base):
        self.rob, self.base, self.seen = T.ThreatRobber(base), base, []

    def __call__(self, env, color):
        acts = legal_actions(env.game)
        i = self.rob(env, color)
        if all(a.action_type.value == "MOVE_ROBBER" for a in acts):
            st = env.game.state
            me = st.current_color()
            best = max(T.harm(st, me, a.value[0]) for a in acts)
            chosen = next(a for a in acts if __import__("catan_rl.env.actions", fromlist=["x"]).to_index(a) == i)
            self.seen.append((T.harm(st, me, chosen.value[0]), best))
        else:
            assert i == self.base(env, color)  # not a robber decision: the wrapped agent's own choice
        return i


def test_the_wrapped_agent_always_takes_the_max_harm_hex_and_never_changes_other_moves():
    spies = {}

    def mk(c):
        spies[c] = Spy(A.get("ppo:checkpoints/ppo_FINAL.pt").factory(c))
        return spies[c]
    env = CatanEnv(track_viewers=[], record_events=False)
    env.reset(21, {c: mk(c) for c in COLORS})
    env.play()
    seen = [x for s in spies.values() for x in s.seen]
    assert len(seen) >= 5
    assert all(abs(c - b) < 1e-9 for c, b in seen if b > 0)


def test_the_registry_name_builds_the_wrapper():
    spec = A.get("ppo_rob:checkpoints/ppo_FINAL.pt")
    assert isinstance(spec.factory(COLORS[0]), T.ThreatRobber)


def test_outcome_verdict_needs_an_interval_that_excludes_no_change():
    o = lambda wd, wci, vd, vci: {"won": {"diff": wd, "ci": wci}, "vp": {"diff": vd, "ci": vci}}
    assert ab.outcome_verdict(o(0.05, [0.01, 0.09], 0.2, [0.05, 0.35])).startswith("POSITIVE")
    assert ab.outcome_verdict(o(-0.05, [-0.09, -0.01], -0.2, [-0.35, -0.05])).startswith("NEGATIVE")
    assert ab.outcome_verdict(o(0.02, [-0.03, 0.07], 0.1, [-0.1, 0.3])).startswith("INCONCLUSIVE")


def test_paired_outcome_on_rows():
    rows = []
    rng = np.random.default_rng(0)
    for s in range(60):
        for rot in range(4):
            for ag in ("a", "b", "a", "b"):
                rows.append({"seed": s, "agent": ag, "won": bool(rng.random() < (0.3 if ag == "b" else 0.2)),
                             "vp": 7 + (1.0 if ag == "b" else 0.0) + rng.normal(0, 1)})
    o = ab.outcome(rows, "a", "b", n=200)
    assert o["vp"]["ci"][0] > 0 and o["vp"]["diff"] > 0.5


def test_counting_its_own_loss_makes_its_own_hex_worse():
    env = CatanEnv(track_viewers=[], record_events=False)
    env.reset(21, {c: A.get("ppo:checkpoints/ppo_FINAL.pt").factory(c) for c in COLORS})
    env.play()
    st = env.game.state
    me = st.colors[0]
    own = next(t for t in st.board.map.land_tiles if any(n in st.buildings_by_color[me].get("SETTLEMENT", ()) or n in st.buildings_by_color[me].get("CITY", ())
                                                         for n in st.board.map.land_tiles[t].nodes.values()) and st.board.map.land_tiles[t].resource)
    assert T.harm(st, me, own, own_weight=1.0) < T.harm(st, me, own, own_weight=0.0)
    assert isinstance(A.get("ppo_robnet:checkpoints/ppo_FINAL.pt").factory(COLORS[0]), T.ThreatRobber)


def test_outcome_reports_luck_and_a_luck_adjusted_vp():
    rng = np.random.default_rng(1)
    rows = []
    for s in range(80):
        for rot in range(4):
            for ag in ("a", "b", "a", "b"):
                luck = rng.normal(0.0 if ag == "a" else 3.0, 5)  # b was luckier with the dice, and that alone raises its VP
                rows.append({"seed": s, "agent": ag, "won": False, "vp": 7 + 0.2 * luck + rng.normal(0, 0.5),
                             "dice_luck": luck, "dev_vp_luck": rng.normal(0, 0.3)})
    o = ab.outcome(rows, "a", "b", n=200)
    assert o["vp"]["ci"][0] > 0.2            # b looks better ...
    assert abs(o["vp_adj"]["diff"]) < 0.15   # ... but it is just luck: gone after adjusting
    assert o["dice_luck"]["ci"][0] > 0 and 0.15 < o["luck_weights"]["vp_per_dice_card"] < 0.25
    text = ab.render({"a": "a", "b": "b", "seeds": 80, "judge": "outcome", "features": {}, "outcome": o, "verdict": "x",
                      "mixed_table_win_rate": {}})
    assert "arms differed in luck" in text and "luck removed" in text
