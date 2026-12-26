"""What does the trained policy optimise when it moves the robber? (idea 3 of the robber study)

Plays L2 self-play games unchanged (the policy's own choice is always played), and at every robber decision records, for every legal
move, public features: harm to opponents (the ThreatRobber score), harm to itself, the victim's visible points and card count, the hex's
dots, whether it is the leader's hex. Then fits a conditional logit (which move does the policy pick among the legal ones?) and compares
the policy's pick with the ThreatRobber rule's pick where they differ. Descriptive: it explains the policy, it does not judge it.
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

import numpy as np

from catan_rl.eval.threat_robber import DOTS, harm
from catan_rl.env import COLORS, CatanEnv
from catan_rl.env.actions import to_index
from catan_rl.eval import agents as A
from catan_rl.policy.dataset import legal_actions
from catan_rl.trade.rules import visible_vp

L2 = "ppo:checkpoints/ppo_FINAL.pt"
NAMES = ["harm_to_opponents", "own_loss", "victim_vp", "victim_cards", "hex_dots", "on_leader_hex", "can_steal", "n_victims_hex"]


def cards(state, color) -> int:
    i = state.color_to_index[color]
    return sum(int(state.player_state[f"P{i}_{r}_IN_HAND"]) for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"))


def move_features(state, me, a) -> List[float]:
    coord, victim = a.value
    tile = state.board.map.land_tiles[coord]
    leader = max((c for c in state.colors if c != me), key=lambda c: visible_vp(state, c))
    on_hex = {c for c in state.colors if c != me and any(
        n in state.buildings_by_color.get(c, {}).get("SETTLEMENT", ()) or n in state.buildings_by_color.get(c, {}).get("CITY", ())
        for n in tile.nodes.values())}
    return [harm(state, me, coord) / 100.0, -harm(state, me, coord, own_weight=1.0) / 100.0 + harm(state, me, coord) / 100.0,
            visible_vp(state, victim) if victim else 0, cards(state, victim) if victim else 0, DOTS.get(tile.number, 0),
            float(leader in on_hex), float(victim is not None and cards(state, victim) > 0), len(on_hex)]


class Logger:
    def __init__(self, base, sink):
        self.base, self.sink = base, sink

    def __call__(self, env, color):
        i = self.base(env, color)
        acts = legal_actions(env.game)
        if acts and all(a.action_type.value == "MOVE_ROBBER" for a in acts):
            st, me = env.game.state, env.game.state.current_color()
            X = [move_features(st, me, a) for a in acts]
            chosen = next(k for k, a in enumerate(acts) if to_index(a) == i)
            rule = int(np.argmax([x[0] + 1e-6 * x[2] for x in X]))
            self.sink.append({"X": X, "chosen": chosen, "rule": rule})
        return i


def collect(seeds) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    spec = A.get(L2)
    for s in seeds:
        env = CatanEnv(track_viewers=[], record_events=False)
        env.reset(s, {c: Logger(spec.factory(c), out) for c in COLORS})
        env.play()
    return out


def fit(dec: List[Dict[str, Any]], iters: int = 400):
    """Conditional logit on standardised features; returns weights (per 1 sd) and the pick rate of the top-scoring move."""
    import torch
    allx = np.array([x for d in dec for x in d["X"]], dtype=float)
    mu, sd = allx.mean(0), allx.std(0) + 1e-9
    Xs = [torch.tensor((np.array(d["X"]) - mu) / sd, dtype=torch.float32) for d in dec]
    y = [d["chosen"] for d in dec]
    w = torch.zeros(len(NAMES), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = -sum(torch.log_softmax(x @ w, 0)[k] for x, k in zip(Xs, y)) / len(Xs) + 1e-3 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach()
    top = np.mean([int(torch.argmax(x @ w)) == k for x, k in zip(Xs, y)])
    return dict(zip(NAMES, [round(float(v), 3) for v in w])), float(top), mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=150)
    ap.add_argument("--seed0", type=int, default=95000)
    ap.add_argument("--out", default=None)
    x = ap.parse_args()
    dec = collect(range(x.seed0, x.seed0 + x.seeds))
    dec = [d for d in dec if len(d["X"]) > 1]
    w, top, mu, sd = fit(dec)
    differ = [d for d in dec if d["chosen"] != d["rule"]]
    agree = 1 - len(differ) / len(dec)
    rows = []
    for k, n in enumerate(NAMES):
        c = np.mean([d["X"][d["chosen"]][k] for d in differ]); r = np.mean([d["X"][d["rule"]][k] for d in differ])
        rows.append(f"| {n} | {w[n]:+.2f} | {c:.2f} | {r:.2f} |")
    text = [f"# What the policy optimises when it moves the robber ({len(dec)} decisions, {x.seeds} L2 self-play games)", "",
            f"The policy picks the rule's move in {agree:.0%} of decisions. A logit on these features re-picks the policy's move {top:.0%} of the time.",
            "", "Weight: how much a one-sd higher value makes a move more likely to be chosen (all features together). "
            f"Then the mean value of the policy's pick vs the rule's pick in the {len(differ)} decisions where they differ.", "",
            "| feature | weight | policy's pick | rule's pick |", "|---|---|---|---|"] + rows
    print("\n".join(text))
    if x.out:
        open(x.out, "w").write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
