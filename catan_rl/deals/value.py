"""Spec VA6 valuation in L2 units: its value head (about a win probability) on afterstates, from a chosen view.

* Own view: ``public_features(game, me)``: the public state plus its own hand and dev cards (its own information).
* Public view of another player p: ``public_features(game, p)`` with p's hand and dev columns overwritten by public
  estimates (``trade.rules.public_estimate`` / ``dev_estimate``, the trade valuer's partner view), so no hidden card of
  p is read.
* Robber moves are valued with the robber on the new tile (features of the real state with the robber moved, restored
  right after) and averaged over steal outcomes, the stolen card weighted by the victim's public estimate.
* Builds and END_TURN are valued on a copy of the game with the action applied (deterministic, no hidden card moves).
* Threat loss L(target) = V_target(now) - V_target(threat applied): the robber on the target's best-producing tile
  with one steal from it (its own hand when it decides; the public estimate when the threatener estimates), or the
  threatener settling the target's best R1 node within its reach.
* promise_cost: what masking would cost the promiser at its best opportunity now: the best robber move (or the best
  road or settlement it could place, cards ignored) minus the best one the promise allows, never below 0.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import numpy as np
from catanatron.models.enums import Action, ActionType
from catanatron.state_functions import build_settlement as sf_build_settlement

from catan_rl.deals import core
from catan_rl.trade import rules as R
from catan_rl.trade.valuer import HAND_TOTAL, OWN, OWN_DEV
from catan_rl.winprob.features import public_features

BUILDS = (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY)


@contextmanager
def robber_at(state, coord):
    """The real state with the robber on ``coord`` for a features read; always restored."""
    old = state.board.robber_coordinate
    state.board.robber_coordinate = coord
    try:
        yield
    finally:
        state.board.robber_coordinate = old


def _seat_offset(state, viewer, other) -> int:
    cs = list(state.colors)
    return (cs.index(other) - cs.index(viewer)) % 4


class DealValuer:
    """Wraps L2's value head (``trade.valuer.Valuer``) for afterstates."""

    def __init__(self, valuer):
        self.valuer = valuer

    def values(self, rows: Sequence[np.ndarray]) -> np.ndarray:
        return self.valuer.values(np.stack(list(rows))) if len(rows) else np.zeros(0)

    @staticmethod
    def view(game, who, viewer, public: bool) -> np.ndarray:
        x = public_features(game, who)
        if public:
            x[OWN_DEV] = R.dev_estimate(game.state, who, viewer)
            est = R.public_estimate(game.state, who)
            x[OWN] = est if est is not None else 0
        return x

    # ------------------------------------------------------------------ afterstates (own view)
    def robber_values(self, game, me, actions: Sequence[Action]) -> List[float]:
        """V(afterstate) of each MOVE_ROBBER action for ``me``, a steal averaged by the victim's public estimate."""
        st = game.state
        base: Dict[object, np.ndarray] = {}
        rows: List[np.ndarray] = []
        spans: List[List[tuple]] = []
        for a in actions:
            coord, victim = a.value
            if coord not in base:
                with robber_at(st, coord):
                    base[coord] = public_features(game, me)
            x = base[coord]
            est = R.public_estimate(st, victim) if victim is not None else None
            tot = sum(est) if est is not None else 0
            if not tot:
                spans.append([(len(rows), 1.0)])
                rows.append(x)
                continue
            k = _seat_offset(st, me, victim)
            part = []
            for r in range(5):
                if est[r] <= 0:
                    continue
                y = x.copy()
                y[OWN[r]] += 1
                y[HAND_TOTAL[0]] += 1
                y[HAND_TOTAL[k]] -= 1
                part.append((len(rows), est[r] / tot))
                rows.append(y)
            spans.append(part)
        v = self.values(rows)
        return [float(sum(w * v[i] for i, w in part)) for part in spans]

    def action_values(self, game, me, actions: Sequence[Action]) -> List[float]:
        """V(afterstate) of builds and END_TURN for ``me`` (each applied to a copy of the game)."""
        rows = []
        for a in actions:
            g2 = game.copy()
            g2.execute(a, validate_action=False)
            rows.append(public_features(g2, me))
        return [float(x) for x in self.values(rows)]

    # ------------------------------------------------------------------ threat loss
    def loss(self, game, typ: str, threatener, target, viewer, public: bool) -> float:
        """L(target) from ``viewer``'s side: the target's own view (``public`` False: it decides with its own hand), or
        the target's public view (``public`` True: the threatener's estimate)."""
        st = game.state
        x0 = self.view(game, target, viewer, public)
        if typ == core.NO_ROB:
            coord = core.rob_tile(st, target)
            if coord is None:
                return 0.0
            with robber_at(st, coord):
                x1 = self.view(game, target, viewer, public)
            x1[OWN], x1[OWN_DEV] = x0[OWN], x0[OWN_DEV]  # one hand (estimate) before and after: the robber moves no card
            hand = [float(h) for h in x0[OWN]]
            n = sum(hand)
            rows, w = [], []
            if n <= 0:
                rows, w = [x1], [1.0]
            else:
                k = _seat_offset(st, target, threatener)
                for r in range(5):
                    if hand[r] <= 0:
                        continue
                    y = x1.copy()
                    y[OWN[r]] -= 1
                    y[HAND_TOTAL[0]] -= 1
                    y[HAND_TOTAL[k]] += 1
                    rows.append(y)
                    w.append(hand[r] / n)
            v = self.values([x0] + rows)
            return float(v[0] - sum(wi * vi for wi, vi in zip(w, v[1:])))
        node = core.block_node(st, threatener, target)
        if node is None:
            return 0.0
        g2 = game.copy()
        g2.state.board.build_settlement(threatener, node, True)  # placement only: the hypothetical needs no road
        sf_build_settlement(g2.state, threatener, node, True)
        x1 = self.view(g2, target, viewer, public)
        x1[OWN], x1[OWN_DEV] = x0[OWN], x0[OWN_DEV]  # the target's hand (estimate) is the one it has now
        v = self.values([x0, x1])
        return float(v[0] - v[1])

    # ------------------------------------------------------------------ promise cost (bribes)
    def promise_cost(self, game, typ: str, me, promisee) -> float:
        st = game.state
        if typ == core.NO_ROB:
            acts = robber_options(st, me)
            if not acts:
                return 0.0
            v = self.robber_values(game, me, acts)
            ok = [x for a, x in zip(acts, v) if not core.breaks_no_rob(st, me, promisee, a)]
            return max(0.0, max(v) - (max(ok) if ok else min(v)))
        opts = free_builds(st, me)
        if not opts:
            return 0.0
        rows = []
        k = f"P{st.color_to_index[me]}_"
        for a in opts:  # cards ignored: the copy is handed exactly the build's cost from the bank, then the engine builds
            g2 = game.copy()
            for j, (r, n) in enumerate(zip(R.RES, R.COST["road" if a.action_type == ActionType.BUILD_ROAD else "settlement"])):
                g2.state.player_state[f"{k}{r}_IN_HAND"] += n
                g2.state.resource_freqdeck[j] -= n
            g2.execute(a, validate_action=False)
            rows.append(public_features(g2, me))
        v = [float(x) for x in self.values(rows)]
        ok = [x for a, x in zip(opts, v) if not core.breaks_no_block(st, me, promisee, a)]
        return max(0.0, max(v) - (max(ok) if ok else min(v)))


def robber_options(state, me) -> List[Action]:
    """Every robber move ``me`` could make now (as the engine lists them: each tile but the robber's, stealing from
    each other player there that holds cards, or no steal)."""
    out = []
    b = state.board
    for coord, tile in sorted(b.map.land_tiles.items(), key=lambda kv: kv[1].id):
        if coord == b.robber_coordinate:
            continue
        vic = sorted((c for c in core.tile_owners(state, coord) if c != me and R.card_count(state, c) >= 1),
                     key=lambda c: c.value)
        if vic:
            out += [Action(me, ActionType.MOVE_ROBBER, (coord, c)) for c in vic]
        else:
            out.append(Action(me, ActionType.MOVE_ROBBER, (coord, None)))
    return out


def free_builds(state, me) -> List[Action]:
    """Roads and settlements ``me`` could place now if it had the cards (pieces permitting)."""
    ps, k = state.player_state, f"P{state.color_to_index[me]}_"
    out = []
    if ps[f"{k}ROADS_AVAILABLE"] > 0:
        out += [Action(me, ActionType.BUILD_ROAD, tuple(e)) for e in sorted(state.board.buildable_edges(me))]
    if ps[f"{k}SETTLEMENTS_AVAILABLE"] > 0:
        out += [Action(me, ActionType.BUILD_SETTLEMENT, n) for n in state.board.buildable_node_ids(me)]
    return out


def best_index(values: Sequence[float], ok: Optional[Sequence[bool]] = None) -> Optional[int]:
    """Index of the largest value (first on ties) among ``ok`` entries."""
    idx = [i for i in range(len(values)) if ok is None or ok[i]]
    return max(idx, key=lambda i: (values[i], -i)) if idx else None
