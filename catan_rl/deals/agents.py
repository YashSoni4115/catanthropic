"""Spec VA6 seats: L2 with deals (the eval's ``ppo_deal:<checkpoint>`` and the web session's L2 bots), and promise
keeping for scripted bots in the web app.

* ``net_decide``: an L2 seat's move. Unconstrained (no binding promise, no pending threat), it is exactly the plain
  PPO choice (``NetSeat.__call__``). Otherwise the overlay masks actions that break a binding promise (argmax over
  what is left, same tie order), and a pending threat may be followed through. If masking leaves nothing, the seat
  takes its normal choice and the book records the breaks as forced.
* ``player_decide``: a catanatron bot (value_function, alpha_beta, weighted_random) keeping a promise it accepted
  as a bribe in the web app: its own choice among the allowed actions (alpha_beta searches its own list, so a choice
  outside them is replaced by the value-function choice among them). Scripted bots never extort or follow through.
* ``DealTrader``: L2's trader plus the extortion trigger; ``register_deal_agent`` adds ``ppo_deal:<checkpoint>`` to the
  eval registry (the seat, its trader, and the ``DealDriver`` that ``match.play_one`` picks for it).
* Spec VA6b: ``ppo_dealb:<checkpoint>`` is the same seat and trader with VA6b's rules (threats only with leverage it
  holds now, carried out at once): the seat plays a pending punishment first (the eval's driver leaves it to the seat as
  its next move, so a punishment that wins ends the game in the env's own loop; the web app applies the same action as
  an AI step) and otherwise masks as before, which includes keeping an agreed 7-time deal's robber move off its target.
  ``ppo_deal`` keeps VA6's rules, move for move.
"""
from __future__ import annotations

import numpy as np
import torch
from catanatron.players.value import ValueFunctionPlayer

from catan_rl.deals import policy
from catan_rl.deals.value import DealValuer
from catan_rl.env.actions import to_index
from catan_rl.policy.dataset import legal_actions
from catan_rl.rl.agent import NetSeat, PPOAgent, load_net
from catan_rl.rl.net import prep
from catan_rl.trade.valuer import MARGIN, Valuer, ValueTrader

PREFIX = "ppo_deal"
PREFIX_B = "ppo_dealb"  # Spec VA6b


def _logp(seat: NetSeat, env, color, acts) -> np.ndarray:
    x, A = seat.features(env, color, acts)
    with torch.no_grad():
        X, AA, M = prep(seat.net.norm, [x], [A])
        z, _ = seat.net(X, AA, M)
        return torch.log_softmax(z[0], -1).numpy().astype(np.float64)


def net_decide(seat: NetSeat, env, color, book, dval: DealValuer) -> int:
    """The action index an argmax L2 seat plays with the deal overlay."""
    if book is not None and book.rules == "va6b":  # VA6b: a refused threat is carried out at once, before anything else
        a = policy.punishment(book, env.game, color, dval)  # breaks none of its promises (rob_action, blocking_builds)
        if a is not None:
            return to_index(a)
    if book is None or not book.constrains(color.value):
        return NetSeat.__call__(seat, env, color)
    assert seat.mode == "argmax", "the deal overlay supports argmax seats only"
    game = env.game
    acts = legal_actions(game)
    allowed, forced = book.mask(game, color, acts)
    pick = None
    if book.rules != "va6b" and not forced:  # VA6b's punishments are played above (no slack rule)
        pick = policy.follow_through(book, game, color, allowed, dval)
    if pick is None:
        lp = _logp(seat, env, color, acts)
        ok = set(allowed)
        pick = next(acts[i] for i in sorted(range(len(acts)), key=lambda i: (-lp[i], i)) if acts[i] in ok)
    if forced:
        book.set_forced()
    return to_index(pick)


def player_decide(player, env, color, book):
    """A scripted bot's action with its binding promises kept (its normal choice when nothing constrains it)."""
    game = env.game
    acts = game.playable_actions
    if book is None or not book.binding(color.value) or book.mode != "on":
        return player.decide(game, acts)
    allowed, forced = book.mask(game, color, acts)
    a = player.decide(game, allowed)
    if a not in allowed:
        a = ValueFunctionPlayer(color).decide(game, allowed)
    if forced:
        book.set_forced()
    return a


class DealSeat(PPOAgent):
    """``ppo_deal`` seat: the PPO agent (argmax) with the deal overlay; plain L2 whenever nothing constrains it."""

    def __init__(self, color, path: str):
        super().__init__(color, path)
        self.dval = DealValuer(Valuer(self.net))

    def __call__(self, env, color) -> int:
        return net_decide(self, env, color, getattr(env, "deal_book", None), self.dval)


class DealTrader(ValueTrader):
    """L2's trader (T1b: fair offers) that may also open its trade window with an extortion."""

    deals = True

    def __init__(self, color, net, lam: float = 1.0, margin: float = MARGIN, max_offers: int = 2, fair: bool = True,
                 rules: str = "va6"):
        super().__init__(color, net, lam, margin, max_offers, fair)
        self.dval = DealValuer(self.valuer)
        self.rules = rules

    def extortion(self, env, book):
        return policy.extortion(book, env, self.color, self, self.dval)

    def seven_threat(self, env, book):
        return policy.seven_threat(book, env, self.color, self, self.dval)


def register_deal_agent(name: str) -> None:
    """``ppo_deal:<checkpoint>``: L2 (argmax) with deals on (VA6 rules), in the eval harness; ``ppo_dealb:<checkpoint>``
    the same with VA6b's rules."""
    from catan_rl.eval import agents as A
    prefix, path = name.split(":", 1)
    rules = {PREFIX: "va6", PREFIX_B: "va6b"}[prefix]
    base = A.get(f"ppo:{path}")
    A.register(name, lambda c, path=path: DealSeat(c, path), base.peeking, base.needs_belief,
               trader=lambda c, path=path, rules=rules: DealTrader(c, load_net(path), rules=rules))
