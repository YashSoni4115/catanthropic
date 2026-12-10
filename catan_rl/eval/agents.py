"""Named seat agents for evaluation.

A factory takes a Color and returns a CatanEnv seat agent: a catanatron Player, or a
callback ``(env, color) -> action_index``. "Peeking" agents read hidden information
(catanatron's search/value bots use the full game state) and are labeled in all outputs.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from catanatron.models.player import RandomPlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer


@dataclass(frozen=True)
class AgentSpec:
    name: str
    factory: Callable  # color -> seat agent
    peeking: bool = False
    needs_belief: bool = False  # the env must run a BeliefTracker for this seat (callback uses env.determinize)
    trader: Optional[Callable] = None  # color -> player-trade policy (catan_rl.trade); None = never trades


REGISTRY: Dict[str, AgentSpec] = {}
TRADE_LAMBDA = {"ppo_trade": 1.0, "ppo_trade_half": 0.5, "ppo_trade_naive": 0.0}  # Spec T1 lambda per name


def register(name: str, factory: Callable, peeking: bool = False, needs_belief: bool = False,
             trader: Optional[Callable] = None) -> None:
    """Register our own agent. ``factory(color)`` returns a callback ``(env, color) -> index``
    (or a catanatron Player). With workers > 1, register at import time of a module the
    workers also import, or pass the agent as "package.module:factory"."""
    REGISTRY[name] = AgentSpec(name, factory, peeking, needs_belief, trader)


register("random", RandomPlayer)
register("weighted_random", WeightedRandomPlayer)
register("value_function", ValueFunctionPlayer, peeking=True)
register("alpha_beta", AlphaBetaPlayer, peeking=True)


def _phi_greedy(color):
    from catan_rl.agents.phi_greedy import PhiGreedyAgent
    return PhiGreedyAgent(color)


register("phi_greedy", _phi_greedy, needs_belief=True)


def _bc_policy(color):
    from catan_rl.policy.agent import PolicyAgent
    return PolicyAgent(color)


register("bc_policy", _bc_policy)


def get(name: str) -> AgentSpec:
    if name not in REGISTRY and name.endswith("+resp"):  # <bot>+resp: same bot, trades by the scripted rule
        base = get(name[: -len("+resp")])
        from catan_rl.trade.rules import RuleTrader
        register(name, base.factory, base.peeking, base.needs_belief, trader=RuleTrader)
    prefix = name.split(":", 1)[0]
    if name not in REGISTRY and prefix in TRADE_LAMBDA:  # ppo_trade[_naive|_half]:<checkpoint>
        path, lam = name[len(prefix) + 1:], TRADE_LAMBDA[prefix]
        base = get(f"ppo:{path}")

        def trader(c, path=path, lam=lam):
            from catan_rl.rl.agent import load_net
            from catan_rl.trade.valuer import ValueTrader
            return ValueTrader(c, load_net(path), lam)
        register(name, base.factory, base.peeking, base.needs_belief, trader=trader)
    if name not in REGISTRY and name.startswith("ppo:"):  # ppo:<checkpoint path>, argmax, non-peeking
        path = name[4:]
        from catan_rl.rl.agent import needs_belief
        register(name, lambda c: __import__("catan_rl.rl.agent", fromlist=["x"]).PPOAgent(c, path),
                 needs_belief=needs_belief(path))
    if name not in REGISTRY and name.startswith("llm:"):  # llm:<LoRA adapter dir | none>, greedy, non-peeking
        adapter = name[4:]
        register(name, lambda c: __import__("catan_rl.llm.agent", fromlist=["x"]).LLMAgent(c, adapter))
    if name not in REGISTRY and ":" in name:
        mod, attr = name.split(":", 1)
        register(name, getattr(importlib.import_module(mod), attr))
    if name not in REGISTRY:
        raise KeyError(f"unknown agent {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]


def label(name: str) -> str:
    return f"{name} (peeking)" if get(name).peeking else name
