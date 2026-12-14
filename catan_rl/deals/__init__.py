"""Spec VA6: deals and extortion (docs/voice.md). A deal is a legal trade plus a promise (no_rob or no_block).

``core`` (promises, the shared predicates, R1, credibility, the breaker draw), ``value`` (L2's value head on
afterstates), ``policy`` (extortion, answers, follow-through), ``book`` (one per game, attached to the env), ``agents``
(the L2 seat and trader; ``ppo_deal`` in the eval registry), ``driver`` (the eval's trade window), ``parse`` and
``labels`` (deal messages and the parser gate), ``talk`` (deal lines), ``web`` (the web session's hooks), ``eval`` (the
win-rate eval).
"""
