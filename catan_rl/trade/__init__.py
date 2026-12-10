"""Player-to-player trading (Spec T1).

Trades run through the engine's own domestic flow, unpatched:
OFFER_TRADE -> each other seat ACCEPT_TRADE / REJECT_TRADE -> proposer CONFIRM_TRADE (with one
acceptee) or CANCEL_TRADE. ``driver.TradeSeat`` wraps a seat agent so that, at its first
main-phase decision of a turn (after the roll, before any build), it may propose trades, and so
that it answers offers from other seats. Seats that are not wrapped always reject.

* ``valuer``: L2's value head, own view (dV_self) and a public-only view of the partner (dV_partner).
* ``rules``: public estimates and the scripted marginal-value rule used by ``<bot>+resp``.
"""
