"""L2's trade valuer (Spec T1): score(trade, partner) = dV_self - lam * dV_partner.

V is L2's value head (about a win probability; reward is 1 for a win). It reads only the state
features of ``winprob.features.public_features``, so a trade is valued by editing feature columns:
  * own view: own hand (private to the viewer, allowed) and both players' public card counts;
  * partner view: ``public_features(game, partner)`` with the partner's private columns (its hand and
    dev cards) OVERWRITTEN by public estimates (``rules.public_estimate`` / ``rules.dev_estimate``),
    so nothing hidden about the partner reaches the score (see test_trade's leak test).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from catanatron.models.enums import DEVELOPMENT_CARDS

from catan_rl.trade import rules as R
from catan_rl.winprob.features import names_public, public_features

_IDX = {n: i for i, n in enumerate(names_public())}
OWN = [_IDX[f"own_{r}"] for r in R.RES]
OWN_DEV = [_IDX[f"own_dev_{d}"] for d in DEVELOPMENT_CARDS]
HAND_TOTAL = [_IDX[f"p{i}_hand_total"] for i in range(4)]
MARGIN = 0.01


def candidates(hand: Sequence[int], ask_two: bool = False) -> List[Tuple[R.Hand, R.Hand]]:
    """(give, get) offers: 1:1 and 2:1 (same or two different cards given); 1:2 (same card asked)
    only with ``ask_two``: partners almost never hold two of it, so those offers fail."""
    e = [tuple(int(i == j) for i in range(5)) for j in range(5)]
    out = []
    for i in range(5):
        if hand[i] < 1:
            continue
        for j in range(5):
            if j == i:
                continue
            out.append((e[i], e[j]))
            if ask_two:
                out.append((e[i], R.plus(e[j], e[j])))
            if hand[i] >= 2:
                out.append((R.plus(e[i], e[i]), e[j]))
        for k in range(i + 1, 5):
            if hand[k] < 1:
                continue
            for j in range(5):
                if j not in (i, k):
                    out.append((R.plus(e[i], e[k]), e[j]))
    return out


class Valuer:
    def __init__(self, net, lam: float = 1.0):
        self.net, self.lam = net, lam

    def values(self, X: np.ndarray) -> np.ndarray:
        Xn = (np.asarray(X, np.float32) - self.net.norm["xm"]) / self.net.norm["xs"]
        with torch.no_grad():
            v = self.net.v(self.net.pi.state(torch.from_numpy(Xn.astype(np.float32))))
        return v.squeeze(-1).numpy().astype(np.float64)

    def parts(self, game, me, trades: Sequence[Tuple[R.Hand, R.Hand]], partners: Sequence,
              partner_view: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """(dV_self, dV_partner), each [trade, partner], for ``me`` giving trade[0] and getting trade[1].
        dV_self is -inf where the partner cannot hold what it would give (public count too small);
        dV_partner is NaN when ``partner_view`` is False."""
        st = game.state
        colors = list(st.colors)
        T, P = len(trades), len(partners)
        x0 = public_features(game, me)
        rows = [x0]
        for p in partners:  # my view: my hand, my count and the partner's public count change
            k_p = (colors.index(p) - colors.index(me)) % 4
            for give, get in trades:
                d = R.minus(get, give)
                x = x0.copy()
                x[OWN] += d
                x[HAND_TOTAL[0]] += sum(d)
                x[HAND_TOTAL[k_p]] -= sum(d)
                rows.append(x)
        if partner_view:
            for p in partners:  # the partner's view, hidden columns replaced by public estimates
                xp = public_features(game, p)
                xp[OWN_DEV] = R.dev_estimate(st, p, me)
                k_me = (colors.index(me) - colors.index(p)) % 4
                for give, get in trades:
                    est = R.public_estimate(st, p, get)  # it must hold what it gives (my get)
                    before = xp.copy()
                    before[OWN] = est if est is not None else 0
                    d = R.minus(give, get)
                    after = before.copy()
                    after[OWN] += d
                    after[HAND_TOTAL[0]] += sum(d)
                    after[HAND_TOTAL[k_me]] -= sum(d)
                    rows += [before, after]
        v = self.values(np.stack(rows))
        d_self = (v[1: 1 + P * T] - v[0]).reshape(P, T).T
        d_part = np.full((T, P), np.nan)
        if partner_view:
            pv = v[1 + P * T:].reshape(P, T, 2)
            d_part = (pv[:, :, 1] - pv[:, :, 0]).T
        for j, p in enumerate(partners):
            n = R.card_count(st, p)
            for t, (_, get) in enumerate(trades):
                if n < sum(get):
                    d_self[t, j] = -np.inf
        return d_self, d_part

    def scores(self, game, me, trades: Sequence[Tuple[R.Hand, R.Hand]], partners: Sequence) -> np.ndarray:
        """[trade, partner] score dV_self - lam * dV_partner."""
        d_self, d_part = self.parts(game, me, trades, partners, partner_view=bool(self.lam))
        return d_self - self.lam * d_part if self.lam else d_self

    def score_one(self, game, me, partner, give, get) -> float:
        return float(self.scores(game, me, [(tuple(give), tuple(get))], [partner])[0, 0])


class ValueTrader:
    """L2 seat trader: up to ``max_offers`` offers per turn, ranked by its best partner's score;
    accepts and confirms only above MARGIN and never with a near-winning partner. ``fair``: offer only
    1:1 and 2:1 deals the value head estimates the partner also gains from. ``fair=False`` is the
    T1-evaluated greedy version (also asks 1 for 2), whose offers were 97% 1:2 and 98% refused."""

    def __init__(self, color, net, lam: float = 1.0, margin: float = MARGIN, max_offers: int = 2,
                 fair: bool = True):
        self.color, self.valuer, self.margin, self.max_offers = color, Valuer(net, lam), margin, max_offers
        self.fair = fair

    def _others(self, st):
        return [c for c in st.colors if c != self.color]

    def proposals(self, env) -> List[Tuple[R.Hand, R.Hand]]:
        """Offers above the margin, best first (by the best partner's score); the driver skips tried ones."""
        g, st = env.game, env.game.state
        trades = candidates(R.own_hand(st, self.color), ask_two=not self.fair)
        if not trades:
            return []
        partners = self._others(st)
        lam = self.valuer.lam
        d_self, d_part = self.valuer.parts(g, self.color, trades, partners, partner_view=bool(lam) or self.fair)
        S = d_self - lam * d_part if lam else d_self.copy()
        if self.fair:
            S[~(d_part > 0)] = -np.inf
        for j, p in enumerate(partners):
            if R.visible_vp(st, p) >= R.NEAR_WIN_VP:
                for t, (give, get) in enumerate(trades):
                    if R.near_win_refusal(st, p, get, give):
                        S[t, j] = -np.inf
        best = S.max(1)
        order = sorted(range(len(trades)), key=lambda t: (-best[t], t))
        return [trades[t] for t in order if best[t] > self.margin]

    def respond(self, env, offerer, give, get) -> bool:
        st = env.game.state
        if R.near_win_refusal(st, offerer, give, get):
            return False
        return self.valuer.score_one(env.game, self.color, offerer, give=get, get=give) > self.margin

    def choose(self, env, acceptees, give, get) -> Optional[object]:
        st = env.game.state
        ok = [c for c in acceptees if not R.near_win_refusal(st, c, get, give)]
        if not ok:
            return None
        s = self.valuer.scores(env.game, self.color, [(tuple(give), tuple(get))], ok)[0]
        j = int(np.argmax(s))
        return ok[j] if s[j] > self.margin else None
