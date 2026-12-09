"""One browser game: a human seat plus three AI seats, advanced one decision at a time.

State is fully determined by (seed, seat assignment, list of applied action indices), so a
session is saved as a tiny JSON file and restored by replaying the actions (the engine's RNG
streams are seeded; no agent is consulted during replay).

Information policy: ``payload()`` is the ONLY thing sent to the browser. It contains the
human's per-viewer observation (env/observation.py), the public static board, the human's
own legal actions (only when it is the human's turn) and a log built from the human's
per-viewer events. Nothing about opponents' hands, dev identities, actual VP or deck order.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from catanatron.game import Game
from catanatron.models.enums import ActionType
from catanatron.models.player import Color, Player, RandomPlayer

from catan_rl.belief import events as ev
from catan_rl.env.actions import COLORS, DOMESTIC, to_index
from catan_rl.env.env import CatanEnv
from catan_rl.web.board import RES_NAME, describe_action, static_board

_ckpt = Path(os.environ.get("CATAN_WEB_CHECKPOINT", "checkpoints/ppo_FINAL.pt"))
DEFAULT_CHECKPOINT = str(_ckpt if _ckpt.is_absolute() else Path(__file__).resolve().parents[2] / _ckpt)
OPPONENTS = {  # UI name -> agent factory key in catan_rl.eval.agents
    "L2": None,  # resolved to ppo:<checkpoint> lazily
    "value_function": "value_function",
    "alpha_beta": "alpha_beta",
    "weighted_random": "weighted_random",
}
TEST_SEEDS = range(300600, 300700)  # test-only fixed seeds (docs/baselines.md: U0 tests)
EV_RES = {"LUMBER": "wood", "BRICK": "brick", "WOOL": "sheep", "GRAIN": "wheat", "ORE": "ore"}
LOG_MAX = 300


def seat_order(seed: int) -> List[str]:
    """Turn order the engine picks for this seed (seat stream depends only on the seed)."""
    g = Game([RandomPlayer(c) for c in COLORS], seed=seed)
    return [c.value for c in g.state.colors]


def _make_agent(kind: str, color):
    from catan_rl.eval import agents as reg
    key = OPPONENTS[kind] or f"ppo:{DEFAULT_CHECKPOINT}"
    return reg.get(key).factory(color)


def _cards(d: Optional[Dict[str, int]]) -> str:
    if not d:
        return "nothing"
    return ", ".join(f"{n} {EV_RES.get(r, r.lower())}" for r, n in sorted(d.items()) if n)


class GameSession:
    def __init__(self, gid: str, seed: int, human_seat: int, opponents: List[str], actions=None):
        if not 0 <= human_seat <= 3:
            raise ValueError("human_seat must be 0..3")
        if len(opponents) != 3 or any(o not in OPPONENTS for o in opponents):
            raise ValueError(f"need 3 opponents from {sorted(OPPONENTS)}")
        self.gid, self.seed, self.human_seat, self.opponents = gid, seed, human_seat, list(opponents)
        self.lock = threading.Lock()
        order = seat_order(seed)
        self.human = order[human_seat]
        others = [c for c in order if c != self.human]
        self.seat_kind = {c: k for c, k in zip(others, self.opponents)}
        self.seat_kind[self.human] = "human"
        self._agents: Dict[str, Any] = {}
        self.env = CatanEnv(auto_forced=False, record_events=False)
        self.env.on_event = self._on_event
        self._pending: List[object] = []
        self.env.reset(seed, [None] * 4)
        assert [c.value for c in self.env.game.state.colors] == order, "seat order must depend on the seed only"
        self.board = static_board(self.env.game.state.board.map)
        self._tile_ids = {c: t.id for c, t in self.env.game.state.board.map.land_tiles.items()}
        self.actions: List[int] = []
        self.log: List[Dict[str, Any]] = []
        self.last: Optional[Dict[str, Any]] = None
        for a in actions or []:
            self._apply(a)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.gid, "seed": self.seed, "human_seat": self.human_seat,
                "opponents": self.opponents, "actions": self.actions}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GameSession":
        return cls(d["id"], int(d["seed"]), int(d["human_seat"]), list(d["opponents"]), list(d["actions"]))

    # ------------------------------------------------------------ engine
    @property
    def version(self) -> int:
        return len(self.actions)

    def _current(self) -> str:
        return self.env.current_player().value

    def awaiting(self) -> str:
        if self.env.done:
            return "over"
        if self._current() == self.human and len(self.env.game.playable_actions) > 1:
            return "human"
        return "ai"  # an AI decision, or a forced (single-option) move of anyone

    def _on_event(self, viewer, e) -> None:
        if viewer == self.human:
            self._pending.append(e)

    def _apply(self, index: int) -> None:
        g = self.env.game
        actor = self._current()
        self._pending = []
        self.env._apply(self.env._resolve(index))  # same path as CatanEnv.step, without auto-advance
        self.actions.append(int(index))
        rec = g.state.action_records[-1]
        self._log(actor, rec, self._pending)

    def apply_human(self, index: int) -> None:
        if self.awaiting() != "human":
            raise PermissionError("not your turn")
        if index not in self.env.legal_actions():
            raise ValueError("illegal action")
        self._apply(index)

    def step_ai(self) -> None:
        if self.awaiting() != "ai":
            raise PermissionError("no AI or forced move pending")
        acts = self.env.game.playable_actions
        cur = self.env.current_player()
        if len(acts) == 1:
            self._apply(to_index(acts[0]))
            return
        c = cur.value
        if c not in self._agents:
            self._agents[c] = _make_agent(self.seat_kind[c], cur)
        agent = self._agents[c]
        if isinstance(agent, Player):
            self._apply(to_index(agent.decide(self.env.game, acts)))
        else:
            self._apply(int(agent(self.env, cur)))

    # ------------------------------------------------------------ public log (human's view)
    def _name(self, c: str) -> str:
        return "You" if c == self.human else c.title()

    def _log(self, actor: str, rec, events: List[object]) -> None:
        a, t = rec.action, rec.action.action_type
        who = self._name(actor)
        lines: List[str] = []
        last: Dict[str, Any] = {"color": actor, "type": t.value}
        if t == ActionType.ROLL:
            d = list(rec.result)
            last["dice"] = d
            lines.append(f"{who} rolled {sum(d)} ({d[0]}+{d[1]})")
        elif t in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
            kind = {ActionType.BUILD_ROAD: "road", ActionType.BUILD_SETTLEMENT: "settlement",
                    ActionType.BUILD_CITY: "city"}[t]
            last["target"] = f"{min(a.value)}-{max(a.value)}" if kind == "road" else a.value
            lines.append(f"{who} built a {kind}")
        elif t == ActionType.BUY_DEVELOPMENT_CARD:
            card = next((e.card for e in events if isinstance(e, ev.DevBuyEvent) and e.card), None)
            lines.append(f"{who} bought a development card" + (f" ({card.replace('_', ' ').lower()})" if card else ""))
        elif t == ActionType.PLAY_KNIGHT_CARD:
            lines.append(f"{who} played a knight")
        elif t == ActionType.PLAY_ROAD_BUILDING:
            lines.append(f"{who} played road building")
        elif t == ActionType.PLAY_YEAR_OF_PLENTY:
            lines.append(f"{who} played year of plenty: " + " + ".join(RES_NAME[x] for x in a.value))
        elif t == ActionType.PLAY_MONOPOLY:
            m = next((e for e in events if isinstance(e, ev.MonopolyEvent)), None)
            lines.append(f"{who} played monopoly on {RES_NAME[a.value]}" + (f" and took {m.total}" if m else ""))
        elif t == ActionType.MOVE_ROBBER:
            coord, victim = a.value
            tid = self._tile_ids[coord]
            last["target"] = tid
            s = f"{who} moved the robber to tile {tid}"
            if victim is not None:
                st = next((e for e in events if isinstance(e, ev.StealEvent)), None)
                known = EV_RES[st.card] if st is not None and st.card else None  # only if the human was thief or victim
                card = f" ({known})" if known else ""
                last["steal"] = {"thief": actor, "victim": victim.value, "card": known}
                s += f" and stole from {self._name(victim.value)}{card}"
            lines.append(s)
        elif t == ActionType.MARITIME_TRADE:
            give = [x for x in a.value[:4] if x is not None]
            lines.append(f"{who} traded {len(give)} {RES_NAME[give[0]]} for 1 {RES_NAME[a.value[4]]}")
        elif t == ActionType.DISCARD_RESOURCE:
            lines.append(f"{who} discarded 1 {RES_NAME[a.value]}")
        elif t == ActionType.END_TURN:
            lines.append(f"{who} ended the turn")
        if t in (ActionType.ROLL, ActionType.BUILD_SETTLEMENT):
            gains: Dict[str, Dict[str, int]] = {}
            for e in events:
                if isinstance(e, ev.ProductionEvent):
                    lines.append(f"  {self._name(e.player)} got {_cards(e.cards)}")
                    g = {EV_RES.get(r, r.lower()): int(n) for r, n in sorted((e.cards or {}).items()) if n}
                    if g:
                        gains[e.player] = g
            if t == ActionType.ROLL:
                last["gains"] = gains
        self.last = last
        for s in lines:
            self.log.append({"n": len(self.actions), "color": actor, "text": s})
        del self.log[:-LOG_MAX]

    # ------------------------------------------------------------ browser payload
    def payload(self) -> Dict[str, Any]:
        obs = self.env.observed_state(Color(self.human))
        st = self.env.game.state
        aw = self.awaiting()
        legal = []
        if aw == "human":
            by_idx = {to_index(a): a for a in self.env.game.playable_actions if a.action_type not in DOMESTIC}
            for i in self.env.legal_actions():
                legal.append({"index": i, **describe_action(by_idx[i], self._tile_ids)})
        players = []
        for c in obs["seat_order"]:
            p = obs["players"][c]
            row = {
                "color": c, "kind": self.seat_kind[c], "is_human": c == self.human,
                "vp": p["victory_points"], "cards": p["num_resources"], "dev_cards": p["num_dev_cards"],
                "knights": p["played_dev"]["KNIGHT"], "road_length": p["longest_road_length"],
                "longest_road": bool(p["has_road"]), "largest_army": bool(p["has_army"]),
                "roads_left": p["roads_available"], "settlements_left": p["settlements_available"],
                "cities_left": p["cities_available"],
            }
            if c == self.human:
                row["hand"] = {RES_NAME[r]: n for r, n in p["hand"].items()}
                row["dev_hand"] = dict(p["dev_cards"])
                row["actual_vp"] = p["actual_victory_points"]
            players.append(row)
        winner = self.env.winner
        return {
            "id": self.gid, "version": self.version, "human": self.human,
            "awaiting": aw, "current": obs["current_player"], "prompt": obs["prompt"],
            "turn": obs["turn"], "initial_phase": obs["is_initial_build_phase"],
            "done": self.env.done, "winner": None if winner is None else winner.value,
            "board": self.board,
            "robber": self._tile_ids[obs["robber"]],
            "buildings": [{"node": n, "color": c, "kind": k.lower()} for n, c, k in obs["buildings"]],
            "roads": [{"edge": f"{e[0]}-{e[1]}", "color": c} for e, c in obs["roads"]],
            "bank": dict(zip(["wood", "brick", "sheep", "wheat", "ore"], obs["bank"])),
            "dev_deck": obs["dev_deck_size"],
            "players": players,
            "legal": legal,
            "last": self.last,
            "log": self.log[-80:],
            "vp_to_win": getattr(st, "vps_to_win", 10),
        }


class Store:
    """In-memory sessions plus one JSON file per game (resume across server restarts)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.games: Dict[str, GameSession] = {}
        self.lock = threading.Lock()

    def _path(self, gid: str) -> Path:
        return self.root / f"{gid}.json"

    def put(self, s: GameSession) -> None:
        with self.lock:
            self.games[s.gid] = s
        self.save(s)

    def save(self, s: GameSession) -> None:
        tmp = self._path(s.gid).with_suffix(".tmp")
        tmp.write_text(json.dumps(s.to_dict()))
        tmp.replace(self._path(s.gid))

    def get(self, gid: str) -> Optional[GameSession]:
        if not gid.isalnum():
            return None
        with self.lock:
            s = self.games.get(gid)
            if s is None and self._path(gid).exists():
                s = self.games[gid] = GameSession.from_dict(json.loads(self._path(gid).read_text()))
            return s
