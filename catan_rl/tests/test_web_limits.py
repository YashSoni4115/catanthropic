import gzip
import json

from catan_rl.web.app import create_app
from catan_rl.web.limits import NewGameLimiter


def test_limiter_windows():
    now = [0.0]
    lim = NewGameLimiter(per_hour=2, per_day=3, clock=lambda: now[0])
    assert lim.refuse("a") is None and lim.refuse("a") is None
    assert "hour" in lim.refuse("a")
    assert lim.refuse("b") is None
    assert "today" in lim.refuse("c")
    now[0] = 86400.0
    assert lim.refuse("a") is None


def test_new_game_limit_ignores_spoofed_forwarded_entries(tmp_path, monkeypatch):
    monkeypatch.setenv("CATAN_NEW_GAMES_PER_HOUR", "1")
    c = create_app(tmp_path, tts=None).test_client()
    assert c.post("/api/games", json={}, headers={"X-Forwarded-For": "1.1.1.1, 9.9.9.9"}).status_code == 200
    r = c.post("/api/games", json={}, headers={"X-Forwarded-For": "2.2.2.2, 9.9.9.9"})
    assert r.status_code == 429 and r.get_json()["error"]


def test_gzip_and_pruning(tmp_path, monkeypatch):
    monkeypatch.setenv("CATAN_MAX_GAMES", "2")
    c = create_app(tmp_path, tts=None).test_client()
    ids = []
    for _ in range(3):
        r = c.post("/api/games", json={}, headers={"Accept-Encoding": "gzip"})
        assert r.headers["Content-Encoding"] == "gzip"
        ids.append(json.loads(gzip.decompress(r.data))["id"])
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert c.get(f"/api/games/{ids[0]}").status_code == 404
    plain = c.get(f"/api/games/{ids[2]}")
    assert "Content-Encoding" not in plain.headers and plain.get_json()["id"] == ids[2]
