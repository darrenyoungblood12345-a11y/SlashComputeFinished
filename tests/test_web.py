import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from accounts import fake_google, id_token, sign_in
from fastapi.testclient import TestClient

from slashcompute.common.config import EngineConfig
from slashcompute.coordinator.app import create_app
from slashcompute.launcher.controller import Launcher, LauncherSettings, launch_record, stateless_http
from slashcompute.web.server import create_shell

SHELL = "http://127.0.0.1:8766"   # the shell refuses any Host but loopback


@pytest.fixture(autouse=True)
def _unknown_cmdlines(monkeypatch):
    """The fake pids in these tests belong to no process (or, worse, to some unrelated real one):
    their command lines are unreadable, which leaves the pid files trusted as before."""
    monkeypatch.setattr("slashcompute.launcher.controller.process_cmdline", lambda pid: None)


class FakeProc:
    def __init__(self, pid: int, argv: list[str]) -> None:
        self.pid = pid
        self.argv = argv

    def poll(self):
        return None


class FakeHTTP:
    def __init__(self, health=None) -> None:
        self.health = health

    def get(self, url: str, timeout: float = 1.0, params=None, headers=None):
        if self.health is None:
            raise ConnectionError("down")
        class R:
            status_code = 200
            content = b'{"ok":true,"nodes":1,"jobs":0}'
            headers = {"content-type": "application/json"}
            def json(self_inner):
                return {"ok": True, "nodes": 1, "jobs": 0}
        return R()

    def post(self, url: str, content=None, headers=None, timeout: float = 1.0, **_):
        class R:
            status_code = 200
            content = b'{"user":{"id":"u1","email":"ada@lan.test"},"token":"sess"}'
            headers = {"content-type": "application/json",
                       "set-cookie": "slashcompute_session=sess; HttpOnly; SameSite=lax"}
            def json(self_inner):
                return {"user": {"id": "u1", "email": "ada@lan.test"}, "token": "sess"}
        return R()


def _shell(tmp_path, **kw):
    spawned = []
    n = {"p": 5000}

    def popen(argv, **_):
        n["p"] += 1
        proc = FakeProc(n["p"], argv)
        spawned.append(proc)
        return proc

    launcher = Launcher(
        home=tmp_path,
        python="/opt/venv/bin/python",
        popen=popen,
        http=kw.pop("http", FakeHTTP()),
        discover_fn=kw.pop("discover_fn", lambda timeout=5.0: "http://10.0.0.9:8765"),
        lan_ip_fn=lambda: "192.168.1.20",
        port_free_fn=lambda host, port: True,
    )
    app = create_shell(launcher)
    return app, launcher, spawned


def test_index_and_css(tmp_path):
    app, _, _ = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        r = c.get("/")
        assert r.status_code == 200
        assert b"COMPUTE" in r.content
        for tab in (b"contributions", b"usage", b"pool", b"llm"):
            assert b'data-tab="' + tab + b'"' in r.content
        assert b'data-tab="grants"' not in r.content and b'id="split"' not in r.content
        # A pool comes before everything else, and the first poll picks the view: none is pre-selected.
        nav = r.content[r.content.index(b'class="nav"'):r.content.index(b"</nav>")]
        assert nav.index(b'data-tab="pool"') < nav.index(b'data-tab="contributions"')
        assert b"is-on" not in nav and b'class="view is-on"' not in r.content
        assert b"role=" not in nav   # sections of an app, not tabs: there are no tab panels or arrow keys
        # A file picker is a button the Tab key reaches, in front of its hidden input.
        assert b'<label class="btn' not in r.content
        assert b'data-pick="dataset"' in r.content and b'data-pick="l-file"' in r.content
        # One banner above every view: an error on the Pool tab alone goes unseen from the others.
        assert r.content.index(b'id="app-banner"') < r.content.index(b'class="view"')
        assert b'id="leaders"' in r.content
        assert b'data-ink="signal"' in r.content
        assert b"/static/logo.png" in r.content
        assert c.get("/static/logo.png").status_code == 200
        assert b'data-file="community"' not in r.content
        assert b">COM<" not in r.content
        assert b'data-mode="public"' in r.content
        assert b"Public pool" in r.content
        js = c.get("/static/app.js")
        assert js.status_code == 200
        assert b"AUTH.sc" not in js.content
        assert b"/api/overview" in js.content
        assert b"/api/grants" not in js.content and b"grant_split" not in js.content
        assert b"GOOGLE" not in js.content
        assert b"connect-public" in js.content
        assert b'mode: "host", contribute: false' not in js.content   # hosting must not stop contributing
        css = c.get("/static/app.css")
        assert css.status_code == 200
        assert b"IBM Plex Sans" in css.content
        assert b"archivo-black" not in css.content
        assert c.get("/static/fonts/ibm-plex-sans-regular.woff2").status_code == 200
        assert c.get("/static/fonts/ibm-plex-mono-regular.woff2").status_code == 200


def test_settings_and_status(tmp_path):
    app, launcher, _ = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/settings", json={"mode": "join", "url": "10.1.2.3",
                                          "gpu_percent": 40, "finish": "signal"})
        assert r.status_code == 200
        body = r.json()
        assert body["mode"] == "join" and body["finish"] == "signal"
        assert body["url"] == "10.1.2.3"
        assert body["has_session"] is False
        assert "grant_split" not in body
        got = c.get("/api/settings").json()
        assert got["gpu_percent"] == 40
        st = c.get("/api/status").json()
        assert st["lan_ip"] == "192.168.1.20"
        assert "carbon" in st["finishes"]
    assert launcher.load_settings().finish == "signal"


def test_shell_refuses_foreign_host_and_cross_origin_writes(tmp_path):
    app, launcher, _ = _shell(tmp_path)
    launcher.save_settings(LauncherSettings(session_token="secret-sess"))
    stopped = []
    real_stop = launcher.stop_agent
    launcher.stop_agent = lambda: stopped.append(1) or real_stop()
    with TestClient(app, base_url=SHELL) as c:
        # DNS rebinding: evil.example resolves to 127.0.0.1 but the Host header gives it away.
        for path in ("/api/settings", "/api/status", "/"):
            assert c.get(path, headers={"host": "evil.example:8766"}).status_code == 403
        # CSRF: a "simple" cross-site POST (no preflight) must not act.
        for origin in ("https://evil.example", "null", "http://127.0.0.1.evil.example"):
            r = c.post("/api/stop-agent", headers={"origin": origin, "content-type": "text/plain"})
            assert r.status_code == 403, origin
        for path in ("/api/stop", "/api/discover", "/api/coord/auth/logout"):
            assert c.post(path, headers={"origin": "https://evil.example"}).status_code == 403
        # Another local port is another origin (a dev server, a page from some other local app), even
        # though it is same-site and so still gets the SameSite=Lax session cookie.
        for origin in ("http://localhost:3000", "http://127.0.0.1:9810", "http://[::1]", "https://127.0.0.1"):
            r = c.post("/api/stop-agent", headers={"origin": origin, "content-type": "text/plain"})
            assert r.status_code == 403, origin
        assert not stopped
        assert launcher.load_settings().session_token == "secret-sess"
        # The UI itself: loopback Host with any port and loopback name; Origin on the shell's own port.
        for host in ("127.0.0.1:8766", "localhost:9810", "[::1]:8766", "localhost"):
            assert c.get("/api/shell", headers={"host": host}).status_code == 200, host
        for origin in ("http://127.0.0.1:8766", "http://localhost:8766", "http://[::1]:8766"):
            r = c.post("/api/stop-agent", headers={"origin": origin})
            assert r.status_code == 200, origin
        assert c.post("/api/stop-agent").status_code == 200   # no Origin: not a browser
        assert c.get("/api/settings", headers={"origin": "https://evil.example"}).status_code == 200
    assert len(stopped) == 4


def test_shell_allows_configured_lan_bind_host(tmp_path, monkeypatch):
    monkeypatch.setattr("slashcompute.web.server.SHELL_HOST", "192.168.1.20")
    app, _, _ = _shell(tmp_path)
    with TestClient(app, base_url="http://192.168.1.20:8766") as c:
        assert c.get("/api/shell").status_code == 200
        assert c.post("/api/settings", json={}, headers={"origin": "http://192.168.1.20:8766"}).status_code == 200
        assert c.post("/api/settings", json={}, headers={"origin": "http://192.168.1.20:3000"}).status_code == 403
        assert c.get("/api/shell", headers={"host": "evil.example"}).status_code == 403


def test_settings_never_expose_session_token(tmp_path):
    app, launcher, _ = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        assert c.post("/api/settings", json={"session_token": "secret-sess"}).json()["has_session"] is True
        for path in ("/api/settings", "/api/status", "/api/overview"):
            assert b"secret-sess" not in c.get(path).content, path
        assert c.get("/api/settings").json()["has_session"] is True
        # The UI round-trips settings without the token; that must not sign it out.
        assert c.post("/api/settings", json={"gpu_percent": 30}).json()["has_session"] is True
        assert launcher.load_settings().session_token == "secret-sess"
        assert c.post("/api/settings", json={"session_token": ""}).json()["has_session"] is False
    assert launcher.load_settings().session_token == ""


def test_sign_in_rebinds_running_processes_to_the_pool_that_issued_it(tmp_path):
    app, launcher, _ = _shell(tmp_path)
    rebinds = []
    launcher.rebind_session = lambda: rebinds.append(launcher.session_for(launcher.load_settings()))
    pool_a, pool_b = {"mode": "join", "url": "10.0.0.1"}, {"mode": "join", "url": "10.0.0.2"}
    with TestClient(app, base_url=SHELL) as c:
        assert c.post("/api/settings", json={**pool_a, "session_token": "sess"}).json()["has_session"] is True
        assert rebinds == ["sess"]                    # the running agent and LLM node now earn for it
        c.post("/api/settings", json={**pool_a, "gpu_percent": 30})
        assert rebinds == ["sess"]
        # Another pool never sees this session; coming back to the first one finds it again.
        assert c.post("/api/settings", json=pool_b).json()["has_session"] is False
        assert c.post("/api/settings", json=pool_a).json()["has_session"] is True


def test_start_stop_and_discover(tmp_path, monkeypatch):
    http = FakeHTTP()
    app, launcher, spawned = _shell(tmp_path, http=http)
    monkeypatch.setattr("slashcompute.launcher.controller.process_alive",
                        lambda pid: any(p.pid == pid for p in spawned))
    killed = []   # Stop SIGTERMs the fake coordinator's pid: a real process 5001 must never get it
    monkeypatch.setattr("slashcompute.launcher.controller.os.kill", lambda pid, sig: killed.append((pid, sig)))

    def health_after(url):
        if spawned:
            http.health = {"ok": True, "nodes": 0, "jobs": 0}
            return {"ok": True, "nodes": 0, "jobs": 0}
        return None

    launcher.poll_health = health_after
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/start", json={"mode": "host", "gpu_percent": 50, "contribute": True})
        assert r.status_code == 200, r.text
        assert len(spawned) == 2
        found = c.post("/api/discover").json()
        assert found["url"] == "http://10.0.0.9:8765"
        c.post("/api/stop")
    assert (spawned[0].pid, 15) in killed


def test_join_start_requires_url(tmp_path):
    app, _, spawned = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/start", json={"mode": "join", "url": ""})
        assert r.status_code == 400
        assert spawned == []


def test_proxy_allows_health_and_blocks_other(tmp_path):
    app, launcher, _ = _shell(tmp_path, http=FakeHTTP({"ok": True}))
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        assert c.get("/api/coord/health").status_code == 200
        assert c.get("/api/coord/auth/me").status_code == 200
        assert c.get("/api/coord/verify/secret").status_code == 404
        assert c.get("/api/coord/jobs/../verify/secret").status_code == 404
        assert c.get("/api/coord/VERIFY/secret").status_code == 404
        info = c.get("/api/shell").json()
    assert info["generation"] >= 8 and info["proxy"] == "coord"
    # The window reuses a running shell only when its generation and its app.js/app.css match.
    assert len(info["assets"]) == 12 and int(info["assets"], 16) >= 0


class RoutedHTTP:
    """Answers GETs by path. ``routes`` maps path -> JSON payload."""

    def __init__(self, routes: dict) -> None:
        self.routes = routes

    def get(self, url: str, timeout: float = 1.0, params=None, headers=None):
        path = "/" + url.split("://", 1)[-1].split("/", 1)[-1]
        if path not in self.routes:
            raise ConnectionError("down")
        payload = self.routes[path]

        class R:
            status_code = 200

            def json(self_inner):
                return payload
        return R()


POOL = {
    "/health": {"ok": True, "nodes": 2, "jobs": 2},
    "/nodes": [
        {"node_id": "me", "name": "Air", "matmul_tflops": 2.0, "memory_contrib_bytes": 8 << 30,
         "gpu_percent": 50},
        {"node_id": "b", "name": "Studio", "matmul_tflops": 20.0,
         "memory_contrib_bytes": 64 << 30, "gpu_percent": 80},
    ],
    "/jobs": [
        {"id": "old", "status": "completed", "steps": 10, "progress_step": 10, "submitted_at": 1},
        {"id": "new", "status": "running", "steps": 10, "progress_step": 4, "submitted_at": 2},
    ],
    "/ledger": [
        {"node_id": "me", "kind": "train", "flops": 4e12, "disputed_flops": 0.0},
        {"node_id": "b", "kind": "train", "flops": 9e12, "disputed_flops": 0.0},
    ],
}


def test_overview_offline(tmp_path):
    app, _, _ = _shell(tmp_path, http=RoutedHTTP({}))
    with TestClient(app, base_url=SHELL) as c:
        ov = c.get("/api/overview").json()
    assert ov["pool"]["online"] is False
    assert ov["pool"]["jobs"] == [] and ov["leaderboard"] == []
    assert ov["me"]["flops"] == 0 and ov["me"]["rank"] is None
    assert ov["status"]["lan_ip"] == "192.168.1.20"
    assert ov["status"]["models"][0].endswith("0.5B-Instruct-4bit")
    assert "public_url" in ov["status"]


def test_settings_accept_public_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("SLASHCOMPUTE_PUBLIC_URL", "https://pool.example.com")
    app, launcher, _ = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/settings", json={"mode": "public", "url": "", "gpu_percent": 40})
        assert r.status_code == 200
        assert r.json()["mode"] == "public"
        ov = c.get("/api/overview").json()
        assert ov["status"]["mode"] == "public"
        assert ov["status"]["public_url"] == "https://pool.example.com"
        assert ov["status"]["coordinator_url"] == "https://pool.example.com"


def test_overview_online_ranks_this_mac(tmp_path):
    app, launcher, _ = _shell(tmp_path, http=RoutedHTTP(POOL))
    launcher.save_settings(LauncherSettings(mode="host"))
    launcher.paths.node_id_file.write_text("me\n")
    with TestClient(app, base_url=SHELL) as c:
        ov = c.get("/api/overview").json()
    assert ov["pool"]["online"] is True
    assert [j["id"] for j in ov["pool"]["jobs"]] == ["new", "old"]
    assert ov["pool"]["jobs"][0]["progress"] == 0.4 and ov["pool"]["jobs"][0]["can_cancel"]
    assert ov["pool"]["capacity"]["macs"] == 2 and ov["pool"]["capacity"]["running"] == 1
    assert ov["me"]["flops"] == 4e12
    assert "credits" not in ov["me"]                      # credits are 1:1 with the FLOPs above
    assert (ov["me"]["rank"], ov["me"]["of"]) == (2, 2)
    assert [n["is_me"] for n in ov["pool"]["nodes"]] == [True, False]


def test_overview_keeps_the_last_good_lists_when_a_fetch_times_out(tmp_path):
    http = RoutedHTTP(dict(POOL))   # RoutedHTTP fails any path it has no route for
    app, launcher, _ = _shell(tmp_path, http=http)
    launcher.save_settings(LauncherSettings(mode="host"))
    launcher.paths.node_id_file.write_text("me\n")
    with TestClient(app, base_url=SHELL) as c:
        first = c.get("/api/overview").json()
        assert first["me"]["flops"] == 4e12 and len(first["pool"]["jobs"]) == 2
        del http.routes["/jobs"], http.routes["/ledger"]
        again = c.get("/api/overview").json()
        assert again["pool"]["online"] is True
        assert again["pool"]["jobs"] == first["pool"]["jobs"]
        assert again["leaderboard"] == first["leaderboard"] and again["me"]["flops"] == 4e12
        # An empty answer is news, not a timeout.
        http.routes["/jobs"] = []
        assert c.get("/api/overview").json()["pool"]["jobs"] == []
        # Another pool starts from nothing: pool A's rows are never shown for pool B.
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.2"))
        other = c.get("/api/overview").json()
        assert other["pool"]["online"] is True and other["me"]["flops"] == 0
        # The coordinator going away clears the view.
        http.routes.clear()
        gone = c.get("/api/overview").json()
    assert gone["pool"]["online"] is False and gone["pool"]["jobs"] == [] and gone["leaderboard"] == []


def test_overview_lists_fifty_jobs_but_never_hides_one_that_can_still_be_cancelled(tmp_path):
    """The newest fifty, except that a job still queued or running stays listed however old it is:
    its Cancel button used to vanish once fifty newer jobs had finished. Every job is counted."""
    jobs = [{"id": f"j{i}", "status": "completed", "steps": 10, "progress_step": 10, "submitted_at": i}
            for i in range(60)]
    jobs[0].update(status="queued", progress_step=0)      # the oldest of all, still waiting
    jobs[7].update(status="running", progress_step=3)
    http = RoutedHTTP({**POOL, "/jobs": jobs})
    app, launcher, _ = _shell(tmp_path, http=http)
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        ov = c.get("/api/overview").json()
        ids = [j["id"] for j in ov["pool"]["jobs"]]
        assert len(ids) == 50 and ids[:3] == ["j59", "j58", "j57"]
        assert ids[-2:] == ["j7", "j0"]                               # kept, in order
        assert [j["can_cancel"] for j in ov["pool"]["jobs"][-2:]] == [True, True]
        assert "j12" in ids and "j11" not in ids                      # finished ones fill the rest
        assert (ov["pool"]["capacity"]["running"], ov["pool"]["capacity"]["waiting"]) == (1, 1)
        # More than fifty unfinished: all of them are listed.
        http.routes["/jobs"] = [{**j, "status": "running"} for j in jobs[:55]] + jobs[55:]
        ov = c.get("/api/overview").json()
    assert len(ov["pool"]["jobs"]) == 55 and all(j["can_cancel"] for j in ov["pool"]["jobs"])
    assert ov["pool"]["capacity"]["running"] == 55


def test_stop_agent_endpoint_leaves_coordinator(tmp_path, monkeypatch):
    kills = []
    monkeypatch.setattr("os.kill", lambda pid, sig: kills.append((pid, sig)))
    monkeypatch.setattr("slashcompute.agent.daemon._alive", lambda pid: True)
    app, launcher, _ = _shell(tmp_path)
    (tmp_path / "coordinator.pid").write_text("111\n")
    launcher.paths.pid_file.write_text("222\n")
    with TestClient(app, base_url=SHELL) as c:
        assert c.post("/api/stop-agent").status_code == 200
    assert (222, 15) in kills and (111, 15) not in kills


def test_proxy_forwards_set_cookie(tmp_path):
    app, launcher, _ = _shell(tmp_path, http=FakeHTTP({"ok": True}))
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/coord/auth/google", json={"id_token": "ok"})
        assert r.status_code == 200
        assert "slashcompute_session=sess" in r.headers.get("set-cookie", "")


def test_proxy_never_keeps_a_cookie_but_lends_the_stored_session(tmp_path):
    coord_app = create_app(EngineConfig(home=tmp_path / "coord", scheduler_tick_s=0.05))
    with TestClient(coord_app) as coord:
        app, launcher, _ = _shell(tmp_path / "shell", http=stateless_http(transport=coord._transport))
        launcher.save_settings(LauncherSettings(mode="join", url="http://testserver"))
        with TestClient(app, base_url=SHELL) as c:
            fake_google(coord_app.state.core.auth)
            nonce = c.post("/api/coord/auth/google/challenge").json()["nonce"]
            r = c.post("/api/coord/auth/google", json={"id_token": id_token("ada@lan.test", nonce, "Ada")})
            assert r.status_code == 200, r.text
            assert "slashcompute_session=" in r.headers.get("set-cookie", "")
            # The shell stored the token as it relayed the reply: a poll before the window has saved
            # it is already signed in (the board used to flicker to Sign in in between).
            assert c.get("/api/settings").json()["has_session"] is True
            assert launcher.load_settings().session_token == r.json()["token"]
            c.post("/api/settings", json={"session_token": r.json()["token"]})   # as the window does
            assert c.get("/api/coord/auth/me").json()["user"]["email"] == "ada@lan.test"
            # The window's cookie is never what signs it in: the launcher's copy, bound to this
            # pool, does, as a Bearer token the coordinator accepts.
            c.cookies.clear()
            assert c.get("/api/coord/auth/me").json()["user"]["email"] == "ada@lan.test"
            # Signed out: nothing stored and nothing in the browser leaves nothing to lend.
            c.post("/api/settings", json={"session_token": ""})
            assert c.get("/api/coord/auth/me").json()["user"] is None
            # A stored token the pool does not know (it expired, or the coordinator's database was
            # reset) is dropped the first time the pool says so, not lent forever.
            c.post("/api/settings", json={"session_token": "from-before-the-reset"})
            assert c.get("/api/settings").json()["has_session"] is True
            assert c.get("/api/coord/auth/me").json()["user"] is None
            assert c.get("/api/settings").json()["has_session"] is False
        assert not launcher._http.cookies


class HeaderHTTP(FakeHTTP):
    """Records the headers each GET carried to the coordinator."""

    def __init__(self) -> None:
        super().__init__({"ok": True})
        self.seen: list[dict] = []

    def get(self, url: str, timeout: float = 1.0, params=None, headers=None):
        self.seen.append(dict(headers or {}))
        return super().get(url, timeout, params, headers)


def test_proxy_lends_the_stored_session_to_its_pool_and_never_the_browsers_cookie(tmp_path):
    http = HeaderHTTP()
    app, launcher, _ = _shell(tmp_path, http=http)
    pool_a = LauncherSettings(mode="join", url="10.0.0.1")
    launcher.save_settings(launcher.with_session(pool_a, "tok-a"))
    with TestClient(app, base_url=SHELL) as c:
        # The stored session signs the window in, cookie or no cookie. pywebview on macOS ignores
        # storage_path, so the WKWebView jar is shared by every home on this Mac and may hold a stale
        # token from another one: forwarded, it used to shadow the valid stored token.
        c.get("/api/coord/auth/me", headers={"cookie": "theme=dark; slashcompute_session=stale-other-home"})
        assert http.seen[-1] == {"authorization": "Bearer tok-a"}
        c.get("/api/coord/auth/me", headers={"cookie": "slashcompute_session=tok-a"})
        assert http.seen[-1] == {"authorization": "Bearer tok-a"}
        c.get("/api/coord/auth/me")
        assert http.seen[-1] == {"authorization": "Bearer tok-a"}
        # The browser's own Authorization wins over the stored session.
        c.get("/api/coord/auth/me", headers={"authorization": "Bearer mine"})
        assert http.seen[-1] == {"authorization": "Bearer mine"}
        # Connected to another pool: the browser still holds pool A's cookie, which must not reach B,
        # and the stored token (A's) is not lent to B either.
        c.post("/api/settings", json={"mode": "join", "url": "10.0.0.2"})
        c.get("/api/coord/auth/me", headers={"cookie": "slashcompute_session=tok-a"})
        assert http.seen[-1] == {}
        c.get("/api/coord/auth/me")
        assert http.seen[-1] == {}
        # Back on pool A everything is as it was.
        c.post("/api/settings", json={"mode": "join", "url": "10.0.0.1"})
        c.get("/api/coord/auth/me", headers={"cookie": "slashcompute_session=tok-a"})
        assert http.seen[-1] == {"authorization": "Bearer tok-a"}


def _json_response(payload, status: int = 200):
    raw = json.dumps(payload).encode()

    class R:
        status_code = status
        content = raw
        headers = {"content-type": "application/json"}

        def json(self_inner):
            return payload
    return R()


class SessionHTTP:
    """A coordinator that knows which session tokens are live, as the real one behaves: /auth/me
    answers 200 {user: null} for a token it does not know (never 401); a sign-in issues "fresh";
    `strict` paths 401 an unknown Bearer but answer a stranger; `private` paths 401 anyone unknown.
    Every call's headers are recorded."""

    def __init__(self, live=("sess",), strict=(), private=()) -> None:
        self.live, self.strict, self.private = set(live), set(strict), set(private)
        self.seen: list[dict] = []

    @staticmethod
    def _path(url: str) -> str:
        return "/" + url.split("://", 1)[-1].split("/", 1)[-1].split("?")[0]

    @staticmethod
    def _bearer(headers) -> str | None:
        auth = (headers or {}).get("authorization", "")
        return auth[7:] if auth.lower().startswith("bearer ") else None

    def get(self, url: str, timeout: float = 1.0, params=None, headers=None):
        self.seen.append(dict(headers or {}))
        path, token = self._path(url), self._bearer(headers)
        if path == "/auth/me":
            return _json_response({"user": {"id": "u1", "email": "ada@lan.test"} if token in self.live else None})
        if path in self.private and token not in self.live:
            return _json_response({"detail": "Sign in first."}, 401)
        if path in self.strict and token is not None and token not in self.live:
            return _json_response({"detail": "Sign in first."}, 401)
        return _json_response({"ok": True, "path": path})

    def post(self, url: str, content=None, headers=None, timeout: float = 1.0, **_):
        self.seen.append(dict(headers or {}))
        path = self._path(url)
        if path == "/auth/google":
            if json.loads(content or b"{}").get("id_token") == "wrong":
                return _json_response({"detail": "Google sign-in failed."}, 401)
            self.live.add("fresh")
            return _json_response({"user": {"id": "u1", "email": "ada@lan.test"}, "token": "fresh"})
        return _json_response({"detail": "not found"}, 404)


def test_proxy_forgets_a_stored_session_its_pool_no_longer_knows(tmp_path):
    """A token that expired, or from before the coordinator's database was reset, used to be lent to
    every request forever: /auth/me kept answering {user: null} (it never 401s) and every submit
    "Sign in first.", with nothing to clear it but a manual sign-out."""
    http = SessionHTTP(live=["sess"])
    app, launcher, _ = _shell(tmp_path, http=http)
    launcher.save_settings(launcher.with_session(LauncherSettings(mode="host"), "stale"))
    with TestClient(app, base_url=SHELL) as c:
        assert c.get("/api/settings").json()["has_session"] is True
        assert c.get("/api/coord/auth/me").json()["user"] is None
        assert http.seen[-1] == {"authorization": "Bearer stale"}
        assert c.get("/api/settings").json()["has_session"] is False
        c.get("/api/coord/auth/me")
        assert http.seen[-1] == {}                                  # nothing dead is lent again
        # A live token stays stored, and so does one the browser answered for itself: when the
        # window sends its own Authorization the shell lent nothing and learns nothing.
        launcher.save_settings(launcher.with_session(launcher.load_settings(), "sess"))
        assert c.get("/api/coord/auth/me").json()["user"]["email"] == "ada@lan.test"
        assert c.get("/api/coord/auth/me", headers={"authorization": "Bearer stranger"}).json()["user"] is None
        assert c.get("/api/settings").json()["has_session"] is True
    assert launcher.load_settings().session_token == "sess"


def test_proxy_retries_a_refused_lent_token_as_a_stranger(tmp_path):
    """A 401 to a request the shell signed in itself: asked again without the token, an answer means
    the token was what was wrong, so it is dropped. A route that needs a sign-in 401s both times
    and the token is kept (the next /auth/me poll settles it)."""
    http = SessionHTTP(live=[], strict=["/community/leaderboard"], private=["/auth/me/nodes"])
    app, launcher, _ = _shell(tmp_path, http=http)
    launcher.save_settings(launcher.with_session(LauncherSettings(mode="host"), "stale"))
    with TestClient(app, base_url=SHELL) as c:
        r = c.get("/api/coord/auth/me/nodes")
        assert r.status_code == 401 and "Sign in" in r.json()["detail"]
        assert [h.get("authorization") for h in http.seen] == ["Bearer stale", None]
        assert launcher.load_settings().session_token == "stale"
        http.seen.clear()
        r = c.get("/api/coord/community/leaderboard")
        assert r.status_code == 200 and r.json()["path"] == "/community/leaderboard"
        assert [h.get("authorization") for h in http.seen] == ["Bearer stale", None]
        assert launcher.load_settings().session_token == ""
        http.seen.clear()
        assert c.get("/api/coord/community/leaderboard").status_code == 200
        assert http.seen == [{}]                                    # one try, nothing to lend


def test_proxy_stores_the_session_a_sign_in_issues_as_it_relays_the_reply(tmp_path):
    """The window saves the token itself, after the reply; a poll in between found no stored session
    and the board flickered to Sign in. Stored at once, the next poll is signed in and a sign-out
    revokes the right token."""
    http = SessionHTTP(live=[])
    app, launcher, _ = _shell(tmp_path, http=http)
    launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.1"))
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/coord/auth/google", json={"id_token": "wrong"})
        assert r.status_code == 401 and launcher.load_settings().session_token == ""
        r = c.post("/api/coord/auth/google", json={"id_token": "ok"})
        assert r.status_code == 200 and r.json()["token"] == "fresh"
        s = launcher.load_settings()
        assert (s.session_token, s.session_url) == ("fresh", "http://10.0.0.1:8765")
        assert c.get("/api/settings").json()["has_session"] is True
        c.cookies.clear()
        assert c.get("/api/coord/auth/me").json()["user"]["email"] == "ada@lan.test"
        assert http.seen[-1] == {"authorization": "Bearer fresh"}
        # The window's own save of the same token changes nothing (and re-binds what runs here).
        assert c.post("/api/settings", json={"session_token": "fresh"}).json()["has_session"] is True
        # Another pool never sees it.
        c.post("/api/settings", json={"mode": "join", "url": "10.0.0.2"})
        c.get("/api/coord/auth/me")
        assert http.seen[-1] == {}


def test_a_sign_in_through_the_proxy_rebinds_the_running_agent_to_its_session(tmp_path, monkeypatch):
    """The window no longer posts the token back after a sign-in: storing it as the reply is relayed
    must also restart what runs here with it, or the agent keeps earning for nobody until the next
    Start."""
    monkeypatch.delenv("SLASHCOMPUTE_SESSION", raising=False)
    app, launcher, spawned = _shell(tmp_path, http=SessionHTTP(live=[]))
    sessions, spawn = [], launcher._popen

    def popen(argv, env=None, **kw):
        sessions.append((env or {}).get("SLASHCOMPUTE_SESSION", ""))
        return spawn(argv, env=env, **kw)

    launcher._popen = popen
    launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.1"))
    pool = launcher.proxy_url(launcher.load_settings())
    launcher.paths.pid_file.write_text("77\n")                                   # our agent, no session
    (tmp_path / "agent.args").write_text(json.dumps(launch_record(launcher.agent_argv(pool, 50), "")))
    running = {77: True}
    monkeypatch.setattr("slashcompute.launcher.controller.process_alive", lambda pid: running.get(pid, False))

    def stop(paths):
        running[77] = False
        paths.clear_pid()

    monkeypatch.setattr("slashcompute.launcher.controller.request_stop", stop)
    with TestClient(app, base_url=SHELL) as c:
        assert c.get("/api/status").json()["agent_running"]
        r = c.post("/api/coord/auth/google", json={"id_token": "ok"})
        assert r.status_code == 200 and r.json()["token"] == "fresh"
        assert c.get("/api/settings").json()["has_session"] is True
    assert launcher.load_settings().session_token == "fresh"
    assert [p.argv for p in spawned] == [launcher.agent_argv(pool, 50)] and sessions == ["fresh"]
    assert json.loads((tmp_path / "agent.args").read_text()) == launch_record(spawned[0].argv, "fresh")


def test_start_merges_its_body_under_the_lock_so_a_save_meanwhile_survives(tmp_path):
    """Start merged the body into the settings it had loaded and then waited for the lock: a slider
    save that landed in between was overwritten by what Start saved once it had the lock."""
    app, launcher, _ = _shell(tmp_path, http=FakeHTTP({"ok": True}))
    launcher.save_settings(LauncherSettings(mode="host", gpu_percent=50))
    with TestClient(app, base_url=SHELL) as c:
        with launcher._lock:                   # another Start (or a poll) holds the lock
            connect = threading.Thread(target=lambda: c.post(
                "/api/start", json={"mode": "join", "url": "10.0.0.5", "training": False}))
            connect.start()
            time.sleep(0.2)                    # it has its body and waits for the lock
            launcher.save_settings(replace(launcher.load_settings(), gpu_percent=30))   # the slider lands
        connect.join(10)
    assert not connect.is_alive()
    s = launcher.load_settings()
    assert (s.mode, s.url, s.gpu_percent, s.training) == ("join", "10.0.0.5", 30, False)


def test_overview_answers_with_the_last_snapshot_while_a_start_holds_the_lock(tmp_path, monkeypatch):
    """A Start holds the launcher's lock for up to ~25 s; every poll used to wait behind it and the
    window's pills froze. Bounded, the poll answers at once with what the last snapshot said."""
    monkeypatch.setattr("slashcompute.web.server.OVERVIEW_WAIT_S", 0.1)
    app, launcher, _ = _shell(tmp_path, http=FakeHTTP({"ok": True}))
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        first = c.get("/api/overview").json()["status"]
        assert first["coordinator_up"] is True and first["agent_restart_pending"] is False
        launcher._http.health = None           # the pool went away...
        with launcher._lock:                   # ...while a Start holds the lock
            t0 = time.monotonic()
            held = c.get("/api/overview").json()["status"]
            assert time.monotonic() - t0 < 1.0
        assert held["coordinator_up"] is True  # the last snapshot, not a stall
        fresh = c.get("/api/overview").json()["status"]
    assert fresh["coordinator_up"] is False    # free again: a full poll


@pytest.mark.parametrize("path", ["/api/overview", "/api/coord/auth/me"])
def test_launcher_calls_stay_off_the_event_loop(tmp_path, path):
    """Start and Start serving hold the launcher's lock for seconds. A handler that read the settings
    on the event loop waited there, and with the loop the whole window froze: polls, static files,
    the chat stream. While one request is stuck in the launcher, another must still be answered."""
    app, launcher, _ = _shell(tmp_path, http=FakeHTTP({"ok": True}))
    launcher.save_settings(LauncherSettings(mode="host"))
    real, inside = launcher.load_settings, threading.Event()

    def held_up():
        inside.set()
        time.sleep(0.4)          # a Start holding the lock
        return real()

    launcher.load_settings = held_up
    with TestClient(app, base_url=SHELL) as c:
        stuck = threading.Thread(target=lambda: c.get(path))
        stuck.start()
        assert inside.wait(5)
        t0 = time.monotonic()
        assert c.get("/api/shell").status_code == 200
        quick = time.monotonic() - t0
        stuck.join()
    assert quick < 0.15, f"the shell froze for {quick:.2f}s while a handler waited on the launcher"


def test_partial_settings_keep_the_stored_fields(tmp_path):
    app, launcher, _ = _shell(tmp_path)
    launcher.save_settings(LauncherSettings(mode="join", url="10.1.2.3", inference=True,
                                            memory_gb=8, models_dir="/Volumes/m", transport="relay",
                                            training=False, inference_memory_gb=12))
    with TestClient(app, base_url=SHELL) as c:
        body = c.post("/api/settings", json={"gpu_percent": 30}).json()   # the slider alone
    assert body["gpu_percent"] == 30
    s = launcher.load_settings()
    assert (s.mode, s.url, s.inference, s.memory_gb, s.models_dir, s.transport,
            s.training, s.inference_memory_gb) == \
        ("join", "10.1.2.3", True, 8, "/Volumes/m", "relay", False, 12)
    assert body["mode"] == "join" and body["models_dir"] == "/Volumes/m"
    # The body never sets the session fields directly (only session_token, as a sign-in or sign-out).
    assert launcher.load_settings().session_url == ""


def test_unexpected_errors_are_json_and_logged(tmp_path):
    app, launcher, _ = _shell(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    launcher.snapshot = boom
    with TestClient(app, base_url=SHELL, raise_server_exceptions=False) as c:
        r = c.get("/api/status")
        assert r.status_code == 500 and r.json() == {"detail": "RuntimeError: boom"}
        # FastAPI's 422 list becomes one readable line.
        bad = c.post("/api/settings", json=[1, 2])
        assert bad.status_code == 422 and isinstance(bad.json()["detail"], str)
        assert "body" in bad.json()["detail"] and "dictionary" in bad.json()["detail"]
    log = (tmp_path / "logs" / "shell.log").read_text()
    assert "GET /api/status" in log and "RuntimeError: boom" in log and "Traceback" in log


@pytest.mark.parametrize("method,path", [
    ("get", "/api/grants"), ("post", "/api/grants"), ("post", "/api/grants/g1/fund"),
    ("post", "/api/grants/g1/review"),
])
def test_grants_routes_are_gone(tmp_path, method, path):
    app, launcher, _ = _shell(tmp_path, http=RoutedHTTP(POOL))
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        r = c.request(method, path, json={} if method == "post" else None)
    assert r.status_code in (404, 405), r.text


def test_settings_saved_with_a_credit_split_still_load(tmp_path):
    """A settings file from before the split was removed has the field: it is dropped, not an error."""
    app, launcher, _ = _shell(tmp_path)
    launcher.save_settings(LauncherSettings(mode="join", url="10.1.2.3", gpu_percent=40))
    stored = json.loads(launcher.settings_path.read_text())
    launcher.settings_path.write_text(json.dumps({**stored, "grant_split": 25}))
    s = launcher.load_settings()
    assert (s.mode, s.url, s.gpu_percent) == ("join", "10.1.2.3", 40)
    with TestClient(app, base_url=SHELL) as c:
        # An older window may still send it with a save.
        body = c.post("/api/settings", json={"gpu_percent": 30, "grant_split": 60}).json()
    assert body["gpu_percent"] == 30 and "grant_split" not in body
    assert "grant_split" not in json.loads(launcher.settings_path.read_text())


def test_leaderboard_reaches_the_window_from_a_real_coordinator(tmp_path):
    """Against the real coordinator, not a stand-in: the rows carry what the card reads."""
    coord_app = create_app(EngineConfig(home=tmp_path / "coord", scheduler_tick_s=0.05))
    with TestClient(coord_app) as coord:
        core = coord_app.state.core
        people = {name: sign_in(core.auth, f"{name}@lan.test", name)[0] for name in ("ada", "bea")}
        core.credits.contribute(people["ada"].id, 10.0)
        core.credits.contribute(people["bea"].id, 50.0)
        app, launcher, _ = _shell(tmp_path / "shell", http=stateless_http(transport=coord._transport))
        launcher.save_settings(LauncherSettings(mode="join", url="http://testserver"))
        with TestClient(app, base_url=SHELL) as c:
            board = c.get("/api/coord/community/leaderboard").json()   # no session: it is public
    assert [(r["user_id"], r["name"], r["lifetime_earned"]) for r in board] == \
        [(people["bea"].id, "bea", 50.0), (people["ada"].id, "ada", 10.0)]


# Runs app.js under Node with a stub DOM; fetch answers from the `routes` the
# test swaps in, so a poll can see the coordinator come and go.


APP_JS = Path(__file__).resolve().parents[1] / "src/slashcompute/web/static/app.js"


DOM_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const [appJs, phasesFile] = process.argv.slice(1);
const phases = JSON.parse(fs.readFileSync(phasesFile, "utf8"));
const stub = () => new Proxy(function () {}, {
  get: (_, k) => (k === Symbol.toPrimitive ? () => "" : k === "then" ? undefined : stub()),
  apply: () => stub(),
});
const els = new Map();
const element = (sel) => {
  if (!els.has(sel)) {
    const props = { textContent: "", innerHTML: "", className: "", hidden: false, disabled: false, value: "",
      dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } };
    els.set(sel, new Proxy(props, { get: (o, k) => (k in o ? o[k] : stub()) }));
  }
  return els.get(sel);
};
let routes = {};
const ctx = {
  document: { querySelector: element, querySelectorAll: () => [], addEventListener() {},
    createElement: element, body: stub(), activeElement: null },
  window: { setInterval() {}, setTimeout() {}, clearTimeout() {}, confirm: () => true,
    addEventListener() {}, removeEventListener() {} },
  CSS: { escape: (s) => s }, navigator: stub(), XMLHttpRequest: function () {},
  FormData: function () {}, console, calls: [],
  fetch: async (path, opts = {}) => {
    ctx.calls.push({ path, method: opts.method || "GET", body: opts.body ? JSON.parse(opts.body) : null });
    const body = routes[path.split("?")[0]];
    const ok = body !== undefined;
    const headers = routes.__headers__ || {};   // what the shell says with every answer it relays
    return { ok, status: ok ? 200 : 404, statusText: "x", headers: { get: (name) => headers[name.toLowerCase()] ?? null },
      text: async () => JSON.stringify(ok ? body : { detail: "nope" }) };
  },
};
vm.createContext(ctx);
const settle = () => new Promise((r) => setTimeout(r, 30));
(async () => {
  const seen = [];
  for (const [i, phase] of phases.entries()) {
    routes = phase.routes;
    if (i === 0) {
      vm.runInContext(fs.readFileSync(appJs, "utf8"), ctx);
    } else {
      vm.runInContext(phase.run, ctx);
    }
    await settle();
    seen.push({ leaders: element("#leaders").innerHTML, probe: phase.probe && vm.runInContext(phase.probe, ctx) });
  }
  console.log(JSON.stringify(seen));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_leaderboard_follows_the_coordinator_on_poll(tmp_path):
    app, launcher, _ = _shell(tmp_path / "up", http=RoutedHTTP(POOL))
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        up = c.get("/api/overview").json()
    assert up["status"]["coordinator_up"]
    app, _, _ = _shell(tmp_path / "down", http=RoutedHTTP({}))
    with TestClient(app, base_url=SHELL) as c:
        down = c.get("/api/overview").json()
    assert not down["status"]["coordinator_up"]
    accounts = [{"user_id": "u1", "name": "Ada", "lifetime_earned": 9e12, "balance": 9e12},
                {"user_id": "u2", "name": "Bea", "lifetime_earned": 4e12, "balance": 1e12}]
    me = {"user": {"id": "u2", "name": "Bea", "accepted_terms": True}, "credits": {"balance": 1e12}}
    board = "/api/coord/community/leaderboard"
    live = {"/api/overview": up, "/api/coord/auth/me": me, board: accounts}
    more = {**live, board: accounts + [{"user_id": "u3", "name": "Cy", "lifetime_earned": 1e12}]}
    phases = [
        {"routes": live},
        {"routes": {"/api/overview": down}, "run": "poll()"},
        {"routes": live, "run": "poll()"},
        # Same coordinator, a new account: only the slow refresh picks it up.
        {"routes": more, "run": "poll()"},
        {"routes": more, "run": "state.leadersAt -= 60000; poll()"},
        # A pool with no accounts yet (or one that will not say): the overview's ranking of its Macs.
        {"routes": {**live, board: []}, "run": "state.leadersAt -= 60000; poll()"},
        {"routes": {"/api/overview": up, "/api/coord/auth/me": me}, "run": "state.leadersAt -= 60000; poll()"},
    ]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    first, offline, back, unchanged, refreshed, no_accounts, silent = \
        [s["leaders"] for s in json.loads(out.stdout.strip().splitlines()[-1])]
    assert first.index("Ada") < first.index("Bea") and first.count("<li") == 2
    assert first.count("You") == 1 and first.index("Bea") < first.index("You")   # the signed-in account
    assert "Start or join a pool" in offline and "Ada" not in offline
    assert back == first
    assert unchanged == first
    assert "Cy" in refreshed and refreshed.count("<li") == 3
    assert no_accounts.index("Studio") < no_accounts.index("Air") and "Ada" not in no_accounts
    assert silent == no_accounts


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_credits_tile_shows_what_the_account_earned(tmp_path):
    """Everything earned is the account's: no share is given away, whatever an older pool reports."""
    probe = """renderContributions();
        ({ earned: $("#c-earned").textContent, earnedSub: $("#c-earned-sub").textContent,
           usage: (renderUsage(), $("#u-pill").textContent),
           all: fmtFlops(100e12), allUnit: withUnit(100e12), part: withUnit(5e12) })"""
    phases = [
        {"routes": {}},
        {"routes": {}, "probe": probe, "run": """
            state.user = { id: "u1" };
            state.credits = { balance: 60e12, lifetime_earned: 100e12, pending_earnings: 0 };"""},
        {"routes": {}, "probe": probe, "run": "state.credits.pending_earnings = 5e12;"},
        # a pool from before the split was removed still reports it: nothing here reads it
        {"routes": {}, "probe": probe, "run": """
            state.user = { id: "u1", grant_split: 40 };
            state.credits = { balance: 60e12, lifetime_earned: 100e12, lifetime_to_grants: 40e12,
                              lifetime_kept: 60e12 };"""},
        # signed out: an estimate from this Mac's own work
        {"routes": {}, "probe": probe, "run": """
            state.user = null; state.credits = null;
            state.ov = { me: { flops: 100e12 } };"""},
    ]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    paid, pending, older, signed_out = [s["probe"] for s in json.loads(out.stdout.strip().splitlines()[-1])[1:]]
    assert paid["earned"] == paid["all"] and paid["earnedSub"] == "On this account · 1:1 with FLOPs"
    assert pending["earnedSub"] == f"On this account · {pending['part']} more pending checks"
    assert (older["earned"], older["earnedSub"]) == (paid["earned"], paid["earnedSub"])
    assert signed_out["earned"] == paid["all"] and signed_out["earnedSub"] == "Estimated from this Mac's work"
    assert signed_out["usage"] == f"≈ {signed_out['allUnit']} to spend"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_chat_shows_a_thinking_models_reasoning(tmp_path):
    """reasoning_content deltas render as a dim Thinking… block before the answer, so a thinking
    model's reply is never blank, even when it runs out of tokens before answering."""
    log = 'renderChat(); $("#l-log").innerHTML'
    phases = [
        {"routes": {}},
        {"routes": {}, "probe": log, "run": """
            state.llm.messages = [{ role: "user", content: "Is 1001 a prime number?" },
                                  { role: "assistant", content: "", live: true }];
            applyChatEvent(state.llm.messages[1], { choices: [{ delta: { role: "assistant" } }] });
            applyChatEvent(state.llm.messages[1], { choices: [{ delta: { reasoning_content: "1001 = 7 * 11" } }] });
            applyChatEvent(state.llm.messages[1], { choices: [{ delta: { reasoning_content: " * 13 <so no>" } }] });"""},
        {"routes": {}, "probe": log,
         "run": 'applyChatEvent(state.llm.messages[1], { choices: [{ delta: { content: "No." } }] })'},
        # the user opened it: the next render keeps it open
        {"routes": {}, "probe": log, "run": "state.llm.messages[1].thinkOpen = true"},
        {"routes": {}, "probe": log, "run": """
            const r = { role: "assistant", content: "", live: true };
            state.llm.messages.push(r);
            applyChatEvent(r, { choices: [{ delta: { reasoning_content: "Hmm" }, finish_reason: "length" }] });
            r.live = false;"""},
    ]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    thinking, answered, reopened, ran_out = [s["probe"] for s in json.loads(out.stdout.strip().splitlines()[-1])[1:]]
    assert "<summary>Thinking…</summary>" in thinking and 'open=""' in thinking
    assert "1001 = 7 * 11 * 13 &lt;so no&gt;" in thinking and "<p>…</p>" not in thinking
    assert "<summary>Thoughts</summary>" in answered and 'open=""' not in answered
    assert answered.index("1001 = 7") < answered.index("<p>No.</p>")
    assert 'open=""' in reopened
    assert "Ran out of tokens while thinking" in ran_out.split("Hmm")[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_start_hosting_stays_clickable_after_the_coordinator_fails(tmp_path):
    """A coordinator that died (its port was taken) must not leave Start hosting disabled."""
    def probe(st):
        return (f'state.settings = {{ mode: "host" }}; state.ov = {{ status: {json.dumps(st)} }}; '
                'renderPool(); [$("#p-start").hidden, $("#p-start").disabled, $("#p-state").textContent]')
    port = "Port 8765 is already in use — quit the other /compute or coordinator, then Start hosting."
    cases = [
        {"coordinator_pid": 4001, "coordinator_up": True, "last_error": ""},
        {"coordinator_pid": None, "coordinator_up": False, "last_error": port},
        # a status from before the launcher noticed the exit, or a pid it cannot vouch for
        {"coordinator_pid": 4001, "coordinator_up": False, "last_error": port},
    ]
    phases = [{"routes": {}}] + [{"routes": {}, "run": "0", "probe": probe(st)} for st in cases]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    hosting, failed, stale = [s["probe"] for s in json.loads(out.stdout.strip().splitlines()[-1])[1:]]
    assert hosting == [True, False, "Hosting"]   # a state line says so; no button that cannot be pressed
    assert failed == [False, False, "Not hosting"]
    assert stale == [False, False, "Not hosting"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_contributing_pill_shows_the_running_share(tmp_path):
    """Moving the slider while contributing saves the next share; the pills keep the live one."""
    def probe(node):
        ov = {"status": {"agent_running": True}, "me": {"flops": 0, **({"node": node} if node else {})}}
        return (f'state.settings = {{ gpu_percent: 30 }}; state.ov = {json.dumps(ov)}; '
                'renderContributions(); renderSidebar(); [$("#c-pill").textContent, $("#side-agent").textContent]')
    phases = [{"routes": {}}] + [{"routes": {}, "run": "0", "probe": probe(n)}
                                 for n in ({"gpu_percent": 50}, None)]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    live, unlisted = [s["probe"] for s in json.loads(out.stdout.strip().splitlines()[-1])[1:]]
    assert live == ["Contributing · 50%", "Contributing · 50%"]
    # not in the pool's node list yet: fall back to the saved share
    assert unlisted == ["Contributing · 30%", "Contributing · 30%"]


def _dom(tmp_path, phases):
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    return [phase.get("probe") for phase in json.loads(out.stdout.strip().splitlines()[-1])]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_sign_in_button_sends_the_user_to_their_browser_and_says_how_it_went(tmp_path):
    """Google refuses its sign-in page inside the app's window, so the button only asks the shell
    to open the browser; the window then waits, and shows why if it did not work out."""
    probes = _dom(tmp_path, [
        {"routes": {}},
        {"routes": {"/api/auth/google/start": {"ok": True}},
         "run": """actions["google-sign-in"]($("#auth-google"));""",
         "probe": """[state.signingIn > 0, $("#auth-msg").textContent,
                      calls.some((c) => c.path === "/api/auth/google/start" && c.method === "POST")]"""},
        {"routes": {"/api/auth/google/status": {"state": "waiting", "message": ""}},
         "run": "watchSignIn();", "probe": "state.signingIn > 0"},
        {"routes": {"/api/auth/google/status": {"state": "failed", "message": "Google did not sign you in."}},
         "run": "watchSignIn();", "probe": """[state.signingIn, $("#auth-msg").textContent]"""},
        {"routes": {}, "run": """
            state.signingIn = Date.now();
            state.user = { id: "u1", email: "ada@example.com", accepted_terms: true };
            watchSignIn();""",
         "probe": """[state.signingIn, $("#auth-msg").textContent]"""},
    ])
    assert probes[1] == [True, "Finish signing in in your browser, then come back here.", True]
    assert probes[2] is True
    assert probes[3] == [0, "Google did not sign you in."]
    assert probes[4] == [0, ""]                     # the poll found the account: nothing left to say


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_sign_in_that_cannot_start_says_why(tmp_path):
    probes = _dom(tmp_path, [
        {"routes": {}},
        {"routes": {}, "run": """actions["google-sign-in"]($("#auth-google"));""",
         "probe": """[state.signingIn, $("#auth-msg").textContent]"""},
    ])
    assert probes[1] == [0, "nope"]                 # the shell's own words (the harness 404s with these)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_sign_out_shows_the_sign_in_button_again(tmp_path):
    routes = {"/api/coord/auth/logout": {}, "/api/settings": {"session_token": ""}}
    probes = _dom(tmp_path, [
        {"routes": {}},
        {"routes": routes, "run": """
            state.user = { id: "u1", email: "ada@example.com", accepted_terms: true };
            state.signingIn = Date.now();
            actions.logout(null);""",
         "probe": """(renderAuth(), [state.user, state.signingIn, $("#auth-gate").hidden,
                      $("#auth-google").textContent])"""},
    ])
    assert probes[1] == [None, 0, False, "Sign in with Google"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_first_run_lands_on_the_open_step_and_names_the_next_one(tmp_path):
    """Nothing works without a pool, so that is where a new user lands. The sidebar names the next step
    from every other tab, and no button promises what it cannot do: no sign-in without a pool, and the
    contribute button says when it would also host one, or sends a joiner to the Pool tab instead."""
    def overview(**status):
        return {"/api/overview": {"status": {"mode": "host", "lan_ip": "192.168.1.20", **status},
                                  "pool": {"online": False, "nodes": [], "jobs": [], "capacity": {}},
                                  "me": {"flops": 0}}}

    look = """[state.tab, $("#side-next").hidden, $("#side-next").textContent, $("#side-next").dataset.tab,
               $("#c-toggle").textContent, $("#auth-google").hidden, $("#auth-offline").hidden,
               $("#auth-google").className.includes("primary")]"""
    starts = 'calls.filter((c) => c.path === "/api/start").length'
    fresh, elsewhere, joiner, sent, pool_up, lending = _dom(tmp_path, [
        {"routes": overview(), "probe": look},
        {"routes": overview(), "run": 'showTab("contributions"); render()', "probe": look},
        {"routes": overview(mode="join"), "run": "poll()", "probe": look},
        {"routes": overview(mode="join"), "run": 'actions["toggle-contribute"]($("#c-toggle"))',
         "probe": f"[state.tab, {starts}]"},
        {"routes": overview(coordinator_up=True), "run": "poll()", "probe": look},
        {"routes": overview(coordinator_up=True, agent_running=True), "run": "poll()", "probe": look},
    ])
    # No pool: land on Pool (so no button leads there), sign-in gives its reason instead of a dead button.
    assert fresh == ["pool", True, "Set up a pool", "pool", "Host a pool and start contributing", True, False, False]
    assert elsewhere[:4] == ["contributions", False, "Set up a pool", "pool"]
    assert joiner[4] == "Join a pool first"
    assert sent == ["pool", 0]                      # opens the Pool tab; nothing was started
    # A pool, this Mac idle: lending it is the next step, and sign-in steps back to a quiet button.
    assert pool_up == ["pool", False, "Contribute this Mac", "contributions", "Start contributing", False, True, False]
    # Contributing: nothing left to point at, so sign-in is the sidebar's one primary action.
    assert (lending[1], lending[4], lending[7]) == (True, "Stop contributing", True)
    # A returning user with a pool already up starts on their numbers.
    assert _dom(tmp_path, [{"routes": overview(coordinator_up=True), "probe": "state.tab"}]) == ["contributions"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_shell_that_stops_answering_keeps_the_last_figures_and_says_so(tmp_path):
    """Zeros and "Not contributing" would read as nothing having happened while this Mac may still be
    lending. The last figures stay, a banner on every tab says how old they are, and nothing can be
    started until the shell answers again."""
    up = {"/api/overview": {"status": {"mode": "host", "coordinator_up": True, "coordinator_pid": 4001,
                                       "agent_running": True, "nodes": 2},
                            "pool": {"online": True, "nodes": [], "jobs": [], "capacity": {}},
                            "me": {"flops": 5e12}}}
    look = """[$("#app-banner").hidden, $("#app-banner-text").textContent, $("#c-flops").textContent,
               $("#c-state").textContent, $("#side-title").textContent, $("#c-toggle").disabled,
               $("#p-stop").disabled, $("#app-banner-x").hidden]"""
    live, gone, back = _dom(tmp_path, [
        {"routes": up, "probe": look},
        {"routes": {}, "run": "poll()", "probe": look},
        {"routes": up, "run": "poll()", "probe": look},
    ])
    assert live[0] is True and live[4] == "Hosting" and live[5] is False
    assert live[2] != "0" and live[3].startswith("Contributing")
    assert gone[0] is False and "not answering" in gone[1] and "These figures are from" in gone[1]
    assert gone[2:4] == live[2:4]                   # the figures and the state are still the last ones
    assert gone[4:] == ["No connection", True, True, True]   # nothing starts or stops; nothing to dismiss
    assert back[0] is True and back[2:7] == live[2:7] and live[6] is False
    # Never answered at all: the same banner, without figures to date.
    (never,) = _dom(tmp_path, [{"routes": {}, "probe": look}])
    assert never[0] is False and "not answering" in never[1] and "figures" not in never[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_last_error_shows_above_every_view_until_dismissed(tmp_path):
    def overview(error):
        return {"/api/overview": {"status": {"mode": "host", "last_error": error},
                                  "pool": {"online": False, "nodes": [], "jobs": [], "capacity": {}},
                                  "me": {"flops": 0}}}
    port = "Port 8765 is already in use."
    look = '[$("#app-banner").hidden, $("#app-banner-text").textContent, $("#app-banner-x").hidden]'
    shown, dismissed, cleared, again = _dom(tmp_path, [
        {"routes": overview(port), "probe": look},
        {"routes": overview(port), "run": 'actions["dismiss-error"](); poll()', "probe": look},
        {"routes": overview(""), "run": "poll()", "probe": look},
        {"routes": overview(port), "run": "poll()", "probe": look},
    ])
    assert shown == [False, port, False]
    assert dismissed[0] is True          # and it stays closed across polls
    assert cleared[0] is True
    assert again == [False, port, False]   # the same error later is news again


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_stop_pool_asks_first_when_someone_is_on_it(tmp_path):
    """Stop pool takes the coordinator from every Mac that joined. It names who is on the pool and asks;
    with nobody on it there is nothing to lose and no question."""
    def hosted(nodes, jobs):
        return {"/api/overview": {"status": {"mode": "host", "coordinator_up": True, "coordinator_pid": 4001,
                                             "nodes": nodes, "jobs": len(jobs)},
                                  "pool": {"online": True, "nodes": [], "jobs": jobs, "capacity": {}},
                                  "me": {"flops": 0}},
                "/api/stop": {}}

    def stop(answer):
        return ('calls.length = 0; globalThis.asked = []; '
                f'window.confirm = (q) => {{ asked.push(q); return {json.dumps(answer)}; }}; '
                'actions["stop-pool"]($("#p-stop"))')

    stops = '[asked, calls.filter((c) => c.path === "/api/stop").length]'
    busy = hosted(3, [{"id": "a", "model": "m", "status": "running"},
                      {"id": "b", "model": "m", "status": "completed"}])
    empty = hosted(0, [])
    declined, confirmed, _, unasked = _dom(tmp_path, [
        {"routes": busy},
        {"routes": busy, "run": stop(False), "probe": stops},
        {"routes": busy, "run": stop(True), "probe": stops},
        {"routes": empty, "run": "poll()"},
        {"routes": empty, "run": stop(False), "probe": stops},
    ])[1:]
    question = "Stop the pool hosted on this Mac? 3 Macs and 1 unfinished job will be left without a coordinator."
    assert declined == [[question], 0]
    assert confirmed == [[question], 1]
    assert unasked == [[], 1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_an_error_toast_stays_until_dismissed(tmp_path):
    """An error often names a log file or a fix: it must not vanish while it is being read."""
    run = ('globalThis.timers = []; window.setTimeout = (fn, ms) => { timers.push(ms); return timers.length; }; '
           'toast("Saved."); toast("The LLM node did not start: see the log.", "bad")')
    shown, closed = _dom(tmp_path, [
        {"routes": {}},
        {"routes": {}, "run": run, "probe": '[timers, $("#toast").hidden, $("#toast").className]'},
        {"routes": {}, "run": 'actions["toast-close"]()', "probe": '$("#toast").hidden'},
    ])[1:]
    assert shown == [[3500], False, "toast bad"]   # only the ordinary toast set a timer
    assert closed is True


def test_non_finite_settings_are_clamped_not_500(tmp_path):
    app, _, _ = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/settings", content='{"gpu_percent": Infinity, "grant_split": -Infinity, '
                                            '"memory_gb": NaN, "inference_memory_gb": 1e999}',
                   headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["gpu_percent"], body["memory_gb"], body["inference_memory_gb"]) == (50, 0, 0)
    assert "grant_split" not in body


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_connect_moves_what_this_mac_lends_and_labels_follow_the_mode(tmp_path):
    """Connect restarts the running agent and LLM node on the new pool (it used to only save the
    address), and a coordinator still running here reads as Hosting only in host mode."""
    up = {"agent_running": True, "inference_running": True, "coordinator_pid": 4001, "coordinator_up": True}
    routes = {"/api/start": {"last_error": ""},
              "/api/overview": {"status": {"coordinator_up": True, "coordinator_url": "http://10.0.0.8:8765"}}}

    def labels(mode):
        return (f'state.settings = {{ mode: "{mode}" }}; state.ov = {{ status: {json.dumps(up)} }}; '
                'renderSidebar(); renderPool(); [$("#side-title").textContent, $("#p-status").innerHTML]')

    def connect(confirmed):
        return (f'calls.length = 0; window.confirm = () => {json.dumps(confirmed)}; '
                f'state.settings = {{ mode: "join", url: "", gpu_percent: 50 }}; state.ov = {{ status: {json.dumps(up)} }}; '
                '$("#url").value = "10.0.0.8"; actions.connect({})')

    starts = 'calls.filter((c) => c.path === "/api/start").map((c) => c.body)'
    phases = [{"routes": {}},
              {"routes": {}, "run": "0", "probe": labels("host")},
              {"routes": {}, "run": "0", "probe": labels("join")},
              {"routes": routes, "run": connect(False), "probe": starts},
              {"routes": routes, "run": connect(True), "probe": starts}]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    host, join, declined, started = [s["probe"] for s in json.loads(out.stdout.strip().splitlines()[-1])[1:]]
    assert host[0] == "Hosting" and "hosting here" in host[1] and "Pool hosted here" not in host[1]
    assert join[0] == "Joined" and "reachable" in join[1] and "Pool hosted here" in join[1]
    assert declined == []   # keeping the pool hosted here: nothing changes
    assert len(started) == 1
    assert {k: started[0][k] for k in ("mode", "url", "training", "inference")} == {
        "mode": "join", "url": "10.0.0.8", "training": True, "inference": True}


def _dom_probes(tmp_path, phases):
    """Runs app.js under the Node DOM harness; each phase's probe after the first (the load)."""
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return [s["probe"] for s in json.loads(out.stdout.strip().splitlines()[-1])[1:]]


# A LAN pool whose coordinator has model controls: net(models) is its /inference/status, model(status, more)
# one row of it. (Not pool(): app.js has its own.)
LLM_POOL = """
  state.keys = {}; state.user = null; state.settings = { mode: "host" }; state.busy.clear();
  state.ov = { status: { coordinator_up: true } };
  globalThis.model = (status, more = {}) => ({ id: "q.gguf", status, status_reason: null, size_gb: 0.5, arch: "qwen3",
    uploaded: false, sha256: "aaa", heads: ["Studio"], downloading: {}, servable: status === "ready", min_memory_gb: 2,
    load: null, held_by: [], restorable: true, ...more });
  globalThis.net = (models, more = {}) => ({ pool_id: "pool-a", model_controls: true, nodes: [], pipelines: [], models,
    ...more });
  globalThis.air = { name: "Air", online: false, removing: false, error: null, kept: false, kept_folder: null };
"""

# The harness has no DOM, so renderModels' patch loop would find no cards. These stand in for them: one
# per .job in the markup last written to #l-catalog, with its .meta, .notes and a stub per button. Writing
# the markup again replaces every card, as a browser does, so a patched row can be told from a rebuilt one.
JOB_CARDS = """{
  const card = (job) => {
    const meta = { textContent: "" }, notes = { innerHTML: "", dataset: {} };
    const buttons = (job.match(/<button /g) || []).map(() => ({ disabled: false }));
    return { meta, notes, buttons, querySelector: (s) => ({ ".meta": meta, ".notes": notes })[s] || null,
             querySelectorAll: (s) => (s === ".acts .btn" ? buttons : []) };
  };
  let markup = "";
  globalThis.jobCards = [];
  Object.defineProperty($("#l-catalog"), "innerHTML", { configurable: true, get: () => markup,
    set: (html) => { markup = html; jobCards = html.split('<div class="job ').slice(1).map(card); } });
  document.querySelectorAll = (sel) => (sel === "#l-catalog .job" ? jobCards : []);
}
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_llm_rows_offer_the_buttons_each_model_state_allows(tmp_path):
    """Unload only while loaded or loading, Stop serving / Serve by the switch, Remove again and Add
    back on a removed model once nothing is in flight (a pool's uploaded copy that outlived Remove
    included); a kept copy names its folder; no buttons for a non-admin on a public pool or under a
    coordinator without model controls."""
    rows = """(() => {
      const row = (m, manage = true, removable = true) => {
        const v = llmRow(m, manage, removable);
        return { tag: v.tag, tone: v.tone, acts: v.acts.map((a) => a.label + (a.on ? `:${a.on}` : "")), notes: v.notes.map((n) => n[0]) };
      };
      const kept = (folder) => row(model("removed", { restorable: false,
        held_by: [{ ...air, online: true, kept: true, kept_folder: folder }] })).notes;
      const stuck = (more, manage) => row(model("removed", { restorable: false, uploaded: true, ...more }), manage);
      return {
        loaded: row(model("ready", { load: "loaded" })),
        loading: row(model("ready", { load: "loading" })),
        idle: row(model("ready")),
        unloading: row(model("ready", { load: "unloading" })),
        disabled: row(model("disabled", { servable: false })),
        offline: row(model("removed", { restorable: false, held_by: [air] })),
        oldRecord: row(model("removed", { restorable: false, held_by: [{ ...air, superseded: true }] })),
        restorable: row(model("removed", { load: "unloading" })),
        removing: row(model("removed", { held_by: [{ ...air, online: true, removing: true }] })),
        failed: row(model("removed", { restorable: false, held_by: [{ ...air, online: true, error: "q.gguf: Operation not permitted" }] })),
        kept: [kept("models"), kept("app"), kept(null)],
        stuck: stuck({ upload_error: "Operation not permitted" }),
        unknown: stuck({ upload_error: null }),
        unmanaged: stuck({ upload_error: "Operation not permitted" }, false),
        deleted: row(model("removed", { restorable: false, uploaded: false, held_by: [air] })).notes,
        rejected: row(model("rejected", { servable: false, status_reason: "unknown arch" })),
        nobody: llmRow(model("ready", { load: "loaded" }), false).acts,
        // a pool that does not say who it is (an older /compute) is never sent a Remove
        unbound: [row(model("ready", { load: "loaded" }), true, false), row(model("removed", { held_by: [air] }), true, false)],
      };
    })()"""
    catalog = 'state.keys = {}; renderModels(); [canManageModels(), $("#l-catalog").innerHTML, $("#l-count").textContent]'
    lan = 'state.llm.net = net([model("ready", { load: "loaded" }), model("removed", { id: "old.gguf", held_by: [air] })]);'
    public = 'state.settings = { mode: "public" }; state.user = { id: "u1", admin: %s }; state.llm.net = net([model("ready")]);'
    older = 'state.llm.net = net([model("ready", { load: "loaded" })], { model_controls: undefined });'
    unbound = 'state.llm.net = net([model("ready", { load: "loaded" })], { pool_id: undefined });'
    phases = [{"routes": {}},
              {"routes": {}, "run": LLM_POOL, "probe": rows},
              {"routes": {}, "run": LLM_POOL + lan, "probe": catalog},
              {"routes": {}, "run": LLM_POOL + public % "false", "probe": catalog},
              {"routes": {}, "run": LLM_POOL + public % "true", "probe": catalog},
              {"routes": {}, "run": LLM_POOL + older, "probe": catalog},
              {"routes": {}, "run": LLM_POOL + unbound, "probe": catalog}]
    r, lan_html, stranger, admin, old, no_id = _dom_probes(tmp_path, phases)

    assert r["loaded"] == {"tag": "loaded", "tone": "is-active", "acts": ["Unload", "Stop serving:0", "Remove"], "notes": []}
    assert r["loading"]["tag"] == "loading" and r["loading"]["acts"] == ["Unload", "Stop serving:0", "Remove"]
    assert r["idle"] == {"tag": "", "tone": "is-active", "acts": ["Stop serving:0", "Remove"], "notes": []}
    assert r["unloading"]["tag"] == "unloading" and r["unloading"]["acts"] == ["Stop serving:0", "Remove"]
    assert any("reply in progress finishes first" in n for n in r["unloading"]["notes"])
    assert r["disabled"]["tag"] == "not served" and r["disabled"]["acts"] == ["Serve:1", "Remove"]
    assert r["disabled"]["notes"][0].startswith("Stopped for the whole pool")
    assert r["offline"] == {"tag": "removed", "tone": "", "acts": ["Remove again"],
                            "notes": ["Air is offline and keeps its copy. Press Remove again once it is back."]}
    # an old record of a Mac that is online under a new id: not "offline", and Remove again clears it
    assert r["oldRecord"]["acts"] == ["Remove again"]
    assert r["oldRecord"]["notes"] == ["An old record of Air still lists a copy. Press Remove again."]
    assert r["restorable"]["tag"] == "removed" and r["restorable"]["acts"] == ["Add back:1"]
    assert r["removing"] == {"tag": "removing", "tone": "", "acts": [], "notes": ["Removing from Air…"]}
    assert r["failed"]["acts"] == ["Remove again"] and r["failed"]["notes"] == ["Air: q.gguf: Operation not permitted"]
    assert r["kept"] == [
        ["Kept in Air's own models folder. Delete it there by hand if you want it gone."],
        ["Kept in Air's app folder (~/.slashcompute/models): this pool has no record of sending that copy. "
         "Delete it there by hand if you want it gone."],
        ["Kept on Air. Delete it there by hand if you want it gone."],   # an older node does not say where
    ]
    # the coordinator could not delete the pool's uploaded copy: the row stays, with why and Remove again
    assert r["stuck"] == {"tag": "removed", "tone": "is-waiting", "acts": ["Remove again"], "notes": [
        "The pool's uploaded copy could not be deleted: Operation not permitted. Press Remove again."]}
    assert r["unknown"]["acts"] == ["Remove again"] and r["unknown"]["tone"] == ""   # e.g. after the host restarted
    assert r["unknown"]["notes"] == ["The pool's uploaded copy is still there. Press Remove again."]
    assert r["unmanaged"]["acts"] == [] and r["unmanaged"]["notes"] == [
        "The pool's uploaded copy could not be deleted: Operation not permitted."]
    assert not any("uploaded copy" in n for n in r["deleted"])
    assert r["rejected"]["tag"] == "rejected" and r["rejected"]["acts"] == ["Remove"]
    assert r["nobody"] == []

    manage, html, count = lan_html
    assert manage is True and count == "1"   # the removed row is listed but not counted
    assert 'data-act="llm-unload" data-model="q.gguf"' in html and 'data-act="llm-remove"' in html
    assert '<div class="acts">' in html and '<span class="tag ok">loaded</span>' in html
    assert 'data-model="old.gguf"' in html and ">Remove again<" in html
    manage, html, _ = stranger
    assert manage is False and "data-act" not in html and '<div class="acts">' not in html
    assert "admin can unload" in html
    manage, html, _ = admin
    assert manage is True and 'data-act="llm-serving"' in html
    assert '<span class="tag' not in html   # an idle ready model has no tag
    manage, html, _ = old
    assert "data-act" not in html and "older /compute" in html
    assert r["unbound"][0]["acts"] == ["Unload", "Stop serving:0"]
    assert r["unbound"][1]["acts"] == ["Add back:1"] and r["unbound"][1]["notes"] == ["Air is offline and keeps its copy."]
    manage, html, _ = no_id
    assert 'data-act="llm-unload"' in html and 'data-act="llm-remove"' not in html
    assert "update the hosting Mac to remove models here" in html


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_llm_catalog_keeps_its_buttons_across_download_progress_and_patches_rows_in_place(tmp_path):
    """A download's progress changes every poll: renderModels patches it into the row's card, never a
    rebuild that replaces the buttons under the pointer. A tag change does rebuild. Each card gets its
    own model's line, notes and busy buttons."""
    rebuild = """(() => {
      state.llm.net = net([model("ready", { load: "loaded" })]);
      renderModels();
      const [card] = jobCards;
      state.llm.net.models[0].downloading = { Air: 0.4 };
      renderModels();
      const kept = [jobCards[0] === card, card.meta.textContent];
      state.llm.net.models[0].load = "unloading";
      renderModels();
      return { kept, rebuilt: jobCards[0] !== card, meta: jobCards[0].meta.textContent };
    })()"""
    rows = """(() => {
      state.llm.net = net([model("ready", { downloading: { Air: 0.4 } }), model("removed", { id: "old.gguf", held_by: [air] }),
        model("removed", { id: "up.gguf", restorable: false, uploaded: true, upload_error: "Operation not permitted" })]);
      state.busy.add(llmKey("old.gguf"));
      renderModels();
      return { cards: jobCards.map((c) => [c.meta.textContent, c.notes.innerHTML, c.buttons.map((b) => b.disabled)]),
               stuck: $("#l-catalog").innerHTML.split('<div class="job ')[3] };
    })()"""
    patch = """(() => {
      const meta = { textContent: "" };
      const notes = { innerHTML: "", dataset: {} };
      const buttons = [{ disabled: false }, { disabled: false }];
      const card = { querySelector: (s) => ({ ".meta": meta, ".notes": notes })[s] || null,
                     querySelectorAll: (s) => (s === ".acts .btn" ? buttons : []) };
      const v = llmRow(model("removed", { held_by: [air] }), true);
      patchModelCard(card, v, true);
      const first = [meta.textContent, notes.innerHTML, buttons.map((b) => b.disabled)];
      notes.innerHTML = "untouched";   // the same notes again are not written again
      patchModelCard(card, v, false);
      return { first, again: [notes.innerHTML, buttons.map((b) => b.disabled)] };
    })()"""
    phases = [{"routes": {}},
              {"routes": {}, "run": LLM_POOL + JOB_CARDS, "probe": rebuild},
              {"routes": {}, "run": LLM_POOL + JOB_CARDS, "probe": rows},
              {"routes": {}, "run": LLM_POOL, "probe": patch}]
    rebuilt, rendered, patched = _dom_probes(tmp_path, phases)
    assert rebuilt["kept"] == [True, "0.5 GB · qwen3 · downloading on Air 40%"]
    assert rebuilt["rebuilt"] is True
    assert rebuilt["meta"] == "0.5 GB · qwen3 · downloading on Air 40%"   # a rebuilt card is patched too
    assert rendered["cards"] == [
        ["0.5 GB · qwen3 · downloading on Air 40%", "", [False, False]],
        ["0.5 GB · qwen3 · removed from this pool",
         '<p class="note info">Air is offline and keeps its copy. Press Remove again once it is back.</p>', [True, True]],
        # no Mac holds it, but the pool's uploaded copy outlived Remove: listed, with why, until Remove again works
        ["0.5 GB · qwen3 · removed from this pool",
         '<p class="note ">The pool&#39;s uploaded copy could not be deleted: Operation not permitted. Press Remove again.</p>',
         [False]],
    ]
    assert rendered["stuck"].startswith('is-waiting">') and 'data-act="llm-remove" data-model="up.gguf"' in rendered["stuck"]
    assert ">Remove again<" in rendered["stuck"]
    meta, notes, disabled = patched["first"]
    assert meta == "0.5 GB · qwen3 · removed from this pool"
    assert notes == '<p class="note info">Air is offline and keeps its copy. Press Remove again once it is back.</p>'
    assert disabled == [True, True]
    assert patched["again"] == ["untouched", [False, False]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_llm_remove_asks_first_and_names_what_happens_on_each_mac(tmp_path):
    """The confirm names the Macs and says what Remove does there: copies this pool sent are deleted,
    any other copy goes to the Trash (LAN) or stays (public); a download under way is named too, and a
    Mac that came back under a new id is not also called offline. Cancel sends nothing, OK sends one
    POST with the model in the body (never in the path), naming what the question showed: the pool, the
    copy, its status, and whether other copies go to the Trash. The toast says what was done, and is an
    error giving the coordinator's reason when the pool's uploaded copy could not be deleted, or when the
    pool refused a Remove whose list is out of date. A pool that does not say who it is gets no Remove."""
    held = ('state.llm.net = net([model("ready", { uploaded: true, held_by: '
            '[{ ...air, name: "Studio", online: true }, air] })]);')
    questions = """[removeQuestion(llmModel("q.gguf"), false), removeQuestion(model("ready", { id: "z.gguf" }), false),
                    removeQuestion(llmModel("q.gguf"), true),
                    removeQuestion(model("ready", { id: "d.gguf", downloading: { Studio: 0.4 } }), false),
                    removeQuestion(model("ready", { id: "s.gguf", held_by: [{ ...air, name: "Studio", superseded: true },
                      { ...air, name: "Studio", online: true }, { ...air, name: "Studio", online: true }, air] }), false),
                    removeQuestion(model("ready", { id: "t.gguf", held_by: [{ ...air, name: "Studio" },
                      { ...air, name: "Studio", online: true }] }), false)]"""
    remove = ('calls.length = 0; globalThis.asked = []; globalThis.toasts = []; '
              'toast = (text, tone = "ok") => toasts.push([text, tone]); '
              'window.confirm = (q) => { asked.push(q); return %s; }; '
              'actions["llm-remove"]({ dataset: { model: "q.gguf" }, textContent: "Remove" });')
    sent = ('[calls.filter((c) => c.path.includes("/inference/models")).map((c) => [c.method, c.path, c.body]),'
            ' asked.length, toasts]')
    removed = {"ok": True, "model": "q.gguf", "macs": ["Studio"], "offline": ["Air"], "uploaded": True,
               "upload_error": None}
    routes = {"/api/coord/inference/models/remove": removed}
    stuck = {"/api/coord/inference/models/remove": {**removed, "upload_error": "Operation not permitted"}}
    admin = 'state.settings = { mode: "public" }; state.user = { id: "u1", admin: true };'
    unbound = 'state.llm.net.pool_id = undefined;'
    refused = ('globalThis.fetch = async (path, opts = {}) => { calls.push({ path, method: opts.method || "GET",'
               ' body: opts.body ? JSON.parse(opts.body) : null });'
               ' return { ok: false, status: 409, statusText: "x", text: async () => JSON.stringify({ detail:'
               ' "Nothing was changed: that list of models is from another pool." }) }; };')
    phases = [{"routes": {}},
              {"routes": {}, "run": LLM_POOL + held, "probe": questions},
              {"routes": routes, "run": LLM_POOL + held + remove % "false", "probe": sent},
              {"routes": routes, "run": LLM_POOL + held + remove % "true", "probe": sent},
              {"routes": stuck, "run": LLM_POOL + held + remove % "true", "probe": sent},
              {"routes": routes, "run": LLM_POOL + held + admin + remove % "true", "probe": sent},
              {"routes": routes, "run": LLM_POOL + held + unbound + remove % "true", "probe": sent},
              {"routes": routes, "run": LLM_POOL + held + remove.replace("calls.length = 0; ", "calls.length = 0; " + refused)
               % "true", "probe": sent}]
    ((lan, nobody, public, copying, moved, namesake), cancelled, confirmed, failed, on_public, older,
     out_of_date) = _dom_probes(tmp_path, phases)
    assert lan.startswith("Remove q.gguf from this pool?")
    assert "unloaded now" in lan and "a reply in progress finishes first" in lan
    assert "The pool's uploaded copy is deleted." in lan
    assert ("On Studio: copies this pool sent are deleted. Any other copy (in a Mac's own models folder, say) "
            "goes to that Mac's Trash.") in lan
    assert "Macs that are offline keep their copy for now: Air. Press Remove again once they are back." in lan
    assert "downloading" not in lan
    assert "No Mac has a copy" in nobody and "Trash" not in nobody and "uploaded copy" not in nobody
    assert ("On Studio: copies this pool sent are deleted. Any other copy (in a Mac's own models folder, say) "
            "stays where it is: a public pool never moves files to the Trash.") in public
    assert "goes to that Mac's Trash" not in public
    # Studio's old, offline row is the same Mac back under a new id: named once, as online
    assert "On Studio: copies this pool sent" in moved
    assert "Macs that are offline keep their copy for now: Air." in moved
    # an offline Mac that only shares a name with an online one is another Mac: it is named as offline
    assert "On Studio: copies this pool sent" in namesake
    assert "Macs that are offline keep their copy for now: Studio." in namesake
    # a head part-way through a download is not a holder yet, but it finishes and keeps that copy
    assert "No Mac has a copy" not in copying
    assert "Macs still downloading it keep the copy they finish: Studio. Press Remove again once they are done." in copying
    assert cancelled == [[], 1, []]   # asked, nothing sent
    shown = {"pool": "pool-a", "sha256": "aaa", "status": "ready"}
    post = ["POST", "/api/coord/inference/models/remove", {"model": "q.gguf", "seen": shown, "trash": True}]
    assert confirmed == [[post], 1, [["Removed q.gguf. Deleting its copies on Studio. Offline, still holding it: Air.", "ok"]]]
    assert failed == [[post], 1, [["Removed q.gguf. The pool's uploaded copy could not be deleted: Operation not permitted. "
                                   "Deleting its copies on Studio. Offline, still holding it: Air.", "bad"]]]
    assert on_public[0] == [["POST", "/api/coord/inference/models/remove", {"model": "q.gguf", "seen": shown, "trash": False}]]
    assert older == [[], 0, [["This pool's coordinator runs an older /compute: update the hosting Mac to remove models here.",
                              "bad"]]]   # not even asked
    assert out_of_date[0] == [post] and out_of_date[2] == [
        ["Nothing was changed: that list of models is from another pool.", "bad"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_llm_why_offers_serve_for_a_stopped_model(tmp_path):
    """A model whose Serve switch is off: the box under Send says so and its Serve posts on=true (a
    real boolean: the coordinator refuses 1); someone who may not manage models is told to ask the
    admin. The picker drops a removed model and labels a stopped one. Stop serving in the Models list
    posts on=false, a boolean too."""
    setup = LLM_POOL + """
      state.llm.net = net([model("disabled", { servable: false }), model("removed", { id: "gone.gguf", held_by: [air] })]);
      state.llm.models = []; state.llm.model = "q.gguf"; state.llm.error = "";
      globalThis.st = { coordinator_up: true, inference_running: true, inference_status: { node_id: "n1", available: true } };"""
    why = """(() => {
      const admin = llmWhy(st, {}, state.llm, false);
      state.settings = { mode: "public" }; state.user = { id: "u1", admin: false };
      const stranger = llmWhy(st, {}, state.llm, false);
      state.settings = { mode: "host" }; state.user = null;
      renderLlm();
      return { admin, stranger, choices: llmChoices(state.llm).map((m) => m.id), picker: $("#l-model").innerHTML,
               pipe: $("#l-pipe").innerHTML };
    })()"""
    click = ('{ renderWhy(llmWhy(st, {}, state.llm, false)); calls.length = 0; '
             'const b = $("#l-why-act"); actions[b.dataset.act](b); }')
    # The Models list's Stop serving, clicked with the data-* attributes it was rendered with.
    stop = """
      state.llm.net = net([model("ready")]); renderModels(); calls.length = 0;
      { const tag = $("#l-catalog").innerHTML.match(/<button [^>]*>Stop serving</)[0];
        const dataset = Object.fromEntries([...tag.matchAll(/data-(\\w+)="([^"]*)"/g)].map((m) => [m[1], m[2]]));
        actions[dataset.act]({ dataset, textContent: "Stop serving" }); }"""
    # JSON.parse'd in the harness: Python reads {"on": 1} as equal to {"on": True}, so the JS type is checked too.
    sent = ('calls.filter((c) => c.path === "/api/coord/inference/models/serving")'
            '.map((c) => [c.body, typeof c.body.on])')
    routes = {"/api/coord/inference/models/serving": {"ok": True, "serving": True, "pipelines": 0}}
    phases = [{"routes": {}},
              {"routes": {}, "run": setup, "probe": why},
              {"routes": routes, "run": setup + click, "probe": sent},
              {"routes": routes, "run": setup + stop, "probe": sent}]
    shown, posted, stopped = _dom_probes(tmp_path, phases)
    assert shown["admin"]["text"].startswith("q.gguf is not being served")
    assert shown["admin"]["action"] == {"label": "Serve", "act": "llm-serving", "model": "q.gguf", "on": "1"}
    assert "ask the pool's admin" in shown["stranger"]["text"].lower() and "action" not in shown["stranger"]
    assert shown["choices"] == ["q.gguf"]
    assert "q.gguf · 0.5 GB · stopped" in shown["picker"] and "gone.gguf" not in shown["picker"]
    assert "stopped for the whole pool" in shown["pipe"] and "Press Serve" in shown["pipe"]
    assert posted == [[{"model": "q.gguf", "on": True, "seen": {"pool": "pool-a", "sha256": "aaa", "status": "disabled"}},
                       "boolean"]]
    assert stopped == [[{"model": "q.gguf", "on": False, "seen": {"pool": "pool-a", "sha256": "aaa", "status": "ready"}},
                        "boolean"]]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_llm_why_button_follows_the_box_while_another_model_is_busy(tmp_path):
    """The button under Send offers what the box explains, even while the model it last named is busy
    with an action pressed elsewhere (Remove in the Models list) or this Mac starts serving from the
    switch. Only an action pressed on the button itself keeps its label until done."""
    setup = LLM_POOL + """
      state.llm.net = net([model("disabled", { servable: false })]);
      state.llm.models = []; state.llm.model = "q.gguf"; state.llm.error = "";
      state.ov = { status: { coordinator_up: true, inference_running: true,
                             inference_status: { node_id: "n1", available: true } } };
      globalThis.button = () => { const b = $("#l-why-act");
        return [$("#l-why-text").textContent, b.textContent, b.dataset.act, b.dataset.model, b.hidden, b.disabled]; };"""
    elsewhere = """(() => {
      renderLlm();
      const serve = button();
      state.busy.add(llmKey("q.gguf"));   // Remove pressed on q.gguf in the Models list; its refresh picks y.gguf
      state.llm.net = net([model("removed", { held_by: [air] }), model("ready", { id: "y.gguf" })]);
      state.llm.model = "y.gguf";
      renderLlm();
      const waiting = button();
      state.ov.status.inference_running = false;
      renderLlm();
      const start = button();
      actions["toggle-llm"]($("#l-toggle"));   // this Mac starts serving from the switch, not from the box
      renderLlm();
      return { serve, waiting, start, toggled: button() };
    })()"""
    # (Set in the probe: the switch's start above ends while this phase settles, and its poll clears state.ov.)
    pressed = """(() => {
      state.llm.net = net([model("ready", { id: "y.gguf" })]); state.llm.model = "y.gguf";
      state.ov = { status: { coordinator_up: true, inference_running: false } };
      renderLlm();
      const b = $("#l-why-act");
      actions[b.dataset.act](b);
      renderLlm();   // a poll while it starts: the box says so, the button keeps its label
      return button();
    })()"""
    phases = [{"routes": {}},
              {"routes": {}, "run": setup, "probe": elsewhere},
              {"routes": {}, "run": setup, "probe": pressed}]
    shown, own = _dom_probes(tmp_path, phases)
    assert shown["serve"][1:] == ["Serve", "llm-serving", "q.gguf", False, False]
    assert shown["waiting"][0] == "Waiting for y.gguf to reach this Mac." and shown["waiting"][4] is True
    assert shown["start"] == ["No Mac is serving y.gguf yet.", "Start serving on this Mac", "llm-serve", "", False, False]
    assert shown["toggled"][0] == "Starting llama.cpp on this Mac…" and shown["toggled"][4] is True
    assert own == ["Starting llama.cpp on this Mac…", "Starting…", "llm-serve", "", False, True]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_llm_pipeline_card_shows_the_serving_pipeline_and_keeps_unload_across_speed_updates(tmp_path):
    """The pipeline serving now is shown before one still draining; the live speed doesn't rebuild the
    card; a draining pipeline's Unload is a disabled Unloading…, and an older coordinator keeps the
    per-pipeline Unload."""
    pipes = ('state.llm.model = "q.gguf"; state.llm.net = net([model("ready", { load: "loaded" })], { pipelines: ['
             '{ id: "p-old", model: "q.gguf", state: "draining", members: [], explanation: "" },'
             '{ id: "p-new", model: "q.gguf", state: "active", members: [], explanation: "", live_tok_s: 5 }] });')
    card = """(() => {
      renderLlm();
      const first = [$("#l-pipe-tag").textContent, $("#l-pipe").innerHTML, state.keys["llm-pipe"]];
      state.llm.net.pipelines[1].live_tok_s = 9;
      renderLlm();
      const steady = state.keys["llm-pipe"] === first[2];
      const draining = pipeUnload(state.llm.net.pipelines[0]);
      state.llm.net.model_controls = false;
      return { first: first.slice(0, 2), steady, draining, older: pipeUnload(state.llm.net.pipelines[1]) };
    })()"""
    phases = [{"routes": {}}, {"routes": {}, "run": LLM_POOL + pipes, "probe": card}]
    (shown,) = _dom_probes(tmp_path, phases)
    tag, html = shown["first"]
    assert tag == "active"
    assert 'data-act="llm-unload" data-model="q.gguf">Unload<' in html and "data-pipeline" not in html
    assert shown["steady"] is True
    assert "disabled" in shown["draining"] and "Unloading…" in shown["draining"] and "data-act" not in shown["draining"]
    assert 'data-pipeline="p-new"' in shown["older"]


def _llm_pool(pool_id: str, address: str, sha: str) -> dict:
    """The shell's answers while the app points at one LAN pool: its overview, and its LLMs tab's lists
    (q.gguf, loaded; every pool here has a model of that name)."""
    q = {"id": "q.gguf", "status": "ready", "status_reason": None, "sha256": sha, "size_gb": 0.5, "arch": "qwen3",
         "uploaded": True, "heads": ["Studio"], "downloading": {}, "servable": True, "min_memory_gb": 2, "load": "loaded",
         "held_by": [], "restorable": True}
    return {"/api/overview": {"status": {"mode": "join", "url": address, "coordinator_up": True,
                                         "coordinator_url": f"http://{address}:8765"},
                              "pool": {"online": True, "nodes": [], "jobs": [], "capacity": {}}, "me": {"flops": 0}},
            "/api/coord/inference/status": {"pool_id": pool_id, "model_controls": True, "nodes": [], "pipelines": [],
                                            "models": [q]},
            "/api/coord/v1/models": {"data": [{"id": "q.gguf"}]},
            # what the pool would answer if a change reached it
            "/api/coord/inference/models/remove": {"ok": True, "model": "q.gguf", "macs": [], "offline": [],
                                                   "uploaded": True, "upload_error": None},
            "/api/coord/inference/models/unload": {"ok": True, "pipelines": 1},
            "/api/coord/inference/models/serving": {"ok": True, "serving": False, "pipelines": 1},
            # the shell names the pool it read every answer from
            "__headers__": {"x-compute-read-from": f"http://{address}:8765"}}


# Every model button of the LLMs tab pressed, as rendered (Remove confirmed), and what reached the shell.
PRESS_ALL = """
  calls.length = 0; globalThis.asked = []; globalThis.toasts = [];
  toast = (text, tone = "ok") => toasts.push([text, tone]);
  window.confirm = (q) => { asked.push(q); return true; };
  actions["llm-remove"]({ dataset: { model: "q.gguf" }, textContent: "Remove" });
  actions["llm-unload"]({ dataset: { model: "q.gguf" }, textContent: "Unload" });
  actions["llm-serving"]({ dataset: { model: "q.gguf", on: "0" }, textContent: "Stop serving" });
"""
SENT = '[calls.filter((c) => c.path.includes("/inference/models")).map((c) => [c.path, c.body]), asked.length, toasts]'
CATALOG = ('[$("#l-catalog").innerHTML.includes("q.gguf"), jobCards.map((c) => c.buttons.map((b) => b.disabled)),'
           ' ($("#l-catalog").innerHTML.match(/<p class="hint">([^<]*)</) || [])[1] || "", $("#l-pick").disabled]')


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_model_list_kept_while_the_service_is_away_is_read_only_and_sends_nothing(tmp_path):
    """The finding: the LLMs tab listed pool A's models; the launcher then moved to pool B (a model of the
    same name there) and the overview stopped answering. A's list stays on screen (PR #10: the last
    figures, with the banner), but its buttons are off and say why, and a press sends nothing: no Remove,
    Unload or Stop serving reaches B, not even the question."""
    a = _llm_pool("pool-a", "10.0.0.8", "aaa")
    b = {k: v for k, v in _llm_pool("pool-b", "10.0.0.9", "bbb").items() if k != "/api/overview"}   # not answering
    live, gone, pressed = _dom_probes(tmp_path, [
        {"routes": a},
        {"routes": a, "run": JOB_CARDS + 'showTab("llm")', "probe": CATALOG},
        {"routes": b, "run": "poll()", "probe": f'[$("#app-banner").hidden, {CATALOG}]'},
        {"routes": b, "run": PRESS_ALL, "probe": SENT},
    ])
    assert live == [True, [[False, False, False]], "", False]   # Unload, Stop serving, Remove
    banner_hidden, (listed, buttons, hint, pick) = gone
    assert banner_hidden is False and listed is True              # the last list stays, under the banner
    assert buttons == [[True, True, True]] and pick is True
    assert hint == "The /compute service on this Mac is not answering: models can&#39;t be changed until it is back."
    away = "The /compute service on this Mac is not answering: models can't be changed until it is back."
    assert pressed == [[], 0, [[away, "bad"]] * 3]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_pool_change_drops_the_old_model_list_before_anything_can_act_on_it(tmp_path):
    """Healthy polls, another pool: A's list leaves the screen as soon as the overview names pool B, before
    B's list has loaded (it is slow here), and a button pressed on A's list sends nothing. Once B's list is
    in, Remove names B and its own copy."""
    a = _llm_pool("pool-a", "10.0.0.8", "aaa")
    b = _llm_pool("pool-b", "10.0.0.9", "bbb")
    slow = ('globalThis.realFetch = fetch; '
            'fetch = (path, opts) => (path.includes("/inference/status") ? new Promise(() => {}) : realFetch(path, opts)); '
            'poll()')
    loaded = 'fetch = realFetch; loadLlm().then(renderLlm)'
    remove = SENT.replace("asked.length, toasts", "asked.length, toasts, state.llm.netFor")
    shown, moved, pressed, _, again = _dom_probes(tmp_path, [
        {"routes": a},
        {"routes": a, "run": JOB_CARDS + 'showTab("llm")', "probe": CATALOG},
        {"routes": b, "run": slow, "probe": f"[state.llm.net, {CATALOG}]"},
        {"routes": b, "run": PRESS_ALL, "probe": SENT},
        {"routes": b, "run": loaded, "probe": "0"},
        {"routes": b, "run": PRESS_ALL.split("actions[\"llm-unload\"]")[0], "probe": remove},
    ])
    assert shown[0] is True and shown[1] == [[False, False, False]]
    net, (listed, buttons, _, _) = moved
    assert net is None and listed is False and buttons == []      # gone at once, nothing left to press
    gone = "q.gguf is not in this pool's list any more."
    assert pressed == [[], 0, [[gone, "bad"]] * 3]
    body = {"model": "q.gguf", "seen": {"pool": "pool-b", "sha256": "bbb", "status": "ready"}, "trash": True}
    assert again[:2] == [[["/api/coord/inference/models/remove", body]], 1]
    assert again[3] == "http://10.0.0.9:8765"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_change_pressed_on_a_list_names_the_pool_that_list_came_from(tmp_path):
    """The page's status can be a poll old when a button is pressed, so each change says which pool its
    list came from (X-Compute-List-From), taken as it is pressed, before Remove's question: the shell then
    sends it there or nowhere. When the shell refuses, the toast gives its reason and the list leaves the
    screen at once, saying it is loading until the pool's own list is in."""
    a = _llm_pool("pool-a", "10.0.0.8", "aaa")
    record = ('globalThis.realFetch = globalThis.realFetch || fetch; globalThis.listed = []; '
              'fetch = (path, opts = {}) => { if (path.includes("/inference/models/")) '
              'listed.push([path.split("/").pop(), (opts.headers || {})["x-compute-list-from"]]); '
              'return realFetch(path, opts); }; window.confirm = () => true; ')
    moving = ('window.confirm = () => { state.ov = { ...state.ov, status: { ...state.ov.status, '
              'coordinator_url: "http://10.0.0.9:8765" } }; return true; }; ')
    other = ("Nothing was changed: that list of models is from another pool, and /compute now points at a "
             "different one. Look at the list again.")
    refused = ('fetch = (path, opts = {}) => (path.endsWith("/inference/models/remove") ? Promise.resolve({ ok: false, '
               f'status: 409, statusText: "x", text: async () => JSON.stringify({{ detail: {json.dumps(other)} }}) }})'
               ' : realFetch(path, opts)); window.confirm = () => true; globalThis.toasts = []; '
               'toast = (text, tone = "ok") => toasts.push([text, tone, state.llm.net, '
               '$("#l-catalog").innerHTML.includes("Loading this pool\'s models…")]); ')
    remove = 'actions["llm-remove"]({ dataset: { model: "q.gguf" }, textContent: "Remove" })'
    unloaded, stopped, removed, shown = _dom_probes(tmp_path, [
        {"routes": a},
        {"routes": a, "run": JOB_CARDS + 'showTab("llm")', "probe": "0"},
        {"routes": a, "run": record + 'actions["llm-unload"]({ dataset: { model: "q.gguf" }, textContent: "Unload" })',
         "probe": "listed"},
        {"routes": a, "run": record + 'actions["llm-serving"]({ dataset: { model: "q.gguf", on: "0" }, textContent: "x" })',
         "probe": "listed"},
        {"routes": a, "run": record + moving + remove, "probe": "listed"},
        {"routes": a, "run": refused + remove, "probe": "toasts"},
    ])[1:]
    assert unloaded == [["unload", "http://10.0.0.8:8765"]]
    assert stopped == [["serving", "http://10.0.0.8:8765"]]
    assert removed == [["remove", "http://10.0.0.8:8765"]]        # as listed, not where the page looked after
    assert shown == [[other, "bad", None, True]]                    # the list left the screen with the answer


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_list_is_labelled_with_the_pool_the_shell_read_it_from(tmp_path):
    """The page's status still said pool A when the shell, already moved to pool B, answered the tab's reads
    with B's list. The list is labelled B, as the shell says, not A: while the status says A it is locked;
    once the poll catches up, a Remove confirmed on it names B, even if the page hears of A again while the
    question is up (the shell then refuses it unless it still points at B). Two reads the shell took from
    two pools, or one it does not name, make no list."""
    a = _llm_pool("pool-a", "10.0.0.8", "aaa")
    b = _llm_pool("pool-b", "10.0.0.9", "bbb")
    behind = {**b, "/api/overview": a["/api/overview"]}             # the shell reads from B; the status says A
    look = f"[state.llm.netFor, {CATALOG}]"
    record = ('globalThis.realFetch = globalThis.realFetch || fetch; globalThis.listed = []; '
              'fetch = (path, opts = {}) => { if (path.includes("/inference/models/")) '
              'listed.push([path.split("/").pop(), (opts.headers || {})["x-compute-list-from"]]); '
              'return realFetch(path, opts); }; ')
    back_to_a = ('window.confirm = () => { state.ov = { ...state.ov, status: { ...state.ov.status, '
                 'coordinator_url: "http://10.0.0.8:8765" } }; return true; }; ')
    remove = 'actions["llm-remove"]({ dataset: { model: "q.gguf" }, textContent: "Remove" })'

    def answered(where):   # the shell's word on where it read /v1/models (or on everything, "all")
        return ('dropLlm(); fetch = (p, o) => realFetch(p, o).then((r) => ('
                f'p.includes({json.dumps(where[0])}) ? {{ ...r, headers: {{ get: () => {json.dumps(where[1])} }} }} : r)); '
                'loadLlm().then(renderLlm)')

    locked, pressed, caught_up, removed, two_pools, unnamed = _dom_probes(tmp_path, [
        {"routes": a},
        {"routes": behind, "run": JOB_CARDS + 'showTab("llm")', "probe": look},
        {"routes": behind, "run": PRESS_ALL, "probe": SENT},
        {"routes": b, "run": "poll()", "probe": look},
        # (a new toasts list: probes are kept as live values until the end, and this Remove toasts)
        {"routes": b, "run": "globalThis.toasts = []; " + record + back_to_a + remove, "probe": "listed"},
        {"routes": b, "run": answered(["/v1/models", "http://10.0.0.8:8765"]), "probe": look},
        {"routes": b, "run": answered(["/api/coord/", None]), "probe": look},
    ])
    assert locked == ["http://10.0.0.9:8765", [True, [[True, True, True]],
                                               "This list is from another pool: it reloads in a moment.", False]]
    assert pressed == [[], 0, [["This list is from another pool: it reloads in a moment.", "bad"]] * 3]
    assert caught_up == ["http://10.0.0.9:8765", [True, [[False, False, False]], "", False]]
    assert removed == [["remove", "http://10.0.0.9:8765"]]         # the pool it was read from
    assert two_pools == unnamed == ["", [False, [], "", False]]   # no list ("Loading this pool's models…")


# A build that runs beside another /compute on the same Mac (scripts/macos/build_dmg.sh) takes its
# data folder, ports and Bonjour service from the environment. Unset, nothing changes.


def test_status_and_overview_carry_this_builds_ports_and_data_folder(tmp_path, monkeypatch):
    app, launcher, _ = _shell(tmp_path)
    with TestClient(app, base_url=SHELL) as c:
        for st in (c.get("/api/status").json(), c.get("/api/overview").json()["status"]):
            assert (st["coordinator_port"], st["data_port"]) == (8765, 9700)
            assert st["home"] == str(tmp_path)

    monkeypatch.setenv("SLASHCOMPUTE_COORDINATOR_PORT", "8775")
    monkeypatch.setenv("SLASHCOMPUTE_DATA_PORT", "9710")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    app, launcher, _ = _shell(tmp_path / ".slashcompute-classic",
                              discover_fn=lambda timeout=5.0: "10.0.0.9")
    with TestClient(app, base_url=SHELL) as c:
        for st in (c.get("/api/status").json(), c.get("/api/overview").json()["status"]):
            assert (st["coordinator_port"], st["data_port"]) == (8775, 9710)
            assert st["home"] == "~/.slashcompute-classic"   # shown the way a user would type it
    # an address found without a port gets this build's port, not the usual one
    assert launcher.find_on_lan() == "http://10.0.0.9:8775"


def test_agent_start_uses_the_configured_data_port(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from slashcompute.agent import main as agent_main

    seen = {}

    class Stop(Exception):
        pass

    def options(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(agent_main, "AgentOptions", options)
    CliRunner().invoke(agent_main.app, ["start", "--home", str(tmp_path)])
    assert seen["data_port"] == 9700
    monkeypatch.setenv("SLASHCOMPUTE_DATA_PORT", "9710")
    CliRunner().invoke(agent_main.app, ["start", "--home", str(tmp_path)])
    assert seen["data_port"] == 9710
    CliRunner().invoke(agent_main.app, ["start", "--data-port", "9800", "--home", str(tmp_path)])
    assert seen["data_port"] == 9800   # an explicit --data-port still wins


def test_bonjour_service_from_the_environment():
    # read in a fresh interpreter: the service type is fixed when the module is first imported
    def service(**env):
        code = "from slashcompute.common.discovery import MDNS_SERVICE_TYPE as s; print(s)"
        return subprocess.run([sys.executable, "-c", code], env={**os.environ, **env},
                              capture_output=True, text=True, check=True).stdout.strip()

    assert service(SLASHCOMPUTE_MDNS_SERVICE="") == "_slashcompute._tcp.local."
    assert (service(SLASHCOMPUTE_MDNS_SERVICE="_compute-classic._tcp.local.")
            == "_compute-classic._tcp.local.")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_ui_hints_name_this_builds_ports_and_data_folder(tmp_path):
    app, launcher, _ = _shell(tmp_path, http=RoutedHTTP(POOL))
    launcher.save_settings(LauncherSettings(mode="host"))
    with TestClient(app, base_url=SHELL) as c:
        usual = c.get("/api/overview").json()
    classic = {**usual, "status": {**usual["status"], "coordinator_port": 8775, "data_port": 9710,
                                   "home": "~/.slashcompute-classic"}}
    older = {**usual, "status": {k: v for k, v in usual["status"].items()
                                 if k not in ("coordinator_port", "data_port", "home")}}
    probe = ('[document.querySelector("#p-hint").textContent, document.querySelector("#url").placeholder,'
             ' keptWhere({kept_folder: "app", name: "Air"})].join(" | ")')
    phases = [{"routes": {"/api/overview": older}},
              {"routes": {"/api/overview": older}, "run": "showTab('pool')", "probe": probe},
              {"routes": {"/api/overview": classic}, "run": "poll()", "probe": probe}]
    (tmp_path / "phases.json").write_text(json.dumps(phases))
    out = subprocess.run(["node", "-e", DOM_HARNESS, str(APP_JS), str(tmp_path / "phases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    # a shell that sends no ports or folder: the usual ones are shown
    assert "TCP 8765 on this Mac and 9700 on each" in seen[1]["probe"]
    assert "192.168.1.10:8765" in seen[1]["probe"] and "(~/.slashcompute/models)" in seen[1]["probe"]
    assert "TCP 8775 on this Mac and 9710 on each" in seen[2]["probe"]
    assert "192.168.1.10:8775" in seen[2]["probe"]
    assert "(~/.slashcompute-classic/models)" in seen[2]["probe"]


# unicode-pool-name-disables-model-catalog-51ec: a pool reached under a name a header can't carry as it is (a CJK
# or emoji hostname) is named in X-Compute-Read-From and X-Compute-List-From percent-encoded, the same way by the
# shell and the page; every address a header could carry before goes byte for byte as before.


class _PoolUnderAnyName:
    """The launcher's HTTP client as one pool with LLM support, whatever address the shell dials: every request
    but /health is recorded (method, the URL dialled) and answered 200."""

    def __init__(self) -> None:
        self.got = []

    def answer(self, method, url, **_):
        import httpx
        if url.endswith("/health"):
            return httpx.Response(200, json={"ok": True, "inference_nodes": 0, "inference_transport": "direct"})
        self.got.append((method, url))
        return httpx.Response(200, json={"ok": True})

    def get(self, url, **kw):
        return self.answer("GET", url, **kw)

    def post(self, url, **kw):
        return self.answer("POST", url, **kw)

    def delete(self, url, **kw):
        return self.answer("DELETE", url, **kw)


def _shell_for_any_pool_name(tmp_path, pool: _PoolUnderAnyName, uploads: list):
    """A shell whose launcher dials ``pool`` and whose uploads land in ``uploads`` (the URL each was sent to)."""
    import httpx

    def stream(request):
        uploads.append(str(request.url))
        return httpx.Response(200, json={"name": "q.gguf", "layers": 4, "pushed": 1})

    launcher = Launcher(home=tmp_path, python="/opt/venv/bin/python", popen=lambda *a, **k: None, http=pool,
                        discover_fn=lambda timeout=5.0: None, lan_ip_fn=lambda: "192.168.1.20",
                        port_free_fn=lambda host, port: True)
    return create_shell(launcher, stream_client=httpx.AsyncClient(transport=httpx.MockTransport(stream))), launcher


def _header_bytes_on_the_wire(app, seen: list):
    """The shell with header values as the bytes on the wire, as a browser sends and reads them (one byte per
    character: Latin-1), where the test client carries only UTF-8 and ASCII. A test sends such a header as its
    UTF-8; each response's headers are kept in ``seen`` as bytes, and only the ASCII ones reach the client."""
    async def wire(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "headers": [(k, v.decode().encode("latin-1")) for k, v in scope["headers"]]}

        async def to_client(message):
            if message["type"] == "http.response.start":
                seen.append(dict(message["headers"]))
                message = {**message, "headers": [(k, v) for k, v in message["headers"] if v.isascii()]}
            await send(message)

        await app(scope, receive, to_client)
    return wire


# Pool addresses as a user types them: an IPv4 with no port, IPv6 literals (one with a zone), mixed case with the
# punctuation urllib's quote and encodeURIComponent treat differently, Latin-1 (its last character, and the first
# beyond it), CJK, both at once, and an emoji.
POOL_NAMES_TYPED = ["10.0.0.9", "[::1]:8775", "http://[fe80::1%25en0]:8765",
                    "Pool.Example.COM:9000/a b;c?d=e&f=g!*'()~%41#h", "café.local", "ÿĀ.local",
                    "池.local", "café-池.example", "😀.local"]
UNDER_CJK = "http://%E6%B1%A0.local:8765"   # http://池.local:8765 as the two headers carry it


def _every_pool_name_as_the_shell_says_it(c, launcher, seen) -> dict:
    """{coordinator_url: the X-Compute-Read-From bytes of a list read from it} for every POOL_NAMES_TYPED."""
    named = {}
    for typed in POOL_NAMES_TYPED:
        launcher.save_settings(LauncherSettings(mode="join", url=typed))
        address = c.get("/api/status").json()["coordinator_url"]
        assert c.get("/api/coord/inference/status").status_code == 200, typed
        named[address] = seen[-1].get(b"x-compute-read-from")
    return named


def test_the_shell_names_every_pool_in_a_header_and_takes_that_name_back(tmp_path):
    """Every address is named (X-Compute-Read-From), and a change that names it back (X-Compute-List-From) reaches
    that pool, and only while /compute still points there. An address a header could carry before is sent and
    taken byte for byte as before, so an older window still works with this shell; one beyond Latin-1 is
    percent-encoded as UTF-8, run by run, instead of being left out."""
    pool, uploads, seen = _PoolUnderAnyName(), [], []
    app, launcher = _shell_for_any_pool_name(tmp_path, pool, uploads)
    unload = "/api/coord/inference/models/unload"
    with TestClient(_header_bytes_on_the_wire(app, seen), base_url=SHELL) as c:
        named = _every_pool_name_as_the_shell_says_it(c, launcher, seen)
        as_before = {address: said for address, said in named.items() if max(map(ord, address)) <= 0xFF}
        assert len(as_before) == 5 and all(said == address.encode("latin-1") for address, said in as_before.items())
        assert {address: said for address, said in named.items() if address not in as_before} == {
            "http://ÿĀ.local:8765": b"http://\xff%C4%80.local:8765",
            "http://池.local:8765": UNDER_CJK.encode(),
            "http://café-池.example:8765": b"http://caf\xe9-%E6%B1%A0.example:8765",
            "http://😀.local:8765": b"http://%F0%9F%98%80.local:8765"}

        for typed, (address, said) in zip(POOL_NAMES_TYPED, named.items()):
            launcher.save_settings(LauncherSettings(mode="join", url=typed))
            r = c.post(unload, json={"model": "q.gguf"}, headers={"x-compute-list-from": said.decode("latin-1").encode()})
            assert r.status_code == 200 and pool.got[-1] == ("POST", f"{address}/inference/models/unload"), address
        reached = len(pool.got)
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.8"))   # /compute moved on
        for address, said in named.items():
            r = c.post(unload, json={"model": "q.gguf"}, headers={"x-compute-list-from": said.decode("latin-1").encode()})
            assert r.status_code == 409, address
        assert len(pool.got) == reached


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_names_every_pool_as_the_shell_does(tmp_path):
    """What the page compares a list's label with, and sends back with a change or an upload, is the shell's own
    name for the pool, character for character, for every address. Encoding twice changes nothing."""
    pool, uploads, seen = _PoolUnderAnyName(), [], []
    app, launcher = _shell_for_any_pool_name(tmp_path, pool, uploads)
    with TestClient(_header_bytes_on_the_wire(app, seen), base_url=SHELL) as c:
        named = _every_pool_name_as_the_shell_says_it(c, launcher, seen)
    addresses = list(named)
    page = f"{json.dumps(addresses)}.map(poolHeader)"
    once, twice = _dom_probes(tmp_path, [{"routes": {}}, {"routes": {}, "run": "0", "probe": page},
                                         {"routes": {}, "run": "0", "probe": f"{page}.map(poolHeader)"}])
    assert once == [said.decode("latin-1") for said in named.values()]
    assert twice == once


# A browser's fetch: a header value outside Latin-1 is a TypeError, as in every browser. Each change to a model
# is recorded with the pool it names (X-Compute-List-From).
BROWSER_FETCH = """
  globalThis.realFetch = globalThis.realFetch || fetch; globalThis.listed = [];
  fetch = (path, opts = {}) => {
    const bad = Object.values(opts.headers || {}).find((v) => /[^\\x00-\\xff]/.test(v));
    if (bad !== undefined) return Promise.reject(new TypeError(`Invalid header value: ${bad}`));
    if (path.includes("/inference/models/")) listed.push([path.split("/").pop(), (opts.headers || {})["x-compute-list-from"]]);
    return realFetch(path, opts);
  };
  globalThis.toasts = []; toast = (text, tone = "ok") => toasts.push([text, tone]); window.confirm = () => true;
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_pool_under_a_cjk_name_keeps_its_model_list_and_takes_the_changes_pressed_on_it(tmp_path):
    """The finding: the app joined 池.local. The shell names the pool its answers came from, percent-encoded, so
    the LLMs tab keeps the pool's list, labelled with it and open to changes. Unload, Stop serving and Remove each
    name that pool in a header the window can send, and the shell lets them through to it; once /compute points at
    another pool, the same changes are refused and that pool hears nothing."""
    pool, uploads = _PoolUnderAnyName(), []
    app, launcher = _shell_for_any_pool_name(tmp_path, pool, uploads)
    launcher.save_settings(LauncherSettings(mode="join", url="池.local"))
    press = {"unload": 'actions["llm-unload"]({ dataset: { model: "q.gguf" }, textContent: "Unload" })',
             "serving": 'actions["llm-serving"]({ dataset: { model: "q.gguf", on: "0" }, textContent: "Stop serving" })',
             "remove": 'actions["llm-remove"]({ dataset: { model: "q.gguf" }, textContent: "Remove" })'}
    with TestClient(app, base_url=SHELL) as c:
        said = c.get("/api/coord/inference/status").headers.get("x-compute-read-from")
        assert said == UNDER_CJK and c.get("/api/status").json()["coordinator_url"] == "http://池.local:8765"
        page = {**_llm_pool("pool-c", "池.local", "ccc"), "__headers__": {"x-compute-read-from": said}}
        shown, *pressed = _dom_probes(tmp_path, [
            {"routes": page},
            {"routes": page, "run": JOB_CARDS + 'showTab("llm")', "probe": f"[state.llm.netFor, state.llm.error, {CATALOG}]"},
            *({"routes": page, "run": BROWSER_FETCH + act, "probe": "[listed, toasts.filter(([, tone]) => tone === 'bad')]"}
              for act in press.values()),
        ])
        assert shown == [UNDER_CJK, "", [True, [[False, False, False]], "", False]]   # kept, labelled, unlocked
        assert pressed == [[[[change, UNDER_CJK]], []] for change in press]

        body = {"model": "q.gguf", "seen": {"pool": "pool-c", "sha256": "ccc", "status": "ready"}}
        for change in press:   # what the page sent, as the shell takes it
            r = c.post(f"/api/coord/inference/models/{change}", json=body, headers={"x-compute-list-from": UNDER_CJK})
            assert r.status_code == 200 and pool.got[-1] == ("POST", f"http://池.local:8765/inference/models/{change}")
        reached = len(pool.got)
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.9"))   # /compute moved on
        other = ("Nothing was changed: that list of models is from another pool, and /compute now points at a "
                 "different one. Look at the list again.")
        for change in press:
            r = c.post(f"/api/coord/inference/models/{change}", json=body, headers={"x-compute-list-from": UNDER_CJK})
            assert (r.status_code, r.json()) == (409, {"detail": other}), change
        assert len(pool.got) == reached


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_list_the_shell_names_no_pool_for_says_why_it_is_not_shown(tmp_path):
    """Should the shell ever answer without naming the pool (it names every pool it can reach now), the tab shows
    no list it could not label, and says why under Send instead of waiting in silence."""
    page = {k: v for k, v in _llm_pool("pool-c", "池.local", "ccc").items() if k != "__headers__"}
    [unnamed] = _dom_probes(tmp_path, [
        {"routes": page},
        {"routes": page, "run": JOB_CARDS + 'showTab("llm"); dropLlm(); loadLlm().then(renderLlm)',
         "probe": f"[state.llm.net, state.llm.error, {CATALOG}, (state.llm.why || {{}}).text]"},
    ])
    named_none = "/compute did not say which pool its list of models came from."
    assert unnamed == [None, named_none, [False, [], "", False], f"Can't reach the pool's LLM service: {named_none}"]


# An XMLHttpRequest as browsers have it: setRequestHeader takes a Latin-1 byte string and throws a TypeError for
# anything else. `refuse` names a step that throws regardless (a request this window can't start).
BROWSER_XHR = """
  globalThis.xhrs = []; globalThis.refuse = ""; globalThis.threw = "";
  XMLHttpRequest = function () {
    const x = { upload: {}, headers: {}, url: "", sent: false, status: 0, responseText: "",
      open(method, url) { if (refuse === "open") throw new TypeError("open refused"); x.url = url; },
      setRequestHeader(name, value) {
        if (refuse === "setRequestHeader" || /[^\\x00-\\xff]/.test(value)) {
          throw new TypeError("Failed to execute 'setRequestHeader' on 'XMLHttpRequest': String contains non ISO-8859-1 code point.");
        }
        x.headers[name] = value;
      },
      send(file) { if (refuse === "send") throw new TypeError("send refused"); x.sent = true; } };
    xhrs.push(x);
    return x;
  };
  globalThis.upload = (name) => { try { uploadModel({ name, size: 1024 }); } catch (e) { threw = String(e); } };
"""
UPLOADING = ('[state.llm.upload && state.llm.upload.name, xhrs.map((x) => [x.url, x.headers["x-compute-list-from"] ?? null, '
             'x.sent]), $("#l-upmsg").textContent, $("#l-upmsg").className, threw]')


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_an_upload_to_a_pool_under_a_cjk_name_goes_and_one_that_cannot_start_never_blocks_the_next(tmp_path):
    """Uploading to 池.local starts: the header naming the pool is one the window can send, and the shell takes the
    upload to that pool (and refuses it once /compute points elsewhere). When the window can't start a request at
    all, whatever the reason, the upload is not left marked as on its way: it says so, and the next one starts."""
    pool, uploads = _PoolUnderAnyName(), []
    app, launcher = _shell_for_any_pool_name(tmp_path, pool, uploads)
    launcher.save_settings(LauncherSettings(mode="join", url="池.local"))
    page = {**_llm_pool("pool-c", "池.local", "ccc"), "__headers__": {"x-compute-read-from": UNDER_CJK}}
    finish = ('xhrs[0].status = 200; xhrs[0].responseText = JSON.stringify({ name: "q.gguf", layers: 4, pushed: 1 }); '
              'xhrs[0].onload && xhrs[0].onload()')   # (an upload that never started has no onload)
    not_started = "Upload failed: this window could not start sending the file."
    started, finished, header_refused, after_header, open_refused, send_refused, after_send = _dom_probes(tmp_path, [
        {"routes": page},
        {"routes": page, "run": BROWSER_XHR + 'upload("q.gguf")', "probe": UPLOADING},
        {"routes": page, "run": finish, "probe": "[state.llm.upload, $('#l-upmsg').textContent]"},
        {"routes": page, "run": 'refuse = "setRequestHeader"; upload("r.gguf")', "probe": UPLOADING},
        {"routes": page, "run": 'refuse = ""; upload("r.gguf")', "probe": UPLOADING},
        {"routes": page, "run": 'xhrs.at(-1).onabort?.(); refuse = "open"; upload("s.gguf")', "probe": UPLOADING},
        {"routes": page, "run": 'refuse = "send"; upload("s.gguf")', "probe": UPLOADING},
        {"routes": page, "run": 'refuse = ""; upload("s.gguf")', "probe": UPLOADING},
    ])
    upload = "/api/models/upload?name="
    assert started[:2] == ["q.gguf", [[f"{upload}q.gguf", UNDER_CJK, True]]] and started[4] == ""
    assert finished[0] is None and finished[1].startswith("q.gguf: 4 layers, sent to 1 head.")
    for refused in (header_refused, open_refused, send_refused):
        assert refused[0] is None and refused[2:] == [not_started, "msg bad", ""]
    assert after_header[0] == "r.gguf" and after_header[1][-1] == [f"{upload}r.gguf", UNDER_CJK, True]
    assert after_send[0] == "s.gguf" and after_send[1][-1] == [f"{upload}s.gguf", UNDER_CJK, True]

    with TestClient(app, base_url=SHELL) as c:   # what the page sent, as the shell takes it
        r = c.post("/api/models/upload?name=q.gguf", content=b"GGUF", headers={"x-compute-list-from": started[1][0][1]})
        assert r.status_code == 200 and len(uploads) == 1
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.9"))
        r = c.post("/api/models/upload?name=q.gguf", content=b"GGUF", headers={"x-compute-list-from": started[1][0][1]})
        assert r.status_code == 409 and r.json()["detail"].startswith("Nothing was uploaded") and len(uploads) == 1
