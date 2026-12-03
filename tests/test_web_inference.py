"""Shell + launcher side of LLM inference: the LLMs view, streaming chat/upload passthrough, the inference node."""

import asyncio
import hashlib
import json
import os
import re
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from slashcompute.launcher.controller import Launcher, LauncherSettings
from slashcompute.web.server import _drop_upstream, create_shell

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
        health = self.health

        class R:
            status_code = 200
            content = json.dumps(health).encode()
            headers = {"content-type": "application/json"}

            def json(self_inner):
                return health
        return R()


def _launcher(tmp_path, health=None):
    spawned = []
    n = {"p": 6000}

    def popen(argv, **_):
        n["p"] += 1
        spawned.append(FakeProc(n["p"], argv))
        return spawned[-1]

    launcher = Launcher(home=tmp_path, python="/opt/venv/bin/python", popen=popen, http=FakeHTTP(health),
                        discover_fn=lambda timeout=5.0: None, lan_ip_fn=lambda: "192.168.1.20",
                        port_free_fn=lambda host, port: True)
    return launcher, spawned


CURRENT = {"ok": True, "inference_nodes": 0, "inference_transport": "direct"}
OUTDATED = {"ok": True, "nodes": 4, "jobs": 1}   # /health of a coordinator from before LLM inference


def _shell(tmp_path, handler, health=CURRENT):
    launcher, _ = _launcher(tmp_path, health)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return create_shell(launcher, stream_client=client)


# ------------------------------------------------------------ UI

def test_llm_view_is_served(tmp_path):
    with TestClient(_shell(tmp_path, lambda r: httpx.Response(404)), base_url=SHELL) as c:
        html = c.get("/").content
        assert b'data-tab="llm"' in html and b'id="view-llm"' in html and b'id="chat-form"' in html
        js = c.get("/static/app.js").content
        assert b"/api/chat" in js and b"/api/models/upload" in js and b'"inference_memory_gb"' in js
        assert b"GOOGLE" not in js


# ------------------------------------------------------------ streaming passthrough

def test_chat_streams_sse_through_with_session(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["cookie"] = request.headers.get("cookie")
        seen["authorization"] = request.headers.get("authorization")
        sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    app = _shell(tmp_path, handler)
    launcher = app.state.launcher
    launcher.save_settings(launcher.with_session(launcher.load_settings(), "tok"))   # signed in to this pool
    with TestClient(app, base_url=SHELL) as c:
        c.cookies.set("slashcompute_session", "stale-from-another-home")   # the shared WKWebView jar
        r = c.post("/api/chat", json={"model": "m.gguf", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.text.endswith("data: [DONE]\n\n")
    assert seen["url"] == "http://127.0.0.1:8765/v1/chat/completions"
    assert seen["body"]["stream"] is True
    # The stored session signs the chat in; the browser's cookie is never forwarded.
    assert seen["authorization"] == "Bearer tok" and seen["cookie"] is None


def test_chat_reads_the_settings_off_the_event_loop(tmp_path):
    """A Start holding the launcher's lock must not freeze the shell for a chat that is only reading
    the settings on its way to the coordinator."""
    app = _shell(tmp_path, lambda r: httpx.Response(200, content=b"data: [DONE]\n\n",
                                                    headers={"content-type": "text/event-stream"}))
    launcher = app.state.launcher
    real, inside = launcher.load_settings, threading.Event()

    def held_up():
        inside.set()
        time.sleep(0.4)
        return real()

    launcher.load_settings = held_up
    with TestClient(app, base_url=SHELL) as c:
        stuck = threading.Thread(target=lambda: c.post("/api/chat", json={"model": "m", "messages": []}))
        stuck.start()
        assert inside.wait(5)
        t0 = time.monotonic()
        assert c.get("/api/shell").status_code == 200
        quick = time.monotonic() - t0
        stuck.join()
    assert quick < 0.15, f"the shell froze for {quick:.2f}s while a handler waited on the launcher"


async def test_an_upstream_response_that_will_not_be_relayed_is_closed():
    """send_upstream lets go of a coordinator response that arrived just as the window left (or just
    as the cancel did): the response must still be closed, or its connection stays leased."""
    closed = []

    class Arrived:
        async def aclose(self):
            closed.append(True)

    loop = asyncio.get_running_loop()
    arrived = loop.create_future()
    arrived.set_result(Arrived())
    await _drop_upstream(arrived)
    assert closed == [True]
    failed = loop.create_future()
    failed.set_exception(httpx.ConnectError("refused"))
    await _drop_upstream(failed)                         # nothing to close, nothing raised
    pending = asyncio.ensure_future(asyncio.sleep(60))
    await _drop_upstream(pending)
    assert pending.cancelled()


class BreaksMidStream(httpx.AsyncByteStream):
    """A coordinator answer that dies after the first token (the coordinator restarted, a node died)."""

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        raise httpx.ReadError("connection lost")


def test_chat_turns_a_mid_stream_failure_into_an_error_event(tmp_path):
    def handler(request):
        return httpx.Response(200, stream=BreaksMidStream(), headers={"content-type": "text/event-stream"})

    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        r = c.post("/api/chat", json={"model": "m", "messages": []})
    assert r.status_code == 200
    events = [e for e in r.text.split("\n\n") if e]
    assert events[0] == 'data: {"choices":[{"delta":{"content":"hi"}}]}'
    assert "connection lost" in json.loads(events[1][len("data: "):])["error"]["message"]
    assert events[2] == "data: [DONE]"


async def test_chat_stops_waiting_for_the_pipeline_when_the_window_leaves(tmp_path):
    """Forming a pipeline can take minutes before the first byte. A window that gave up meanwhile
    (Stop, a closed tab) must not keep the coordinator request open until then."""
    import asyncio

    asked, cancelled = asyncio.Event(), []

    async def handler(request):
        asked.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return httpx.Response(200)

    app = _shell(tmp_path, handler)
    body = json.dumps({"model": "m", "messages": []}).encode()
    inbox = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if inbox:
            return inbox.pop(0)
        await asked.wait()                 # the window leaves once the coordinator has the request
        return {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/api/chat", "raw_path": b"/api/chat", "root_path": "", "query_string": b"",
             "headers": [(b"host", b"127.0.0.1:8766"), (b"content-type", b"application/json"),
                         (b"content-length", str(len(body)).encode())],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8766)}
    await asyncio.wait_for(app(scope, receive, send), 10)
    assert cancelled and sent[0]["status"] == 499


def test_multipart_forms_stream_through_the_proxy(tmp_path):
    """A job's dataset goes to the coordinator as it arrives, boundary and all, off the event loop."""
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["content_type"] = request.headers["content-type"]
        seen["body"] = await request.aread()
        return httpx.Response(200, json={"id": "job-1"})

    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        r = c.post("/api/coord/jobs/upload", files={"dataset": ("d.jsonl", b'{"text":"a"}\n')},
                   data={"model": "m", "steps": "3"})
    assert r.status_code == 200 and r.json() == {"id": "job-1"}
    assert seen["url"] == "http://127.0.0.1:8765/jobs/upload"
    assert seen["content_type"].startswith("multipart/form-data; boundary=")
    assert b'name="dataset"; filename="d.jsonl"' in seen["body"] and b'{"text":"a"}' in seen["body"]
    assert b'name="steps"' in seen["body"]


def test_chat_errors_keep_their_status(tmp_path):
    def handler(request):
        return httpx.Response(503, json={"error": {"message": "no eligible head node has m.gguf on disk"}})

    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        r = c.post("/api/chat", json={"model": "m.gguf", "messages": []})
    assert r.status_code == 503 and "no eligible head" in r.json()["error"]["message"]


def test_chat_without_a_coordinator_is_502(tmp_path):
    def handler(request):
        raise httpx.ConnectError("refused")

    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        assert c.post("/api/chat", json={"model": "m", "messages": []}).status_code == 502


def test_chat_rejects_bodies_that_are_not_a_json_object(tmp_path):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200)

    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        for raw in (b"notjson", b"[1,2]", b'"hi"', b"", b"\xff"):
            r = c.post("/api/chat", content=raw, headers={"content-type": "application/json"})
            assert r.status_code == 400, (raw, r.text)
            assert "JSON" in r.json()["detail"]
    assert sent == []


def test_upload_streams_the_file_to_the_coordinator(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read()
        return httpx.Response(200, json={"name": "m.gguf", "size": len(seen["body"])})

    data = os.urandom(300_000)
    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        r = c.post("/api/models/upload", content=data, headers={"x-filename": "m.gguf"})
        assert r.status_code == 200 and r.json()["size"] == len(data)
        assert seen["url"] == "http://127.0.0.1:8765/inference/models/upload?name=m.gguf"
        assert seen["body"] == data
        # The window sends the name as a query parameter (headers mangle non-ASCII); it wins.
        r = c.post("/api/models/upload?name=Qwen2.5-7B.gguf", content=data, headers={"x-filename": "old.gguf"})
        assert r.status_code == 200
        assert httpx.URL(seen["url"]).params["name"] == "Qwen2.5-7B.gguf"


class ToPool:
    """The launcher's HTTP client, wired to one coordinator app whatever address the shell dials (the
    TestClient takes no timeout)."""

    def __init__(self, client) -> None:
        self.client = client

    def get(self, url, timeout=None, **kw):
        return self.client.get(url, **kw)

    def post(self, url, timeout=None, **kw):
        return self.client.post(url, **kw)

    def delete(self, url, timeout=None, **kw):
        return self.client.delete(url, **kw)


def test_a_remove_from_another_pools_list_is_refused_through_the_shell(tmp_path):
    """The finding end to end: the shell now points at pool B, which has a model of the same name (the
    same bytes, even) as pool A's list showed. A Remove confirmed on A's list goes through the shell's
    proxy to B: B refuses it and the window gets the reason; B's model and uploaded copy stay. A Remove
    confirmed on B's own list removes it."""
    from slashcompute.inference.config import InferenceSettings
    from slashcompute.inference.coordinator import db, registry
    from slashcompute.inference.coordinator.layers import synthetic_layout
    from slashcompute.inference.coordinator.service import create_inference_app

    folder = tmp_path / "b-models"
    pool_b = create_inference_app(InferenceSettings(DB_PATH=":memory:", MODELS_DIR=str(folder), BACKGROUND_TASKS=False))
    data = b"GGUF the same bytes on both pools"
    sha = hashlib.sha256(data).hexdigest()
    with TestClient(pool_b) as b:
        conn = pool_b.state.inference.conn
        (folder / "q.gguf").write_bytes(data)
        conn.execute("INSERT INTO model_files (name, size, sha256, uploaded_at) VALUES (?,?,?,?)",
                     ("q.gguf", len(data), sha, time.time()))
        layout = synthetic_layout("q.gguf", n_layers=4, total_bytes=4 << 20, head_bytes=1 << 20)
        registry.store_layout(conn, "q.gguf", layout, "upload", size_bytes=len(data), sha256=sha)
        launcher = Launcher(home=tmp_path / "home", python="/opt/venv/bin/python", popen=lambda *a, **k: None,
                            http=ToPool(b), discover_fn=lambda timeout=5.0: None, lan_ip_fn=lambda: "192.168.1.20",
                            port_free_fn=lambda host, port: True)
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.9"))
        from_a = {"pool": db.pool_id(db.connect(":memory:")), "sha256": sha, "status": "ready"}
        with TestClient(create_shell(launcher), base_url=SHELL) as c:
            r = c.post("/api/coord/inference/models/remove", json={"model": "q.gguf", "seen": from_a, "trash": True})
            assert r.status_code == 409
            assert r.json()["detail"].startswith("Nothing was changed: that list of models is from another pool")
            assert (folder / "q.gguf").read_bytes() == data
            listed = c.get("/api/coord/inference/status").json()
            [q] = listed["models"]
            assert (q["status"], q["sha256"], q["uploaded"]) == ("ready", sha, True)
            here = {"pool": listed["pool_id"], "sha256": q["sha256"], "status": q["status"]}
            r = c.post("/api/coord/inference/models/remove", json={"model": "q.gguf", "seen": here, "trash": True})
            assert r.status_code == 200 and r.json()["uploaded"] is True
            assert not (folder / "q.gguf").exists()


class OlderPool:
    """A coordinator from before pools said who they are: it ignores ``seen`` and does whatever it is
    asked (a Remove deletes). Every request that reaches it is recorded."""

    def __init__(self) -> None:
        self.got = []

    def answer(self, method: str, url: str, **kw):
        self.got.append((method, url.split("8765", 1)[-1], {k.lower() for k in (kw.get("headers") or {})}))
        return httpx.Response(200, json=CURRENT if url.endswith("/health") else {"ok": True})

    def get(self, url, **kw):
        return self.answer("GET", url, **kw)

    def post(self, url, **kw):
        return self.answer("POST", url, **kw)

    def delete(self, url, **kw):
        return self.answer("DELETE", url, **kw)


def test_a_change_pressed_on_another_pools_list_never_leaves_the_shell(tmp_path):
    """The page's status is up to a poll old: the shell may already point at another pool, and an older
    one ignores what a change names and deletes by name. A change that says which pool its list came from
    (X-Compute-List-From, the address the page was given) goes there or nowhere: the shell refuses it with
    the pool's own words and the pool hears nothing. The address the shell points at now passes, and so
    does a request that names no list (a script). An empty address matches nothing. Uploads too."""
    older = OlderPool()
    uploads = []

    def stream(request):
        uploads.append(str(request.url))
        return httpx.Response(200, json={"name": "q.gguf", "size": 4})

    launcher = Launcher(home=tmp_path, python="/opt/venv/bin/python", popen=lambda *a, **k: None, http=older,
                        discover_fn=lambda timeout=5.0: None, lan_ip_fn=lambda: "192.168.1.20",
                        port_free_fn=lambda host, port: True)
    launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.9"))
    shell = create_shell(launcher, stream_client=httpx.AsyncClient(transport=httpx.MockTransport(stream)))
    changes = [("/models/remove", {"model": "q.gguf", "seen": {"pool": "pool-a"}, "trash": True}),
               ("/models/serving", {"model": "q.gguf", "on": False, "seen": {"pool": "pool-a"}}),
               ("/models/unload", {"model": "q.gguf", "seen": {"pool": "pool-a"}})]
    other = ("Nothing was changed: that list of models is from another pool, and /compute now points at a "
             "different one. Look at the list again.")
    with TestClient(shell, base_url=SHELL) as c:
        def send(path, body, listed):
            headers = {} if listed is None else {"X-Compute-List-From": listed}
            return c.post(f"/api/coord/inference{path}", json=body, headers=headers)

        for listed in ("http://10.0.0.8:8765", "", "10.0.0.9"):
            for path, body in changes:
                r = send(path, body, listed)
                assert (r.status_code, r.json()) == (409, {"detail": other}), (listed, path)
        up = c.post("/api/models/upload?name=q.gguf", content=b"GGUF",
                    headers={"X-Compute-List-From": "http://10.0.0.8:8765"})
        assert up.status_code == 409 and up.json()["detail"].startswith("Nothing was uploaded")
        assert older.got == [] and uploads == []                      # nothing reached a pool

        for listed in ("http://10.0.0.9:8765", None):                  # the pool it points at; a script
            for path, body in changes:
                assert send(path, body, listed).status_code == 200
        assert [(m, p) for m, p, _ in older.got] == [("POST", f"/inference{p}") for p, _ in changes] * 2
        assert not any("x-compute-list-from" in h for _, _, h in older.got)   # not sent on
        up = c.post("/api/models/upload?name=q.gguf", content=b"GGUF",
                    headers={"X-Compute-List-From": "http://10.0.0.9:8765"})
        assert up.status_code == 200 and len(uploads) == 1

    # Hosting: the page was given this Mac's LAN address, while the shell dials loopback.
    launcher.save_settings(LauncherSettings(mode="host"))
    older.got.clear()
    with TestClient(create_shell(launcher), base_url=SHELL) as c:
        r = c.post("/api/coord/inference/models/unload", json={"model": "q.gguf"},
                   headers={"X-Compute-List-From": "http://192.168.1.20:8765"})
        assert r.status_code == 200 and older.got[0][:2] == ("POST", "/inference/models/unload")
        r = c.post("/api/coord/inference/models/unload", json={"model": "q.gguf"},
                   headers={"X-Compute-List-From": "http://10.0.0.9:8765"})
        assert r.status_code == 409 and len(older.got) == 1


def test_every_answer_the_shell_relays_says_which_pool_it_read_it_from(tmp_path):
    """The window labels a list with the pool it came from. Its own status can be a poll old, so the label
    comes from the shell: each relayed answer names the address it was read from (X-Compute-Read-From),
    as the window knows that pool (this Mac's LAN address when hosting, never the loopback the shell
    dials), from the settings that request was sent with. A refusal read nothing and names nothing; an
    address a header can't carry as it is (a CJK hostname) is named percent-encoded, not left out."""
    class Dialled(OlderPool):
        def answer(self, method, url, **kw):
            self.dialled = url
            return super().answer(method, url, **kw)

    pool = Dialled()
    launcher = Launcher(home=tmp_path, python="/opt/venv/bin/python", popen=lambda *a, **k: None, http=pool,
                        discover_fn=lambda timeout=5.0: None, lan_ip_fn=lambda: "192.168.1.20",
                        port_free_fn=lambda host, port: True)
    read_from = "x-compute-read-from"
    with TestClient(create_shell(launcher), base_url=SHELL) as c:
        def read(path="/api/coord/inference/status"):
            r = c.get(path)
            return r.status_code, r.headers.get(read_from), pool.dialled

        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.9"))
        assert read() == (200, "http://10.0.0.9:8765", "http://10.0.0.9:8765/inference/status")
        assert read("/api/coord/v1/models")[1] == "http://10.0.0.9:8765"
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.8"))     # moved between two reads
        assert read() == (200, "http://10.0.0.8:8765", "http://10.0.0.8:8765/inference/status")
        launcher.save_settings(LauncherSettings(mode="host"))
        assert read() == (200, "http://192.168.1.20:8765", "http://127.0.0.1:8765/inference/status")
        r = c.post("/api/coord/inference/models/unload", json={"model": "q.gguf"},
                   headers={"X-Compute-List-From": "http://10.0.0.8:8765"})
        assert r.status_code == 409 and read_from not in r.headers
        launcher.save_settings(LauncherSettings(mode="join", url="池.local"))
        assert read()[:2] == (200, "http://%E6%B1%A0.local:8765")


def test_upload_too_big_for_any_pool_is_refused_with_a_reason(tmp_path):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json={})

    with TestClient(_shell(tmp_path, handler), base_url=SHELL) as c:
        r = c.post("/api/models/upload?name=huge.gguf", content=b"GGUF",
                   headers={"content-length": str((64 << 30) + 1)})
    assert r.status_code == 413 and "huge.gguf" in r.json()["detail"] and "64 GiB" in r.json()["detail"]
    assert sent == []


def test_outdated_coordinator_is_explained_before_anything_is_sent(tmp_path):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(404, json={"detail": "Not Found"})

    with TestClient(_shell(tmp_path, handler, OUTDATED), base_url=SHELL) as c:
        up = c.post("/api/models/upload", content=b"GGUF" + bytes(1000), headers={"x-filename": "m.gguf"})
        chat = c.post("/api/chat", json={"model": "m", "messages": []})
        status = c.get("/api/status").json()
    assert up.status_code == chat.status_code == 409
    assert "older /compute" in up.json()["detail"] and "older /compute" in chat.json()["detail"]
    assert seen == []                                   # the GGUF never left this Mac
    assert status["inference_supported"] is False


def test_inference_support_follows_coordinator_health(tmp_path):
    for health, expected in ((CURRENT, True), (OUTDATED, False), (None, None)):
        launcher, _ = _launcher(tmp_path, health)
        launcher.save_settings(LauncherSettings(mode="join", url="10.0.0.5"))
        assert launcher.snapshot().inference_supported is expected


# ------------------------------------------------------------ launcher

def test_new_settings_round_trip_and_clamp(tmp_path):
    launcher, _ = _launcher(tmp_path)
    launcher.save_settings(LauncherSettings(inference=True, training=False, inference_memory_gb=24,
                                            inference_head=False, models_dir="/Volumes/m", transport="relay"))
    s = launcher.load_settings()
    assert (s.inference, s.training, s.inference_memory_gb, s.inference_head, s.models_dir, s.transport) == \
        (True, False, 24, False, "/Volumes/m", "relay")
    bad = LauncherSettings(transport="carrier-pigeon", inference_memory_gb="lots").clamp()
    assert bad.transport == "direct" and bad.inference_memory_gb == 0


def test_inference_argv(tmp_path):
    launcher, _ = _launcher(tmp_path)
    argv = launcher.inference_argv("http://127.0.0.1:8765", LauncherSettings(
        inference_memory_gb=12, inference_head=False, session_token="tok", session_url="http://127.0.0.1:8765"))
    assert argv[:4] == ["/opt/venv/bin/python", "-m", "slashcompute.inference.node", "start"]
    assert argv[argv.index("--url") + 1] == "http://127.0.0.1:8765"
    assert argv[argv.index("--memory-gb") + 1] == "12"
    assert "--no-head" in argv and "--session-token" not in argv   # the session goes through the environment
    # a model removed from a LAN pool may go to this Mac's Trash; a public pool's coordinator is a stranger's
    for mode, trash in (("host", True), ("join", True), ("public", False)):
        argv = launcher.inference_argv("http://127.0.0.1:8765", LauncherSettings(mode=mode))
        assert ("--trash-removed" in argv) is trash and "--keep-removed" not in argv
    assert launcher.coordinator_argv("relay")[-2:] == ["--inference-transport", "relay"]
    assert "--inference-transport" not in launcher.coordinator_argv()


def test_host_with_inference_spawns_the_node_and_relay_coordinator(tmp_path):
    launcher, spawned = _launcher(tmp_path)
    launcher.poll_health = lambda url: {"ok": True, "inference_transport": "relay"} if spawned else None
    launcher.start(LauncherSettings(mode="host", contribute=True, inference=True, transport="relay"))
    mods = [p.argv[2] for p in spawned]
    assert mods == ["slashcompute.coordinator.main", "slashcompute.agent.main", "slashcompute.inference.node"]
    assert spawned[0].argv[-2:] == ["--inference-transport", "relay"]
    assert "127.0.0.1" in spawned[2].argv[spawned[2].argv.index("--url") + 1]


def test_training_off_lends_only_to_inference(tmp_path):
    launcher, spawned = _launcher(tmp_path)
    launcher.poll_health = lambda url: {"ok": True} if spawned else None
    launcher.start(LauncherSettings(mode="host", contribute=True, training=False, inference=True))
    assert [p.argv[2] for p in spawned] == ["slashcompute.coordinator.main", "slashcompute.inference.node"]


def test_changed_inference_settings_restart_the_node(tmp_path, monkeypatch):
    launcher, spawned = _launcher(tmp_path, {"ok": True})
    running = {"pid": None}
    monkeypatch.setattr(launcher, "read_inference_pid", lambda: running["pid"])
    stopped = []
    monkeypatch.setattr(launcher, "_stop_inference", lambda wait=0.0: (stopped.append(1), running.update(pid=None)))
    launcher.start(LauncherSettings(mode="join", url="10.0.0.9", training=False, inference=True))
    running["pid"] = spawned[-1].pid
    launcher.start(LauncherSettings(mode="join", url="10.0.0.9", training=False, inference=True))
    assert len(spawned) == 1                                    # same settings: keep running
    launcher.start(LauncherSettings(mode="join", url="10.0.0.9", training=False, inference=True,
                                    inference_memory_gb=8))
    assert len(spawned) == 2 and stopped                        # new memory: drained and rejoined
    assert spawned[-1].argv[spawned[-1].argv.index("--memory-gb") + 1] == "8"


def test_transport_change_restarts_our_coordinator(tmp_path, monkeypatch):
    launcher, spawned = _launcher(tmp_path, {"ok": True, "inference_transport": "direct"})
    monkeypatch.setattr(launcher, "read_coordinator_pid", lambda: 4242)   # we started it
    killed = []
    monkeypatch.setattr("slashcompute.launcher.controller.os.kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr("slashcompute.launcher.controller.process_alive", lambda pid: False)
    monkeypatch.setattr(launcher, "wait_health", lambda url, timeout=8.0: True)
    launcher.start(LauncherSettings(mode="host", contribute=False, transport="relay"))
    assert killed and killed[0][0] == 4242
    assert spawned[0].argv[-2:] == ["--inference-transport", "relay"]


# ------------------------------------------------------------ Start serving touches only the LLM node


def _serving_launcher(tmp_path, monkeypatch, health=CURRENT):
    launcher, spawned = _launcher(tmp_path, health)
    monkeypatch.setattr(launcher, "_ensure_coordinator", lambda s, url: None)
    return launcher, spawned


def test_start_serving_never_restarts_the_training_agent(tmp_path, monkeypatch):
    """Start serving used to resend every setting through start(): a training setting saved since
    the agent started (here its memory) restarted the agent, which can't stop while it downloads
    a model, so the click failed with "Training agent is still stopping"."""
    launcher, spawned = _serving_launcher(tmp_path, monkeypatch)
    monkeypatch.setattr(launcher, "_await_node", lambda proc, timeout=8.0: None)
    monkeypatch.setattr(launcher, "_agent_running", lambda: True)
    monkeypatch.setattr(launcher, "_ensure_agent", lambda *a: pytest.fail("touched the training agent"))
    monkeypatch.setattr("slashcompute.launcher.controller.request_stop",
                        lambda paths: pytest.fail("stopped the training agent"))
    launcher.save_settings(LauncherSettings(mode="host", contribute=False, training=True, memory_gb=8))
    launcher.set_inference(True, inference_memory_gb=9, memory_gb=2, training=False)  # the last two ignored
    [node] = spawned
    assert node.argv[2] == "slashcompute.inference.node"
    assert node.argv[node.argv.index("--memory-gb") + 1] == "9"
    assert "127.0.0.1" in node.argv[node.argv.index("--url") + 1]
    s = launcher.load_settings()
    assert (s.inference, s.contribute, s.training, s.memory_gb, s.inference_memory_gb) == (True, True, True, 8, 9)
    assert launcher.inference_pid_path.read_text().strip() == str(node.pid)   # recorded at spawn


def test_second_start_serving_click_does_not_start_a_second_node(tmp_path, monkeypatch):
    launcher, spawned = _serving_launcher(tmp_path, monkeypatch)
    monkeypatch.setattr(launcher, "_await_node", lambda proc, timeout=8.0: None)
    monkeypatch.setattr("slashcompute.launcher.controller.process_alive", lambda pid: pid == 6001)
    launcher.set_inference(True)
    launcher.set_inference(True)            # before the node itself got to write its pid
    assert len(spawned) == 1


def test_node_that_exits_on_start_says_why(tmp_path, monkeypatch):
    launcher, _ = _serving_launcher(tmp_path, monkeypatch)
    monkeypatch.setattr("slashcompute.launcher.controller.process_alive", lambda pid: False)
    log = launcher.log_dir / "inference.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("an older run's noise\n")

    def popen(argv, stdout=None, **_):
        stdout.write(b"llama.cpp RPC server not found (/x/rpc-server): run scripts/build_llama.sh\n")
        stdout.flush()
        return SimpleNamespace(pid=7001, argv=argv, poll=lambda: 1)

    launcher._popen = popen
    snap = launcher.set_inference(True)
    assert not snap.inference_running
    assert "exited with code 1" in snap.last_error and "RPC server not found" in snap.last_error
    assert "older run" not in snap.last_error


def test_node_that_cannot_join_says_why(tmp_path, monkeypatch):
    launcher, spawned = _serving_launcher(tmp_path, monkeypatch)
    status = tmp_path / "inference" / "status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({"pid": 6001, "reason": "unsupported",
                                  "last_error": "the coordinator has no LLM inference"}))
    snap = launcher.set_inference(True)
    assert len(spawned) == 1 and "no LLM inference" in snap.last_error


def test_stop_serving_stops_only_the_node(tmp_path, monkeypatch):
    launcher, _ = _serving_launcher(tmp_path, monkeypatch)
    stopped = []
    monkeypatch.setattr(launcher, "_stop_inference", lambda wait=0.0: stopped.append(1))
    monkeypatch.setattr("slashcompute.launcher.controller.request_stop",
                        lambda paths: pytest.fail("stopped the training agent"))
    launcher.save_settings(LauncherSettings(inference=True))
    launcher.set_inference(False)
    assert stopped and launcher.load_settings().inference is False


def test_start_serving_route_passes_only_llm_settings(tmp_path, monkeypatch):
    launcher, _ = _launcher(tmp_path, CURRENT)
    calls = []
    monkeypatch.setattr(launcher, "set_inference",
                        lambda on, **changes: (calls.append((on, changes)), launcher.snapshot())[1])
    app = create_shell(launcher, stream_client=httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(404))))
    with TestClient(app, base_url=SHELL) as c:
        r = c.post("/api/inference", json={"on": True, "inference_memory_gb": 9, "memory_gb": 2,
                                           "training": False})
    assert r.status_code == 200 and calls == [(True, {"inference_memory_gb": 9})]


def test_static_assets_are_versioned_and_revalidated(tmp_path):
    """The app window kept running an old app.js after an update, so UI fixes never showed."""
    with TestClient(_shell(tmp_path, lambda r: httpx.Response(404)), base_url=SHELL) as c:
        page = c.get("/")
        assert page.headers["cache-control"] == "no-cache"
        v = re.search(r'/static/app\.js\?v=([0-9a-f]{12})"', page.text).group(1)
        assert f'/static/app.css?v={v}"' in page.text
        js = c.get(f"/static/app.js?v={v}")
        assert js.status_code == 200 and js.headers["cache-control"] == "no-cache"
        assert b'"/api/inference"' in js.content and b'id="l-why"' in page.content
