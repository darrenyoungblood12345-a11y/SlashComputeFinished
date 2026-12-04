import asyncio
from pathlib import Path

import pytest

from slashcompute.agent.paths import resolve_data_host
from slashcompute.agent.throttle import sleep_s
from slashcompute.transport import Frame, LinkServer, TcpLink


def test_sleep_s_duty_cycle():
    assert sleep_s(2.0, 100) == 0.0
    assert sleep_s(2.0, 50) == pytest.approx(2.0)
    assert sleep_s(1.0, 25) == pytest.approx(3.0)
    assert sleep_s(1.0, 0) == 3600.0


def test_resolve_data_host_localhost():
    assert resolve_data_host(True) == "127.0.0.1"
    assert resolve_data_host(False) != ""


def test_benchmark_profile_shape():
    from slashcompute.agent.benchmark import benchmark
    from slashcompute.common.protocol import DeviceProfile

    d = benchmark(max_memory_bytes=512 * 1024 * 1024)
    assert isinstance(d, DeviceProfile)
    assert d.memory_contrib_bytes <= 512 * 1024 * 1024
    assert d.matmul_tflops > 0 and d.mem_bandwidth_gbps > 0
    assert d.chip


async def test_hello_reject_does_not_leak_expect():
    server = await LinkServer("127.0.0.1", 0, {"job_id": "secret", "epoch": 9}).start()
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
    link = TcpLink(reader, writer)
    await link.send(Frame("hello", {"job_id": "nope", "epoch": 0}))
    ack = await link.recv(5)
    assert ack.kind == "hello_reject"
    assert "expect" not in ack.meta and "secret" not in str(ack.meta)
    assert "job_id" in ack.meta["reason"]               # says what's wrong, not the value
    await link.close()
    await server.close()


def test_agent_options_localhost_host(tmp_path):
    from slashcompute.agent.daemon import AgentOptions

    opt = AgentOptions(url="http://127.0.0.1:8765", home=tmp_path, localhost=True)
    assert opt.data_host == "127.0.0.1"
    assert opt.node_id == AgentOptions(url="http://127.0.0.1:8765", home=tmp_path).node_id


def test_claim_data_port_skips_a_busy_port():
    import socket

    from slashcompute.agent.paths import claim_data_port

    busy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    busy.bind(("127.0.0.1", 0))
    port = busy.getsockname()[1]
    try:
        claimed = claim_data_port(port, host="127.0.0.1")
        assert claimed != port
        assert 1024 <= claimed <= 65535
    finally:
        busy.close()


# ------------------------------------------------------------ coordinator outages


def _fake_profile(_max_bytes=None):
    from slashcompute.common.protocol import DeviceProfile

    return DeviceProfile(chip="fake", memory_total_bytes=16 << 30, memory_available_bytes=8 << 30,
                         working_set_bytes=12 << 30, memory_contrib_bytes=8 << 30, matmul_tflops=1.0,
                         mem_bandwidth_gbps=100.0)


async def _fake_coordinator(on_register):
    """A /ws/agent endpoint that calls ``on_register(ws, n)`` for the n-th registration."""
    import websockets

    count = {"n": 0}

    async def handler(ws):
        await ws.recv()                                    # Register
        count["n"] += 1
        await on_register(ws, count["n"])

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}", count


async def test_agent_reconnects_after_the_coordinator_restarts(tmp_path, monkeypatch):
    """A coordinator restart (close 1012) used to end the agent with a traceback; it must rejoin."""
    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import Welcome, dump

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)
    rejoined = asyncio.Event()

    async def on_register(ws, n):
        await ws.send(dump(Welcome(node_id="x", heartbeat_interval_s=30)))
        if n == 1:
            await ws.close(code=1012, reason="service restart")
            return
        rejoined.set()
        await ws.wait_closed()

    server, url, count = await _fake_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True))
    running = asyncio.create_task(daemon.run())
    try:
        await asyncio.wait_for(rejoined.wait(), 10)
        assert count["n"] == 2 and not running.done()
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 5)
        server.close()
    assert daemon.status == "stopped"


async def test_agent_stops_when_the_coordinator_refuses_it(tmp_path, monkeypatch):
    from slashcompute.agent.daemon import AgentOptions, Daemon

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)

    async def on_register(ws, n):
        await ws.close(code=4003, reason="banned")

    server, url, count = await _fake_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True))
    try:
        with pytest.raises(SystemExit, match="banned"):
            await asyncio.wait_for(daemon.run(), 10)
    finally:
        server.close()
    assert count["n"] == 1                                 # no retry loop against a refusal


async def test_agent_survives_a_message_handler_raising_an_http_error(tmp_path, monkeypatch):
    """A blob upload/download failing (httpx error, not OSError) used to kill the daemon
    outright; it must not even cost the session (a reconnect would drop a running stage)."""
    import httpx

    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import Drain, Welcome, dump

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)
    handled = []
    second = asyncio.Event()

    async def on_register(ws, n):
        await ws.send(dump(Welcome(node_id="x", heartbeat_interval_s=30)))
        await ws.send(dump(Drain(job_id="j", epoch=1)))
        await ws.send(dump(Drain(job_id="j", epoch=2)))
        await ws.wait_closed()

    async def boom(msg):
        handled.append(msg.epoch)
        if msg.epoch == 1:
            raise httpx.ConnectError("coordinator blob store unreachable")
        second.set()

    server, url, count = await _fake_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True))
    monkeypatch.setattr(daemon, "_handle", boom)
    running = asyncio.create_task(daemon.run())
    try:
        await asyncio.wait_for(second.wait(), 10)
        assert handled == [1, 2] and count["n"] == 1 and not running.done()
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 5)
        server.close()


# ------------------------------------------------------------ verification


class _HeldBundle:
    def save_bundle(self, step, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"bundle")
        return True


def _assignment(job_id="j", epoch=1, stage_idx=0):
    from slashcompute.common.protocol import LoraFinetuneSpec, StageAssignment

    return StageAssignment(
        job_id=job_id, epoch=epoch, stage_idx=stage_idx, num_stages=1, layer_start=0, layer_end=8,
        num_layers=8, spec=LoraFinetuneSpec(dataset_path="dataset.jsonl", steps=2),
        checkpoint_every=25, verify_ring_size=8,
    )


def _held_stage(job_id="j", epoch=1):
    from slashcompute.agent.daemon import _Stage

    return _Stage(_assignment(job_id, epoch), session=_HeldBundle())


def _verify_daemon(tmp_path):
    from slashcompute.agent.daemon import AgentOptions, Daemon

    daemon = Daemon(AgentOptions(url="http://127.0.0.1:9930", home=tmp_path, localhost=True))
    sent = []

    async def send(msg):
        sent.append(msg)

    daemon.send = send
    return daemon, sent


@pytest.mark.parametrize("status", [None, 413])
async def test_failed_bundle_upload_is_reported_not_raised(tmp_path, monkeypatch, status):
    """The stage must answer VerifyFetch with an error instead of crashing on a failed upload.
    A coordinator it cannot reach is tried again first (this one is older and does not say how
    long it waits: the fixed schedule), and the answer says the bundle is still here; an answer
    from the coordinator (413) is final."""
    import httpx

    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.common.protocol import VerifyBundleReady, VerifyFetch

    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_RETRY_DELAYS_S", (0.01, 0.01, 0.01, 0.01))
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    calls = []

    def put_bytes(path, data, params=None, timeout=None):
        calls.append(path)
        req = httpx.Request("POST", "http://127.0.0.1:9931" + path)
        if status is None:
            raise httpx.ConnectError("connection refused", request=req)
        httpx.Response(status, request=req).raise_for_status()

    daemon.opt.http.put_bytes = put_bytes
    await daemon._on_fetch(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3))
    await _until(lambda: sent)
    [reply] = sent
    assert isinstance(reply, VerifyBundleReady) and reply.verify_id == "v1"
    assert reply.path is None and "upload failed" in reply.error
    if status is None:
        assert len(calls) == 5 and reply.error_kind == "unreachable"
    else:
        assert len(calls) == 1 and reply.error_kind is None
    assert daemon._uploads == 0


async def test_a_bundle_upload_that_cannot_reach_the_coordinator_is_tried_again(tmp_path, monkeypatch):
    """One failed upload used to be reported at once, and the coordinator took the step as kept
    back: everything the Mac had earned in the epoch so far was lost to a network blip."""
    import httpx

    from slashcompute.agent import daemon as daemon_mod

    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_RETRY_DELAYS_S", (0.01, 0.01, 0.01, 0.01))
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    calls = []

    def put_bytes(path, data, params=None, timeout=None):
        calls.append(data)
        if len(calls) < 3:
            raise httpx.ConnectError("connection refused",
                                     request=httpx.Request("POST", "http://c" + path))

    daemon.opt.http.put_bytes = put_bytes
    await daemon._handle(_fetch("v1"))
    await _until(lambda: _bundle_replies(sent))
    reply = _bundle_replies(sent)["v1"]
    assert calls == [b"bundle"] * 3                          # two blips, then through
    assert reply.error is None and reply.error_kind is None and reply.path


async def test_uploading_a_bundle_does_not_hold_up_the_message_loop(tmp_path):
    """An in-process stage's bundle was uploaded inside the message loop: with retries, a
    coordinator out of reach would have kept a CancelStage behind it unread for half a minute."""
    import threading

    from slashcompute.agent.daemon import _Stage
    from slashcompute.common.protocol import CancelStage, StageFinished

    daemon, sent = _verify_daemon(tmp_path)
    stage = daemon._stage = _Stage(_assignment(), session=_FakeSession())
    gate = threading.Event()
    daemon.opt.http.put_bytes = lambda path, data, params=None, timeout=None: gate.wait(10)
    try:
        await asyncio.wait_for(daemon._handle(_fetch("v1")), 5)
        await asyncio.wait_for(daemon._handle(CancelStage(job_id="j", epoch=1)), 5)
        assert stage.session.cancelled
        assert [m.reason for m in sent if isinstance(m, StageFinished)] == ["cancelled"]
        assert not _bundle_replies(sent) and daemon._uploads == 1   # still uploading
    finally:
        gate.set()
    await _until(lambda: _bundle_replies(sent))
    assert _bundle_replies(sent)["v1"].error is None and daemon._uploads == 0


async def test_a_bundle_upload_stops_trying_when_the_agent_stops(tmp_path, monkeypatch):
    """Stop waits a little for sampled steps to be uploaded, then the retries end with it."""
    import httpx

    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.agent.daemon import _Stage

    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_RETRY_DELAYS_S", (30.0, 30.0, 30.0, 30.0))
    monkeypatch.setattr(daemon_mod, "LEAVE_FLUSH_S", 0.2)
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _Stage(_assignment(), session=_FakeSession())
    calls = []

    def put_bytes(path, data, params=None, timeout=None):
        calls.append(path)
        raise httpx.ConnectError("connection refused",
                                 request=httpx.Request("POST", "http://c" + path))

    daemon.opt.http.put_bytes = put_bytes
    await daemon._handle(_fetch("v1"))
    await _until(lambda: calls)                              # failed once, waiting to try again
    await asyncio.wait_for(daemon.shutdown(), 5)
    await _until(lambda: _bundle_replies(sent) and not daemon._tasks, 2)
    reply = _bundle_replies(sent)["v1"]
    assert len(calls) == 1 and reply.error_kind == "unreachable" and daemon._uploads == 0


async def test_a_bundle_upload_keeps_trying_for_as_long_as_the_coordinator_waits(tmp_path, monkeypatch):
    """The agent gave up after about 30 s while the coordinator waits 120 s: a longer outage
    still cost the epoch. It tries until shortly before the wait the coordinator announced has
    passed, and then says it could not get through."""
    import time

    import httpx

    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.common.protocol import VerifyFetch

    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_RETRY_DELAYS_S", (0.01, 0.01, 0.01, 0.01))
    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_STEADY_DELAY_S", 0.01)
    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_MARGIN_S", 0.3)
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    tries = []

    def put_bytes(path, data, params=None, timeout=None):
        tries.append(time.monotonic())
        raise httpx.ConnectError("connection refused",
                                 request=httpx.Request("POST", "http://c" + path))

    daemon.opt.http.put_bytes = put_bytes
    start = time.monotonic()
    await daemon._handle(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3,
                                     wait_s=1.0))
    await _until(lambda: _bundle_replies(sent), 5)
    answered = time.monotonic() - start
    assert _bundle_replies(sent)["v1"].error_kind == "unreachable"
    assert len(tries) > 5 and tries[-1] - start > 0.5           # well past the fixed schedule
    assert answered < 1.0                                       # and done before it stops waiting


async def test_one_slow_connect_cannot_outlast_the_coordinators_wait(tmp_path):
    """Connecting had the whole HTTP timeout (120 s): an address that drops packets used up the
    coordinator's wait in one try. The rest of an upload is cut to that wait too (see the test
    of replay-transfer-failure-erases-earnings-b83f at the end); without one it keeps the
    client's own timeout."""
    import threading
    import time

    import httpx

    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.common.protocol import VerifyFetch

    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    released, timeouts = threading.Event(), []

    def put_bytes(path, data, params=None, timeout=None):
        timeouts.append(timeout)                                # no answer until the connect gives up
        released.wait(timeout.connect if timeout is not None else 120)
        raise httpx.ConnectTimeout("timed out", request=httpx.Request("POST", "http://c" + path))

    daemon.opt.http.put_bytes = put_bytes
    start = time.monotonic()
    try:
        await daemon._handle(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3,
                                         wait_s=1.2))
        await _until(lambda: _bundle_replies(sent), 5)
    finally:
        released.set()
    assert time.monotonic() - start < 1.2 + 0.5
    assert _bundle_replies(sent)["v1"].error_kind == "unreachable"
    [first] = timeouts
    assert max(first.connect, first.read, first.write, first.pool) <= 1.2

    daemon.opt.http.put_bytes = lambda path, data, params=None, timeout=None: timeouts.append(timeout)
    await daemon._handle(_fetch("v2"))                          # an older coordinator says nothing
    await _until(lambda: "v2" in _bundle_replies(sent))
    assert timeouts[1].connect == daemon_mod.BUNDLE_CONNECT_TIMEOUT_S < daemon.opt.http.timeout
    assert timeouts[1].read == timeouts[1].write == daemon.opt.http.timeout


def test_a_timeout_given_to_one_upload_applies_to_that_upload_only(monkeypatch):
    import httpx

    from slashcompute.agent.http import CoordHTTP

    seen = []

    class Answer:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(httpx, "post", lambda url, **kw: (seen.append(kw["timeout"]), Answer())[1])
    http = CoordHTTP("http://127.0.0.1:9", timeout=120.0)
    short = httpx.Timeout(120.0, connect=10.0)
    http.put_bytes("/verify/v/bundle", b"x", timeout=short)
    http.put_bytes("/jobs/j/checkpoints/1", b"x", {"stage": 0})
    assert seen == [short, 120.0]


async def test_replay_does_not_block_the_event_loop(tmp_path, monkeypatch):
    """A replay longer than the heartbeat timeout used to starve heartbeats and get the verifier dropped."""
    import time

    from slashcompute.common.protocol import VerifyRequest, VerifyResult

    daemon, sent = _verify_daemon(tmp_path)
    daemon.opt.http.get_file = lambda path, dest: (dest.write_bytes(b"bundle"), dest)[1]
    daemon.opt.http.put_bytes = lambda *a, **k: None

    def slow_replay(req, bundle, dest):
        time.sleep(0.5)
        dest.write_bytes(b"out")
        return {"wall_s": 0.5}

    monkeypatch.setattr("slashcompute.agent.daemon.run_replay", slow_replay)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    t = asyncio.create_task(ticker())
    try:
        await daemon._on_verify(VerifyRequest(verify_id="v2", kind="replay", model="m",
                                              bundle_url="/verify/v2/bundle"))
    finally:
        t.cancel()
    assert ticks >= 5                                     # the loop kept running during the replay
    [reply] = sent
    assert isinstance(reply, VerifyResult) and reply.error is None and reply.stats == {"wall_s": 0.5}


def test_chosen_memory_is_lent_even_above_what_is_free_but_not_past_the_working_set(monkeypatch):
    from slashcompute.agent import benchmark as bm

    monkeypatch.setattr(bm, "_memory", lambda: (16 << 30, 5 << 30))   # 16 GB Mac, 5 GB free
    monkeypatch.setattr(bm, "_matmul_tflops", lambda: 1.0)
    monkeypatch.setattr(bm, "_mem_bandwidth_gbps", lambda: 100.0)
    assert bm.benchmark().memory_contrib_bytes == 5 << 30            # automatic: what is free
    assert bm.benchmark(10 << 30).memory_contrib_bytes == 10 << 30   # the owner's choice
    assert bm.benchmark(3 << 30).memory_contrib_bytes == 3 << 30
    assert bm.benchmark(15 << 30).memory_contrib_bytes == 12 << 30   # capped at 75% of RAM


def test_sandbox_profile_ships_inside_the_package():
    import slashcompute.agent as agent_pkg
    from slashcompute.agent.sandbox import profile_path

    profile = profile_path()
    assert profile.is_file()
    assert profile.parent == Path(agent_pkg.__file__).resolve().parent
    assert "(deny default)" in profile.read_text()


def test_wrap_command_fails_closed_without_profile(monkeypatch, tmp_path):
    from slashcompute.agent import sandbox

    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/usr/bin/sandbox-exec")
    monkeypatch.setattr(sandbox, "profile_path", lambda: tmp_path / "missing.sb")
    with pytest.raises(RuntimeError, match="unsandboxed"):
        sandbox.wrap_command(["python", "-m", "worker"], tmp_path, tmp_path)


def test_wrap_command_fails_closed_without_sandbox_exec(monkeypatch, tmp_path):
    from slashcompute.agent import sandbox

    monkeypatch.setattr(sandbox.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="unsandboxed"):
        sandbox.wrap_command(["python", "-m", "worker"], tmp_path, tmp_path)


def test_wrap_command_prefixes_sandbox_exec(monkeypatch, tmp_path):
    from slashcompute.agent import sandbox

    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/usr/bin/sandbox-exec")
    cmd = sandbox.wrap_command(["python", "-m", "worker"], tmp_path / "job", tmp_path)
    assert cmd[:3] == ["/usr/bin/sandbox-exec", "-f", str(sandbox.profile_path())]
    assert cmd[-4:] == ["--", "python", "-m", "worker"]


async def test_bad_dataset_reports_a_fatal_stage_error(tmp_path, tiny_model):
    from slashcompute.agent.worker import WorkerContext, run_stage
    from slashcompute.common.protocol import StageAssignment, StageFinished
    from slashcompute.jobs import LoraFinetuneSpec

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"nope": 1}\n')

    class Http:
        def get_file(self, url, dest):
            dest.write_bytes(bad.read_bytes())
            return dest

    spec = LoraFinetuneSpec(model=str(tiny_model), dataset_path=str(bad), steps=2, batch_size=2,
                            microbatches=1, lora_rank=4)
    asg = StageAssignment(job_id="j", epoch=1, stage_idx=0, num_stages=1, layer_start=0,
                          layer_end=6, num_layers=6, spec=spec, dataset_url="/jobs/j/dataset",
                          checkpoint_every=10, verify_ring_size=2)
    ctx = WorkerContext(assignment=asg, http=Http(), job_dir=tmp_path / "job", data_bind="127.0.0.1",
                        data_port=0, gpu_percent=100, node_id="n")
    sent = []

    async def emit(msg):
        sent.append(msg)

    with pytest.raises(ValueError):
        await run_stage(ctx, emit)
    assert len(sent) == 1 and isinstance(sent[0], StageFinished)
    assert sent[0].reason == "error" and sent[0].fatal
    assert "unrecognised dataset row keys" in sent[0].detail


# ------------------------------------------------------------ peer handshake cleanup


def _free_port():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _peer_ctx(tmp_path, port, next_port=None):
    """A downstream stage (it listens on ``port``), dialing ``next_port`` when it is a middle one."""
    from slashcompute.agent.worker import WorkerContext
    from slashcompute.common.protocol import PeerAddr

    nxt = PeerAddr(node_id="next", host="127.0.0.1", port=next_port) if next_port else None
    asg = _assignment(stage_idx=1).model_copy(update={"next_peer": nxt, "peer_timeout_s": 5.0})
    return WorkerContext(assignment=asg, http=None, job_dir=tmp_path / "job", data_bind="127.0.0.1",
                         data_port=port, gpu_percent=100, node_id="n")


async def _bind_again(port):
    """What the agent's next stage does with its data port; EADDRINUSE while a listener leaks."""
    server = await LinkServer("127.0.0.1", port, {"job_id": "next", "epoch": 1}).start()
    await server.close()


async def test_cancelled_peer_handshake_frees_the_data_port(tmp_path):
    """A stage cancelled while it waited for its neighbours kept its listener (run_stage only
    gets the links once the handshake returns), so on a --no-sandbox agent no later stage
    could bind the data port until the process restarted."""
    from slashcompute.agent.worker import _peer_links

    port = _free_port()
    for i in range(120):                       # a cancel landing anywhere from start() to accept()
        task = asyncio.create_task(_peer_links(_peer_ctx(tmp_path, port)))
        for _ in range(i % 12):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _bind_again(port)


async def test_cancelled_peer_handshake_closes_the_link_it_already_dialed(tmp_path):
    from slashcompute.agent.worker import _peer_links
    from slashcompute.transport import LinkClosed, LinkTimeout

    port = _free_port()
    for i in range(24):
        hello = {"job_id": "j", "epoch": 1}
        # A short resume window: a connection dropped mid-hello ends the link once it passes.
        downstream = await LinkServer("127.0.0.1", 0, hello, resume_window=0.2).start()
        task = asyncio.create_task(_peer_links(_peer_ctx(tmp_path, port, downstream.port)))
        dialed = None
        try:
            dialed = await downstream.accept(timeout=10)
            if i % 2:                                      # odd: the dial has returned, the stage
                await asyncio.sleep(0.02)                  # waits for its upstream; even: mid-hello
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await _bind_again(port)
            with pytest.raises(LinkClosed) as closed:      # not left holding a dead connection
                await dialed.recv(5)
            assert not isinstance(closed.value, LinkTimeout)
        finally:
            task.cancel()
            if dialed is not None:                         # or downstream.close() waits for it
                await dialed.close()
            await downstream.close()


async def test_failed_peer_handshake_frees_the_data_port(tmp_path, monkeypatch):
    from slashcompute.agent import worker

    monkeypatch.setattr(worker, "PEER_HANDSHAKE_TIMEOUT_S", 0.05)
    port = _free_port()
    for _ in range(12):
        nobody = _free_port()                  # the next stage never comes up: the dial gives up
        with pytest.raises(OSError):
            await worker._peer_links(_peer_ctx(tmp_path, port, nobody))
        await _bind_again(port)


async def test_stage_cancelled_during_the_handshake_lets_the_next_stage_listen(tmp_path, tiny_model):
    """The same through run_stage, twice on one port: what an in-process agent does when the
    coordinator cancels an epoch that is still connecting and assigns the next one."""
    from slashcompute.agent.worker import WorkerContext, run_stage
    from slashcompute.common.protocol import StageAssignment, StageFinished
    from slashcompute.jobs import LoraFinetuneSpec

    port = _free_port()
    spec = LoraFinetuneSpec(model=str(tiny_model), dataset_path="unused.jsonl", steps=2, batch_size=2,
                            microbatches=1, lora_rank=4)

    async def listening():
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            return False
        writer.close()
        return True

    for epoch in (1, 2):
        asg = StageAssignment(job_id="j", epoch=epoch, stage_idx=1, num_stages=2, layer_start=3,
                              layer_end=6, num_layers=6, spec=spec, checkpoint_every=10,
                              verify_ring_size=2)
        ctx = WorkerContext(assignment=asg, http=None, job_dir=tmp_path / f"job-{epoch}",
                            data_bind="127.0.0.1", data_port=port, gpu_percent=100, node_id="n")
        sent = []

        async def emit(msg):
            sent.append(msg)

        task = asyncio.create_task(run_stage(ctx, emit))
        for _ in range(600):                   # loading the tiny model comes first
            if task.done() or await listening():
                break
            await asyncio.sleep(0.05)
        assert not task.done(), sent           # epoch 2 failed here with "address already in use"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [type(m) for m in sent] == [StageFinished] and sent[0].reason == "cancelled"
    await _bind_again(port)


# A sandboxed worker whose stage runs until drained: the real stdio CLI around a fake stage.


_DRAINABLE_WORKER = """
import asyncio, sys
from types import SimpleNamespace
from slashcompute.agent import worker
from slashcompute.common.protocol import StageFinished, StageReady


async def run_stage(ctx, emit):
    asg = ctx.assignment
    ctx.session.runner = SimpleNamespace(drain=asyncio.Event())
    await emit(StageReady(job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx))
    await ctx.session.runner.drain.wait()
    await emit(StageFinished(job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx,
                             reason="drained", last_step=7))

worker.run_stage = run_stage
worker._stdio_app()
"""


async def test_stop_drains_a_sandboxed_worker_before_disconnecting(tmp_path, monkeypatch):
    """`stop` used to drop the websocket under a sandboxed worker, so the job rolled back."""
    import json
    import os
    import sys

    import slashcompute
    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import LoraFinetuneSpec, StageAssignment

    src = str(Path(slashcompute.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
    monkeypatch.setattr("slashcompute.agent.daemon.wrap_command",
                        lambda cmd, *_: [sys.executable, "-c", _DRAINABLE_WORKER, *cmd[3:]])
    monkeypatch.setattr("slashcompute.agent.daemon.fetch_command",
                        lambda model: [sys.executable, "-c", _INSTANT_FETCH])

    sent, closed = [], asyncio.Event()

    class FakeWS:
        async def send(self, raw):
            assert not closed.is_set(), "sent after the websocket closed"
            sent.append(json.loads(raw))

        async def close(self):
            closed.set()

    opt = AgentOptions(url="http://127.0.0.1:9920", home=tmp_path, localhost=True, sandbox=True)
    opt.cfg.grace_period_s = 20
    daemon = Daemon(opt)
    daemon._ws = FakeWS()
    asg = StageAssignment(
        job_id="j", epoch=1, stage_idx=0, num_stages=1, layer_start=0, layer_end=8,
        num_layers=8, spec=LoraFinetuneSpec(dataset_path="dataset.jsonl", steps=100),
        checkpoint_every=25, verify_ring_size=8,
    )
    stage = await daemon._start_stage(asg)
    await asyncio.wait_for(stage.starter, 30)
    proc = stage.proc
    try:
        for _ in range(200):
            if any(m["type"] == "stage_ready" for m in sent):
                break
            await asyncio.sleep(0.05)
        assert daemon.status == "running"
        await asyncio.wait_for(daemon.shutdown(), 15)
        finished = [m for m in sent if m["type"] == "stage_finished"]
        assert finished and finished[0]["reason"] == "drained" and finished[0]["last_step"] == 7
        assert closed.is_set() and proc.returncode == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


def _run_sandboxed(code, tmp_path):
    import shutil
    import subprocess
    import sys

    from slashcompute.agent import sandbox

    if shutil.which("sandbox-exec") is None:
        pytest.skip("sandbox-exec not available")
    cmd = sandbox.wrap_command([sys.executable, "-c", code], tmp_path / "job", tmp_path)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


def test_sandboxed_worker_can_chmod_and_touch_in_user_cache_but_not_write_elsewhere(tmp_path):
    outside = Path(__file__).resolve().parent / f"sbx-probe-{tmp_path.name}.txt"
    code = f"""
import os, subprocess, tempfile


cache = subprocess.check_output(["getconf", "DARWIN_USER_CACHE_DIR"], text=True).strip()
with tempfile.TemporaryDirectory(prefix="slashcompute-sbx-", dir=cache) as d:
    p = os.path.join(d, "monolithic_metal.pcm")
    with open(p + ".tmp", "w") as f:
        f.write("x")
    os.chmod(p + ".tmp", 0o644)
    os.utime(p + ".tmp", None)
    os.rename(p + ".tmp", p)
try:
    open({str(outside)!r}, "w").close()
except PermissionError:
    print("outside denied")
"""
    try:
        proc = _run_sandboxed(code, tmp_path)
    finally:
        outside.unlink(missing_ok=True)
    assert proc.returncode == 0, proc.stderr
    assert "outside denied" in proc.stdout


def test_sandboxed_worker_can_keep_and_let_go_of_bundles_in_its_job_dir(tmp_path):
    """Steps that leave the ring unreported are written to the job directory through a temp
    file and deleted once the coordinator has had them: the sandbox must allow all three."""
    mx = pytest.importorskip("mlx.core")
    del mx
    code = f"""
from pathlib import Path

import mlx.core as mx
import numpy as np

from slashcompute.pipeline.stage import _write_bundle

job = Path({str(tmp_path / 'job')!r})
path = job / "bundle_4.safetensors"
_write_bundle(path, {{"x_in": (np.ones((2, 3), dtype=np.float32), "float32")}}, 4)
assert mx.load(str(path))["x_in"].shape == (2, 3)
assert [p.name for p in job.glob(".*.safetensors")] == []
path.unlink()
print("kept and dropped")
"""
    proc = _run_sandboxed(code, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "kept and dropped" in proc.stdout


def test_sandboxed_worker_can_build_a_metal_kernel_from_source(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal not available")
    # A never-seen kernel source forces a runtime compile through MTLCompilerService.
    code = f"""
import mlx.core as mx


k = mx.fast.metal_kernel(name="sbx_probe", input_names=["inp"], output_names=["out"],
                         source="out[thread_position_in_grid.x] = inp[thread_position_in_grid.x] + 1.0f; // {tmp_path.name}")


a = mx.zeros(4)
(o,) = k(inputs=[a], grid=(4, 1, 1), threadgroup=(4, 1, 1), output_shapes=[a.shape], output_dtypes=[a.dtype])
print(o.tolist())
"""
    proc = _run_sandboxed(code, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "[1.0, 1.0, 1.0, 1.0]" in proc.stdout


async def test_sandboxed_worker_resolves_the_model_the_daemon_fetched(tmp_path, monkeypatch):
    """The worker used to snapshot_download inside the sandbox, which can't write the HF cache
    (~/.cache/huggingface locks/refs/blobs): "Operation not permitted" on a model not yet cached."""
    import json
    import os
    import shutil
    import sys
    import tempfile

    import slashcompute
    from slashcompute.agent import sandbox
    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import LoraFinetuneSpec, StageAssignment

    if shutil.which("sandbox-exec") is None:
        pytest.skip("sandbox-exec not available")
    # The cache must sit where the profile denies writes, like ~/.cache (tmp dirs are writable).
    home = Path(tempfile.mkdtemp(prefix=".sbx-home-", dir=Path(__file__).resolve().parent))
    hf_home = home / ".cache" / "huggingface"
    model, sha = "slashcompute-test/tiny", "0" * 40
    src = str(Path(slashcompute.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9720")    # nothing listens: no real network

    # The daemon's unsandboxed download (agent.fetch), writing HF's cache layout.
    fetch = f"""
import json, os
from pathlib import Path
repo = Path(os.environ["HF_HOME"]) / "hub" / "models--{model.replace('/', '--')}"
snap = repo / "snapshots" / "{sha}"
snap.mkdir(parents=True)
(snap / "config.json").write_text('{{"model_type": "tiny"}}')
(repo / "refs").mkdir()
(repo / "refs" / "main").write_text("{sha}")
print(json.dumps({{"type": "done", "path": str(snap)}}))
"""

    opt = AgentOptions(url="http://127.0.0.1:9720", home=tmp_path, localhost=True, sandbox=True)
    job_dir = opt.paths.job_dir("j", 1)
    probe = f"""
import json, os
from slashcompute.pipeline.model_profile import resolve_model_path
out = {{}}
try:
    out["config"] = json.loads((resolve_model_path({model!r}) / "config.json").read_text())
except Exception as e:
    out["error"] = f"{{type(e).__name__}}: {{e}}"
try:
    locks = os.path.join(os.environ["HF_HOME"], "hub", ".locks")
    os.makedirs(locks, exist_ok=True)
    open(os.path.join(locks, "probe.lock"), "w").close()
    out["cache"] = "writable"
except PermissionError:
    out["cache"] = "read-only"
open({str(job_dir / "probe.json")!r}, "w").write(json.dumps(out))
"""
    monkeypatch.setattr("slashcompute.agent.daemon.fetch_command",
                        lambda name: [sys.executable, "-c", fetch])
    monkeypatch.setattr("slashcompute.agent.daemon.wrap_command",
                        lambda cmd, *a: sandbox.wrap_command([sys.executable, "-c", probe], *a))
    daemon = Daemon(opt)
    asg = StageAssignment(
        job_id="j", epoch=1, stage_idx=0, num_stages=1, layer_start=0, layer_end=8,
        num_layers=8, spec=LoraFinetuneSpec(model=model, dataset_path="dataset.jsonl", steps=2),
        checkpoint_every=25, verify_ring_size=8,
    )
    try:
        stage = await daemon._start_stage(asg)
        await asyncio.wait_for(stage.starter, 60)
        await asyncio.wait_for(stage.pump, 120)
        out = json.loads((job_dir / "probe.json").read_text())
    finally:
        shutil.rmtree(home, ignore_errors=True)
    assert out.get("config") == {"model_type": "tiny"}, out.get("error")
    assert out["cache"] == "read-only"


# ------------------------------------------------------------ stage lifecycle races


_INSTANT_FETCH = 'import json; print(json.dumps({"type": "done", "path": "x"}))'
# A download that never ends: notes its pid, then reports progress until it is killed.
_SLOW_FETCH = """
import json, os, sys, time
open(sys.argv[1], "a").write(f"{os.getpid()}\\n")
for i in range(1, 600):
    print(json.dumps({"type": "progress", "done": i * 1000, "total": 10**9}), flush=True)
    time.sleep(0.1)
"""


def _patch_agent_children(tmp_path, monkeypatch, worker="import time; time.sleep(30)",
                          fetch=_INSTANT_FETCH):
    """Stand-ins for the sandboxed worker and the model download (``fetch`` is a script)."""
    import sys

    monkeypatch.setattr("slashcompute.agent.daemon.wrap_command",
                        lambda cmd, *_: [sys.executable, "-c", worker])
    monkeypatch.setattr("slashcompute.agent.daemon.fetch_command",
                        lambda model: [sys.executable, "-c", fetch, str(tmp_path / "fetch-pids")])


def _sandboxed_daemon(tmp_path, monkeypatch, worker="import time; time.sleep(30)", fetch=_INSTANT_FETCH):
    from slashcompute.agent.daemon import AgentOptions, Daemon

    _patch_agent_children(tmp_path, monkeypatch, worker, fetch)
    daemon = Daemon(AgentOptions(url="http://127.0.0.1:9940", home=tmp_path, localhost=True,
                                 sandbox=True))
    sent = []

    async def send(msg):
        sent.append(msg)

    daemon.send = send
    return daemon, sent


async def _started(daemon, asg):
    """Assign ``asg`` and wait until its worker is up (the start runs on its own)."""
    stage = await daemon._start_stage(asg)
    await asyncio.wait_for(stage.starter, 30)
    return stage


async def test_finished_worker_does_not_clobber_the_next_stage(tmp_path, monkeypatch):
    daemon, _ = _sandboxed_daemon(tmp_path, monkeypatch)
    a = await _started(daemon, _assignment(epoch=1))
    b = await _started(daemon, _assignment(epoch=2))  # replaces (and stops) epoch 1
    try:
        await asyncio.wait_for(a.pump, 10)  # epoch 1's pump ran its cleanup after epoch 2 began
        assert a.proc.returncode is not None
        assert daemon._stage is b and daemon._proc is b.proc and b.proc.returncode is None
        assert (daemon.status, daemon.job_id, daemon.epoch) == ("loading", "j", 2)
    finally:
        await daemon._cancel_stage()
    assert b.proc.returncode is not None and daemon._stage is None and daemon.status == "idle"


async def test_stale_stage_commands_are_ignored(tmp_path):
    from slashcompute.agent.daemon import AgentOptions, Daemon, _Stage
    from slashcompute.common.protocol import CancelStage, Drain, VerifyFetch

    class Session(_HeldBundle):
        drained = cancelled = False

        def request_drain(self):
            self.drained = True

        async def cancel(self):
            self.cancelled = True

    daemon = Daemon(AgentOptions(url="http://127.0.0.1:9941", home=tmp_path, localhost=True))
    sent = []

    async def send(msg):
        sent.append(msg)

    daemon.send = send
    session = Session()
    stage = daemon._stage = _Stage(_assignment(epoch=2), session=session)

    await daemon._handle(Drain(job_id="j", epoch=1))
    await daemon._handle(CancelStage(job_id="j", epoch=1))
    await daemon._handle(CancelStage(job_id="other", epoch=2))
    await daemon._on_fetch(VerifyFetch(verify_id="v", job_id="j", epoch=1, stage_idx=0, step=3))
    assert not session.drained and not session.cancelled and daemon._stage is stage
    await _until(lambda: sent)                        # the answer goes out from a task
    assert sent[-1].error == "bundle no longer held"  # epoch 1's ring is not this one

    await daemon._handle(Drain(job_id="j", epoch=2))
    assert session.drained
    await daemon._handle(CancelStage(job_id="j", epoch=2))
    assert session.cancelled and daemon._stage is None


async def test_repeated_assignment_keeps_the_running_stage(tmp_path, monkeypatch):
    daemon, _ = _sandboxed_daemon(tmp_path, monkeypatch)
    first = await _started(daemon, _assignment(epoch=1))
    try:
        again = await daemon._start_stage(_assignment(epoch=1))  # e.g. replayed after a reconnect
        assert again is first and daemon._stage is first and first.proc.returncode is None
    finally:
        await daemon._cancel_stage()


async def test_worker_that_dies_silently_is_reported(tmp_path, monkeypatch):
    from slashcompute.common.protocol import StageFinished

    daemon, sent = _sandboxed_daemon(tmp_path, monkeypatch, worker="raise SystemExit(3)")
    stage = await _started(daemon, _assignment(epoch=1))
    await asyncio.wait_for(stage.pump, 10)
    [finished] = [m for m in sent if isinstance(m, StageFinished)]
    assert finished.reason == "error" and "exited with code 3" in finished.detail
    assert daemon._stage is None and daemon.status == "idle"


# ------------------------------------------------------------ sampled steps of a sandboxed worker

# The real stdio CLI around a stage that holds one sampled step (3) until it is killed.
_BUNDLE_WORKER = """
import asyncio
from slashcompute.agent import worker
from slashcompute.common.protocol import StageReady


class Ring:
    def save_bundle(self, step, path):
        if step != 3:
            return False
        path.write_bytes(b"bundle-3")
        return True


async def run_stage(ctx, emit):
    asg = ctx.assignment
    ctx.session.compute = Ring()
    await emit(StageReady(job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx))
    await asyncio.Event().wait()

worker.run_stage = run_stage
worker._stdio_app()
"""


def _bundle_daemon(tmp_path, monkeypatch, wrap=None, home=None):
    """A daemon whose sandboxed worker is ``_BUNDLE_WORKER`` (``wrap`` builds its command
    line), with the coordinator's blob store replaced by the returned ``uploads`` dict."""
    import os
    import sys

    import slashcompute

    src = str(Path(slashcompute.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
    daemon, sent = _sandboxed_daemon(home or tmp_path, monkeypatch)
    if wrap is not False:
        monkeypatch.setattr(
            "slashcompute.agent.daemon.wrap_command",
            wrap or (lambda cmd, *_: [sys.executable, "-c", _BUNDLE_WORKER, *cmd[3:]]))
    uploads = {}
    daemon.opt.http.put_bytes = lambda path, data, params=None, timeout=None: uploads.__setitem__(path, data)
    return daemon, sent, uploads


def _fetch(verify_id, step=3, job_id="j", epoch=1):
    from slashcompute.common.protocol import VerifyFetch

    return VerifyFetch(verify_id=verify_id, job_id=job_id, epoch=epoch, stage_idx=0, step=step)


def _bundle_replies(sent):
    from slashcompute.common.protocol import VerifyBundleReady

    return {m.verify_id: m for m in sent if isinstance(m, VerifyBundleReady)}


async def test_sampled_step_is_fetched_from_a_sandboxed_worker(tmp_path, monkeypatch):
    """Only an in-process stage could hand over a sampled step: for the default, sandboxed
    worker the daemon answered "bundle no longer held" while the worker still held it, so
    sandboxed work was never replayed."""
    daemon, sent, uploads = _bundle_daemon(tmp_path, monkeypatch)
    stage = await _started(daemon, _assignment())
    try:
        await _until(lambda: stage.ready, 30)
        await daemon._handle(_fetch("v1"))
        await _until(lambda: "v1" in _bundle_replies(sent), 30)
        reply = _bundle_replies(sent)["v1"]
        assert reply.error is None and (reply.job_id, reply.stage_idx, reply.step) == ("j", 0, 3)
        assert Path(reply.path) == daemon.opt.paths.job_dir("j", 1) / "bundle_3.safetensors"
        assert uploads == {"/verify/v1/bundle": b"bundle-3"}

        await daemon._handle(_fetch("v2", step=9))             # a step the worker doesn't hold
        await daemon._handle(_fetch("v3", epoch=2))            # another epoch's ring
        await daemon._handle(_fetch("v4", job_id="other"))
        await _until(lambda: len(_bundle_replies(sent)) == 4, 30)
        replies = _bundle_replies(sent)
        assert {replies[v].error for v in ("v2", "v3", "v4")} == {"bundle no longer held"}
        assert {replies[v].error_kind for v in ("v2", "v3", "v4")} == {"not_held"}
        assert all(replies[v].path is None for v in ("v2", "v3", "v4"))
        assert set(uploads) == {"/verify/v1/bundle"} and stage.proc.returncode is None
    finally:
        await daemon._cancel_stage()


async def test_fetch_from_a_busy_worker_does_not_hold_up_the_message_loop(tmp_path, monkeypatch):
    """A worker deep in a compute call answers late (this one never does): the daemon must
    go on reading messages, and still answer the fetch once the worker is gone."""
    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.common.protocol import CancelStage

    monkeypatch.setattr(daemon_mod, "BUNDLE_STOP_GRACE_S", 0.2)
    daemon, sent, uploads = _bundle_daemon(tmp_path, monkeypatch, wrap=False)   # sleeps, reads nothing
    stage = await _started(daemon, _assignment())
    try:
        await asyncio.wait_for(daemon._handle(_fetch("v1")), 2)
        assert not _bundle_replies(sent)                       # waiting on the worker, off the loop
        await asyncio.wait_for(daemon._handle(CancelStage(job_id="j", epoch=1)), 10)
        assert stage.proc.returncode is not None
        await _until(lambda: _bundle_replies(sent), 5)         # not left to the answer timeout
        assert _bundle_replies(sent)["v1"].error == "bundle no longer held" and not uploads
    finally:
        await daemon._cancel_stage()


async def test_fetch_just_before_a_cancel_still_gets_the_bundle(tmp_path, monkeypatch):
    """The coordinator asks for the step that spent a job's budget and cancels the job in the
    same breath; the worker must get to answer before it is stopped."""
    from slashcompute.common.protocol import CancelStage, StageFinished

    daemon, sent, uploads = _bundle_daemon(tmp_path, monkeypatch)
    stage = await _started(daemon, _assignment())
    await _until(lambda: stage.ready, 30)
    await daemon._handle(_fetch("v1"))
    await daemon._handle(CancelStage(job_id="j", epoch=1))
    await _until(lambda: _bundle_replies(sent), 30)
    assert _bundle_replies(sent)["v1"].error is None
    assert uploads == {"/verify/v1/bundle": b"bundle-3"}
    assert stage.proc.returncode is not None and daemon._stage is None
    assert [m.reason for m in sent if isinstance(m, StageFinished)] == ["cancelled"]


async def test_sampled_step_is_fetched_through_the_real_sandbox(tmp_path, monkeypatch):
    """Under sandbox-exec the worker may only write where the profile allows; the bundle goes
    to its job directory, which the profile names (the agent home here is outside every temp
    directory the profile also allows)."""
    import shutil
    import sys
    import tempfile

    from slashcompute.agent import sandbox

    if shutil.which("sandbox-exec") is None:
        pytest.skip("sandbox-exec not available")
    home = Path(tempfile.mkdtemp(prefix=".sbx-home-", dir=Path(__file__).resolve().parent))
    daemon, sent, uploads = _bundle_daemon(
        tmp_path, monkeypatch, home=home,
        wrap=lambda cmd, *a: sandbox.wrap_command([sys.executable, "-c", _BUNDLE_WORKER, *cmd[3:]], *a))
    try:
        stage = await _started(daemon, _assignment())
        await _until(lambda: stage.ready or stage.proc.returncode is not None, 120)
        assert stage.ready, "the sandboxed worker did not start"
        await daemon._handle(_fetch("v1"))
        await _until(lambda: _bundle_replies(sent), 60)
        assert _bundle_replies(sent)["v1"].error is None
        assert uploads == {"/verify/v1/bundle": b"bundle-3"}
        assert (daemon.opt.paths.job_dir("j", 1) / "bundle_3.safetensors").read_bytes() == b"bundle-3"
    finally:
        await daemon._cancel_stage()
        shutil.rmtree(home, ignore_errors=True)


def _worker_ctx(tmp_path, held=(3,)):
    """A sandboxed worker's side of the pipe: its context, and the steps it was asked to save."""
    from slashcompute.agent.worker import StageSession, WorkerContext

    saved = []

    class Ring:
        def save_bundle(self, step, path):
            saved.append((step, path))
            if step not in held:
                return False
            path.write_bytes(b"x")
            return True

    session = StageSession()
    session.compute = Ring()
    ctx = WorkerContext(assignment=_assignment(job_id="j", epoch=4), http=None, job_dir=tmp_path / "job",
                        data_bind="127.0.0.1", data_port=0, gpu_percent=100, node_id="n",
                        session=session)
    return ctx, saved


def test_worker_exports_only_its_own_stage_and_only_into_its_job_dir(tmp_path):
    from slashcompute.agent.worker import _export_bundle

    ctx, saved = _worker_ctx(tmp_path)
    ask = {"type": "bundle", "job_id": "j", "epoch": 4, "step": 3}
    assert _export_bundle(ctx, ask) == {**ask, "ok": True}
    assert saved == [(3, tmp_path / "job" / "bundle_3.safetensors")]
    assert _export_bundle(ctx, {**ask, "step": 5}) == {**ask, "step": 5, "ok": False}   # not held

    del saved[:]
    stray = tmp_path / "elsewhere.safetensors"
    for bad in ({**ask, "job_id": "other"}, {**ask, "epoch": 3}, {**ask, "epoch": "4"},
                {**ask, "epoch": 4.0}, {**ask, "step": "3"}, {**ask, "step": True},
                {**ask, "step": 3.0}, {**ask, "step": None}, {"type": "bundle"},
                {**ask, "step": "../../elsewhere"}, {**ask, "path": str(stray), "step": [3]}):
        reply = _export_bundle(ctx, bad)
        assert reply["ok"] is False and reply["type"] == "bundle", bad
    assert not saved and not stray.exists()
    assert sorted(p.name for p in (tmp_path / "job").iterdir()) == ["bundle_3.safetensors"]


def test_worker_answers_a_failed_export_instead_of_dying(tmp_path):
    from slashcompute.agent.worker import _export_bundle

    ctx, _ = _worker_ctx(tmp_path)
    ctx.session.compute.save_bundle = lambda step, path: 1 / 0
    assert _export_bundle(ctx, {"type": "bundle", "job_id": "j", "epoch": 4, "step": 3})["ok"] is False
    ctx.session.compute = None                                  # the stage has not built its ring yet
    assert _export_bundle(ctx, {"type": "bundle", "job_id": "j", "epoch": 4, "step": 3})["ok"] is False


async def test_only_the_answer_to_a_pending_request_counts(tmp_path):
    """The worker's stdout is the less trusted end: an answer for another job, epoch or step,
    or one nobody asked for, resolves nothing (and is not forwarded to the coordinator)."""
    import json

    from slashcompute.agent.daemon import _Stage, _bundle_answer

    stage = _Stage(_assignment(job_id="j", epoch=4))
    waiter = stage.bundles[3] = asyncio.get_running_loop().create_future()
    ok = {"type": "bundle", "job_id": "j", "epoch": 4, "step": 3, "ok": True}
    for other in ({**ok, "job_id": "x"}, {**ok, "epoch": 5}, {**ok, "epoch": True}, {**ok, "step": 4},
                  {**ok, "step": "3"}, {**ok, "step": 3.0}, {"type": "bundle"}):
        assert _bundle_answer(stage, json.dumps(other)) is True     # recognised, and dropped
        assert not waiter.done()
    for not_ours in ("not json", "[1]", json.dumps({"type": "stage_ready"}), json.dumps({**ok, "type": "x"})):
        assert _bundle_answer(stage, not_ours) is False
    assert _bundle_answer(stage, json.dumps({**ok, "ok": "yes"})) is True
    assert waiter.result() is False                                 # only a literal true is a yes
    waiter = stage.bundles[3] = asyncio.get_running_loop().create_future()
    assert _bundle_answer(stage, json.dumps(ok)) is True and waiter.result() is True
    assert _bundle_answer(stage, json.dumps(ok)) is True            # a repeat: nothing left to wake


async def test_second_shutdown_is_a_no_op_and_blocks_new_stages(tmp_path, monkeypatch):
    from slashcompute.agent.daemon import _Stage

    daemon, _ = _sandboxed_daemon(tmp_path, monkeypatch)
    daemon.opt.cfg.grace_period_s = 0.5
    session = _HeldBundle()
    session.request_drain = lambda: None
    session.task = asyncio.create_task(asyncio.sleep(30))  # a stage that never drains

    async def cancel():
        session.task.cancel()

    session.cancel = cancel
    daemon._stage = _Stage(_assignment(epoch=1), session=session, ready=True)
    first = asyncio.create_task(daemon.shutdown())
    await asyncio.sleep(0.05)
    await asyncio.wait_for(daemon.shutdown(), 0.1)  # returns at once instead of draining again
    await daemon._start_stage(_assignment(epoch=2))
    assert daemon._stage is None or daemon._stage.asg.epoch == 1
    await asyncio.wait_for(first, 5)
    assert daemon._stage is None and session.task.cancelled()


# ------------------------------------------------------------ reliable sessions across reconnects


class _FakeSession(_HeldBundle):
    task = None
    drained = cancelled = False

    def request_drain(self):
        self.drained = True

    async def cancel(self):
        self.cancelled = True


async def _scripted_coordinator(on_register):
    """Like _fake_coordinator, but passes the parsed Register too."""
    import websockets

    from slashcompute.common.protocol import parse_agent_message

    count = {"n": 0}

    async def handler(ws):
        reg = parse_agent_message(await ws.recv())
        count["n"] += 1
        await on_register(ws, count["n"], reg)

    server = await websockets.serve(handler, "127.0.0.1", 0)
    return server, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", count


async def _until(cond, timeout=10.0):
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


def _step(step=1):
    from slashcompute.common.protocol import StepMetrics, UsageSample

    return StepMetrics(job_id="j", epoch=1, stage_idx=0, step=step, in_digest="a", out_digest="b",
                       usage=UsageSample(flops=1.0, tokens=1, peak_mem_bytes=1, resident_mem_bytes=1,
                                         mem_byte_seconds=1.0, wall_s=1.0, busy_s=1.0))


async def _drop_then(second_welcome, tmp_path, monkeypatch, grace=30.0):
    """A coordinator that welcomes a reliable session, drops it, then answers the
    reconnect with ``second_welcome`` (None: never accepts another connection)."""
    from slashcompute.agent.daemon import AgentOptions, Daemon, _Stage
    from slashcompute.common.protocol import Heartbeat, Welcome, dump, parse_agent_message

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)
    monkeypatch.setattr("slashcompute.agent.daemon.LEAVE_FLUSH_S", 0.2)   # this one never acknowledges
    registers, got = [], []

    async def on_register(ws, n, reg):
        registers.append(reg)
        if n == 1:
            await ws.send(dump(Welcome(node_id="x", heartbeat_interval_s=30, session=True,
                                       reconnect_grace_s=grace)))
            await ws.close(code=1012, reason="network blip")
            return
        await ws.send(dump(second_welcome))
        async for raw in ws:
            m = parse_agent_message(raw)
            if not isinstance(m, Heartbeat):
                got.append(m)

    server, url, _ = await _scripted_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True))
    running = asyncio.create_task(daemon.run())
    await _until(lambda: registers and daemon._reliable and daemon._ws is None)
    session = _FakeSession()
    daemon._stage = _Stage(_assignment(), session=session)  # assigned in the first session
    if second_welcome is None:
        server.close()
    await daemon.send(_step())  # sent while the connection is down
    return daemon, running, server, session, registers, got


async def test_reconnect_resumes_the_session_and_replays_what_was_missed(tmp_path, monkeypatch):
    from slashcompute.common.protocol import StepMetrics, Welcome

    resumed = Welcome(node_id="x", heartbeat_interval_s=30, session=True, resumed=True, last_seq=0,
                      reconnect_grace_s=30)
    daemon, running, server, session, registers, got = await _drop_then(resumed, tmp_path, monkeypatch)
    try:
        await _until(lambda: got)
        assert isinstance(got[0], StepMetrics) and got[0].seq == 1  # replayed, not lost
        assert registers[1].session_id == registers[0].session_id
        assert daemon._stage is not None and not session.cancelled  # the stage kept running
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 5)
        server.close()


async def test_fresh_session_after_reconnect_releases_the_stage(tmp_path, monkeypatch):
    from slashcompute.common.protocol import Welcome

    fresh = Welcome(node_id="x", heartbeat_interval_s=30, session=True, reconnect_grace_s=30)
    daemon, running, server, session, _, got = await _drop_then(fresh, tmp_path, monkeypatch)
    try:
        await _until(lambda: daemon._stage is None)
        assert session.cancelled  # the coordinator restarted: it knows nothing of this stage
        await asyncio.sleep(0.2)
        assert got == []  # nor of the old session's messages
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 5)
        server.close()


async def test_stage_is_released_once_the_grace_window_passes(tmp_path, monkeypatch):
    daemon, running, server, session, _, _ = await _drop_then(None, tmp_path, monkeypatch, grace=0.2)
    try:
        await _until(lambda: daemon._stage is None, timeout=10)
        assert session.cancelled
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 5)


async def test_replayed_coordinator_message_is_handled_once(tmp_path, monkeypatch):
    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import Ack, Drain, Welcome, dump, parse_agent_message

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)
    acks = []

    async def on_register(ws, n, reg):
        await ws.send(dump(Welcome(node_id="x", heartbeat_interval_s=30, session=True,
                                   reconnect_grace_s=30)))
        drain = Drain(job_id="j", epoch=1, seq=1)
        await ws.send(dump(drain))
        await ws.send(dump(drain))
        async for raw in ws:
            m = parse_agent_message(raw)
            if isinstance(m, Ack):
                acks.append(m.upto)

    server, url, _ = await _scripted_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True))
    handled = []

    async def handle(msg):
        handled.append(msg)

    monkeypatch.setattr(daemon, "_handle", handle)
    running = asyncio.create_task(daemon.run())
    try:
        await _until(lambda: len(acks) == 2)
        assert len(handled) == 1 and acks == [1, 1]
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 5)
        server.close()


async def test_checkpoint_upload_retries_connection_failures_only(tmp_path, monkeypatch):
    import httpx

    from slashcompute.agent import worker

    monkeypatch.setattr(worker, "UPLOAD_RETRY_DELAYS_S", (0.01, 0.01, 0.01))
    path = tmp_path / "ckpt.safetensors"
    path.write_bytes(b"weights")
    calls = []

    class Http:
        def put_bytes(self, url, data, params=None):
            calls.append(data)
            req = httpx.Request("POST", "http://c" + url)
            if len(calls) < 3:
                raise httpx.ConnectError("coordinator unreachable", request=req)
            if url.endswith("/stale"):
                httpx.Response(409, request=req).raise_for_status()

    await worker.upload_checkpoint(Http(), "/jobs/j/checkpoints/5", path, {"epoch": 1})
    assert calls == [b"weights"] * 3  # two blips, then through

    calls.clear()
    with pytest.raises(httpx.HTTPStatusError):  # the coordinator said no: retrying won't help
        await worker.upload_checkpoint(Http(), "/stale", path, {})
    assert len(calls) == 3


async def test_worker_that_cannot_start_is_reported_at_once(tmp_path, monkeypatch):
    from slashcompute.common.protocol import StageFinished

    daemon, sent = _sandboxed_daemon(tmp_path, monkeypatch)

    async def no_sandbox(*args, **kwargs):
        raise FileNotFoundError("sandbox-exec")

    async def fetched(stage):
        pass

    monkeypatch.setattr(daemon, "_fetch_model", fetched)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_sandbox)
    await _started(daemon, _assignment(epoch=1))
    [finished] = [m for m in sent if isinstance(m, StageFinished)]
    # Not a stage stuck "loading" until the coordinator's 15-minute start timeout.
    assert finished.reason == "error" and "could not start the worker" in finished.detail
    assert daemon._stage is None and daemon.status == "idle"


# ------------------------------------------------------------ a model download never blocks the agent


def _fetch_pids(tmp_path):
    f = tmp_path / "fetch-pids"
    return [int(x) for x in f.read_text().split()] if f.exists() else []


def _gone(pid):
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _finished(sent):
    from slashcompute.common.protocol import StageFinished

    return [(m.reason, m.epoch) for m in sent if isinstance(m, StageFinished)]


async def test_cancel_during_model_fetch_returns_quickly_and_kills_the_fetch(tmp_path, monkeypatch):
    """A 7B download used to hold the agent's message loop for 10 minutes: the cancel (and
    every job assigned after it) sat unread, so the jobs showed "starting" and never ran."""
    import time

    from slashcompute.common.protocol import CancelStage

    daemon, sent = _sandboxed_daemon(tmp_path, monkeypatch, fetch=_SLOW_FETCH)
    stage = await daemon._start_stage(_assignment(epoch=1))
    await _until(lambda: stage.fetch_done)
    beat = daemon._heartbeat_msg()
    assert (beat.status, beat.phase) == ("loading", "fetching") and beat.fetch_total_bytes == 10**9
    assert daemon.opt.paths.read_status()["fetch_done_bytes"]
    [pid] = _fetch_pids(tmp_path)
    t0 = time.monotonic()
    await asyncio.wait_for(daemon._handle(CancelStage(job_id="j", epoch=1)), 10)
    assert time.monotonic() - t0 < 3
    assert _gone(pid) and stage.proc is None and stage.starter.done()
    assert _finished(sent) == [("cancelled", 1)]
    assert daemon._stage is None and daemon.status == "idle"
    assert daemon._heartbeat_msg().phase is None
    assert daemon.opt.paths.read_status()["fetch_done_bytes"] is None


async def test_cancel_right_after_assignment_never_starts_the_fetch(tmp_path, monkeypatch):
    from slashcompute.common.protocol import CancelStage

    daemon, sent = _sandboxed_daemon(tmp_path, monkeypatch, fetch=_SLOW_FETCH)
    await daemon._handle(_assignment(epoch=1))
    await daemon._handle(CancelStage(job_id="j", epoch=1))   # no chance for the start to run
    await asyncio.sleep(0.5)
    assert _fetch_pids(tmp_path) == [] and daemon._stage is None
    assert _finished(sent) == [("cancelled", 1)]


async def test_new_assignment_during_fetch_preempts_it(tmp_path, monkeypatch):
    import time

    daemon, sent = _sandboxed_daemon(tmp_path, monkeypatch, fetch=_SLOW_FETCH)
    first = await daemon._start_stage(_assignment(epoch=1))
    await _until(lambda: first.fetch_done)
    [pid] = _fetch_pids(tmp_path)
    t0 = time.monotonic()
    second = await asyncio.wait_for(daemon._start_stage(_assignment(epoch=2)), 10)
    try:
        assert time.monotonic() - t0 < 3
        assert _gone(pid) and daemon._stage is second
        assert (daemon.status, daemon.job_id, daemon.epoch) == ("loading", "j", 2)
        assert _finished(sent) == [("cancelled", 1)]
        await _until(lambda: second.fetch_done)               # the new one downloads
    finally:
        await daemon._cancel_stage()
    assert _finished(sent) == [("cancelled", 1), ("cancelled", 2)]


async def test_fetch_failure_is_reported_as_a_stage_error(tmp_path, monkeypatch):
    failing = ('import json, sys; print(json.dumps({"type": "error", '
               '"detail": "RuntimeError: CAS Client Error"})); sys.exit(1)')
    daemon, sent = _sandboxed_daemon(tmp_path, monkeypatch, fetch=failing)
    stage = await _started(daemon, _assignment(epoch=1))
    from slashcompute.common.protocol import StageFinished

    [finished] = [m for m in sent if isinstance(m, StageFinished)]
    assert finished.reason == "error" and "model fetch failed: RuntimeError: CAS Client Error" in finished.detail
    assert stage.proc is None and daemon._stage is None and daemon.status == "idle"


async def _agent_against(tmp_path, monkeypatch, on_message):
    """A real daemon.run() against a coordinator that welcomes it, assigns epoch 1 and hands
    every message it gets to ``on_message(ws, msg)``."""
    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import Welcome, dump, parse_agent_message

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)
    _patch_agent_children(tmp_path, monkeypatch, fetch=_SLOW_FETCH)
    got = []

    async def on_register(ws, n, reg):
        await ws.send(dump(Welcome(node_id="x", heartbeat_interval_s=0.1)))
        await ws.send(dump(_assignment(epoch=1)))
        async for raw in ws:
            msg = parse_agent_message(raw)
            got.append(msg)
            await on_message(ws, msg)

    server, url, _ = await _scripted_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True, sandbox=True))
    return daemon, asyncio.create_task(daemon.run()), server, got


async def test_shutdown_during_fetch_exits_promptly(tmp_path, monkeypatch):
    """Stop used to wait out the download (36 minutes on Oct 3), so the app said the training
    agent was "still stopping" and would not start it again."""
    import time

    from slashcompute.common.protocol import Heartbeat, StageFinished

    async def nothing(ws, msg):
        pass

    daemon, running, server, got = await _agent_against(tmp_path, monkeypatch, nothing)
    try:
        await _until(lambda: any(isinstance(m, Heartbeat) and m.phase == "fetching"
                                 and m.fetch_done_bytes for m in got))
        [pid] = _fetch_pids(tmp_path)
        t0 = time.monotonic()
        await asyncio.wait_for(daemon.shutdown(), 10)
        await asyncio.wait_for(running, 10)
        assert time.monotonic() - t0 < 4
        assert _gone(pid)
        assert [m.reason for m in got if isinstance(m, StageFinished)] == ["cancelled"]
        assert daemon.opt.paths.read_status()["status"] == "stopped"
    finally:
        if not running.done():
            running.cancel()
        server.close()


async def test_cancel_over_the_socket_is_handled_mid_fetch(tmp_path, monkeypatch):
    import time

    from slashcompute.common.protocol import CancelStage, Heartbeat, StageFinished, dump

    cancelled_at = []

    async def cancel_once_fetching(ws, msg):
        if not cancelled_at and isinstance(msg, Heartbeat) and msg.phase == "fetching":
            cancelled_at.append(time.monotonic())
            await ws.send(dump(CancelStage(job_id="j", epoch=1)))

    daemon, running, server, got = await _agent_against(tmp_path, monkeypatch, cancel_once_fetching)
    try:
        await _until(lambda: any(isinstance(m, StageFinished) for m in got))
        assert time.monotonic() - cancelled_at[0] < 3
        [finished] = [m for m in got if isinstance(m, StageFinished)]
        assert finished.reason == "cancelled"
        after = got.index(finished)
        await _until(lambda: any(isinstance(m, Heartbeat) and m.status == "idle" and m.phase is None
                                 for m in got[after:]))
        assert all(_gone(pid) for pid in _fetch_pids(tmp_path))
    finally:
        await daemon.shutdown()
        await asyncio.wait_for(running, 10)
        server.close()


async def test_in_process_stage_runs_only_after_prefetch(tmp_path, monkeypatch):
    from slashcompute.agent.daemon import AgentOptions, Daemon
    from slashcompute.common.protocol import CancelStage

    calls = []

    async def run_stage(ctx, emit):
        calls.append(ctx.assignment.epoch)
        await asyncio.sleep(30)

    monkeypatch.setattr("slashcompute.agent.daemon.run_stage", run_stage)
    _patch_agent_children(tmp_path, monkeypatch, fetch=_SLOW_FETCH)
    daemon = Daemon(AgentOptions(url="http://127.0.0.1:9942", home=tmp_path, localhost=True,
                                 sandbox=False))
    sent = []

    async def send(msg):
        sent.append(msg)

    daemon.send = send
    stage = await daemon._start_stage(_assignment(epoch=1))
    await _until(lambda: stage.fetch_done)
    assert calls == []                                    # not on this loop, mid-download
    await daemon._handle(CancelStage(job_id="j", epoch=1))
    await asyncio.sleep(0.2)
    assert calls == [] and _finished(sent) == [("cancelled", 1)]

    _patch_agent_children(tmp_path, monkeypatch, fetch=_INSTANT_FETCH)
    await _started(daemon, _assignment(epoch=2))
    await _until(lambda: calls == [2])
    await daemon._cancel_stage()
    assert _finished(sent) == [("cancelled", 1), ("cancelled", 2)]


def test_fetch_progress_counts_complete_and_partial_files(tmp_path):
    from slashcompute.agent.fetch import downloaded_bytes

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    expected = {"a": 100, "b": 50_000, "c": 7}
    (blobs / "a").write_bytes(b"x" * 100)                          # finished
    (blobs / "b.1234abcd.incomplete").write_bytes(b"x" * 4096)     # ours, half way
    (blobs / "c.0ld0ld00.incomplete").write_bytes(b"x" * 7)        # another process's
    (blobs / "zz.99999999.incomplete").write_bytes(b"x" * 4096)    # not a file we fetch
    done = downloaded_bytes(blobs, expected, ignore=frozenset({"c.0ld0ld00.incomplete"}))
    assert done == 100 + 4096
    (blobs / "b.1234abcd.incomplete").rename(blobs / "b")
    (blobs / "b").write_bytes(b"x" * 50_000)
    assert downloaded_bytes(blobs, expected, ignore=frozenset({"c.0ld0ld00.incomplete"})) == 50_100


def test_sweep_removes_only_unlocked_orphans(tmp_path, monkeypatch):
    from filelock import FileLock

    from slashcompute.agent import fetch

    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    repo, locks = fetch._cache_dirs("org/model")
    (repo / "blobs").mkdir(parents=True)
    locks.mkdir(parents=True)
    orphan = repo / "blobs" / "aaa.11111111.incomplete"     # its download was killed
    live = repo / "blobs" / "bbb.22222222.incomplete"       # another process is writing it
    orphan.write_bytes(b"x")
    live.write_bytes(b"y")
    with FileLock(str(locks / "bbb.lock")):
        removed = fetch.sweep_orphans("org/model")
    assert removed == [orphan] and not orphan.exists() and live.exists()


def test_fetch_child_dies_promptly_on_sigterm(tmp_path):
    """Stopping a download that is stuck on the network is a SIGTERM, not a 40-minute wait."""
    import os
    import socket
    import subprocess
    import sys
    import time

    import slashcompute

    hub = socket.socket()
    hub.bind(("127.0.0.1", 0))
    hub.listen(16)                       # accepts connections, never answers: a stalled hub
    env = {**os.environ, "HF_HOME": str(tmp_path / "hf"),
           "HF_ENDPOINT": f"http://127.0.0.1:{hub.getsockname()[1]}",
           "PYTHONPATH": str(Path(slashcompute.__file__).resolve().parents[1])}
    for k in ("HF_HUB_OFFLINE", "HF_HUB_CACHE"):
        env.pop(k, None)
    proc = subprocess.Popen([sys.executable, "-m", "slashcompute.agent.fetch", "org/model"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        time.sleep(1.5)
        assert proc.poll() is None, proc.stderr.read().decode()
        t0 = time.monotonic()
        proc.terminate()
        assert proc.wait(5) == 143 and time.monotonic() - t0 < 2
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        hub.close()


# ------------------------------------------------------------ sampled steps are kept until reported


class _Settling(_FakeSession):
    """A stage that records what it is told is settled, and holds no bundle in memory."""

    def __init__(self):
        self.settled = []

    def settle(self, step):
        self.settled.append(step)

    def save_bundle(self, step, dest):
        return False


def _reliable_daemon(tmp_path):
    """A daemon in a reliable session whose connection is down: what it sends waits."""
    from slashcompute.agent.daemon import AgentOptions, Daemon

    daemon = Daemon(AgentOptions(url="http://127.0.0.1:9930", home=tmp_path, localhost=True))
    daemon._reliable = True
    uploads = {}
    daemon.opt.http.put_bytes = lambda path, data, params=None, timeout=None: uploads.__setitem__(path, data)
    return daemon, uploads


async def test_a_stage_keeps_its_steps_until_the_coordinator_has_their_reports(tmp_path):
    from slashcompute.agent.daemon import _Stage

    daemon, _ = _reliable_daemon(tmp_path)
    session = _Settling()
    daemon._stage = _Stage(_assignment(), session=session)
    for step in (1, 2, 3):
        await daemon.send(_step(step))                       # no connection: they wait in the outbox
    assert session.settled == [] and len(daemon._unsettled) == 3
    daemon._acknowledged(2)                                  # it has read the first two
    assert session.settled == [2] and len(daemon._unsettled) == 1
    daemon._acknowledged(2)
    assert session.settled == [2]


async def test_resuming_a_session_settles_nothing_until_what_was_held_back_has_arrived(tmp_path):
    """The coordinator read a step's report, sampled it, and the agent dropped off before the
    request went out. On the way back its Welcome says how far it has read, then come the
    requests it kept. Letting the step go at the Welcome meant answering the request that
    follows with "bundle no longer held"."""
    from slashcompute.agent.daemon import _Stage
    from slashcompute.common.protocol import Ack, Welcome

    daemon, _ = _reliable_daemon(tmp_path)
    session = _Settling()
    daemon._stage = _Stage(_assignment(), session=session)
    await daemon.send(_step(1))

    class Socket:
        async def send(self, raw):
            pass

    await daemon._on_welcome(Socket(), Welcome(node_id="x", heartbeat_interval_s=30, session=True,
                                               resumed=True, last_seq=1, reconnect_grace_s=30))
    assert session.settled == [] and len(daemon._unsettled) == 1 and len(daemon._outbox) == 0
    await daemon._receive(Ack(upto=1))                       # after its held-back requests
    assert session.settled == [1] and not daemon._unsettled


async def test_without_acknowledgements_a_step_is_settled_once_sent(tmp_path):
    from slashcompute.agent.daemon import _Stage

    daemon, _ = _reliable_daemon(tmp_path)
    daemon._reliable = False                                 # an older coordinator: no session
    session = _Settling()
    daemon._stage = _Stage(_assignment(), session=session)
    await daemon.send(_step(4))
    assert session.settled == [4] and not daemon._unsettled


async def test_a_step_sampled_after_its_stage_ended_is_still_handed_over(tmp_path):
    """The last steps of a stage are sampled as it winds down. It used to have let go of
    everything by then and answered "bundle no longer held"."""
    from slashcompute.agent.daemon import _Stage
    from slashcompute.agent.worker import bundle_path

    daemon, uploads = _reliable_daemon(tmp_path)
    stage = daemon._stage = _Stage(_assignment(), session=_Settling())
    for step in (1, 2, 3):
        await daemon.send(_step(step))
    job_dir = daemon.opt.paths.job_dir("j", 1)
    for step in (2, 3):                                      # what the stage left for unreported steps
        bundle_path(job_dir, step).write_bytes(b"step-%d" % step)
    daemon._release(stage)
    sent = []

    async def send(msg):
        sent.append(msg)

    daemon.send = send
    await daemon._handle(_fetch("v3", step=3))
    await _until(lambda: "v3" in _bundle_replies(sent))
    assert _bundle_replies(sent)["v3"].error is None
    assert uploads == {"/verify/v3/bundle": b"step-3"}

    daemon._acknowledged(3)                                  # every report read, and 2 was not asked for
    assert not bundle_path(job_dir, 2).exists()
    assert bundle_path(job_dir, 3).exists()
    await daemon._handle(_fetch("v2", step=2))
    await _until(lambda: "v2" in _bundle_replies(sent))
    assert _bundle_replies(sent)["v2"].error == "bundle no longer held"
    assert _bundle_replies(sent)["v2"].error_kind == "not_held"


async def test_a_stage_that_has_just_ended_still_answers_from_its_ring(tmp_path):
    from slashcompute.agent.daemon import _Stage

    daemon, sent = _verify_daemon(tmp_path)
    uploads = {}
    daemon.opt.http.put_bytes = lambda path, data, params=None, timeout=None: uploads.__setitem__(path, data)
    stage = daemon._stage = _Stage(_assignment(), session=_HeldBundle())
    daemon._release(stage)                                   # its StageFinished went out
    await daemon._handle(_fetch("v1"))
    await _until(lambda: "v1" in _bundle_replies(sent))
    assert _bundle_replies(sent)["v1"].error is None and uploads == {"/verify/v1/bundle": b"bundle"}
    await daemon._handle(_fetch("v2", job_id="other"))
    await _until(lambda: "v2" in _bundle_replies(sent))
    assert _bundle_replies(sent)["v2"].error == "bundle no longer held"


async def test_a_new_session_keeps_what_the_old_one_may_still_be_asked_for(tmp_path, monkeypatch):
    """Back after the coordinator had dropped us, the bundles the old session had not settled
    were deleted at once. But the coordinator asks again for a step it sampled before: a Mac
    back a little late had nothing to hand over and lost the epoch so far. They are kept a
    while, then let go of (also with a coordinator from before this, which never asks again)."""
    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.agent.daemon import _Stage
    from slashcompute.agent.worker import bundle_path
    from slashcompute.common.protocol import Welcome

    monkeypatch.setattr(daemon_mod, "OLD_SESSION_KEEP_S", 0.5)
    daemon, uploads = _reliable_daemon(tmp_path)
    stage = daemon._stage = _Stage(_assignment(), session=_Settling())
    job_dir = daemon.opt.paths.job_dir("j", 1)
    for step in (1, 2):
        await daemon.send(_step(step))
        bundle_path(job_dir, step).write_bytes(b"step-%d" % step)
    daemon._release(stage)

    class Socket:
        async def send(self, raw):
            pass

    await daemon._on_welcome(Socket(), Welcome(node_id="x", heartbeat_interval_s=30, session=True))
    assert not daemon._unsettled                             # nothing to settle in this session
    sent = []

    async def send(msg):
        sent.append(msg)

    daemon.send = send
    await daemon._handle(_fetch("v2", step=2))               # asked again for a step it sampled
    await _until(lambda: "v2" in _bundle_replies(sent))
    assert _bundle_replies(sent)["v2"].error is None and uploads == {"/verify/v2/bundle": b"step-2"}
    assert bundle_path(job_dir, 1).exists()
    await _until(lambda: not bundle_path(job_dir, 1).exists())   # the old session's time is up
    assert bundle_path(job_dir, 2).exists()                  # asked for: it stays


async def test_a_step_whose_bundle_went_with_its_worker_is_not_reported(tmp_path):
    """A worker that dies takes the steps in its memory with it. Their reports, waiting for the
    connection, went out regardless when it came back; the coordinator sampled one, and the Mac
    lost the epoch so far for it. They are taken back instead: the coordinator never reads them,
    so it neither pays for those steps nor asks for them. A step left on disk is still reported."""
    from slashcompute.agent.daemon import _Stage
    from slashcompute.agent.worker import bundle_path
    from slashcompute.common.protocol import Welcome, parse_agent_message

    daemon, _ = _reliable_daemon(tmp_path)
    stage = daemon._stage = _Stage(_assignment(), session=_Settling())
    for step in (1, 2, 3):
        await daemon.send(_step(step))                       # cut off: they wait in the outbox
    bundle_path(daemon.opt.paths.job_dir("j", 1), 2).write_bytes(b"step-2")   # on disk already
    daemon._release(stage)
    daemon._sweep_bundles(stage)                             # its worker is gone
    assert list(daemon._unsettled.values()) == [("j", 1, 2)]
    replayed = []

    class Socket:
        async def send(self, raw):
            replayed.append(parse_agent_message(raw))

    await daemon._on_welcome(Socket(), Welcome(node_id="x", heartbeat_interval_s=30, session=True,
                                               resumed=True, last_seq=0, reconnect_grace_s=30))
    assert [m.step for m in replayed] == [2]


# A sandboxed worker whose stage is inside one long compute call (it holds the event loop), and
# that holds the sampled step 3 and the unreported step 5.
_BUSY_WORKER = """
import asyncio, time
from slashcompute.agent import worker
from slashcompute.common.protocol import StageReady


class Ring:
    def __init__(self, job_dir):
        self.job_dir = job_dir

    def save_bundle(self, step, path):
        if step != 3:
            return False
        path.write_bytes(b"bundle-3")
        return True

    def keep_unsettled(self):
        (self.job_dir / "bundle_5.safetensors").write_bytes(b"unreported-5")


async def run_stage(ctx, emit):
    asg = ctx.assignment
    ctx.session.compute = Ring(ctx.job_dir)
    await emit(StageReady(job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx))
    while True:
        time.sleep(60)
        await asyncio.sleep(0)

worker.run_stage = run_stage
worker._stdio_app()
"""


async def test_a_worker_deep_in_a_compute_call_still_hands_over_a_sampled_step(tmp_path, monkeypatch):
    """A sandboxed worker answered between two compute calls, which on a big model can take more
    than a minute: the daemon gave up and told the coordinator the step was no longer held,
    though the worker had it. The worker answers from a thread of its own now."""
    import sys

    from slashcompute.agent import daemon as daemon_mod

    monkeypatch.setattr(daemon_mod, "BUNDLE_ANSWER_TIMEOUT_S", 3.0)
    daemon, sent, uploads = _bundle_daemon(
        tmp_path, monkeypatch, wrap=lambda cmd, *_: [sys.executable, "-c", _BUSY_WORKER, *cmd[3:]])
    stage = await _started(daemon, _assignment())
    try:
        await _until(lambda: stage.ready, 30)
        await daemon._handle(_fetch("v1"))                   # mid compute call
        await _until(lambda: "v1" in _bundle_replies(sent), 30)
        reply = _bundle_replies(sent)["v1"]
        assert reply.error is None and uploads == {"/verify/v1/bundle": b"bundle-3"}
        assert stage.proc.returncode is None
    finally:
        stage.proc.kill()
        await daemon._cancel_stage()


async def test_a_worker_stopped_in_the_middle_of_a_compute_call_leaves_its_unreported_steps_on_disk(
        tmp_path, monkeypatch):
    """A worker in a compute call does not get to its SIGTERM handler before it is killed (5 s
    on), so the steps in its memory went with it. It is asked to put them on disk first, which
    its stdin thread does at once."""
    import sys

    daemon, _, _ = _bundle_daemon(
        tmp_path, monkeypatch, wrap=lambda cmd, *_: [sys.executable, "-c", _BUSY_WORKER, *cmd[3:]])
    daemon._unsettled[1] = ("j", 1, 5)                       # its report not acknowledged yet
    stage = await _started(daemon, _assignment())
    await _until(lambda: stage.ready, 30)
    await asyncio.wait_for(daemon._cancel_stage(), 15)
    assert stage.proc.returncode == -9                       # killed: no handler ran
    path = daemon.opt.paths.job_dir("j", 1) / "bundle_5.safetensors"
    assert path.read_bytes() == b"unreported-5"


@pytest.mark.parametrize("wait_s", [None, 1.0])
async def test_a_worker_that_does_not_answer_is_not_said_to_have_let_go_of_the_step(
        tmp_path, monkeypatch, wait_s):
    """No answer is not an answer that the step is gone: "bundle no longer held" went out for a
    worker that had not answered yet. It waits as long as the coordinator says it waits (an
    older coordinator says nothing: BUNDLE_ANSWER_TIMEOUT_S), then says it had no answer."""
    from slashcompute.agent import daemon as daemon_mod
    from slashcompute.common.protocol import VerifyFetch

    monkeypatch.setattr(daemon_mod, "BUNDLE_ANSWER_TIMEOUT_S", 0.5)
    daemon, sent, uploads = _bundle_daemon(tmp_path, monkeypatch, wrap=False)   # reads nothing
    stage = await _started(daemon, _assignment())
    try:
        await daemon._handle(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3,
                                         wait_s=wait_s))
        await _until(lambda: "v1" in _bundle_replies(sent), 10)
        reply = _bundle_replies(sent)["v1"]
        assert reply.error == "the stage did not answer in time" and reply.error_kind is None
        assert not uploads and stage.proc.returncode is None
    finally:
        await daemon._cancel_stage()


# A sandboxed worker that, like StageCompute.release_ring, leaves an unreported step on disk when
# its stage ends.
_RELEASING_WORKER = """
import asyncio
from slashcompute.agent import worker
from slashcompute.common.protocol import StageReady


async def run_stage(ctx, emit):
    asg = ctx.assignment
    await emit(StageReady(job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx))
    try:
        await asyncio.Event().wait()
    finally:
        (ctx.job_dir / "bundle_5.safetensors").write_bytes(b"unreported-5")

worker.run_stage = run_stage
worker._stdio_app()
"""


async def test_stopping_a_sandboxed_worker_leaves_its_unreported_steps_on_disk(tmp_path, monkeypatch):
    """A stage that is stopped leaves the steps whose reports the coordinator has not
    acknowledged on disk. In-process it did; a sandboxed worker died of the SIGTERM with them in
    its memory, so a step sampled from them could no longer be handed over (the agent stops its
    stage when its reconnect window runs out, which is when such steps are most likely)."""
    import sys

    from slashcompute.common.protocol import StageFinished

    daemon, sent, _ = _bundle_daemon(
        tmp_path, monkeypatch,
        wrap=lambda cmd, *_: [sys.executable, "-c", _RELEASING_WORKER, *cmd[3:]])
    daemon._unsettled[1] = ("j", 1, 5)                       # its report not acknowledged yet
    stage = await _started(daemon, _assignment())
    await _until(lambda: stage.ready, 30)
    await asyncio.wait_for(daemon._cancel_stage(), 10)
    assert stage.proc.returncode == 0
    path = daemon.opt.paths.job_dir("j", 1) / "bundle_5.safetensors"
    assert path.read_bytes() == b"unreported-5"
    assert [m.reason for m in sent if isinstance(m, StageFinished)] == ["cancelled"]


async def test_stopping_waits_for_the_coordinator_to_ask_for_the_last_step(tmp_path, monkeypatch):
    """Stop contributing drained the stage and hung up at once. The coordinator samples a step
    when it reads its report: asked a moment later, the agent was gone, and a Mac that stopped
    in good order was treated as having kept the step back."""
    from slashcompute.agent.daemon import AgentOptions, Daemon, _Stage
    from slashcompute.common.protocol import (
        Ack, StepMetrics, VerifyBundleReady, VerifyFetch, Welcome, dump, parse_agent_message,
    )

    monkeypatch.setattr("slashcompute.agent.daemon.benchmark", _fake_profile)
    got = []

    async def on_register(ws, n, reg):
        await ws.send(dump(Welcome(node_id="x", heartbeat_interval_s=30, session=True,
                                   reconnect_grace_s=30)))
        async for raw in ws:
            msg = parse_agent_message(raw)
            got.append(msg)
            if isinstance(msg, StepMetrics):
                await asyncio.sleep(0.3)                     # busy: it reads the report a little late
                await ws.send(dump(VerifyFetch(verify_id="v9", job_id="j", epoch=1, stage_idx=0,
                                               step=msg.step, seq=1)))
            if getattr(msg, "seq", None) is not None:
                await ws.send(dump(Ack(upto=msg.seq)))

    server, url, _ = await _scripted_coordinator(on_register)
    daemon = Daemon(AgentOptions(url=url, home=tmp_path, localhost=True))
    uploads = {}
    daemon.opt.http.put_bytes = lambda path, data, params=None, timeout=None: uploads.__setitem__(path, data)
    running = asyncio.create_task(daemon.run())
    try:
        await _until(lambda: daemon._reliable and daemon._ws is not None)
        stage = daemon._stage = _Stage(_assignment(), session=_HeldBundle())
        await daemon.send(_step(7))                          # its last step
        daemon._release(stage)                               # and the stage is over
        await asyncio.wait_for(daemon.shutdown(), 10)
        await asyncio.wait_for(running, 10)
        assert uploads == {"/verify/v9/bundle": b"bundle"}
        ready = [m for m in got if isinstance(m, VerifyBundleReady)]
        assert len(ready) == 1 and ready[0].error is None
    finally:
        if not running.done():
            running.cancel()
        server.close()


# ------------------------------------------------------------ replay-transfer-failure-erases-earnings-b83f
# Scan finding replay-transfer-failure-erases-earnings-b83f: a bundle upload answered with a server
# error (the coordinator's own 500, a proxy's 502, 503 or 504, a 429) was tried once and reported
# as a plain error, which the coordinator takes as the Mac keeping the step back: what it earned in
# the epoch so far, and a strike, for an outage that was not its doing. And every try but its
# connect kept the client's 120 s timeout, so the last one could run two minutes past the wait.


def _answering(statuses, calls):
    """An upload that the n-th try finds answered with the HTTP status ``statuses[n]`` (past the
    end, the last one; None: it gets through)."""
    import httpx

    def put_bytes(path, data, params=None, timeout=None):
        calls.append(timeout)
        answer = statuses[min(len(calls), len(statuses)) - 1]
        if answer is not None:
            req = httpx.Request("POST", "http://c" + path)
            httpx.Response(answer, request=req).raise_for_status()

    return put_bytes


def _quick_retries(monkeypatch, margin=0.1):
    """Pauses between tries of 0.01 s, the last try ``margin`` before the coordinator's wait ends."""
    from slashcompute.agent import daemon as daemon_mod

    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_RETRY_DELAYS_S", (0.01, 0.01, 0.01, 0.01))
    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_STEADY_DELAY_S", 0.01)
    monkeypatch.setattr(daemon_mod, "BUNDLE_UPLOAD_MARGIN_S", margin)


@pytest.mark.parametrize("status", [500, 502, 503, 504, 429, 408])
async def test_a_bundle_upload_answered_with_a_server_error_is_tried_again_and_gets_through(
        tmp_path, monkeypatch, status):
    _quick_retries(monkeypatch)
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    calls = []
    daemon.opt.http.put_bytes = _answering([status, status, None], calls)
    await daemon._handle(_fetch("v1"))
    await _until(lambda: _bundle_replies(sent))
    reply = _bundle_replies(sent)["v1"]
    assert len(calls) == 3                                      # two server errors, then through
    assert reply.error is None and reply.error_kind is None and reply.path
    assert daemon._uploads == 0


@pytest.mark.parametrize("wait_s", [0.4, None])
async def test_a_server_error_that_lasts_is_reported_as_not_getting_through_never_as_a_refusal(
        tmp_path, monkeypatch, wait_s):
    """Tried for as long as the coordinator waits, or on the fixed schedule for one that does
    not say how long (an older coordinator, which reads "unreachable" as still waiting)."""
    import time

    from slashcompute.common.protocol import VerifyFetch

    _quick_retries(monkeypatch)
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    calls = []
    daemon.opt.http.put_bytes = _answering([503], calls)
    start = time.monotonic()
    await daemon._handle(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3,
                                     wait_s=wait_s))
    await _until(lambda: _bundle_replies(sent), 5)
    reply = _bundle_replies(sent)["v1"]
    assert reply.error_kind == "unreachable" and "503" in reply.error and reply.path is None
    if wait_s is None:
        assert len(calls) == 5                                  # the fixed schedule
    else:
        assert len(calls) > 5 and time.monotonic() - start < wait_s
    assert daemon._uploads == 0


@pytest.mark.parametrize("status", [400, 403, 404, 409, 413])
async def test_an_answer_that_turns_the_bundle_down_is_still_tried_once_and_final(
        tmp_path, monkeypatch, status):
    _quick_retries(monkeypatch)
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    calls = []
    daemon.opt.http.put_bytes = _answering([status], calls)
    await daemon._handle(_fetch("v1"))
    await _until(lambda: _bundle_replies(sent))
    reply = _bundle_replies(sent)["v1"]
    assert len(calls) == 1 and reply.error_kind is None and str(status) in reply.error


async def test_no_try_of_a_bundle_upload_runs_past_the_coordinators_wait(tmp_path, monkeypatch):
    """The last try kept the client's own timeout (120 s) once connected: a transfer that stalled
    went on two minutes past the wait, while the coordinator settled the step as not handed over
    and turned the late upload away. Every part of each try's timeout is cut to what is left."""
    import threading
    import time

    import httpx

    from slashcompute.common.protocol import VerifyFetch

    _quick_retries(monkeypatch)
    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    released, tries = threading.Event(), []

    def put_bytes(path, data, params=None, timeout=None):
        tries.append((time.monotonic(), timeout))
        req = httpx.Request("POST", "http://c" + path)
        if len(tries) < 3:
            raise httpx.ConnectError("connection refused", request=req)
        released.wait(timeout.read)                             # sent, and no answer comes
        raise httpx.ReadTimeout("timed out", request=req)

    daemon.opt.http.put_bytes = put_bytes
    wait_s = 0.4
    start = time.monotonic()
    try:
        await daemon._handle(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3,
                                         wait_s=wait_s))
        await _until(lambda: _bundle_replies(sent), 3)
    finally:
        released.set()
    assert time.monotonic() - start < wait_s + 0.3
    assert _bundle_replies(sent)["v1"].error_kind == "unreachable" and len(tries) == 3
    for at, timeout in tries:
        assert max(timeout.connect, timeout.read, timeout.write, timeout.pool) <= (
            start + wait_s - at + 0.2)


async def test_a_bundle_asked_for_once_the_wait_is_over_is_not_sent(tmp_path):
    """Asked again after the coordinator's wait has run out (it says 0 s): nothing it sends can
    arrive in time, so it does not try, and says it could not get the bundle through."""
    from slashcompute.common.protocol import VerifyFetch

    daemon, sent = _verify_daemon(tmp_path)
    daemon._stage = _held_stage()
    calls = []
    daemon.opt.http.put_bytes = _answering([None], calls)
    await daemon._handle(VerifyFetch(verify_id="v1", job_id="j", epoch=1, stage_idx=0, step=3,
                                     wait_s=0.0))
    await _until(lambda: _bundle_replies(sent))
    assert calls == [] and _bundle_replies(sent)["v1"].error_kind == "unreachable"
