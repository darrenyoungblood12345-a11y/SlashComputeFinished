"""Training pays a node only once the steps sampled from its epoch have been checked.

A step is charged to its job at once but held for the node. A failed replay returns the whole
hold to the job, a node that keeps back a sampled step is paid nothing it was held for so far, a
sampled step nobody could check is not paid, and what is left is paid when the epoch has ended
with nothing of it still being checked.
"""

from __future__ import annotations

import asyncio
import itertools
import random
import secrets
import sqlite3
import threading
import time
from contextlib import closing

import httpx
import mlx.core as mx
import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from slashcompute.common import protocol as P
from slashcompute.common.config import EngineConfig
from slashcompute.community.credits import POT_ID, InsufficientCredits
from slashcompute.coordinator.app import create_app
from slashcompute.coordinator.core import Coordinator
from slashcompute.coordinator.db import (
    Checkpoint, EarningHold, Job, JobAccount, Node, StageRun, User, Verification, now,
)
from slashcompute.coordinator.partitioner import StagePlan
from slashcompute.coordinator.registry import Assignment
from slashcompute.coordinator.scheduler import EpochState
from slashcompute.jobs import LoraFinetuneSpec
from slashcompute.metering import stage_step_flops
from slashcompute.pipeline.data import load_examples, make_batch
from slashcompute.pipeline.model_profile import profile_model
from slashcompute.transport.serialization import digest

SEQ = 6          # padded length of the rows in a sampled step
BUDGET = 1e12


def _config(tmp_path, **kw) -> EngineConfig:
    return EngineConfig(home=tmp_path / "home", scheduler_tick_s=0.05, verify_rate=0.0, **kw)


@pytest.fixture
def core(tmp_path):
    return Coordinator(_config(tmp_path))


def _member(core, name):
    """An account that has accepted the terms, and a session for it."""
    user = User(id=secrets.token_hex(8), email=f"{name}@lan.test", password_hash="-", name=name,
                accepted_terms_at=now())
    core.db.add(user)
    return user, core.auth._issue(user)[1]


def _device(mem=8 << 30):
    return P.DeviceProfile(
        chip="test", memory_total_bytes=mem, memory_available_bytes=mem,
        working_set_bytes=mem, memory_contrib_bytes=mem,
        matmul_tflops=1.0, mem_bandwidth_gbps=100.0,
    )


class Pool:
    """A job running as one stage on ``worker``, paid for by ``requester``; ``checker`` is an
    idle Mac of another account that can replay its steps."""

    def __init__(self, core, tiny_model, tiny_dataset):
        self.core = core
        self.sent: dict[str, list] = {}
        self.requester, _ = _member(core, "requester")
        self.host, self.host_token = _member(core, "host")
        self.other, self.other_token = _member(core, "other")
        core.credits.contribute(self.requester.id, BUDGET)
        self.job = core.submit(LoraFinetuneSpec(
            model=str(tiny_model), dataset_path=str(tiny_dataset), steps=20, batch_size=2,
            microbatches=1, lora_rank=4, min_stages=1))
        core.credits.reserve_job(self.requester.id, self.job.id, BUDGET / 2)
        self.job.profile = profile_model(self.job.spec.model)
        layers = self.job.profile.num_layers
        self.job.current = EpochState(epoch=1, plans=[StagePlan(0, "worker", 0, layers, 0)])
        self.job.row.status, self.job.row.epoch = "running", 1
        core.db.save(self.job.row)
        core.db.add(StageRun(job_id=self.job.id, epoch=1, stage_idx=0, node_id="worker",
                             layer_start=0, layer_end=layers))
        # What an honest stage reports for a step whose rows are SEQ long.
        self.cost = stage_step_flops(self.job.profile, 0, layers, 2 * SEQ, SEQ, True)

    async def join(self, node_id, token, mem=8 << 30, session=None):
        """Register ``node_id``; with ``session``, in a reliable session (the same one again
        resumes it)."""
        async def send(msg):
            self.sent.setdefault(node_id, []).append(msg)

        await self.core.on_register(P.Register(
            node_id=node_id, name=node_id, device=_device(mem), data_host="127.0.0.1",
            data_port=9700, gpu_percent=50, session_token=token, session_id=session), send)
        self.core.registry.get(node_id).canary_passed = True
        return self.core.registry.get(node_id)

    def tensors(self, step):
        mx.random.seed(step)
        x = mx.random.randint(0, 50, (2, SEQ))
        return {"x_in": x, "out": mx.random.normal((2, SEQ, 8))}

    async def step(self, step, flops=None):
        t = self.tensors(step)
        await self.core._on_step("worker", P.StepMetrics(
            job_id=self.job.id, epoch=1, stage_idx=0, step=step, loss=1.0,
            in_digest=digest(t["x_in"]), out_digest=digest(t["out"]),
            usage=P.UsageSample(flops=self.cost if flops is None else flops, tokens=2 * SEQ,
                                peak_mem_bytes=1, resident_mem_bytes=1, mem_byte_seconds=1.0,
                                wall_s=1.0, busy_s=0.5)))

    async def sample(self, step) -> str:
        return await self.core.verification.request_replay(self.job, "worker", 1, 0, step)

    async def hand_over(self, vid, step, error=None):
        verification = self.core.verification
        if error is None:
            mx.save_safetensors(str(verification.bundle_path(vid)), self.tensors(step))
        await verification.on_bundle_ready("worker", P.VerifyBundleReady(
            verify_id=vid, job_id=self.job.id, stage_idx=0, step=step,
            path=None if error else "bundle", error=error))

    async def replay(self, vid, step, *, agrees=True):
        """The checker replays the step and reports an output that agrees with the worker's or not."""
        verification = self.core.verification
        await verification.tick()                    # hands the queued replay to the checker
        assert self.status(vid) == "running"
        out = self.tensors(step)["out"]
        mx.save_safetensors(str(verification.result_path(vid)),
                            {"out": out if agrees else out + 1.0})
        await verification.on_result("checker", P.VerifyResult(verify_id=vid, kind="replay"))

    def status(self, vid):
        return self.core.db.get(Verification, vid).status

    def hold(self) -> EarningHold:
        with self.core.db.session() as s:
            return s.exec(select(EarningHold).where(EarningHold.job_id == self.job.id)).one()

    def spent(self) -> float:
        return self.core.credits.job_account(self.job.id).spent_flops

    def book(self) -> float:
        """Every FLOP there is: balances, open reservations and what is held for nodes."""
        credits = self.core.credits
        ids = [self.requester.id, self.host.id, self.other.id, POT_ID]
        return (sum(credits.balance(i) + credits.reserved_in_flight(i) for i in ids)
                + sum(h.flops for h in credits.open_holds()))

    def end_epoch(self):
        self.job.current.closed = True
        self.core.recovery._close_stage_run(self.job.id, 1, 0, "done")


@pytest.fixture
async def pool(core, tiny_model, tiny_dataset):
    p = Pool(core, tiny_model, tiny_dataset)
    await p.join("worker", p.host_token)
    await p.join("checker", p.other_token)
    await core.read_rows(p.job)     # as on a pool, done before the first step is reported
    return p


async def test_a_held_step_cannot_be_spent(pool):
    credits = pool.core.credits
    await pool.step(1)
    assert pool.spent() == pytest.approx(pool.cost)             # the job is charged at once
    assert credits.pending_earnings(pool.host.id) == pytest.approx(pool.cost)
    assert credits.balance(pool.host.id) == 0.0
    with pytest.raises(InsufficientCredits):
        credits.reserve_job(pool.host.id, "another-job", pool.cost / 2)
    assert pool.core.verification.settle_holds() == 0           # its epoch is still running


async def test_a_replay_that_passes_is_paid_once_the_epoch_has_ended(pool):
    credits, verification = pool.core.credits, pool.core.verification
    await pool.step(1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    pool.end_epoch()
    assert verification.settle_holds() == 0                     # a sampled step is still unchecked
    assert credits.balance(pool.host.id) == 0.0
    await pool.replay(vid, 1, agrees=True)
    assert pool.status(vid) == "passed"
    assert verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(pool.cost)
    assert credits.pending_earnings(pool.host.id) == 0.0
    assert verification.settle_holds() == 0                     # paid once


async def test_a_failed_replay_returns_the_whole_epoch_to_the_job(pool):
    """It used to mark the step ``disputed`` and nothing else: the node kept every FLOP."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    vid = await pool.sample(3)
    await pool.hand_over(vid, 3)
    await pool.replay(vid, 3, agrees=False)

    assert pool.status(vid) == "failed"
    assert (pool.hold().status, pool.hold().flops) == ("forfeited", 0.0)
    assert pool.hold().forfeited_flops == pytest.approx(3 * pool.cost)
    assert pool.spent() == pytest.approx(0.0)                    # all three steps, not just the sampled one
    assert credits.lifetime_spent(pool.requester.id) == pytest.approx(0.0)
    assert core.registry.get("worker").canary_passed is False   # gets no more work
    assert pool.job.current.closed and pool.job.row.status == "recovering"
    assert any(isinstance(m, P.CancelStage) for m in pool.sent["worker"])
    assert core.verification.settle_holds() == 0
    assert credits.lifetime_earned(pool.host.id) == 0.0
    assert pool.book() == pytest.approx(before)


async def test_a_node_caught_out_bills_nothing_more_in_that_epoch(pool):
    await pool.step(1)
    assert pool.core.credits.forfeit_hold(pool.job.id, 1, "worker") == pytest.approx(pool.cost)
    assert pool.core.credits.hold_step(pool.job.id, 1, "worker", pool.host.id, pool.cost,
                                       stage_idx=0, step=2) == 0.0
    assert pool.spent() == pytest.approx(0.0)


async def test_a_replay_failing_after_the_job_ended_still_refunds_the_requester(pool):
    core, credits = pool.core, pool.core.credits
    start = credits.balance(pool.requester.id) + credits.reserved_in_flight(pool.requester.id)
    await pool.step(1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    await core.cancel_job(pool.job)                             # settles: the unspent rest goes back
    assert credits.balance(pool.requester.id) == pytest.approx(start - pool.cost)
    assert core.verification.settle_holds() == 0                # the replay is still waiting

    core.registry.get("worker").assignment = None
    await pool.replay(vid, 1, agrees=False)
    assert credits.balance(pool.requester.id) == pytest.approx(start)
    assert credits.reserved_in_flight(pool.requester.id) == 0.0
    assert credits.lifetime_earned(pool.host.id) == 0.0


async def test_a_step_billed_above_what_its_rows_cost_fails_its_replay(pool):
    """The ceiling allows every row to be as long as the job permits. A node that claims it
    for short rows computes the right output and still overcharges."""
    core = pool.core
    ceiling = core._max_step_flops(pool.job, pool.job.current, 0)
    assert ceiling > pool.cost * 2
    await pool.step(1, flops=ceiling)
    assert pool.spent() == pytest.approx(_row_cost(pool.job, 1))  # what the step's rows cost
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    await pool.replay(vid, 1, agrees=True)
    row = core.db.get(Verification, vid)
    assert row.status == "failed" and row.detail.startswith("billed")
    assert pool.spent() == pytest.approx(0.0)
    assert pool.hold().status == "forfeited"


async def test_keeping_back_a_sampled_step_costs_what_was_held_so_far(pool):
    """Answering every sampled step with an error used to be a free way never to be checked,
    and at the price of that one step it still paid: nineteen made-up steps for one given up."""
    core, credits = pool.core, pool.core.credits
    for step in (1, 2, 3):
        await pool.step(step)
    first = await pool.sample(1)
    await pool.hand_over(first, 1, error="bundle no longer held")
    assert pool.status(first) == "refused"
    assert pool.spent() == pytest.approx(0.0)                    # all three, not just the one asked for
    assert credits.pending_earnings(pool.host.id) == 0.0
    assert core.registry.get("worker").canary_passed is True    # not yet treated as a cheat
    assert not pool.job.current.closed
    await pool.step(4)                                          # and it can go on earning
    assert credits.pending_earnings(pool.host.id) == pytest.approx(pool.cost)

    second = await pool.sample(4)
    await pool.hand_over(second, 4, error="bundle no longer held")
    assert pool.status(second) == "refused"
    assert pool.hold().status == "forfeited" and pool.spent() == pytest.approx(0.0)
    assert core.registry.get("worker").canary_passed is False
    assert pool.job.current.closed


async def test_a_bundle_that_is_not_what_the_node_committed_to_is_a_failed_check(pool):
    await pool.step(1)
    vid = await pool.sample(1)
    mx.save_safetensors(str(pool.core.verification.bundle_path(vid)), pool.tensors(2))
    await pool.core.verification.on_bundle_ready("worker", P.VerifyBundleReady(
        verify_id=vid, job_id=pool.job.id, stage_idx=0, step=1, path="bundle"))
    assert pool.status(vid) == "failed"
    assert pool.hold().status == "forfeited" and pool.spent() == pytest.approx(0.0)


async def test_stopping_its_stage_does_not_excuse_a_sampled_step(pool):
    """A stage that had stopped used to owe nothing. A stage stops whenever its node likes: a
    node asked for a step it had made up ended its stage, answered that the bundle was gone,
    and was paid for the whole epoch. An honest agent keeps the bundle past the end of its
    stage, until the coordinator has had the step's report."""
    core, credits = pool.core, pool.core.credits
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(2)
    pool.job.current.finished[0] = "error"
    await pool.hand_over(vid, 2, error="bundle no longer held")
    assert pool.status(vid) == "refused"
    assert credits.pending_earnings(pool.host.id) == 0.0
    pool.end_epoch()
    core.verification.settle_holds()
    assert credits.balance(pool.host.id) == 0.0
    assert credits.lifetime_earned(pool.host.id) == 0.0
    assert pool.spent() == pytest.approx(0.0)


async def test_a_bundle_that_never_comes_counts_as_kept_back(pool):
    core = pool.core
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(1)
    await core.verification.tick()
    assert pool.status(vid) == "fetching"                       # still within its time
    core.cfg.verify_fetch_timeout_s = 0.0
    await core.verification.tick()
    assert pool.status(vid) == "refused"
    assert pool.spent() == pytest.approx(0.0)


async def _cannot_upload(pool, vid, step, kind="unreachable"):
    """The worker reports that it could not hand the bundle over, and why (``kind``)."""
    await pool.core.verification.on_bundle_ready("worker", P.VerifyBundleReady(
        verify_id=vid, job_id=pool.job.id, stage_idx=0, step=step,
        error="bundle upload failed: [Errno 61] Connection refused", error_kind=kind))


async def test_a_bundle_that_could_not_reach_the_coordinator_is_still_waited_for(pool):
    """An upload that failed was taken as a refusal on the spot: a network blip cost the Mac
    everything it had earned in the epoch so far, although it still had the bundle."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    vid = await pool.sample(2)
    await _cannot_upload(pool, vid, 2)
    assert pool.status(vid) == "fetching"                       # still asked for
    assert credits.pending_earnings(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)
    await pool.hand_over(vid, 2)                                # and it gets through in time
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


@pytest.mark.parametrize("kind", [None, "not_held", "a_later_kind"])
async def test_any_other_bundle_error_is_still_a_step_kept_back_at_once(pool, kind):
    """An older agent says nothing of why (None), "not_held" says the bundle is gone, and a kind
    this coordinator does not know is read the way every error was read before."""
    for step in (1, 2):
        await pool.step(step)
    vid = await pool.sample(2)
    await _cannot_upload(pool, vid, 2, kind)
    assert pool.status(vid) == "refused"
    assert pool.spent() == pytest.approx(0.0)
    assert pool.core.credits.pending_earnings(pool.host.id) == 0.0


async def test_a_node_whose_uploads_never_get_through_is_still_caught(pool):
    """Waiting is not an excuse: answering every sampled step with "could not upload" ends the
    way keeping them back does."""
    core = pool.core
    for step in (1, 2, 3):
        await pool.step(step)
    one, two = await pool.sample(1), await pool.sample(2)
    await _cannot_upload(pool, one, 1)
    await _cannot_upload(pool, two, 2)
    core.cfg.verify_fetch_timeout_s = 0.0
    await core.verification.tick()
    assert (pool.status(one), pool.status(two)) == ("refused", "refused")
    assert core.registry.get("worker").canary_passed is False
    assert pool.job.current.closed and pool.hold().status == "forfeited"


class _BundleEndpoint:
    """The coordinator's bundle upload as the worker's agent reaches it: the first ``failures``
    uploads do not get through, and with ``status`` the coordinator answers that instead."""

    def __init__(self, pool, failures=0, status=None):
        self.pool, self.failures, self.status, self.calls = pool, failures, status, 0

    def put_bytes(self, path, data, params=None, timeout=None):
        self.calls += 1
        req = httpx.Request("POST", "http://coordinator" + path)
        if self.calls <= self.failures:
            raise httpx.ConnectError("connection refused", request=req)
        if self.status is not None:
            httpx.Response(self.status, request=req).raise_for_status()
        self.pool.core.verification.store_bundle(path.split("/")[2], data)


def _worker_agent(pool, tmp_path, monkeypatch, endpoint, session=None):
    """The worker's agent: its stage still holds every step (or what ``session`` holds), its
    uploads go to ``endpoint`` and its reports straight to the coordinator. Its pauses between
    tries (2, 4, 8, 16, then every 15 s) take 0.01 s each here."""
    from slashcompute.agent import daemon as agent

    monkeypatch.setattr(agent, "BUNDLE_UPLOAD_RETRY_DELAYS_S", (0.01, 0.01, 0.01, 0.01))
    monkeypatch.setattr(agent, "BUNDLE_UPLOAD_STEADY_DELAY_S", 0.01)
    monkeypatch.setattr(agent, "BUNDLE_UPLOAD_MARGIN_S", 0.1)
    worker = agent.Daemon(agent.AgentOptions(url="http://127.0.0.1:9930", home=tmp_path / "agent",
                                             localhost=True))
    worker.opt.http.put_bytes = endpoint.put_bytes

    async def send(msg):
        await pool.core.verification.on_bundle_ready("worker", msg)

    worker.send = send

    class Ring:
        def save_bundle(self, step, dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(str(dest), pool.tensors(step))
            return True

    layers = pool.job.profile.num_layers
    worker._stage = agent._Stage(P.StageAssignment(
        job_id=pool.job.id, epoch=1, stage_idx=0, num_stages=1, layer_start=0, layer_end=layers,
        num_layers=layers, spec=pool.job.spec, checkpoint_every=25, verify_ring_size=8),
        session=session or Ring())
    return worker


async def _asked(pool, worker, step) -> str:
    """Sample ``step`` and let the worker's agent answer, retries and all."""
    vid = await pool.sample(step)
    [fetch] = [m for m in pool.sent["worker"] if isinstance(m, P.VerifyFetch) and m.verify_id == vid]
    await worker._handle(fetch)
    await asyncio.wait_for(asyncio.gather(*worker._tasks), 10)
    return vid


async def test_a_bundle_upload_that_fails_to_connect_is_retried_and_nothing_is_lost(
        pool, tmp_path, monkeypatch):
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    endpoint = _BundleEndpoint(pool, failures=2)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.calls == 3 and pool.status(vid) == "queued"
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_an_outage_of_a_minute_still_ends_with_the_bundle_delivered_and_paid(
        pool, tmp_path, monkeypatch):
    """The agent gave up after five tries, about 30 s, while the coordinator waits 120 s for the
    bundle: a minute without a connection cost the Mac the epoch. Six failures are that minute."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    endpoint = _BundleEndpoint(pool, failures=6)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.calls == 7 and pool.status(vid) == "queued"
    assert credits.pending_earnings(pool.host.id) == pytest.approx(3 * pool.cost)
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_bundle_upload_that_never_connects_costs_what_a_step_kept_back_costs_once(
        pool, tmp_path, monkeypatch):
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    core.cfg.verify_fetch_timeout_s = 0.5                       # what the agent is told it has
    endpoint = _BundleEndpoint(pool, failures=1000)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.calls > 5 and pool.status(vid) == "fetching"   # tried for all of it
    assert credits.pending_earnings(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)

    core.cfg.verify_fetch_timeout_s = 0.0                       # the coordinator's wait runs out
    await core.verification.tick()
    assert pool.status(vid) == "refused"
    assert pool.spent() == pytest.approx(0.0) and credits.pending_earnings(pool.host.id) == 0.0
    assert core.registry.get("worker").canary_passed is True    # one step kept back, as before
    assert not pool.job.current.closed
    await pool.step(4)
    await core.verification.tick()
    assert credits.pending_earnings(pool.host.id) == pytest.approx(pool.cost)   # taken once
    assert pool.book() == pytest.approx(before)


async def test_a_bundle_upload_the_coordinator_turns_down_is_not_tried_again(
        pool, tmp_path, monkeypatch):
    before = pool.book()
    for step in (1, 2):
        await pool.step(step)
    endpoint = _BundleEndpoint(pool, status=413)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.calls == 1 and pool.status(vid) == "refused"
    assert pool.spent() == pytest.approx(0.0)
    assert pool.book() == pytest.approx(before)


@pytest.mark.parametrize("disk", ["has room", "is full while it is cut off"])
async def test_a_step_sampled_before_a_long_reconnect_is_still_handed_over_and_paid(
        pool, tmp_path, monkeypatch, disk):
    """An agent kept at most 72 steps whose reports had not been acknowledged (8 in memory, 64
    on disk), and dropped any the disk would not take. Cut off for longer than that, or with a
    full disk, an honest Mac asked for an older step had nothing to hand over and lost the epoch
    so far. Here the stage computes 97 more steps before the request reaches it."""
    from slashcompute.agent.worker import StageSession, bundle_path
    from slashcompute.pipeline import stage as stage_mod
    from slashcompute.pipeline.local import build_compute
    from slashcompute.pipeline.stage import RingEntry

    core, credits = pool.core, pool.core.credits
    before = pool.book()
    session = StageSession()
    worker = _worker_agent(pool, tmp_path, monkeypatch, _BundleEndpoint(pool), session=session)
    job_dir, layers = worker.opt.paths.job_dir(pool.job.id, 1), pool.job.profile.num_layers
    compute = session.compute = build_compute(pool.job.spec, 0, layers, layers, ring_size=8,
                                              keep_path=lambda step: bundle_path(job_dir, step))
    write, full = stage_mod._write_bundle, {"now": disk != "has room"}

    def write_bundle(path, held, step):
        if full["now"]:
            raise OSError(28, "No space left on device")
        write(path, held, step)

    monkeypatch.setattr(stage_mod, "_write_bundle", write_bundle)

    def compute_step(step):
        t = pool.tensors(step)
        compute.remember(step, RingEntry(t["x_in"], t["out"], compute.current_adapters()))

    for step in (1, 2, 3):
        compute_step(step)
        await pool.step(step)                                  # read just before the drop
    for step in range(4, 101):                                 # none of these acknowledged
        compute_step(step)
    full["now"] = False                                        # room again by the time it is asked
    vid = await _asked(pool, worker, 2)                        # the request held back for it
    assert pool.status(vid) == "queued"
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


def _no_canaries(core):
    """Keep the checker free for replays: no canary falls due while a test ticks."""
    core.cfg.canary_interval_s = 1e12


def _longest_wait_over(core):
    """Every wait for a bundle has run out: the full one, and what a node is given on top to
    be noticed gone, reconnect or come back."""
    core.cfg.verify_fetch_timeout_s = core.cfg.heartbeat_timeout_s = 0.0
    core.cfg.reconnect_grace_s = 0.0


async def test_the_wait_for_a_bundle_starts_when_the_node_has_the_request(pool):
    """The wait counted from the sampling. A request that sat in the coordinator's outbox while
    the node reconnected used the node's time up before it ever had it, and the Mac lost the
    epoch so far for a bundle it would have handed over at once."""
    core, credits = pool.core, pool.core.credits
    _no_canaries(core)
    await pool.join("worker", pool.host_token, session="s")   # an agent with a reliable session
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    await core.on_disconnect("worker")                         # dropped; its place is held
    vid = await pool.sample(2)
    assert not [m for m in pool.sent["worker"] if isinstance(m, P.VerifyFetch)]
    core.db.update(Verification, vid, created_at=now() - 150)  # longer ago than the 120 s wait
    await core.verification.tick()
    assert pool.status(vid) == "fetching"                      # none of that was the node's time

    await pool.join("worker", pool.host_token, session="s")   # it resumes its session
    [fetch] = [m for m in pool.sent["worker"] if isinstance(m, P.VerifyFetch)]
    await core.handle("worker", P.Ack(upto=fetch.seq))         # and its agent has the request
    await core.verification.tick()
    assert pool.status(vid) == "fetching"
    await pool.hand_over(vid, 2)
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_node_that_has_the_request_and_does_not_answer_still_loses_what_it_did(pool):
    """Counting from when the node has the request is no way out of it: a node that has it and
    lets the wait run out is refused with a strike, as before, and one that never acknowledges
    it is refused once the longest wait is over (the second refusal, so it is caught)."""
    core = pool.core
    await pool.join("worker", pool.host_token, session="s")
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    acked, withheld = await pool.sample(1), await pool.sample(2)
    [fetch] = [m for m in pool.sent["worker"]
               if isinstance(m, P.VerifyFetch) and m.verify_id == acked]
    await core.handle("worker", P.Ack(upto=fetch.seq))         # it has the first request only
    core.cfg.verify_fetch_timeout_s = 0.0
    await core.verification.tick()
    await core.verification.tick()
    assert (pool.status(acked), pool.status(withheld)) == ("refused", "fetching")
    assert pool.spent() == pytest.approx(0.0)                  # the hold so far, as before
    assert core.registry.get("worker").canary_passed is True   # one strike
    _longest_wait_over(core)
    await core.verification.tick()
    assert pool.status(withheld) == "refused"
    assert core.registry.get("worker").canary_passed is False  # two: caught
    assert pool.job.current.closed and pool.hold().status == "forfeited"
    assert pool.book() == pytest.approx(before)


async def test_a_node_that_leaves_with_a_sampled_step_and_stays_away_is_not_paid_for_it(pool):
    """Leaving costs what it did: what the node was held for so far, and no strike. It is no
    longer refused the moment it is gone, so a node that comes back can still hand over."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    await pool.step(1)
    await pool.step(2)
    core.registry.get("worker").assignment = None
    one, two = await pool.sample(1), await pool.sample(2)
    await core.recovery.on_node_lost("worker", "disconnected")
    await core.verification.tick()
    assert (pool.status(one), pool.status(two)) == ("fetching", "fetching")
    _longest_wait_over(core)
    await core.verification.tick()
    assert (pool.status(one), pool.status(two)) == ("refused", "refused")
    assert pool.spent() == pytest.approx(0.0)
    assert pool.hold().status == "held"                         # leaving is not cheating
    assert credits.lifetime_earned(pool.host.id) == 0.0
    assert pool.book() == pytest.approx(before)


async def test_a_node_back_a_little_late_is_asked_again_and_paid(pool):
    """Its reconnect window ran out and it was refused on the spot, though its agent still had
    the bundle: a Mac whose network dropped for a minute and a bit lost the epoch so far. It is
    asked again when it registers anew, with the wait that is left."""
    core, credits = pool.core, pool.core.credits
    _no_canaries(core)
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    vid = await pool.sample(2)
    await core.recovery.on_node_lost("worker", "did not reconnect within 60s")
    await core.verification.tick()
    assert pool.status(vid) == "fetching"
    del pool.sent["worker"]
    await pool.join("worker", pool.host_token, session="after")   # back, in a new session
    await core.verification.tick()
    [again] = [m for m in pool.sent["worker"] if isinstance(m, P.VerifyFetch)]
    cfg = core.cfg
    assert (again.verify_id, again.step) == (vid, 2)
    assert 0 < again.wait_s <= (cfg.heartbeat_timeout_s + cfg.reconnect_grace_s
                                + cfg.verify_fetch_timeout_s)
    await core.verification.tick()
    assert [m for m in pool.sent["worker"] if isinstance(m, P.VerifyFetch)] == [again]   # once
    await pool.hand_over(vid, 2)
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_an_older_agent_asked_again_after_leaving_costs_what_leaving_cost(pool):
    """An agent from before this lets go of what it kept when it comes back in a new session.
    Asked again, it says the bundles are gone, and that costs what leaving cost: the hold so far,
    and no strike (two of them here, which would otherwise have it caught)."""
    core = pool.core
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    one, two = await pool.sample(1), await pool.sample(2)
    await core.recovery.on_node_lost("worker", "did not reconnect within 60s")
    await pool.join("worker", pool.host_token, session="after")
    await core.verification.tick()
    for vid, step in ((one, 1), (two, 2)):
        await pool.hand_over(vid, step, error="bundle no longer held")
    assert (pool.status(one), pool.status(two)) == ("refused", "refused")
    assert pool.spent() == pytest.approx(0.0)
    assert pool.hold().status == "held"
    assert core.registry.get("worker").canary_passed is True
    assert pool.book() == pytest.approx(before)


async def test_saying_every_sampled_step_is_gone_does_not_pay(pool):
    """A node that made its steps up cannot hand a sampled one over, and no reason it gives
    changes what that costs: "did not answer in time" is a reason too. The one way to lose a
    bundle without blame is to take the step's report back before it is read, and a step whose
    report never arrives is never paid."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3, 4):
        await pool.step(step)
    for step in (2, 4):
        vid = await pool.sample(step)
        await pool.hand_over(vid, step, error="the stage did not answer in time")
        assert pool.status(vid) == "refused"
    assert core.registry.get("worker").canary_passed is False
    pool.end_epoch()
    core.verification.settle_holds()
    assert credits.lifetime_earned(pool.host.id) == 0.0
    assert pool.spent() == pytest.approx(0.0)
    assert pool.book() == pytest.approx(before)


async def test_a_replay_nobody_can_run_is_dropped_and_the_rest_is_paid(pool):
    """With no other Mac to replay it, the check would wait for ever and so would the pay. The
    step that was sampled went unchecked, so it is the one step not paid."""
    core, credits = pool.core, pool.core.credits
    await core.recovery.on_node_lost("checker", "disconnected")
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    core.cfg.verify_queue_timeout_s = 0.0
    await core.verification.tick()
    assert pool.status(vid) == "queued"                         # its stage is still running
    pool.end_epoch()
    await core.verification.tick()
    assert pool.status(vid) == "error"
    assert credits.balance(pool.host.id) == pytest.approx(pool.cost)
    assert pool.spent() == pytest.approx(pool.cost)             # the other went back to the job
    assert core.registry.get("worker").canary_passed is True    # nobody's fault


async def test_a_replay_its_checker_could_not_run_pays_everything_but_that_step(pool):
    core, credits = pool.core, pool.core.credits
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(2)
    await pool.hand_over(vid, 2)
    await core.verification.tick()
    await core.verification.on_result("checker", P.VerifyResult(
        verify_id=vid, kind="replay", error="out of memory"))
    assert pool.status(vid) == "error"
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(pool.cost)


async def test_an_account_does_not_check_its_own_work_on_a_public_pool(pool):
    core = pool.core
    await pool.join("second-mac", pool.host_token)             # same account as the worker
    await core.recovery.on_node_lost("checker", "disconnected")
    assert [n.node_id for n in core.verification._verifiers("worker")] == ["second-mac"]
    core.cfg.public_pool = True
    assert core.verification._verifiers("worker") == []
    await pool.join("checker", pool.other_token)
    assert [n.node_id for n in core.verification._verifiers("worker")] == ["checker"]
    core.cfg.public_pool = False                                # a LAN prefers a stranger's Mac
    assert [n.node_id for n in core.verification._verifiers("worker")] == ["checker", "second-mac"]


async def test_holds_and_open_checks_survive_a_restart(pool, tmp_path):
    for step in (1, 2, 3):
        await pool.step(step)
    fetching = await pool.sample(1)
    queued = await pool.sample(2)
    await pool.hand_over(queued, 2)

    again = Coordinator(_config(tmp_path))
    rows = {vid: again.db.get(Verification, vid) for vid in (fetching, queued)}
    assert (rows[fetching].status, rows[fetching].detail) == ("error", "coordinator restarted")
    assert rows[queued].status == "queued"
    # the step whose bundle can no longer be fetched went unchecked: it is not held any more
    assert again.credits.pending_earnings(pool.host.id) == pytest.approx(2 * pool.cost)
    assert again.verification.settle_holds() == 0               # one check is still to run
    again.cfg.verify_queue_timeout_s = 0.0
    await again.verification.tick()
    assert again.credits.balance(pool.host.id) == pytest.approx(pool.cost)


async def test_a_restart_does_not_leave_a_queued_replay_waiting_for_ever(pool, tmp_path):
    """The coordinator stopped while the stage ran, so nothing recorded its end. A replay
    queued for it only timed out once its stage had ended: with no Mac to replay it, it stayed
    queued, and the earnings it held up were never paid or returned."""
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(2)
    await pool.hand_over(vid, 2)

    again = Coordinator(_config(tmp_path))                      # no node has come back
    with again.db.session() as s:
        run = s.exec(select(StageRun).where(StageRun.job_id == pool.job.id)).one()
    assert run.ended_at is not None and run.end_reason == "coordinator restarted"
    await again.verification.tick()
    assert again.db.get(Verification, vid).status == "queued"   # it gets its time to find a Mac
    again.cfg.verify_queue_timeout_s = 0.0
    await again.verification.tick()
    assert again.db.get(Verification, vid).status == "error"
    assert again.credits.open_holds() == []
    assert again.credits.balance(pool.host.id) == pytest.approx(pool.cost)


async def test_a_queued_replay_of_an_epoch_that_is_gone_runs_out_without_a_stage_end(pool):
    core = pool.core
    await core.recovery.on_node_lost("checker", "disconnected")
    await pool.step(1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    pool.job.current.closed = True                              # ended, its stage row never closed
    core.cfg.verify_queue_timeout_s = 0.0
    await core.verification.tick()
    await core.verification.tick()
    assert pool.status(vid) == "error"
    assert core.credits.open_holds() == []


async def test_a_failed_check_and_its_forfeit_are_written_together(pool, monkeypatch):
    """The verdict used to be saved first and the hold forfeited after. A coordinator that
    stopped in between came back to a failed replay and an untouched hold, and paid it."""
    core = pool.core
    await pool.step(1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    await core.verification.tick()                              # the checker has it

    def crash(*a, **kw):
        raise RuntimeError("the coordinator stopped here")

    monkeypatch.setattr(core.credits, "forfeit_hold", crash)
    mx.save_safetensors(str(core.verification.result_path(vid)), {"out": pool.tensors(1)["out"] + 1.0})
    with pytest.raises(RuntimeError):
        await core.verification.on_result("checker", P.VerifyResult(verify_id=vid, kind="replay"))
    assert pool.status(vid) == "running"                        # no verdict without its forfeit
    assert pool.hold().status == "held"


async def test_a_hold_with_a_failed_replay_on_record_is_never_paid(pool, tmp_path):
    """A database an earlier version stopped on: the replay failed, the hold was never touched."""
    await pool.step(1)
    await pool.step(2)
    start = pool.core.credits.balance(pool.requester.id)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    pool.core.db.update(Verification, vid, status="failed", detail="replay mismatch", finished_at=now())

    again = Coordinator(_config(tmp_path))
    assert again.verification.settle_holds() == 0
    assert again.credits.balance(pool.host.id) == 0.0
    assert again.credits.lifetime_earned(pool.host.id) == 0.0
    assert again.credits.job_account(pool.job.id).spent_flops == pytest.approx(0.0)
    await again.cancel_job(again.jobs[pool.job.id])             # and the requester has it back
    assert again.credits.balance(pool.requester.id) == pytest.approx(start + BUDGET / 2)


# --------------------------------------------------------------------------- one step, one outcome


async def _three_steps(pool):
    """Steps 1 to 3 held, and step 2 sampled: the replay the node is going to keep back."""
    for n in (1, 2, 3):
        await pool.step(n)
    return await pool.sample(2)


async def _keep_back(pool, kept):
    """Below the strike limit: everything held so far goes back, and the node goes on earning."""
    await pool.hand_over(kept, 2, error="bundle no longer held")
    assert pool.status(kept) == "refused"


async def test_a_replay_that_runs_out_after_a_refusal_takes_nothing_earned_since(pool):
    """The refusal took steps 1 to 3 back. Step 1's replay, still waiting for a Mac, then ran
    out of time and took step 1's FLOPs back again, out of steps 4 and 5: the requester got
    them twice and the node lost work nobody had questioned."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    await core.recovery.on_node_lost("checker", "disconnected")  # nobody to replay step 1
    kept = await _three_steps(pool)
    waiting = await pool.sample(1)
    await pool.hand_over(waiting, 1)
    await _keep_back(pool, kept)
    assert pool.spent() == pytest.approx(0.0)
    await pool.step(4)
    await pool.step(5)
    pool.end_epoch()
    core.cfg.verify_queue_timeout_s = 0.0
    await core.verification.tick()

    assert pool.status(waiting) == "error"
    assert credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)   # steps 4 and 5
    assert pool.spent() == pytest.approx(2 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_verifier_error_after_a_refusal_takes_nothing_earned_since(pool):
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    kept = await _three_steps(pool)
    checking = await pool.sample(1)
    await pool.hand_over(checking, 1)
    await core.verification.tick()                              # the checker has step 1
    assert pool.status(checking) == "running"
    await _keep_back(pool, kept)
    await pool.step(4)
    await pool.step(5)
    await core.verification.on_result("checker", P.VerifyResult(
        verify_id=checking, kind="replay", error="out of memory"))

    assert pool.status(checking) == "error"
    assert credits.pending_earnings(pool.host.id) == pytest.approx(2 * pool.cost)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_restart_after_a_refusal_takes_nothing_earned_since(pool, tmp_path):
    """Step 1's bundle had not come when the coordinator stopped. The restart ends that check
    without a verdict, which took step 1 back again out of steps 4 and 5."""
    kept = await _three_steps(pool)
    unfetched = await pool.sample(1)
    await _keep_back(pool, kept)
    await pool.step(4)
    await pool.step(5)
    before = pool.book()

    again = Coordinator(_config(tmp_path))
    assert again.db.get(Verification, unfetched).status == "error"
    assert again.credits.pending_earnings(pool.host.id) == pytest.approx(2 * pool.cost)
    assert again.verification.settle_holds() == 1
    assert again.credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    pool.core = again
    assert pool.book() == pytest.approx(before)


@pytest.mark.parametrize("order", ["".join(p) for p in itertools.permutations("REN")])
async def test_each_step_is_paid_or_returned_once_whatever_order_its_checks_end_in(pool, order):
    """R: the node keeps back sampled step 2 (what it is held for so far goes back). E: the
    verifier of step 1 breaks (step 1 is not paid). N: the node earns step 4. Each step costs
    a different amount, so a refund taken from the wrong step shows."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    cost = {n: pool.cost * (1 + n / 10) for n in (1, 2, 3, 4)}
    for n in (1, 2, 3):
        await pool.step(n, flops=cost[n])
    checking = await pool.sample(1)
    await pool.hand_over(checking, 1)
    await core.verification.tick()                              # the checker has step 1
    kept = await pool.sample(2)
    held = {1, 2, 3}

    async def refuse():
        await _keep_back(pool, kept)
        held.clear()

    async def error():
        await core.verification.on_result("checker", P.VerifyResult(
            verify_id=checking, kind="replay", error="out of memory"))
        held.discard(1)

    async def earn():
        await pool.step(4, flops=cost[4])
        held.add(4)

    for event in order:
        await {"R": refuse, "E": error, "N": earn}[event]()
    owed = sum(cost[n] for n in held)
    assert credits.pending_earnings(pool.host.id) == pytest.approx(owed)
    pool.end_epoch()
    core.verification.settle_holds()
    assert credits.balance(pool.host.id) == pytest.approx(owed)
    assert pool.spent() == pytest.approx(owed)                  # the rest went back to the job
    assert pool.book() == pytest.approx(before)


def _forget_held_steps(core):
    """Make the database look like one from before holds were kept step by step."""
    with core.db.engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE IF EXISTS held_steps")


def _step_rows(core):
    with core.db.engine.connect() as conn:
        return sorted(conn.exec_driver_sql("SELECT step, status, flops FROM held_steps").all(),
                      key=lambda r: (r[0] or 0, r[1]))


async def test_an_open_hold_from_before_the_upgrade_is_split_into_its_steps(pool, tmp_path):
    """A pool upgraded mid-epoch: the hold was one total. Rebuilt from what each step was
    billed and the checks that ended since, a check that ends after the upgrade takes nothing
    the refusal already took, and upgrading twice changes nothing."""
    core = pool.core
    await core.recovery.on_node_lost("checker", "disconnected")
    kept = await _three_steps(pool)
    waiting = await pool.sample(1)
    await pool.hand_over(waiting, 1)
    await _keep_back(pool, kept)
    await pool.step(4)
    await pool.step(5)
    before = pool.book()
    _forget_held_steps(core)

    again = Coordinator(_config(tmp_path))
    again.db._migrate()                                         # a second start finds it done
    assert again.credits.pending_earnings(pool.host.id) == pytest.approx(2 * pool.cost)
    again.cfg.verify_queue_timeout_s = 0.0
    await again.verification.tick()
    assert again.db.get(Verification, waiting).status == "error"
    assert again.credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert [(step, status) for step, status, _ in _step_rows(again)] == [
        (1, "forfeited"), (2, "forfeited"), (3, "forfeited"), (4, "released"), (5, "released")]
    pool.core = again
    assert pool.book() == pytest.approx(before)


async def test_an_open_hold_whose_steps_do_not_add_up_is_kept_whole_on_upgrade(pool, tmp_path):
    """Before the upgrade a late check had already taken step 1 back a second time, so the
    hold no longer matches what its steps were billed. It is kept as one amount that no check
    of a single step can reach: what it still holds is paid, and nothing is taken twice again."""
    core = pool.core
    kept = await _three_steps(pool)
    checking = await pool.sample(1)
    await pool.hand_over(checking, 1)
    await core.verification.tick()                              # the checker has step 1
    waiting = await pool.sample(3)
    await pool.hand_over(waiting, 3)                            # step 3 waits for a free Mac
    await _keep_back(pool, kept)
    for n in (4, 5, 6):
        await pool.step(n)
    await core.verification.on_result("checker", P.VerifyResult(
        verify_id=checking, kind="replay", error="out of memory"))
    # What the version before did there: step 1 taken back again, out of steps 4 to 6.
    hold = pool.hold()
    core.db.update(EarningHold, hold.id, flops=hold.flops - pool.cost,
                   forfeited_flops=hold.forfeited_flops + pool.cost)
    core.db.update(JobAccount, pool.job.id, spent_flops=pool.spent() - pool.cost)
    before = pool.book()
    _forget_held_steps(core)

    again = Coordinator(_config(tmp_path))
    assert again.credits.pending_earnings(pool.host.id) == pytest.approx(2 * pool.cost)
    again.cfg.verify_queue_timeout_s = 0.0
    await again.verification.tick()
    assert again.db.get(Verification, waiting).status == "error"
    assert again.credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert _step_rows(again) == [(None, "forfeited", pytest.approx(4 * pool.cost)),
                                  (None, "released", pytest.approx(2 * pool.cost))]
    pool.core = again
    assert pool.book() == pytest.approx(before)


def test_a_hold_pays_or_returns_each_step_once_in_any_order(core):
    """Every order of what can happen to a hold, against what each step should become."""
    credits = core.credits
    credits.contribute("requester", BUDGET)
    cost = {1: 1.0e6, 2: 2.0e6, 3: 4.0e6, 4: 8.0e6}
    for i, order in enumerate(itertools.permutations(
            ("step 1", "so far", "earn 4", "step 4", "all"))):
        job = f"job-{i}"
        credits.reserve_job("requester", job, 1e9)
        charged = [credits.hold_step(job, 1, "worker", None, cost[n], stage_idx=0, step=n)
                   for n in (1, 2, 3, 1)]
        assert charged == [cost[1], cost[2], cost[3], 0.0]      # a step is charged once
        held, closed = {1, 2, 3}, False
        for event in order:
            if event == "earn 4":
                got = credits.hold_step(job, 1, "worker", None, cost[4], stage_idx=0, step=4)
                assert got == (0.0 if closed else cost[4]), order
                if not closed:
                    held.add(4)
            elif event.startswith("step"):
                n = int(event[-1])
                want = cost[n] if n in held else 0.0
                assert credits.forfeit_step(job, 1, "worker", 0, n) == want, order
                held.discard(n)
            else:
                want = sum(cost[n] for n in held)
                assert credits.forfeit_hold(job, 1, "worker", close=event == "all") == want, order
                held.clear()
                closed = closed or event == "all"
        owed = sum(cost[n] for n in held)
        hold = next((h for h in credits.open_holds() if h.job_id == job), None)
        assert (hold is None) == closed, order
        assert (credits.release_hold(hold.id) if hold else 0.0) == pytest.approx(owed), order
        assert credits.job_account(job).spent_flops == pytest.approx(owed), order
    assert (credits.balance(POT_ID) + credits.balance("requester")
            + credits.reserved_in_flight("requester")) == pytest.approx(BUDGET)


# --------------------------------------------------------------------------- checkpoints


def _checkpoint(pool, step):
    """A merged checkpoint on record and on disk, as an upload of ``step`` in the epoch now
    running leaves it."""
    core, job = pool.core, pool.job
    cur = job.current
    path = core.checkpoints.merged_path(job.id, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"adapter")
    core.db.add(Checkpoint(job_id=job.id, step=step, path=str(path), epoch=cur.epoch,
                           parent_id=cur.resume_id, parent_step=cur.resume_step))
    job.row.last_checkpoint_step = job.row.progress_step = step
    core.db.save(job.row)
    return path


def _checkpoint_rows(pool) -> dict[int, Checkpoint]:
    with pool.core.db.session() as s:
        return {c.step: c for c in s.exec(
            select(Checkpoint).where(Checkpoint.job_id == pool.job.id)).all()}


def _checkpoint_steps(pool):
    return sorted(_checkpoint_rows(pool))


@pytest.fixture
def plain_merge(monkeypatch):
    """A merged checkpoint is its stages' uploads joined, so whose file it is can be read back."""
    monkeypatch.setattr("slashcompute.coordinator.checkpoints.merge_checkpoints",
                        lambda parts, out: out.write_bytes(b"".join(p.read_bytes() for p in parts)))
    monkeypatch.setattr("slashcompute.coordinator.checkpoints.check_part", lambda data: None,
                        raising=False)


async def _upload(pool, step) -> bytes:
    """The epoch now running uploads its checkpoint of ``step``. Returns what the file holds."""
    job = pool.job
    data = f"epoch {job.current.epoch} step {step}".encode()
    await pool.core.on_checkpoint_upload(job.id, job.current.epoch, 0, step, data)
    return data


async def _retry(pool) -> P.StageAssignment:
    """The epoch running stops early, and the scheduler starts the next one from the job's
    newest checkpoint on a third Mac. Returns that Mac's assignment."""
    core, job = pool.core, pool.job
    cur = job.current
    if cur is not None and not cur.closed:
        cur.closed = True
        core.recovery._close_stage_run(job.id, cur.epoch, 0, "aborted")
    job.row.status = "recovering"
    await pool.join("third", pool.host_token, mem=16 << 30)    # the roomiest Mac: the plan picks it
    assert await core.scheduler.try_start(job)
    return pool.sent["third"][-1]


def _restart(pool, tmp_path) -> Coordinator:
    """The coordinator starts again on the same pool data; the pool's helpers now drive it."""
    again = Coordinator(_config(tmp_path))
    profile = pool.job.profile
    pool.core, pool.job = again, again.jobs[pool.job.id]
    pool.job.profile = profile
    return again


async def test_a_failed_check_takes_the_job_back_before_the_rejected_step(pool):
    """The epoch was aborted, and the next one resumed from the newest checkpoint: one merged
    after the step the replay rejected, with the rejected node's adapter in it."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    early, late = _checkpoint(pool, 5), _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    await pool.replay(vid, 7, agrees=False)

    assert job.row.status == "recovering" and job.current.closed
    assert job.row.last_checkpoint_step == 5 and job.row.progress_step == 5
    assert core.db.get(type(job.row), job.id).last_checkpoint_step == 5
    assert _checkpoint_steps(pool) == [5]
    assert early.exists() and not late.exists()


async def test_with_no_checkpoint_from_before_it_the_job_starts_over(pool):
    job = pool.job
    for step in range(1, 6):
        await pool.step(step)
    only = _checkpoint(pool, 5)
    vid = await pool.sample(5)                                  # the checkpoint holds this step's update
    await pool.hand_over(vid, 5)
    await pool.replay(vid, 5, agrees=False)
    assert (job.row.last_checkpoint_step, job.row.progress_step) == (0, 0)
    assert _checkpoint_steps(pool) == [] and not only.exists()


async def test_an_epoch_already_running_from_a_rejected_checkpoint_is_restarted(pool):
    """Replays wait until a Mac is free, which is often after the next epoch has started."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    pool.end_epoch()
    layers = job.profile.num_layers
    job.current = EpochState(epoch=2, plans=[StagePlan(0, "third", 0, layers, 0)], resume_step=10)
    job.row.epoch, job.row.status = 2, "running"
    recoveries = job.row.recoveries

    await pool.replay(vid, 7, agrees=False)
    assert job.current.closed and job.row.status == "recovering"
    assert job.row.recoveries == recoveries                     # not this epoch's fault
    assert job.row.last_checkpoint_step == 5 and _checkpoint_steps(pool) == [5]


async def test_an_upload_from_the_rejected_epoch_cannot_bring_its_checkpoint_back(pool):
    core, job = pool.core, pool.job
    for step in range(1, 8):
        await pool.step(step)
    _checkpoint(pool, 5)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    async with core.checkpoint_lock(job.id):                    # the stage's upload of step 10 waits here
        upload = asyncio.ensure_future(core.on_checkpoint_upload(job.id, 1, 0, 10, b"late"))
        await asyncio.sleep(0)
        failing = asyncio.ensure_future(pool.replay(vid, 7, agrees=False))
        await asyncio.sleep(0.05)
    await failing
    with pytest.raises(ValueError):
        await upload
    assert job.row.last_checkpoint_step == 5 and _checkpoint_steps(pool) == [5]


async def test_overbilling_does_not_undo_training_that_was_computed_right(pool):
    core, job = pool.core, pool.job
    await pool.step(1, flops=core._max_step_flops(job, job.current, 0))
    kept = _checkpoint(pool, 1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    await pool.replay(vid, 1, agrees=True)
    assert pool.status(vid) == "failed" and pool.hold().status == "forfeited"
    assert job.row.last_checkpoint_step == 1 and kept.exists()


async def test_a_finished_job_is_not_reopened_but_says_what_its_adapter_holds(pool):
    core, job = pool.core, pool.job
    for step in range(1, 8):
        await pool.step(step)
    _checkpoint(pool, 20)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    pool.end_epoch()
    job.row.status = "completed"
    core.db.save(job.row)
    await pool.replay(vid, 7, agrees=False)
    assert job.row.status == "completed" and job.row.last_checkpoint_step == 20
    assert "step 7" in job.row.error and "failed verification" in job.row.error


# ------------------------------------------------------------ what each checkpoint is built on


async def test_a_late_rejection_keeps_the_checkpoints_of_a_retry_that_trained_the_step_again(
        pool, tmp_path, plain_merge):
    """Scan finding late-replay-drops-independent-checkpoints-3f90: a replay from an old epoch
    was rejected only after a retry, resumed from a checkpoint before the rejected step, had
    trained that step again and checkpointed past it. Its checkpoints were dropped anyway, so the
    retry's next interruption lost all it had done."""
    core, job = pool.core, pool.job
    for step in range(1, 8):
        await pool.step(step)
    await _upload(pool, 5)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    retry = await _retry(pool)                  # epoch 1 stopped before it checkpointed step 7
    assert (retry.epoch, retry.resume_step) == (2, 5)
    made = {step: await _upload(pool, step) for step in (10, 15)}

    await pool.replay(vid, 7, agrees=False)
    assert pool.status(vid) == "failed"
    assert job.current.epoch == 2 and not job.current.closed   # the retry runs on
    assert job.row.last_checkpoint_step == 15
    assert _checkpoint_steps(pool) == [5, 10, 15]
    for step, data in made.items():
        assert core.checkpoints.merged_path(job.id, step).read_bytes() == data
    rows = _checkpoint_rows(pool)
    assert (rows[5].epoch, rows[5].parent_id, rows[5].parent_step) == (1, None, 0)
    assert (rows[10].epoch, rows[10].parent_id, rows[10].parent_step) == (2, rows[5].id, 5)

    again = _restart(pool, tmp_path)            # and the next epoch still starts from them
    assert again.db.get(Job, job.id).last_checkpoint_step == 15
    resumed = await _retry(pool)
    assert (resumed.resume_step, resumed.checkpoint_url) == (15, f"/jobs/{job.id}/checkpoints/15")
    assert pool.job.current.resume_id == rows[15].id
    assert again.checkpoints.merged_path(job.id, 15).read_bytes() == made[15]


async def test_a_retry_that_resumed_from_a_rejected_checkpoint_is_still_taken_back(
        pool, plain_merge):
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    first = await _upload(pool, 5)
    await _upload(pool, 10)                     # it holds the step about to be rejected
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    assert (await _retry(pool)).resume_step == 10
    await _upload(pool, 15)
    recoveries = job.row.recoveries

    await pool.replay(vid, 7, agrees=False)
    assert job.current.epoch == 2 and job.current.closed and job.row.status == "recovering"
    assert job.row.recoveries == recoveries     # not the retry's fault
    assert (job.row.last_checkpoint_step, job.row.progress_step) == (5, 5)
    assert _checkpoint_steps(pool) == [5]
    assert core.checkpoints.merged_path(job.id, 5).read_bytes() == first
    assert not any(core.checkpoints.merged_path(job.id, s).exists() for s in (10, 15))


@pytest.mark.parametrize("built_on_it", [True, False], ids=["retry-built-on-it", "retry-redid-it"])
async def test_after_a_restart_a_late_rejection_still_tells_the_retries_apart(
        pool, tmp_path, plain_merge, built_on_it):
    """No epoch survives a restart, but what each checkpoint was built on does."""
    core, job = pool.core, pool.job
    for step in range(1, 11 if built_on_it else 8):
        await pool.step(step)
    await _upload(pool, 5)
    if built_on_it:
        await _upload(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    await _retry(pool)
    made = {step: await _upload(pool, step) for step in (15, 20)}

    again = _restart(pool, tmp_path)
    await pool.join("checker", pool.other_token)
    await pool.replay(vid, 7, agrees=False)
    kept = [5] if built_on_it else [5, 15, 20]
    assert _checkpoint_steps(pool) == kept
    assert pool.job.row.last_checkpoint_step == kept[-1]
    assert again.db.get(Job, job.id).last_checkpoint_step == kept[-1]
    for step, data in made.items():
        path = again.checkpoints.merged_path(job.id, step)
        assert path.read_bytes() == data if step in kept else not path.exists()


@pytest.mark.parametrize("built_on_it", [True, False], ids=["adapter-built-on-it", "adapter-redid-it"])
async def test_a_finished_job_says_its_adapter_holds_rejected_training_only_when_it_does(
        pool, plain_merge, built_on_it):
    core, job = pool.core, pool.job
    for step in range(1, 11 if built_on_it else 8):
        await pool.step(step)
    await _upload(pool, 5)
    if built_on_it:
        await _upload(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    await _retry(pool)
    await _upload(pool, 20)                     # the last step: the adapter is made from it
    job.current.closed = True
    job.row.status = "completed"
    core.db.save(job.row)

    await pool.replay(vid, 7, agrees=False)
    assert job.row.status == "completed" and job.row.last_checkpoint_step == 20
    assert _checkpoint_steps(pool) == ([5, 10, 20] if built_on_it else [5, 20])  # not reopened
    if built_on_it:
        assert "step 7" in job.row.error and "failed verification" in job.row.error
    else:
        assert job.row.error is None            # step 7 was trained again: nothing to own up to


async def test_rejecting_an_epoch_again_leaves_the_retry_that_redid_its_steps_alone(
        pool, tmp_path, plain_merge):
    """The retry checkpointed a step the rejected epoch also had a checkpoint of, so the file of
    that step is the retry's now. Rejecting the old epoch again (another of its sampled steps
    failing, or the same rejection applied once more after a restart) must not take it."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    await _upload(pool, 5)
    await _upload(pool, 10)
    first, second = await pool.sample(7), await pool.sample(9)
    await pool.hand_over(first, 7)
    await pool.hand_over(second, 9)
    await pool.replay(first, 7, agrees=False)
    assert _checkpoint_steps(pool) == [5] and not core.checkpoints.merged_path(job.id, 10).exists()
    assert (await _retry(pool)).resume_step == 5
    redone = await _upload(pool, 10)

    await pool.replay(second, 9, agrees=False)  # the node's first rejected step is still 7
    assert job.current.epoch == 2 and not job.current.closed
    assert job.row.last_checkpoint_step == 10 and _checkpoint_steps(pool) == [5, 10]
    assert core.checkpoints.merged_path(job.id, 10).read_bytes() == redone

    again = _restart(pool, tmp_path)
    await again.distrust_from(pool.job, 1, 7, "applied again after a restart")
    assert pool.job.row.last_checkpoint_step == 10 and _checkpoint_steps(pool) == [5, 10]
    assert again.checkpoints.merged_path(job.id, 10).read_bytes() == redone


@pytest.mark.parametrize("rejected", [7, 12])
async def test_checkpoints_from_before_the_upgrade_are_distrusted_from_the_rejected_step_on(
        tmp_path, tiny_model, tiny_dataset, plain_merge, rejected):
    """A pool's database from before checkpoints recorded what they were built on. Those may
    rest on anything, so they go from the rejected step on, as they always did; a checkpoint
    a new epoch built on one of them goes or stays with it."""
    cfg = _config(tmp_path)
    cfg.coordinator_dir.mkdir(parents=True)
    db_path = cfg.coordinator_dir / "coordinator.db"
    with closing(sqlite3.connect(db_path)) as conn:             # the table as it was
        conn.execute("CREATE TABLE checkpoints (id INTEGER NOT NULL PRIMARY KEY, job_id VARCHAR "
                     "NOT NULL, step INTEGER NOT NULL, path VARCHAR NOT NULL, created_at FLOAT "
                     "NOT NULL)")
    pool = Pool(Coordinator(cfg), tiny_model, tiny_dataset)
    await pool.join("worker", pool.host_token)
    await pool.join("checker", pool.other_token)
    core, job = pool.core, pool.job
    for step in range(1, rejected + 1):
        await pool.step(step)
    with closing(sqlite3.connect(db_path)) as conn:             # written by the old coordinator
        for step in (5, 10):
            path = core.checkpoints.merged_path(job.id, step)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"old")
            conn.execute("INSERT INTO checkpoints (job_id, step, path, created_at) "
                         "VALUES (?, ?, ?, ?)", (job.id, step, str(path), now()))
        conn.commit()
    job.row.last_checkpoint_step = 10
    core.db.save(job.row)
    vid = await pool.sample(rejected)
    await pool.hand_over(vid, rejected)
    assert (await _retry(pool)).resume_step == 10
    await _upload(pool, 15)

    await pool.replay(vid, rejected, agrees=False)
    if rejected == 7:                           # the old checkpoint of step 10 goes, as before
        assert _checkpoint_steps(pool) == [5] and job.current.closed
        assert job.row.last_checkpoint_step == 5
    else:                                       # step 10 came before step 12: it stays
        assert _checkpoint_steps(pool) == [5, 10, 15] and not job.current.closed
        assert job.row.last_checkpoint_step == 15
        assert _checkpoint_rows(pool)[10].epoch is None             # nothing was made up for it


# --------------------------------------------------------------------------- replays after a restart


def _restart_cold(pool, tmp_path):
    """The coordinator stops and starts again on the same data, its jobs' model shapes
    forgotten as a real restart forgets them (``_restart`` above carries the shape over); ``pool``
    follows it."""
    pool.core = Coordinator(_config(tmp_path))
    pool.job = pool.core.jobs[pool.job.id]
    return pool.core


async def _checker_back(pool):
    """The checker reconnects, and its canary has just passed."""
    node = await pool.join("checker", pool.other_token)
    node.last_canary = time.monotonic()


async def _shape_read(pool):
    """Wait until the restarted coordinator has finished reading the job's model again."""
    await asyncio.wait_for(asyncio.shield(pool.job.profile_read), 10)


def _complete(pool):
    pool.end_epoch()
    pool.job.row.status, pool.job.row.finished_at = "completed", now()
    pool.core.db.save(pool.job.row)
    pool.core.credits.settle_job(pool.job.id)


async def test_a_finished_jobs_replay_is_still_checked_after_a_restart(pool, tmp_path):
    """A restart forgets every job's model shape, and only the scheduler read it again, for the
    job it was about to start. The saved replay of a finished job was dropped as "metadata
    missing" as soon as a Mac could check it, and the step it sampled was not paid."""
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(2)
    await pool.hand_over(vid, 2)
    _complete(pool)
    before = pool.book()

    again = _restart_cold(pool, tmp_path)
    await _checker_back(pool)
    await again.verification.tick()
    assert pool.status(vid) == "queued"                         # while its model is read again
    await _shape_read(pool)
    await pool.replay(vid, 2, agrees=True)
    assert pool.status(vid) == "passed"
    assert again.verification.settle_holds() == 1
    assert again.credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert again.credits.open_holds() == []
    assert pool.book() == pytest.approx(before)


async def test_a_replay_of_a_job_further_back_in_the_queue_is_checked_after_a_restart(
        pool, tmp_path, tiny_model, tiny_dataset):
    """The scheduler reads the model of the first job it can start and stops there, so a
    recovering job behind it had no shape when a Mac came to check its replay."""
    first = pool.core.submit(LoraFinetuneSpec(
        model=str(tiny_model), dataset_path=str(tiny_dataset), steps=20, batch_size=2,
        microbatches=1, lora_rank=4, min_stages=1))
    first.row.submitted_at = pool.job.row.submitted_at - 60
    pool.core.db.save(first.row)
    await pool.step(1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    before = pool.book()

    again = _restart_cold(pool, tmp_path)
    await pool.join("worker", pool.host_token)
    await again.scheduler.tick()                                # starts the first job on the worker
    assert again.jobs[first.id].row.status == "starting"
    assert pool.job.row.status == "recovering" and pool.job.profile is None
    await _checker_back(pool)
    await again.verification.tick()
    assert pool.status(vid) == "queued"
    await _shape_read(pool)
    await pool.replay(vid, 1, agrees=True)
    assert pool.status(vid) == "passed"
    assert again.verification.settle_holds() == 1
    assert again.credits.balance(pool.host.id) == pytest.approx(pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_replay_waits_while_its_jobs_model_is_read_again(pool, tmp_path, monkeypatch):
    """The scheduler reads a model off the loop, which can take a while (from the Hub). A replay
    of that job was dropped meanwhile; and the time the read takes is no time spent waiting
    for a Mac, so it must not run the replay's wait out either."""
    gate, reads = threading.Event(), []

    def slow(model):
        reads.append(model)
        gate.wait(10)
        return profile_model(model)

    monkeypatch.setattr("slashcompute.coordinator.scheduler.profile_model", slow)
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(2)
    await pool.hand_over(vid, 2)
    before = pool.book()

    again = _restart_cold(pool, tmp_path)
    held = again.credits.pending_earnings(pool.host.id)
    scheduling = asyncio.ensure_future(again.scheduler.tick())  # no Mac yet: it only reads
    for _ in range(500):
        if reads:
            break
        await asyncio.sleep(0.01)
    assert reads
    await _checker_back(pool)
    again.cfg.verify_queue_timeout_s = 0.0
    for _ in range(3):
        await again.verification.tick()
    assert pool.status(vid) == "queued"
    assert again.credits.pending_earnings(pool.host.id) == pytest.approx(held)

    # The read takes a minute, longer than a free Mac is waited for.
    again.cfg.verify_queue_timeout_s = 30.0
    with again.db.session() as s:
        run = s.exec(select(StageRun).where(StageRun.job_id == pool.job.id)).one()
        run.ended_at -= 60
        s.add(run)
        s.commit()
    again.db.update(Verification, vid, created_at=now() - 60)
    gate.set()
    await asyncio.wait_for(scheduling, 10)
    assert len(reads) == 1                                      # one read, shared
    assert pool.job.row.status == "recovering"                  # the pool was empty when it looked
    await pool.replay(vid, 2, agrees=True)
    assert pool.status(vid) == "passed"
    assert again.verification.settle_holds() == 1
    assert again.credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_replay_whose_model_can_no_longer_be_read_ends_unchecked_once(
        pool, tmp_path, monkeypatch):
    def gone(model):
        raise FileNotFoundError(f"{model}: no such folder")

    monkeypatch.setattr("slashcompute.coordinator.scheduler.profile_model", gone)
    await pool.step(1)
    await pool.step(2)
    vid = await pool.sample(2)
    await pool.hand_over(vid, 2)
    _complete(pool)
    before = pool.book()

    again = _restart_cold(pool, tmp_path)
    await _checker_back(pool)
    verification, ended = again.verification, []
    no_verdict = verification._no_verdict

    def counted(v, detail):
        ended.append(detail)
        no_verdict(v, detail)

    monkeypatch.setattr(verification, "_no_verdict", counted)
    await verification.tick()
    await _shape_read(pool)
    for _ in range(3):
        await verification.tick()
    row = again.db.get(Verification, vid)
    assert row.status == "error" and row.detail.startswith("could not read model")
    assert len(ended) == 1
    assert pool.job.row.status == "completed"                   # a finished job stays finished
    assert again.credits.open_holds() == []
    assert again.credits.balance(pool.host.id) == pytest.approx(pool.cost)  # all but that step
    assert pool.book() == pytest.approx(before)


async def test_a_step_billed_above_its_cost_is_still_caught_after_a_restart(pool, tmp_path):
    core = pool.core
    await pool.step(1, flops=core._max_step_flops(pool.job, pool.job.current, 0))
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    before = pool.book()

    again = _restart_cold(pool, tmp_path)
    await _checker_back(pool)
    await again.verification.tick()
    await _shape_read(pool)
    await pool.replay(vid, 1, agrees=True)
    row = again.db.get(Verification, vid)
    assert row.status == "failed" and row.detail.startswith("billed")
    assert pool.spent() == pytest.approx(0.0)
    assert pool.hold().status == "forfeited"
    assert again.credits.lifetime_earned(pool.host.id) == 0.0
    assert pool.book() == pytest.approx(before)


# ------------------------------------------------------------ a rewind cut short by a stop
# Scan finding recovery-reuses-rejected-checkpoint-c8b0: a failed check is written with what it
# costs, but the job went back before the rejected step only afterwards. A coordinator that
# stopped in between came back with nothing to say the job had to go back, and resumed it from
# the checkpoint built on the rejected step.


def _stop_now(*args, **kwargs):
    raise RuntimeError("the coordinator stopped here")


async def _stop(*args, **kwargs):
    _stop_now()


def _rewinds_owed(core) -> list[tuple]:
    """The rewinds on record that are still to be seen through, as (job, epoch, step)."""
    with core.db.engine.connect() as conn:
        return conn.exec_driver_sql(
            "SELECT job_id, epoch, step FROM rewinds ORDER BY created_at").all()


async def _schedule(pool):
    """A Mac joins (after a restart, say) and the scheduler runs once. Returns the assignment it
    sent, or None if it started nothing."""
    core = pool.core
    if core.registry.get("third") is None:
        await pool.join("third", pool.host_token, mem=16 << 30)
    sent = len(pool.sent["third"])
    await core.scheduler.tick()
    new = [m for m in pool.sent["third"][sent:] if isinstance(m, P.StageAssignment)]
    return new[-1] if new else None


async def _until(done, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.005)


async def _disagree(pool):
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    await pool.replay(vid, 7, agrees=False)


async def _misreport(pool):
    vid = await pool.sample(7)
    mx.save_safetensors(str(pool.core.verification.bundle_path(vid)), pool.tensors(8))
    await pool.core.verification.on_bundle_ready("worker", P.VerifyBundleReady(
        verify_id=vid, job_id=pool.job.id, stage_idx=0, step=7, path="bundle"))


async def _keep_back_twice(pool):
    first, second = await pool.sample(7), await pool.sample(9)
    await pool.hand_over(first, 7, error="bundle no longer held")
    await pool.hand_over(second, 9, error="bundle no longer held")


@pytest.mark.parametrize("caught", [_disagree, _misreport, _keep_back_twice],
                         ids=["replay-disagreed", "bundle-not-committed", "kept-back-twice"])
async def test_a_stop_between_a_failed_check_and_its_rewind_still_takes_the_job_back(
        pool, tmp_path, monkeypatch, caught):
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    early, late = _checkpoint(pool, 5), _checkpoint(pool, 10)
    before = pool.book()
    monkeypatch.setattr(core.verification, "_caught", _stop)
    with pytest.raises(RuntimeError):
        await caught(pool)
    assert core.db.get(Job, job.id).last_checkpoint_step == 10   # nothing went back before the stop

    again = _restart(pool, tmp_path)
    assignment = await _schedule(pool)
    assert (assignment.resume_step, assignment.checkpoint_url) == (5, f"/jobs/{job.id}/checkpoints/5")
    assert _checkpoint_steps(pool) == [5] and early.exists() and not late.exists()
    assert again.db.get(Job, job.id).last_checkpoint_step == 5
    assert _rewinds_owed(again) == []
    assert pool.book() == pytest.approx(before)


async def test_a_stop_after_a_check_that_only_overbilled_does_not_take_the_job_back(
        pool, tmp_path, monkeypatch):
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step, flops=core._max_step_flops(job, job.current, 0) if step == 7 else None)
    _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    monkeypatch.setattr(core.verification, "_caught", _stop)
    with pytest.raises(RuntimeError):
        await pool.replay(vid, 7, agrees=True)
    assert pool.status(vid) == "failed"

    again = _restart(pool, tmp_path)
    assert (await _schedule(pool)).resume_step == 10       # the step was computed right
    assert _checkpoint_steps(pool) == [5, 10] and _rewinds_owed(again) == []


async def test_a_stop_while_a_failed_check_is_written_leaves_neither_it_nor_its_rewind(
        pool, tmp_path, monkeypatch):
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    forfeit = core.credits.forfeit_hold

    def stop_before_commit(*args, also, **kwargs):
        def write_then_stop(s):
            also(s)
            s.flush()                                   # all of it written, nothing committed
            raise RuntimeError("the coordinator stopped here")
        return forfeit(*args, also=write_then_stop, **kwargs)

    monkeypatch.setattr(core.credits, "forfeit_hold", stop_before_commit)
    with pytest.raises(RuntimeError):
        await pool.replay(vid, 7, agrees=False)
    assert pool.status(vid) == "running" and pool.hold().status == "held"
    assert _rewinds_owed(core) == []

    again = _restart(pool, tmp_path)
    assert again.db.get(Verification, vid).status == "queued"  # it will be replayed again
    assert (await _schedule(pool)).resume_step == 10            # nothing was rejected yet
    assert _checkpoint_steps(pool) == [5, 10]


async def test_a_stop_in_the_middle_of_a_rewind_still_removes_the_rejected_checkpoint(
        pool, tmp_path, monkeypatch):
    """It stopped after the job's record went back and before the checkpoint's file was deleted.
    Nothing named the file any more, so it stayed, and was served, for ever."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    early, late = _checkpoint(pool, 5), _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    monkeypatch.setattr(core.checkpoints, "merged_steps", _stop_now)   # runs after the commit
    with pytest.raises(RuntimeError):
        await pool.replay(vid, 7, agrees=False)
    assert _checkpoint_steps(pool) == [5] and late.exists()

    app = create_app(_config(tmp_path))                 # the coordinator starts again
    again = app.state.core
    await again.scheduler.tick()
    client = TestClient(app)
    assert client.get(f"/jobs/{job.id}/checkpoints/10").status_code == 404
    assert client.get(f"/jobs/{job.id}/checkpoints/5").status_code == 200
    assert not late.exists() and early.exists()
    assert _rewinds_owed(again) == []


async def test_a_rewind_left_on_record_is_applied_once_more_and_then_never_again(
        pool, tmp_path, monkeypatch):
    """It stopped after the job had gone back and before that was crossed off. The next start
    applies it again, which changes nothing, and crosses it off: a rewind applied at every start
    would take each time a checkpoint that carries nothing about what it rests on."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    early = _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    distrust_from = core.distrust_from

    async def then_stop(*args, **kwargs):
        await distrust_from(*args, **kwargs)
        raise RuntimeError("the coordinator stopped here")

    monkeypatch.setattr(core, "distrust_from", then_stop)
    with pytest.raises(RuntimeError):
        await pool.replay(vid, 7, agrees=False)
    assert _checkpoint_steps(pool) == [5]

    again = _restart(pool, tmp_path)
    assert len(_rewinds_owed(again)) == 1
    await again.scheduler.tick()
    assert _rewinds_owed(again) == [] and _checkpoint_steps(pool) == [5] and early.exists()

    # A checkpoint past the rejected step with no record of what it rests on, as from before the
    # upgrade: applying the rewind once more would take it.
    probe = again.checkpoints.merged_path(job.id, 12)
    probe.write_bytes(b"old")
    again.db.add(Checkpoint(job_id=job.id, step=12, path=str(probe)))
    again.db.update(Job, job.id, last_checkpoint_step=12)
    _restart(pool, tmp_path)
    assert (await _schedule(pool)).resume_step == 12
    assert _checkpoint_steps(pool) == [5, 12] and probe.exists()


@pytest.mark.parametrize("first", ["old-epoch", "retry"])
async def test_two_rewinds_cut_short_by_one_stop_are_both_applied(
        pool, tmp_path, plain_merge, first):
    """A retry resumed from the checkpoint of step 10; then a replay of the old epoch's step 7
    failed, and the retry kept back two sampled steps. Both rewinds were waiting for a checkpoint
    merge when the coordinator stopped. The retry's alone would only take back its own step 15."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    first_data = await _upload(pool, 5)
    await _upload(pool, 10)
    old = await pool.sample(7)
    await pool.hand_over(old, 7)
    assert (await _retry(pool)).resume_step == 10
    await _upload(pool, 15)
    kept = {step: await core.verification.request_replay(job, "third", 2, 0, step)
            for step in (12, 13)}
    before = pool.book()

    async def reject_old():
        await pool.replay(old, 7, agrees=False)

    async def reject_retry():
        for step, vid in kept.items():
            await core.verification.on_bundle_ready("third", P.VerifyBundleReady(
                verify_id=vid, job_id=job.id, stage_idx=0, step=step, error="bundle no longer held"))

    rejections = [(reject_old, lambda: pool.status(old) == "failed"),
                  (reject_retry, lambda: pool.status(kept[13]) == "refused")]
    if first == "retry":
        rejections.reverse()
    async with core.checkpoint_lock(job.id):            # a merge under way: both rewinds wait
        waiting = []
        for reject, done in rejections:
            waiting.append(asyncio.ensure_future(reject()))
            await _until(done)
        for task in waiting:                            # the coordinator stops here
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)
    assert len(_rewinds_owed(core)) == 2

    again = _restart(pool, tmp_path)
    assert (await _schedule(pool)).resume_step == 5
    assert _checkpoint_steps(pool) == [5] and _rewinds_owed(again) == []
    assert again.checkpoints.merged_path(job.id, 5).read_bytes() == first_data
    assert not any(again.checkpoints.merged_path(job.id, s).exists() for s in (10, 15))
    assert pool.book() == pytest.approx(before)


async def test_a_stop_before_a_finished_job_heard_of_a_failed_check_still_marks_its_adapter(
        pool, tmp_path, monkeypatch):
    core, job = pool.core, pool.job
    for step in range(1, 8):
        await pool.step(step)
    _checkpoint(pool, 20)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    pool.end_epoch()
    job.row.status = "completed"
    core.db.save(job.row)
    before = pool.book()
    monkeypatch.setattr(core.verification, "_caught", _stop)
    with pytest.raises(RuntimeError):
        await pool.replay(vid, 7, agrees=False)

    again = _restart(pool, tmp_path)
    await again.scheduler.tick()
    row = again.db.get(Job, job.id)
    assert row.status == "completed" and row.last_checkpoint_step == 20     # not reopened
    assert "step 7" in row.error and "failed verification" in row.error
    assert _rewinds_owed(again) == []
    assert pool.book() == pytest.approx(before)


async def test_a_job_whose_rewind_cannot_be_applied_does_not_start(pool, tmp_path, monkeypatch):
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    monkeypatch.setattr(core.verification, "_caught", _stop)
    with pytest.raises(RuntimeError):
        await _disagree(pool)

    again = _restart(pool, tmp_path)
    again.distrust_from = _stop                          # the disk or the database fails
    assert await _schedule(pool) is None                # it waits rather than start from step 10
    assert len(_rewinds_owed(again)) == 1
    del again.distrust_from
    assert (await _schedule(pool)).resume_step == 5
    assert _rewinds_owed(again) == []


async def test_the_scheduler_waits_for_a_rewind_under_way_rather_than_start_from_its_checkpoint(
        pool):
    """The rewind waited for a checkpoint merge while the scheduler ran: it started the next
    epoch from the rejected checkpoint, which the rewind then had to abort."""
    core, job = pool.core, pool.job
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    await pool.join("third", pool.host_token, mem=16 << 30)

    def assignments():
        return [m for sent in pool.sent.values() for m in sent if isinstance(m, P.StageAssignment)]

    async with core.checkpoint_lock(job.id):            # a merge under way: the rewind waits
        failing = asyncio.ensure_future(pool.replay(vid, 7, agrees=False))
        await _until(lambda: pool.status(vid) == "failed")
        scheduling = asyncio.ensure_future(core.scheduler.tick())
        await asyncio.sleep(0.05)
        assert assignments() == []
    await failing
    await scheduling
    assert [a.resume_step for a in assignments()] == [5]
    assert job.current.epoch == 2 and not job.current.closed
    assert _rewinds_owed(core) == []


async def test_a_failed_check_from_before_the_upgrade_is_not_applied_at_a_start(pool, tmp_path):
    """A pool's history holds failed checks whose rewinds were done long ago, by rules that took
    more: only a rewind recorded with its verdict is applied again."""
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    _checkpoint(pool, 10)
    vid = await pool.sample(7)
    await pool.hand_over(vid, 7)
    pool.core.db.update(Verification, vid, status="failed", detail="replay mismatch",
                        finished_at=now())

    again = _restart(pool, tmp_path)
    assert (await _schedule(pool)).resume_step == 10
    assert _checkpoint_steps(pool) == [5, 10] and _rewinds_owed(again) == []


# --------------------------------------------------------------------------- what a step bills


def _row_cost(job, step):
    """What an honest stage meters for ``step`` of ``job``: its rows drawn and padded as the
    first stage draws and pads them (make_batch), through the whole model."""
    spec = job.spec
    batch = make_batch(load_examples(spec.dataset_path, spec.model, spec.max_seq_len), step,
                       spec.batch_size, spec.seed)
    return stage_step_flops(job.profile, 0, job.profile.num_layers, batch.inputs.size,
                            batch.inputs.shape[1], True)


async def _report(pool, epoch, step, flops=None, job=None):
    """The worker's report of ``step`` in ``epoch`` (Pool.step reports epoch 1 of the pool's job)."""
    t = pool.tensors(step)
    await pool.core._on_step("worker", P.StepMetrics(
        job_id=(job or pool.job).id, epoch=epoch, stage_idx=0, step=step, loss=1.0,
        in_digest=digest(t["x_in"]), out_digest=digest(t["out"]),
        usage=P.UsageSample(flops=pool.cost if flops is None else flops, tokens=2 * SEQ,
                            peak_mem_bytes=1, resident_mem_bytes=1, mem_byte_seconds=1.0,
                            wall_s=1.0, busy_s=0.5)))


def _next_epoch(pool, resume=None) -> int:
    """The scheduler starts the job's next epoch on the worker, from its last checkpoint (or
    from ``resume``). Returns the epoch."""
    core, job = pool.core, pool.job
    epoch, layers = job.row.epoch + 1, job.profile.num_layers
    resume = job.row.last_checkpoint_step if resume is None else resume
    job.current = EpochState(epoch=epoch, plans=[StagePlan(0, "worker", 0, layers, 0)],
                             resume_step=resume)
    job.row.epoch, job.row.status = epoch, "running"
    core.db.save(job.row)
    core.db.add(StageRun(job_id=job.id, epoch=epoch, stage_idx=0, node_id="worker",
                         layer_start=0, layer_end=layers))
    core.registry.get("worker").assignment = Assignment(job.id, epoch, 0)
    return epoch


def _sampled(pool, epoch) -> list[int]:
    with pool.core.db.session() as s:
        return sorted(v.step for v in s.exec(select(Verification).where(
            Verification.kind == "replay", Verification.job_id == pool.job.id,
            Verification.epoch == epoch)).all())


async def _fails_itself(pool, epoch, last_step):
    """The worker's stage stops with an error of its own (out of memory, say)."""
    await pool.core.recovery.on_stage_finished("worker", P.StageFinished(
        job_id=pool.job.id, epoch=epoch, stage_idx=0, reason="error", last_step=last_step,
        detail="out of memory"))


async def test_a_step_claimed_at_the_most_it_could_cost_is_billed_what_its_rows_cost(pool):
    """Each step was billed up to the most any step of the stage could cost: every row as long
    as the job allows. A node that claimed that for every step was paid 30 to 75 times what
    the tiny job's short rows cost, and only a sampled step could show it."""
    core, job = pool.core, pool.job
    before = pool.book()
    ceiling = core._max_step_flops(job, job.current, 0)
    for step in range(1, 8):
        await pool.step(step, flops=ceiling)
    billed = {r.step: r.billed_flops for r in core.ledger.job_records(job.id)}
    assert billed == {step: pytest.approx(_row_cost(job, step)) for step in range(1, 8)}
    assert max(billed.values()) < ceiling / 25
    assert pool.spent() == pytest.approx(sum(billed.values()))
    assert core.credits.pending_earnings(pool.host.id) == pytest.approx(sum(billed.values()))
    assert pool.book() == pytest.approx(before)


async def test_an_honest_step_is_billed_what_it_reports_and_never_more(pool):
    core, job = pool.core, pool.job
    claims = {step: _row_cost(job, step) for step in range(1, 6)}   # what an honest stage meters
    claims[6] = _row_cost(job, 6) / 3                               # less than its rows cost
    for step, claim in claims.items():
        await pool.step(step, flops=claim)
    billed = {r.step: r.billed_flops for r in core.ledger.job_records(job.id)}
    assert billed == claims                                         # to the last FLOP


async def test_until_the_rows_of_a_dataset_are_read_a_step_is_billed_up_to_its_ceiling(
        core, tiny_model, tiny_dataset, monkeypatch):
    """The coordinator needs the dataset's rows (and for text, the model's tokenizer) to know
    what a step's rows cost. Without them it bills as before: up to the most a step can cost."""
    def unreadable(*a):
        raise OSError("tokenizer not available")

    monkeypatch.setattr("slashcompute.coordinator.core.row_lengths", unreadable)
    pool = Pool(core, tiny_model, tiny_dataset)
    await pool.join("worker", pool.host_token)
    assert await core.read_rows(pool.job) is None
    ceiling = core._max_step_flops(pool.job, pool.job.current, 0)
    await pool.step(1, flops=1e15)
    assert pool.spent() == pytest.approx(ceiling)


async def test_a_node_cannot_spend_a_budget_faster_than_its_batches_cost(pool):
    """One node reporting steps, each claiming far more than it cost: the budget lasts as many
    steps as the real batches allow, then the job is cancelled as spent."""
    core, spec = pool.core, pool.job.spec
    job = core.submit(spec.model_copy())
    job.profile = pool.job.profile
    await core.read_rows(job)
    costs = [_row_cost(job, step) for step in range(1, 21)]
    budget = sum(costs[:3]) + costs[3] / 2
    core.credits.reserve_job(pool.requester.id, job.id, budget)
    job.current = EpochState(epoch=1, plans=[StagePlan(0, "worker", 0, job.profile.num_layers, 0)])
    job.row.status, job.row.epoch = "running", 1
    before = pool.book()
    reported = 0
    for step in range(1, 21):
        if job.row.status == "cancelled":
            break
        await _report(pool, 1, step, flops=1e15, job=job)
        reported += 1
    assert (reported, job.row.error) == (4, "FLOP budget spent")
    billed = [r.billed_flops for r in core.ledger.job_records(job.id)]
    assert billed == pytest.approx(costs[:3] + [costs[3] / 2])
    assert core.credits.job_account(job.id).spent_flops == pytest.approx(budget)
    assert pool.book() == pytest.approx(before)


# --------------------------------------------------------------------------- a checked step per epoch


async def test_every_epoch_a_node_bills_in_has_a_sampled_step_and_not_a_fixed_one(pool):
    """Each step was sampled on its own at verify_rate (1 in 20), so a short epoch usually had
    none, and its steps were paid on the node's word. Now one of each node's steps is drawn as
    it bills the first: over many draws every epoch has one, and it can be any of its steps."""
    core = pool.core
    core.cfg.verify_rate = 0.05
    first = []
    for seed in range(200):
        core.verification.rng = random.Random(seed)
        epoch = _next_epoch(pool, resume=15)                    # five steps left: 16..20
        for step in range(16, 21):
            await _report(pool, epoch, step)
        sampled = _sampled(pool, epoch)
        assert sampled, seed
        first.append(sampled[0])
        pool.job.current.closed = True
    assert set(first) == set(range(16, 21))


async def test_the_drawn_step_comes_no_later_than_the_epochs_next_checkpoint(pool):
    """A node that ends its own epoch is paid up to the job's last checkpoint (see below), so
    the step drawn to be checked comes before the first checkpoint the epoch makes."""
    core = pool.core
    core.cfg.verify_rate, core.cfg.checkpoint_every = 0.05, 4
    first = set()
    for seed in range(100):
        core.verification.rng = random.Random(seed)
        epoch = _next_epoch(pool, resume=0)
        for step in range(1, 9):
            await _report(pool, epoch, step)
        first.add(_sampled(pool, epoch)[0])
        pool.job.current.closed = True
    assert first == {1, 2, 3, 4}


async def test_with_nobody_to_check_a_node_it_is_sampled_and_paid_as_before(pool):
    """A pool of one Mac (or, on a public pool, of one account's Macs) has nobody to replay a
    step: nothing that needs a check changes there. Steps are sampled as they always were, a
    node that ends its own epoch keeps what it billed, and keeping steps back is counted per
    epoch."""
    core, job = pool.core, pool.job
    await core.recovery.on_node_lost("checker", "disconnected")
    assert core.verification.can_check("worker") is False
    core.cfg.verify_rate = 0.05
    for seed in range(100):
        core.verification.rng, today = random.Random(seed), random.Random(seed)
        epoch = _next_epoch(pool, resume=10)
        for step in range(11, 21):
            await _report(pool, epoch, step)
        assert _sampled(pool, epoch) == [s for s in range(11, 21) if today.random() < 0.05], seed
        job.current.closed = True

    core.cfg.verify_rate = 0.0
    spent = pool.spent()
    for _ in range(2):
        epoch = _next_epoch(pool, resume=0)
        await _report(pool, epoch, 1)
        vid = await core.verification.request_replay(job, "worker", epoch, 0, 1)
        await pool.hand_over(vid, 1, error="bundle no longer held")
        assert pool.status(vid) == "refused"                    # step 1 goes back to the job
        await _report(pool, epoch, 2)
        await _fails_itself(pool, epoch, 2)
    assert core.registry.get("worker").canary_passed is True    # one kept back in each epoch
    assert pool.spent() == pytest.approx(spent + 2 * pool.cost)  # step 2 of each, as before


# --------------------------------------------------------------------------- ending one's own epoch


async def test_a_node_that_ends_its_own_epoch_cannot_bill_the_same_steps_again(pool):
    """Each epoch resumes from the job's last checkpoint, so the steps after it are run and
    billed again. A node that ended its own epoch (an error of its own stage) could bill them
    once per epoch, up to max_recoveries times, all paid."""
    core = pool.core
    before = pool.book()
    for step in range(1, 6):
        await pool.step(step)
    _checkpoint(pool, 5)
    for step in range(6, 11):
        await pool.step(step)
    epoch = 1
    for _ in range(5):
        await _fails_itself(pool, epoch, 10)
        epoch = _next_epoch(pool)                               # from the checkpoint of step 5
        for step in range(6, 11):
            await _report(pool, epoch, step)
    assert pool.spent() == pytest.approx(10 * pool.cost)        # each step once
    assert pool.book() == pytest.approx(before)


async def test_a_node_that_ends_its_own_epoch_keeps_its_strikes(pool):
    """Keeping back verify_max_target_errors (2) sampled steps in one epoch catches a node. The
    count started again with every epoch, and a node ends its own epoch whenever it likes."""
    core, job = pool.core, pool.job
    await pool.step(1)
    first = await pool.sample(1)
    await pool.hand_over(first, 1, error="bundle no longer held")
    assert core.registry.get("worker").canary_passed is True
    await _fails_itself(pool, 1, 1)

    epoch = _next_epoch(pool)
    await _report(pool, epoch, 1)
    second = await core.verification.request_replay(job, "worker", epoch, 0, 1)
    await pool.hand_over(second, 1, error="bundle no longer held")
    assert pool.status(second) == "refused"
    assert core.registry.get("worker").canary_passed is False   # the second in the job
    assert job.current.closed


async def test_a_node_caught_in_an_earlier_epoch_has_no_step_to_keep_back(pool):
    core, job = pool.core, pool.job
    await pool.step(1)
    vid = await pool.sample(1)
    await pool.hand_over(vid, 1)
    await pool.replay(vid, 1, agrees=False)
    assert pool.status(vid) == "failed"
    core.registry.get("worker").canary_passed = True            # it reconnected and passed one

    epoch = _next_epoch(pool)
    await _report(pool, epoch, 1)
    again = await core.verification.request_replay(job, "worker", epoch, 0, 1)
    await pool.hand_over(again, 1, error="bundle no longer held")
    assert core.registry.get("worker").canary_passed is False
    assert job.current.closed


async def test_a_step_a_node_left_with_is_no_strike_in_a_later_epoch_whatever_its_agent_says(pool):
    """Leaving with a sampled step costs the hold so far and no strike, in the job's later epochs
    too. A node back in a new session is asked again, and an older agent then answers that the
    bundle is gone: that is on record as leaving, not as a step kept back, so a step it does
    keep back in the next epoch is its first strike in the job and not its second."""
    from slashcompute.coordinator.verification import LEFT_DETAIL

    core, job = pool.core, pool.job
    await pool.step(1)
    gone = await pool.sample(1)
    await core.recovery.on_node_lost("worker", "did not reconnect within 60s")
    await pool.join("worker", pool.host_token, session="after")
    await core.verification.tick()                              # asked again
    await pool.hand_over(gone, 1, error="bundle no longer held")
    assert pool.status(gone) == "refused"
    assert core.db.get(Verification, gone).detail == f"{LEFT_DETAIL} (bundle no longer held)"

    epoch = _next_epoch(pool)
    await _report(pool, epoch, 1)
    kept = await core.verification.request_replay(job, "worker", epoch, 0, 1)
    await pool.hand_over(kept, 1, error="bundle no longer held")
    assert pool.status(kept) == "refused"
    assert core.registry.get("worker").canary_passed is True    # one kept back, not two
    assert not job.current.closed


async def test_an_honest_node_that_crashes_once_loses_only_the_steps_after_the_checkpoint(pool):
    """The lid of a Mac closes: its steps after the last checkpoint are lost and the job runs
    them again, so they are not paid twice. Everything the job keeps is paid as usual, and the
    Mac is not treated as a cheat."""
    core, credits, job = pool.core, pool.core.credits, pool.job
    before = pool.book()
    core.registry.get("worker").assignment = Assignment(job.id, 1, 0)
    for step in range(1, 13):
        await pool.step(step)
    _checkpoint(pool, 10)
    await core.recovery.on_node_lost("worker", "heartbeat timeout")
    assert job.current.closed and job.row.status == "recovering" and job.row.recoveries == 1
    assert pool.spent() == pytest.approx(10 * pool.cost)        # steps 11 and 12 run again
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(10 * pool.cost)
    assert core.db.get(Node, "worker").canary_passed is not False
    with core.db.session() as s:
        assert not s.exec(select(Verification).where(Verification.status.in_(
            ["failed", "refused"]))).all()
    assert pool.book() == pytest.approx(before)


# --------------------------------------------------------------------------- checkpoint-abort-forfeits-retained-work-51ec
# Scan finding checkpoint-abort-forfeits-retained-work-51ec: a node ended its epoch while the
# epoch's checkpoint was being merged. Its steps after the job's last checkpoint went back to the
# job, and then the merge moved the job on to the new checkpoint anyway, so the retry resumed from
# it: the job kept steps nobody was paid for.


@pytest.fixture
def held_merge(monkeypatch, plain_merge):
    """A merge (plain_merge's) waits in the coordinator's worker thread until it is let go, so
    the loop does other things while an upload awaits it."""
    started, go = threading.Event(), threading.Event()

    def merge(parts, out):
        started.set()
        assert go.wait(10)
        out.write_bytes(b"".join(p.read_bytes() for p in parts))

    monkeypatch.setattr("slashcompute.coordinator.checkpoints.merge_checkpoints", merge)
    return started, go


async def _while_merging(pool, held, step, *meanwhile):
    """The epoch running uploads its checkpoint of ``step``, and ``meanwhile`` run on the loop,
    in order, while the coordinator merges it. Returns the error the upload was refused with
    (None if it was taken)."""
    started, go = held
    upload = asyncio.ensure_future(_upload(pool, step))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        for then in meanwhile:
            await then()
    finally:
        go.set()
    try:
        await upload
    except ValueError as e:
        return e
    return None


def _node_ends_it(pool, how):
    """The worker ends epoch 1 itself, one of the ways that costs it its steps after the job's
    last checkpoint."""
    core = pool.core

    async def drain_overruns():
        node = core.registry.get("worker")
        node.draining, node.drain_deadline = True, time.monotonic() - 1
        await core.recovery.tick()

    async def leaves():
        await core.recovery.on_node_lost("worker", "heartbeat timeout")

    async def fails():
        await _fails_itself(pool, 1, 10)

    return {"its drain overran": drain_overruns, "it left": leaves, "its stage failed": fails}[how]


@pytest.mark.parametrize("how", ["its drain overran", "it left", "its stage failed"])
async def test_a_checkpoint_still_merging_when_its_node_ends_the_epoch_is_not_kept(
        pool, held_merge, how):
    core, job = pool.core, pool.job
    before = pool.book()
    core.registry.get("worker").assignment = Assignment(job.id, 1, 0)
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    refused = await _while_merging(pool, held_merge, 10, _node_ends_it(pool, how))

    retry = await _retry(pool)
    # Steps 6 to 10 went back to the job, which runs them again: it pays for what it keeps.
    assert retry.resume_step == 5
    assert pool.spent() == pytest.approx(retry.resume_step * pool.cost)
    assert isinstance(refused, ValueError)
    assert job.row.last_checkpoint_step == 5 and core.db.get(Job, job.id).last_checkpoint_step == 5
    assert _checkpoint_steps(pool) == [5]
    assert not core.checkpoints.merged_path(job.id, 10).exists()
    assert pool.book() == pytest.approx(before)


async def test_a_retry_that_starts_while_the_old_epoch_merges_keeps_its_own_checkpoint(
        pool, held_merge):
    """The other order: the retry started from the checkpoint of step 5 before the old epoch's
    merge of step 10 was done. The job's resume point then jumped to step 10 under the retry,
    and the retry's own upload of step 10 was not merged, as a recorded step never is again."""
    core, job = pool.core, pool.job
    before = pool.book()
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    retries = []

    async def retry():
        retries.append(await _retry(pool))

    refused = await _while_merging(pool, held_merge, 10, _node_ends_it(pool, "its stage failed"),
                                   retry)
    [asg] = retries
    assert asg.resume_step == 5
    ours = await _upload(pool, 10)                              # the retry's own, of the same step
    assert core.checkpoints.merged_path(job.id, 10).read_bytes() == ours
    record = _checkpoint_rows(pool)[10]
    assert (record.epoch, record.parent_step) == (asg.epoch, 5)
    assert job.row.last_checkpoint_step == 10
    assert isinstance(refused, ValueError)
    assert pool.spent() == pytest.approx(5 * pool.cost)         # 6 to 10 went back to the job
    assert pool.book() == pytest.approx(before)


async def test_a_checkpoint_recorded_before_its_node_ends_the_epoch_is_kept_and_paid(
        pool, plain_merge):
    """Recorded first, it is what the epoch ended at: the node loses nothing up to it."""
    core, job = pool.core, pool.job
    before = pool.book()
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    await _upload(pool, 10)
    await _fails_itself(pool, 1, 10)
    retry = await _retry(pool)
    assert retry.resume_step == 10 and _checkpoint_steps(pool) == [5, 10]
    assert pool.spent() == pytest.approx(10 * pool.cost)
    assert pool.book() == pytest.approx(before)


# --------------------------------------------------------------------------- coordinator-checkpoint-error-forfeits-contributor-credit-51ec
# Scan finding coordinator-checkpoint-error-forfeits-contributor-credit-51ec: the coordinator could
# not store a checkpoint (its disk was full, say) and answered the upload with a 500. The worker
# reports any failed upload as its stage failing, and the coordinator took that as the node ending
# its own epoch: its steps after the job's last checkpoint went back to the job.


def _coordinator_fails(pool, monkeypatch, where):
    """From now on the coordinator's own disk or database fails ``where`` in every upload."""
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    def locked(*rows):
        raise RuntimeError("database is locked")

    if where == "at the record":
        monkeypatch.setattr(pool.core.db, "save_all", locked)
        return
    name = "_write_atomic" if where == "storing the upload" else "merge_checkpoints"
    monkeypatch.setattr(f"slashcompute.coordinator.checkpoints.{name}", full)


@pytest.mark.parametrize("where", ["storing the upload", "in the merge", "at the record"])
async def test_a_checkpoint_the_coordinator_cannot_store_costs_its_node_nothing(
        pool, plain_merge, monkeypatch, where):
    core, job, credits = pool.core, pool.job, pool.core.credits
    before = pool.book()
    core.registry.get("worker").assignment = Assignment(job.id, 1, 0)
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    _coordinator_fails(pool, monkeypatch, where)
    with pytest.raises(Exception):
        await _upload(pool, 10)                                 # answered with a 500
    await _fails_itself(pool, 1, 10)                            # as the worker reports any failed upload

    assert pool.spent() == pytest.approx(10 * pool.cost)        # nothing went back to the job
    assert job.current.closed and job.row.status == "recovering" and job.row.recoveries == 1
    assert "could not store the checkpoint of step 10" in job.row.error
    assert job.row.last_checkpoint_step == 5 and core.db.get(Job, job.id).last_checkpoint_step == 5
    assert _checkpoint_steps(pool) == [5]
    assert not core.checkpoints.merged_path(job.id, 10).exists()
    assert core.registry.get("worker").canary_passed is True    # no strike either
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(10 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_coordinator_that_can_never_store_a_checkpoint_still_ends_the_job(
        pool, plain_merge, monkeypatch):
    """Each epoch it ends that way is one of the job's recoveries, as any failed epoch is, so the
    job does not retry for ever; and nobody is blamed for any of them."""
    core, job = pool.core, pool.job
    core.cfg.max_recoveries = 3
    before = pool.book()
    _coordinator_fails(pool, monkeypatch, "in the merge")
    epoch, billed = 1, 0
    while True:
        for step in range(1, 6):
            await _report(pool, epoch, step)
            billed += 1
        with pytest.raises(Exception):
            await _upload(pool, 5)
        await _fails_itself(pool, epoch, 5)
        if job.row.status == "failed" or epoch > core.cfg.max_recoveries:
            break
        epoch = _next_epoch(pool)
    assert job.row.status == "failed" and "too many recoveries" in job.row.error
    assert epoch == core.cfg.max_recoveries + 1
    assert pool.spent() == pytest.approx(billed * pool.cost)    # every step it ran, paid once
    assert pool.book() == pytest.approx(before)


async def test_a_checkpoint_file_that_cannot_be_read_is_the_failure_of_the_node_that_sent_it(pool):
    """Refused to it as it comes, so its stage fails as its own, and it is the one that ended the
    epoch; before, the merge failed on it, on whichever stage's upload completed the step."""
    core, job = pool.core, pool.job
    before = pool.book()
    for step in range(1, 11):
        await pool.step(step)
    _checkpoint(pool, 5)
    with pytest.raises(ValueError, match="not a checkpoint file"):
        await _upload(pool, 10)
    assert not job.current.closed and job.row.last_checkpoint_step == 5
    await _fails_itself(pool, 1, 10)
    retry = await _retry(pool)
    assert retry.resume_step == 5
    assert pool.spent() == pytest.approx(5 * pool.cost)         # 6 to 10 are run again
    assert pool.book() == pytest.approx(before)


# --------------------------------------------------------------------------- replay-transfer-failure-erases-earnings-b83f
# Scan finding replay-transfer-failure-erases-earnings-b83f: a bundle upload answered with a server
# error was tried once and reported without a kind, which the coordinator takes as the step kept
# back: everything held for the epoch so far, and a strike. That included the coordinator's own
# disk failing while it stored the bundle (a 500), and a proxy's 502, 503 or 504.


async def _pool_with_its_app(tmp_path, tiny_model, tiny_dataset):
    """The ``pool`` fixture's pool, on the coordinator of an app, and a client of that app that
    gets its answers as an agent would (a 500 for an error, not the exception)."""
    app = create_app(_config(tmp_path))
    p = Pool(app.state.core, tiny_model, tiny_dataset)
    await p.join("worker", p.host_token)
    await p.join("checker", p.other_token)
    await p.core.read_rows(p.job)
    return p, TestClient(app, raise_server_exceptions=False)


class _ThroughTheApp:
    """The coordinator's bundle upload as the worker's agent reaches it: through the app."""

    def __init__(self, client):
        self.client, self.answers = client, []

    def put_bytes(self, path, data, params=None, timeout=None):
        r = self.client.post(path, content=data)
        self.answers.append(r.status_code)
        r.raise_for_status()


def _coordinators_disk_fails(pool, monkeypatch, times=None):
    """The coordinator's disk fails the next ``times`` bundles it writes (None: every one), the
    way a full one does: with part of the file written."""
    from pathlib import Path

    root, write, failed = pool.core.cfg.coordinator_dir / "verify", Path.write_bytes, []

    def write_bytes(path, data):
        if root not in path.parents or (times is not None and len(failed) >= times):
            return write(path, data)
        failed.append(path)
        write(path, data[:len(data) // 2])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", write_bytes)


async def test_a_bundle_the_coordinator_could_not_store_at_first_is_sent_again_and_paid(
        tmp_path, tiny_model, tiny_dataset, monkeypatch):
    pool, client = await _pool_with_its_app(tmp_path, tiny_model, tiny_dataset)
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    _coordinators_disk_fails(pool, monkeypatch, times=2)
    endpoint = _ThroughTheApp(client)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.answers == [503, 503, 200] and pool.status(vid) == "queued"
    assert [p.name for p in core.verification.dir(vid).iterdir()] == ["bundle.safetensors"]
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


async def test_a_coordinator_that_can_never_store_the_bundle_blames_nobody_for_it(
        tmp_path, tiny_model, tiny_dataset, monkeypatch):
    """Its own disk, so the Mac is not taken for keeping the step back: the step goes unchecked
    and is not paid, as when no Mac can replay it, and the rest of the epoch is."""
    pool, client = await _pool_with_its_app(tmp_path, tiny_model, tiny_dataset)
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    core.cfg.verify_fetch_timeout_s = 1.0                       # what the agent is told it has
    _coordinators_disk_fails(pool, monkeypatch)
    endpoint = _ThroughTheApp(client)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    # Every try met the coordinator's 503. How many fit into that second is the machine's affair
    # (the test above counts the tries, with no limit on their time).
    assert endpoint.answers and set(endpoint.answers) == {503}
    assert pool.status(vid) == "fetching"
    assert credits.pending_earnings(pool.host.id) == pytest.approx(3 * pool.cost)
    assert not any(core.verification.dir(vid).iterdir())        # nothing half written is kept

    core.cfg.verify_fetch_timeout_s = 0.0                       # the coordinator's wait runs out
    await core.verification.tick()
    row = core.db.get(Verification, vid)
    assert row.status == "error" and "could not store" in row.detail
    assert pool.spent() == pytest.approx(2 * pool.cost)         # the unchecked step alone went back
    assert core.registry.get("worker").canary_passed is True and not pool.job.current.closed
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert pool.book() == pytest.approx(before)


@pytest.mark.parametrize("answer", ["the coordinator could not store it", "it was turned down"])
async def test_an_older_agents_plain_error_costs_what_the_coordinator_saw_of_the_upload(
        tmp_path, tiny_model, tiny_dataset, monkeypatch, caplog, answer):
    """An older agent tries once and reports any HTTP error without a kind. After the coordinator
    could not store the bundle that is no refusal; after an answer that turned it down (a 413, a
    proxy's, which the coordinator never saw) it still is, as before."""
    pool, client = await _pool_with_its_app(tmp_path, tiny_model, tiny_dataset)
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    vid = await pool.sample(2)
    if answer == "the coordinator could not store it":
        _coordinators_disk_fails(pool, monkeypatch)
        assert client.post(f"/verify/{vid}/bundle", content=b"bundle").status_code == 503
        assert f"verification {vid[:8]}: could not store the bundle" in caplog.text
    await _cannot_upload(pool, vid, 2, kind=None)              # what an older agent says to either
    if answer == "it was turned down":
        assert pool.status(vid) == "refused"
        assert pool.spent() == pytest.approx(0.0) and credits.pending_earnings(pool.host.id) == 0.0
        assert pool.book() == pytest.approx(before)
        return
    assert pool.status(vid) == "fetching"
    assert credits.pending_earnings(pool.host.id) == pytest.approx(3 * pool.cost)
    _longest_wait_over(core)
    await core.verification.tick()
    assert pool.status(vid) == "error"
    assert pool.spent() == pytest.approx(2 * pool.cost)
    assert core.registry.get("worker").canary_passed is True
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(2 * pool.cost)
    assert pool.book() == pytest.approx(before)


class _AnsweredOnTheWay:
    """A bundle upload that the first ``failures`` tries find answered with ``status`` before the
    coordinator stores anything: a proxy's 502, 503 or 504, a 429, or the 500 of a coordinator
    from before this fix, which did not record its disk failing."""

    def __init__(self, pool, status, failures):
        self.pool, self.status, self.failures, self.calls = pool, status, failures, 0

    def put_bytes(self, path, data, params=None, timeout=None):
        self.calls += 1
        if self.calls <= self.failures:
            req = httpx.Request("POST", "http://coordinator" + path)
            httpx.Response(self.status, request=req).raise_for_status()
        self.pool.core.verification.store_bundle(path.split("/")[2], data)


@pytest.mark.parametrize("status", [500, 502, 503, 504, 429])
async def test_a_server_error_on_the_way_is_tried_again_and_nothing_is_lost(
        pool, tmp_path, monkeypatch, status):
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    endpoint = _AnsweredOnTheWay(pool, status, failures=2)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.calls == 3 and pool.status(vid) == "queued"
    await pool.replay(vid, 2)
    pool.end_epoch()
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(3 * pool.cost)
    assert pool.book() == pytest.approx(before)


@pytest.mark.parametrize("status", [502, 500])
async def test_a_server_error_on_the_way_that_lasts_costs_what_an_upload_that_never_connects_costs(
        pool, tmp_path, monkeypatch, status):
    """No record of it here (a proxy's error, or an older coordinator's disk), so it is waited
    for and then counts as a step not handed over, exactly as when the upload cannot connect: an
    error the coordinator did not see is no excuse. The new agent says "unreachable", which an
    older coordinator reads the same way; before, it said nothing and lost the same at once."""
    core, credits = pool.core, pool.core.credits
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    core.cfg.verify_fetch_timeout_s = 0.4
    endpoint = _AnsweredOnTheWay(pool, status, failures=1000)
    vid = await _asked(pool, _worker_agent(pool, tmp_path, monkeypatch, endpoint), 2)
    assert endpoint.calls > 1 and pool.status(vid) == "fetching"
    assert credits.pending_earnings(pool.host.id) == pytest.approx(3 * pool.cost)
    core.cfg.verify_fetch_timeout_s = 0.0
    await core.verification.tick()
    assert pool.status(vid) == "refused"
    assert pool.spent() == pytest.approx(0.0) and credits.pending_earnings(pool.host.id) == 0.0
    assert core.registry.get("worker").canary_passed is True    # one step kept back, as before
    assert pool.book() == pytest.approx(before)


async def test_once_the_bundle_is_stored_a_report_that_it_failed_is_a_refusal_again(
        tmp_path, tiny_model, tiny_dataset, monkeypatch):
    """What excuses a report is the coordinator's own failure, and only while it lasts: a node
    whose bundle got stored after all cannot use that failure to say it was not."""
    pool, client = await _pool_with_its_app(tmp_path, tiny_model, tiny_dataset)
    before = pool.book()
    for step in (1, 2, 3):
        await pool.step(step)
    vid = await pool.sample(2)
    _coordinators_disk_fails(pool, monkeypatch, times=1)
    assert client.post(f"/verify/{vid}/bundle", content=b"bundle").status_code == 503
    assert client.post(f"/verify/{vid}/bundle", content=b"bundle").status_code == 200
    await _cannot_upload(pool, vid, 2, kind=None)
    assert pool.status(vid) == "refused"
    assert pool.spent() == pytest.approx(0.0)
    assert pool.book() == pytest.approx(before)
