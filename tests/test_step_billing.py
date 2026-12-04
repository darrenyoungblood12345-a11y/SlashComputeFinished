"""What a training step bills, and that what a node is paid for it has been checked.

Scan finding fabricated-training-flop-payout-0003: a node assigned to a job could bill it with
made-up FLOP figures, and the step that spent the budget ended the job before any check. Each
step is now billed no more than what its own rows cost, and the step that spends the budget is
checked like any other. What was left: a dataset read that failed once billed every later step
of the job up to the most a step can cost, for good; and a job whose budget ran out before a
node's drawn step paid that node for the epoch with none of its steps replayed.
"""

from __future__ import annotations

import asyncio
import random
import threading
from collections import Counter

import mlx.core as mx
import pytest
from sqlmodel import select

from slashcompute.common import protocol as P
from slashcompute.coordinator import core as core_module
from slashcompute.coordinator.db import EarningHold, HeldStep, StageRun, Verification
from slashcompute.coordinator.partitioner import StagePlan
from slashcompute.coordinator.scheduler import EpochState
from slashcompute.pipeline.data import load_examples, make_batch
from slashcompute.transport.serialization import digest

from test_earning_holds import SEQ, Pool, _member, _row_cost, core, pool  # noqa: F401

# --------------------------------------------------------------------------- helpers


def _held(core, job) -> dict[int, float]:
    """What is still held for the nodes of a job of one stage, by step."""
    with core.db.session() as s:
        rows = s.exec(select(HeldStep).join(EarningHold, HeldStep.hold_id == EarningHold.id).where(
            EarningHold.job_id == job.id, HeldStep.status == "held")).all()
        return {r.step: r.flops for r in rows}


def _tensors(job, step):
    """What a stage computed for ``step``: shaped as the step's own rows, so that its replay
    costs what they cost."""
    spec = job.spec
    shape = make_batch(load_examples(spec.dataset_path, spec.model, spec.max_seq_len), step,
                       spec.batch_size, spec.seed).inputs.shape
    mx.random.seed(step)
    return {"x_in": mx.random.randint(0, 50, shape), "out": mx.random.normal((*shape, 8))}


async def _bills(pool, job, node_id, stage_idx, step, flops=None):
    """``node_id``'s report of ``step`` of its stage of ``job`` in epoch 1, claiming what the
    step's rows cost (an honest stage meters that) or ``flops``. Stage k+1 takes in what stage k
    put out, so the chain check is satisfied."""
    core = pool.core
    t = _tensors(job, step)
    claim = core._step_flops(job, job.current, stage_idx, step) if flops is None else flops
    await core._on_step(node_id, P.StepMetrics(
        job_id=job.id, epoch=1, stage_idx=stage_idx, step=step, loss=1.0,
        in_digest=digest(t["x_in"] if stage_idx == 0 else t["out"]),
        out_digest=digest(t["out"]) if stage_idx == 0 else f"stage {stage_idx} step {step}",
        usage=P.UsageSample(flops=claim, tokens=2 * SEQ, peak_mem_bytes=1, resident_mem_bytes=1,
                            mem_byte_seconds=1.0, wall_s=1.0, busy_s=0.5)))


async def _job_on(pool, stages, steps=(1, 2, 3, 4)) -> object:
    """A new job of the pool's requester running epoch 1 from just before ``steps``, as one stage
    on each of ``stages`` (the model's layers split between them), whose budget pays for those
    steps but the last in full, and for half of the first report of the last (the last stage
    reports a step first)."""
    core = pool.core
    job = core.submit(pool.job.spec.model_copy())
    job.profile = pool.job.profile
    await core.read_rows(job)
    layers = job.profile.num_layers
    cuts = [round(i * layers / len(stages)) for i in range(len(stages) + 1)]
    plans = [StagePlan(i, node, cuts[i], cuts[i + 1], 0) for i, node in enumerate(stages)]
    job.current = EpochState(epoch=1, plans=plans, resume_step=steps[0] - 1)
    job.row.status, job.row.epoch = "running", 1
    core.db.save(job.row)
    for p in plans:
        core.db.add(StageRun(job_id=job.id, epoch=1, stage_idx=p.stage_idx, node_id=p.node_id,
                             layer_start=p.layer_start, layer_end=p.layer_end))

    def cost(stage_idx, step):
        return core._step_flops(job, job.current, stage_idx, step)

    budget = (sum(cost(p.stage_idx, s) for p in plans for s in steps[:-1])
              + cost(len(plans) - 1, steps[-1]) / 2)
    core.credits.reserve_job(pool.requester.id, job.id, budget)
    return job


async def _runs_out(pool, job, stages) -> int:
    """Every stage reports its steps, the last stage first, until the job is cancelled. Returns
    the step the budget ran out at."""
    step = 0
    while job.row.status != "cancelled":
        step += 1
        for stage_idx in reversed(range(len(stages))):
            if job.row.status == "cancelled":
                break
            await _bills(pool, job, stages[stage_idx], stage_idx, step)
    assert job.row.error == "FLOP budget spent"
    return step


def _replays(core, job, node_id="worker") -> list[Verification]:
    """The replays asked of ``node_id`` in the job's epoch 1, first sampled first."""
    with core.db.session() as s:
        return sorted(s.exec(select(Verification).where(
            Verification.kind == "replay", Verification.job_id == job.id, Verification.epoch == 1,
            Verification.target_node_id == node_id)).all(), key=lambda v: v.step)


async def _hands_over(pool, job, v, error=None):
    verification = pool.core.verification
    if error is None:
        mx.save_safetensors(str(verification.bundle_path(v.id)), _tensors(job, v.step))
    await verification.on_bundle_ready(v.target_node_id, P.VerifyBundleReady(
        verify_id=v.id, job_id=job.id, stage_idx=v.stage_idx, step=v.step,
        path=None if error else "bundle", error=error))


async def _checker_agrees(pool, job, v):
    verification = pool.core.verification
    await verification.tick()                    # hands the queued replay to the checker
    assert pool.status(v.id) == "running"
    mx.save_safetensors(str(verification.result_path(v.id)), {"out": _tensors(job, v.step)["out"]})
    await verification.on_result("checker", P.VerifyResult(verify_id=v.id, kind="replay"))


def _reads(monkeypatch, *, fail=lambda n: False, gate=None) -> list[int]:
    """The coordinator's reads of a dataset's rows, numbered from 1: read ``n`` fails if
    ``fail(n)``, and every read first waits for ``gate`` (a threading.Event) if one is given.
    Returns the list the reads are counted in."""
    real, calls = core_module.row_lengths, []

    def read(*args):
        calls.append(len(calls) + 1)
        n = len(calls)
        if gate is not None:
            assert gate.wait(10)
        if fail(n):
            raise OSError(11, "Resource temporarily unavailable")
        return real(*args)

    monkeypatch.setattr(core_module, "row_lengths", read)
    return calls


async def _pool_with(core, tiny_model, tiny_dataset) -> Pool:
    """The pool of test_earning_holds, built after the dataset reads were patched (its job's
    first read starts when the job is submitted)."""
    p = Pool(core, tiny_model, tiny_dataset)
    await p.join("worker", p.host_token)
    await p.join("checker", p.other_token)
    return p


# --------------------------------------------------------------------------- the dataset's rows


async def test_a_dataset_read_that_failed_once_is_read_again_and_bills_later_steps_what_they_cost(
        core, tiny_model, tiny_dataset, monkeypatch):
    """A momentary error in the first read of a job's rows billed every later step of the job up
    to the most a step can cost, for the whole life of the job. The read is tried again; once it
    succeeds, the steps after it are billed what their rows cost, and those still held from
    before are charged that too, the rest going back to the job."""
    calls = _reads(monkeypatch, fail=lambda n: n == 1)
    pool = await _pool_with(core, tiny_model, tiny_dataset)
    job = pool.job
    assert await core.read_rows(job) is None                    # the first read failed
    monkeypatch.setattr(core_module, "ROWS_RETRY_S", 0.0, raising=False)   # and the wait is over
    before = pool.book()
    ceiling = core._max_step_flops(job, job.current, 0)
    await pool.step(1, flops=ceiling)
    assert pool.spent() == pytest.approx(ceiling)               # not known yet: the ceiling
    assert await core.read_rows(job) is not None                # read again, and this time read
    await pool.step(2, flops=ceiling)
    await pool.step(3, flops=ceiling)

    costs = {step: _row_cost(job, step) for step in (1, 2, 3)}
    assert _held(core, job) == pytest.approx(costs)
    assert pool.spent() == pytest.approx(sum(costs.values()))
    assert pool.hold().flops == pytest.approx(sum(costs.values()))
    assert len(calls) == 2
    assert pool.book() == pytest.approx(before)


async def test_a_dataset_that_cannot_be_read_is_not_read_again_with_every_step(
        core, tiny_model, tiny_dataset, monkeypatch):
    """A dataset that can never be read is tried again once ROWS_RETRY_S have passed since the
    last failure, when a step needs its rows, and one read at a time: never once per step."""
    gate = threading.Event()
    gate.set()
    calls = _reads(monkeypatch, fail=lambda n: True, gate=gate)
    pool = await _pool_with(core, tiny_model, tiny_dataset)
    job = pool.job
    assert await core.read_rows(job) is None
    before = pool.book()
    ceiling = core._max_step_flops(job, job.current, 0)
    for step in range(1, 11):
        await pool.step(step, flops=1e15)
        await asyncio.sleep(0)
    assert len(calls) == 1                                      # the wait is a minute
    assert pool.spent() == pytest.approx(10 * ceiling)

    monkeypatch.setattr(core_module, "ROWS_RETRY_S", 0.0, raising=False)
    gate.clear()                                                # the next read takes a while
    first, reads = core._row_reads[job.id], set()
    for step in range(11, 16):
        await pool.step(step, flops=1e15)
        await asyncio.sleep(0)
        reads.add(core._row_reads[job.id])
    assert len(reads) == 1 and first not in reads               # one read under way, not five
    gate.set()
    assert await core.read_rows(job) is None
    assert len(calls) == 2
    assert pool.spent() == pytest.approx(15 * ceiling)
    assert pool.book() == pytest.approx(before)


async def test_steps_reported_before_the_first_read_is_done_are_held_at_what_their_rows_cost(
        core, tiny_model, tiny_dataset, monkeypatch):
    """A job's first steps can come before its rows have been read (a large dataset, a tokenizer
    still being fetched): they are billed up to the most a step can cost, and charged what their
    rows cost once the rows are known, if they are still held."""
    gate = threading.Event()
    _reads(monkeypatch, gate=gate)
    pool = await _pool_with(core, tiny_model, tiny_dataset)
    job = pool.job
    before = pool.book()
    ceiling = core._max_step_flops(job, job.current, 0)
    for step in (1, 2, 3):
        await pool.step(step, flops=ceiling)
    assert pool.spent() == pytest.approx(3 * ceiling)
    gate.set()
    assert await core.read_rows(job) is not None

    costs = {step: _row_cost(job, step) for step in (1, 2, 3)}
    assert _held(core, job) == pytest.approx(costs)
    assert pool.spent() == pytest.approx(sum(costs.values()))
    assert core.credits.pending_earnings(pool.host.id) == pytest.approx(sum(costs.values()))
    # What it billed is still on record: had one of those steps been sampled, its replay would
    # show it was billed above what its rows cost.
    billed = {r.step: r.billed_flops for r in core.ledger.job_records(job.id)}
    assert billed == pytest.approx({1: ceiling, 2: ceiling, 3: ceiling})
    assert pool.book() == pytest.approx(before)


async def test_a_job_that_ran_out_on_steps_billed_before_its_rows_were_read_gets_the_rest_back(
        core, tiny_model, tiny_dataset, monkeypatch):
    """Steps billed at the most they can cost spent the budget and ended the job; once the rows
    are read, what those steps did not cost goes back to the requester, as the job is over."""
    gate = threading.Event()
    _reads(monkeypatch, gate=gate)
    pool = await _pool_with(core, tiny_model, tiny_dataset)
    core.credits.settle_job(pool.job.id)                        # the pool's own job is not used
    job = core.submit(pool.job.spec.model_copy())
    job.profile = pool.job.profile
    job.current = EpochState(epoch=1, plans=[StagePlan(0, "worker", 0, job.profile.num_layers, 0)])
    job.row.status, job.row.epoch = "running", 1
    core.db.add(StageRun(job_id=job.id, epoch=1, stage_idx=0, node_id="worker", layer_start=0,
                         layer_end=job.profile.num_layers))
    ceiling = core._max_step_flops(job, job.current, 0)
    core.credits.reserve_job(pool.requester.id, job.id, 2.5 * ceiling)
    before, balance = pool.book(), core.credits.balance(pool.requester.id)
    for step in (1, 2, 3):
        await _bills(pool, job, "worker", 0, step, flops=ceiling)
    assert (job.row.status, job.row.error) == ("cancelled", "FLOP budget spent")
    assert core.credits.balance(pool.requester.id) == pytest.approx(balance)

    gate.set()
    await asyncio.gather(*core._row_reads.values())            # both jobs' reads
    costs = {step: _row_cost(job, step) for step in (1, 2, 3)}
    assert _held(core, job) == pytest.approx(costs)
    assert core.credits.job_account(job.id).spent_flops == pytest.approx(sum(costs.values()))
    assert core.credits.balance(pool.requester.id) == pytest.approx(
        balance + 2.5 * ceiling - sum(costs.values()))
    assert pool.book() == pytest.approx(before)


# --------------------------------------------------------------------------- the end of the budget


async def test_a_job_whose_budget_runs_out_before_the_drawn_step_still_has_a_step_checked(pool):
    """The step drawn to be checked was chosen among the node's first steps (up to 20 of them at
    1 in 20). A budget that paid for fewer ended the job first, and the node was paid for the
    epoch with none of its steps replayed, although another Mac could have. Now the draw is
    among the steps the budget can pay for, and which one is still anybody's guess."""
    core = pool.core
    core.cfg.verify_rate = 0.05
    before, first = pool.book(), []
    for seed in range(200):
        core.verification.rng = random.Random(seed)
        job = await _job_on(pool, ["worker"])
        assert await _runs_out(pool, job, ["worker"]) == 4
        sampled = _replays(core, job)
        assert sampled, seed
        first.append(sampled[0].step)
    assert set(first) == {1, 2, 3, 4}
    assert max(Counter(first).values()) < 0.4 * len(first)     # not mostly the last one
    assert pool.book() == pytest.approx(before)


async def test_a_mac_whose_job_ran_out_is_paid_once_its_checked_step_passes(pool):
    core, credits = pool.core, pool.core.credits
    core.cfg.verify_rate = 0.05
    core.verification.rng = random.Random(3)
    before = pool.book()
    job = await _job_on(pool, ["worker"])
    await _runs_out(pool, job, ["worker"])
    [v] = _replays(core, job)
    spent = credits.job_account(job.id).spent_flops
    assert core.verification.settle_holds() == 0                # not while its check is open
    assert credits.balance(pool.host.id) == 0
    await _hands_over(pool, job, v)                             # its stage has been cancelled
    await _checker_agrees(pool, job, v)
    assert pool.status(v.id) == "passed"
    assert core.verification.settle_holds() == 1
    assert credits.balance(pool.host.id) == pytest.approx(spent)
    assert pool.book() == pytest.approx(before)


async def test_a_mac_whose_job_ran_out_and_that_keeps_its_checked_step_back_is_not_paid(pool):
    """It costs what keeping a sampled step back always cost: what it was held for so far in that
    epoch, which goes back to the requester as the job is over, and one strike."""
    core, credits = pool.core, pool.core.credits
    core.cfg.verify_rate = 0.05
    core.verification.rng = random.Random(3)
    before, balance = pool.book(), credits.balance(pool.requester.id)
    job = await _job_on(pool, ["worker"])
    await _runs_out(pool, job, ["worker"])
    budget = credits.job_account(job.id).reserved_flops
    [v] = _replays(core, job)
    await _hands_over(pool, job, v, error="bundle no longer held")
    assert pool.status(v.id) == "refused"
    core.verification.settle_holds()
    assert credits.balance(pool.host.id) == 0
    assert credits.balance(pool.requester.id) == pytest.approx(balance)
    assert credits.job_account(job.id).spent_flops == 0 and budget > 0
    assert core.registry.get("worker").canary_passed is True    # one strike of two
    assert pool.book() == pytest.approx(before)


async def test_a_mac_that_runs_the_budget_out_with_its_dearest_steps_first_still_has_one_checked(
        pool):
    """The draw is among the steps the budget pays for when they come in order. A node that
    reports the dearest steps left first spends it in fewer: the step that spends it is then
    checked, if none of its steps was."""
    core = pool.core
    core.cfg.verify_rate = 0.05
    before = pool.book()
    for seed in range(100):
        core.verification.rng = random.Random(seed)
        job = await _job_on(pool, ["worker"], steps=(5, 6, 7, 8))
        dearest = sorted(range(6, 21), key=lambda s: -core._step_flops(job, job.current, 0, s))
        for step in [5, *dearest]:
            if job.row.status == "cancelled":
                break
            await _bills(pool, job, "worker", 0, step)
        assert job.row.error == "FLOP budget spent"
        assert _replays(core, job), seed
    assert pool.book() == pytest.approx(before)


async def test_each_mac_of_a_job_that_runs_out_has_a_step_checked(pool):
    """Two Macs run the job's two stages and can check each other. The budget runs out on a step
    of one of them; the other had its drawn step still to come, and was paid unchecked."""
    core = pool.core
    second, token = _member(core, "second")
    await pool.join("second", token)
    core.cfg.verify_rate = 0.05
    stages, before = ["worker", "second"], pool.book()
    for seed in range(100):
        core.verification.rng = random.Random(seed)
        job = await _job_on(pool, stages)
        assert await _runs_out(pool, job, stages) == 4
        assert _replays(core, job, "worker"), seed
        assert _replays(core, job, "second"), seed
    assert pool.book() == pytest.approx(before)


async def test_with_nobody_to_check_it_a_mac_whose_job_runs_out_is_sampled_as_before(pool):
    core = pool.core
    await core.recovery.on_node_lost("checker", "disconnected")
    assert core.verification.can_check("worker") is False
    core.cfg.verify_rate = 0.05
    before = pool.book()
    for seed in range(50):
        core.verification.rng, today = random.Random(seed), random.Random(seed)
        job = await _job_on(pool, ["worker"])
        await _runs_out(pool, job, ["worker"])
        assert [v.step for v in _replays(core, job)] == [
            s for s in (1, 2, 3, 4) if today.random() < 0.05], seed
    assert pool.book() == pytest.approx(before)
