"""unbounded-replay-retention-exhausts-worker-resources-51ec, the agent's side: a stage that
holds a step back until there is room to keep it goes on when the coordinator's
acknowledgements reach it. A sandboxed worker hears of them on stdin, in a thread of its own
(``worker._serve_stdin``); an in-process stage through its StageSession."""

import asyncio
import contextlib
import json
import queue
import threading

import pytest

from slashcompute.pipeline.tiny import make_tiny_dataset


def _waiting_stage(tiny_model, tmp_path, steps=7):
    """A single-stage pipeline with a ring of 2, as an agent runs it, that keeps three steps at
    most: with nothing acknowledged it holds step 6 back. Returns its context and runner."""
    from slashcompute.agent.worker import StageSession, WorkerContext, bundle_path
    from slashcompute.common.protocol import StageAssignment
    from slashcompute.jobs import LoraFinetuneSpec
    from slashcompute.pipeline.data import load_examples
    from slashcompute.pipeline.local import build_compute
    from slashcompute.pipeline.schedule import StageRunner
    from slashcompute.pipeline.stage import KeepLimits

    data = make_tiny_dataset(tmp_path / "even.jsonl", min_len=32, max_len=32)
    spec = LoraFinetuneSpec(model=str(tiny_model), dataset_path=str(data), steps=steps, batch_size=4,
                            microbatches=2, learning_rate=1e-2, lora_rank=4, max_seq_len=32, seed=7)
    asg = StageAssignment(job_id="j", epoch=1, stage_idx=0, num_stages=1, layer_start=0,
                          layer_end=6, num_layers=6, spec=spec, checkpoint_every=steps,
                          verify_ring_size=2)
    job_dir = tmp_path / "job"
    (job_dir / "checkpoints").mkdir(parents=True)
    compute = build_compute(spec, 0, 6, 6, ring_size=2,
                            keep_path=lambda step: bundle_path(job_dir, step))
    weight = _bundle_weight(compute, spec)
    compute.keep_limits = KeepLimits(disk_bytes=3 * weight)
    runner = StageRunner(
        compute=compute, total_steps=steps, microbatches=spec.microbatches,
        microbatch_size=spec.microbatch_size, checkpoint_every=steps,
        checkpoint_dir=job_dir / "checkpoints",
        examples=load_examples(data, spec.model, spec.max_seq_len), batch_size=spec.batch_size,
        seed=spec.seed,
    )
    session = StageSession()
    session.runner, session.compute = runner, compute
    ctx = WorkerContext(assignment=asg, http=None, job_dir=job_dir, data_bind="127.0.0.1",
                        data_port=0, gpu_percent=100, node_id="n", session=session)
    return ctx, runner


def _bundle_weight(compute, spec):
    """What a step of this single stage keeps: the token ids, per-token losses, targets and
    mask of its first microbatch (4 bytes a position, rows of 31), and its adapters."""
    positions = spec.microbatch_size * 31
    return 4 * 4 * positions + sum(a.nbytes for a in compute.current_adapters().values())


async def _until(cond, timeout=30.0):
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


@contextlib.contextmanager
def _stdin_thread(ctx):
    """The sandboxed worker's stdin thread, as ``_stdio_app`` starts it: ``put`` a line."""
    from slashcompute.agent.worker import _serve_stdin

    loop = asyncio.get_running_loop()
    lines, answers = queue.Queue(), []

    def read():
        while (line := lines.get()) is not None:
            yield line

    def on_loop(fn, *args):
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(fn, *args)

    thread = threading.Thread(target=_serve_stdin, args=(ctx, read(), answers.append, on_loop),
                              name="stdin", daemon=True)
    thread.start()
    try:
        yield lambda msg: lines.put(json.dumps(msg).encode())
    finally:
        lines.put(None)
        thread.join(5)


def _bundles(job_dir):
    return sorted(int(p.stem.removeprefix("bundle_")) for p in job_dir.glob("bundle_*.safetensors"))


async def test_a_settled_line_on_stdin_lets_a_sandboxed_stage_that_waits_go_on(tiny_model, tmp_path):
    """In a sandboxed worker the acknowledgements come as stdin lines, read in a thread while
    the stage's loop waits: the stage hears of them there, and goes on."""
    ctx, runner = _waiting_stage(tiny_model, tmp_path)
    task = asyncio.ensure_future(runner.run())
    try:
        with _stdin_thread(ctx) as put:
            await _until(lambda: runner.paused)
            assert _bundles(ctx.job_dir) == [1, 2, 3] and list(runner.compute.ring) == [4, 5]
            put({"type": "settled", "step": 5})
            result = await asyncio.wait_for(task, 30)
    finally:
        task.cancel()
    assert (result.reason, result.last_step) == ("done", 7) and not runner.paused
    assert _bundles(ctx.job_dir) == []                   # 1 to 3 were let go once settled


async def test_settling_an_in_process_stage_that_waits_lets_it_go_on(tiny_model, tmp_path):
    """In-process, the agent settles a stage through its StageSession, on the stage's loop."""
    ctx, runner = _waiting_stage(tiny_model, tmp_path)
    ctx.session.task = asyncio.ensure_future(runner.run())
    try:
        await _until(lambda: runner.paused)
        ctx.session.settle(5)
        result = await asyncio.wait_for(ctx.session.task, 30)
    finally:
        ctx.session.task.cancel()
    assert (result.reason, result.last_step) == ("done", 7)


async def test_a_drain_line_on_stdin_stops_a_stage_that_waits(tiny_model, tmp_path):
    ctx, runner = _waiting_stage(tiny_model, tmp_path, steps=10)
    task = asyncio.ensure_future(runner.run())
    try:
        with _stdin_thread(ctx) as put:
            await _until(lambda: runner.paused)
            put({"type": "drain"})
            result = await asyncio.wait_for(task, 30)
    finally:
        task.cancel()
    assert (result.reason, result.last_step) == ("drained", 5) and not runner.paused
    runner.compute.release_ring()                        # what the stage does as it ends
    assert _bundles(ctx.job_dir) == [1, 2, 3, 4, 5]      # nothing it kept was let go


async def test_cancelling_an_in_process_stage_that_waits_stops_it(tiny_model, tmp_path):
    ctx, runner = _waiting_stage(tiny_model, tmp_path, steps=10)
    ctx.session.task = asyncio.ensure_future(runner.run())
    await _until(lambda: runner.paused)
    await asyncio.wait_for(ctx.session.cancel(), 5)
    assert ctx.session.task.cancelled() and not runner.paused


async def test_a_stage_takes_its_limits_from_this_macs_settings(tmp_path, tiny_model, monkeypatch):
    """What a stage may keep is about this Mac's own disk and memory: its agent's settings set
    it (a sandboxed worker has the agent's environment), not the coordinator."""
    from slashcompute.agent import worker
    from slashcompute.common.protocol import StageAssignment, StageFinished
    from slashcompute.jobs import LoraFinetuneSpec
    from slashcompute.pipeline.stage import KeepLimits

    monkeypatch.setenv("SLASHCOMPUTE_VERIFY_KEEP_DISK_BYTES", "3e9")
    monkeypatch.setenv("SLASHCOMPUTE_VERIFY_KEEP_MEMORY_BYTES", "2e8")
    monkeypatch.setenv("SLASHCOMPUTE_VERIFY_KEEP_FREE_DISK_BYTES", "1e9")
    built = []

    def build_compute(*args, **kw):
        built.append(kw)
        raise RuntimeError("enough")

    monkeypatch.setattr(worker, "build_compute", build_compute)
    spec = LoraFinetuneSpec(model=str(tiny_model), dataset_path="unused.jsonl", steps=2)
    asg = StageAssignment(job_id="j", epoch=1, stage_idx=0, num_stages=1, layer_start=0,
                          layer_end=6, num_layers=6, spec=spec, checkpoint_every=10,
                          verify_ring_size=2)
    ctx = worker.WorkerContext(assignment=asg, http=None, job_dir=tmp_path / "job",
                               data_bind="127.0.0.1", data_port=0, gpu_percent=100, node_id="n")
    sent = []

    async def emit(msg):
        sent.append(msg)

    with pytest.raises(RuntimeError, match="enough"):
        await worker.run_stage(ctx, emit)
    assert [type(m) for m in sent] == [StageFinished]
    assert built[0]["keep_limits"] == KeepLimits(disk_bytes=3_000_000_000, memory_bytes=200_000_000,
                                                 free_disk_bytes=1_000_000_000)

    for name in ("DISK", "MEMORY", "FREE_DISK"):
        monkeypatch.delenv(f"SLASHCOMPUTE_VERIFY_KEEP_{name}_BYTES")
    assert worker.keep_limits() == KeepLimits(disk_bytes=4 * 1024**3, memory_bytes=512 * 1024**2,
                                              free_disk_bytes=2 * 1024**3)


def test_a_sandboxed_worker_can_tell_how_much_room_its_disk_has(tmp_path):
    """The free-disk limit reads the disk the job directory is on, from inside the sandbox."""
    import shutil
    import subprocess
    import sys

    from slashcompute.agent import sandbox

    if shutil.which("sandbox-exec") is None:
        pytest.skip("sandbox-exec not available")
    job = tmp_path / "job"
    job.mkdir()
    code = f"""
import math
from pathlib import Path

from slashcompute.pipeline.stage import _free_bytes

free = _free_bytes(Path({str(job)!r}))
assert 0 < free < math.inf, free
print("free", free)
"""
    cmd = sandbox.wrap_command([sys.executable, "-c", code], job, tmp_path)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "free" in proc.stdout
