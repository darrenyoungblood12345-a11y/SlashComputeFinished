"""Run one pipeline stage: load shard, connect peers, train, report."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Iterable, Iterator, Optional

import httpx

from slashcompute.agent.http import CoordHTTP
from slashcompute.agent.throttle import make_pace
from slashcompute.common.config import EngineConfig
from slashcompute.common.protocol import StageAssignment, StageFinished, StageReady, StepMetrics
from slashcompute.metering.recorder import UsageRecorder
from slashcompute.pipeline.data import load_examples
from slashcompute.pipeline.local import build_compute
from slashcompute.pipeline.model_profile import profile_model
from slashcompute.pipeline.schedule import StageResult, StageRunner, StepStats
from slashcompute.pipeline.stage import KeepLimits
from slashcompute.transport import Link, LinkServer, connect

log = logging.getLogger(__name__)

UPLOAD_RETRY_DELAYS_S = (2.0, 4.0, 8.0, 16.0)

OnMessage = Callable[[object], Awaitable[None]]


def bundle_path(job_dir: Path, step: int) -> Path:
    """Where a stage saves what a replay of ``step`` needs (see ``StageSession.save_bundle``)."""
    return job_dir / f"bundle_{step}.safetensors"


def keep_limits() -> KeepLimits:
    """How much this Mac's stage keeps of the steps the coordinator has not acknowledged yet:
    this Mac's own settings, not the coordinator's, as they are about its disk and memory. (A
    sandboxed worker has the agent's environment.)"""
    cfg = EngineConfig.from_env()
    return KeepLimits(disk_bytes=cfg.verify_keep_disk_bytes,
                      memory_bytes=cfg.verify_keep_memory_bytes,
                      free_disk_bytes=cfg.verify_keep_free_disk_bytes)


class StageSession:
    """In-process stage so the daemon can drain / save verify bundles."""

    def __init__(self) -> None:
        self.runner: Optional[StageRunner] = None
        self.compute = None
        self.task: Optional[asyncio.Task] = None
        self.assignment: Optional[StageAssignment] = None

    def request_drain(self) -> None:
        if self.runner is not None:
            self.runner.drain.set()

    def save_bundle(self, step: int, dest: Path) -> bool:
        if self.compute is None:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        return self.compute.save_bundle(step, dest)

    def settle(self, step: int) -> None:
        """The coordinator has had the report of every step up to ``step`` (see
        ``StageCompute.settle``)."""
        if self.compute is not None:
            self.compute.settle(step)

    def keep_unsettled(self) -> None:
        """The stage is about to be stopped (see ``StageCompute.keep_unsettled``)."""
        if self.compute is not None:
            self.compute.keep_unsettled()

    async def cancel(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass


# A neighbour may still be downloading its share of the model (many GB), so a stage waits for
# it as long as the coordinator lets the epoch start; the coordinator's progress-aware start
# timeout, not this handshake, decides that a start is stuck (and then cancels the stage).
PEER_HANDSHAKE_TIMEOUT_S = 24 * 3600.0


@dataclass
class WorkerContext:
    assignment: StageAssignment
    http: CoordHTTP
    job_dir: Path
    data_bind: str
    data_port: int
    gpu_percent: int
    node_id: str
    session: Optional[StageSession] = None


async def _peer_links(ctx: WorkerContext) -> tuple[Optional[Link], Optional[Link], Optional[LinkServer]]:
    asg = ctx.assignment
    hello = {"job_id": asg.job_id, "epoch": asg.epoch}
    server = None
    prev = nxt = None
    # Downstream listens; upstream dials (see transport.peer).
    try:
        if asg.stage_idx > 0:
            server = await LinkServer(ctx.data_bind, ctx.data_port, hello,
                                      send_timeout=asg.peer_timeout_s,
                                      resume_window=asg.peer_timeout_s).start()
            log.info("listening for upstream on %s:%s", ctx.data_bind, server.port)
        if asg.next_peer is not None:
            log.info("dialing next stage %s:%s", asg.next_peer.host, asg.next_peer.port)
            nxt = await connect(asg.next_peer.host, asg.next_peer.port, hello,
                                timeout=PEER_HANDSHAKE_TIMEOUT_S,
                                send_timeout=asg.peer_timeout_s, resume_window=asg.peer_timeout_s)
        if server is not None:
            prev = await server.accept(timeout=None)
            log.info("upstream connected from %s", getattr(prev, "peername", "?"))
    except BaseException:
        # The caller only gets these once the handshake returns, so a cancel or a failure in
        # the middle of it must let go of them here: a listener left bound keeps this agent's
        # data port, and no later stage in this process (--no-sandbox) could listen on it.
        # The listener first: closing it frees the port before anything below can wait.
        if server is not None:
            await server.close()
        if nxt is not None:
            await nxt.close()
        raise
    return prev, nxt, server


class DatasetError(ValueError):
    """The job's dataset is malformed, so every retry would fail the same way."""


def _load_dataset(path: Path, spec) -> list:
    try:
        return load_examples(path, spec.model, spec.max_seq_len)
    except (ValueError, TypeError, KeyError) as e:
        raise DatasetError(f"bad dataset: {e}") from e


async def upload_checkpoint(http: CoordHTTP, url: str, path: Path, params: dict) -> None:
    """Upload off the event loop, so peer links keep flowing, and retry connection
    failures: a blip that briefly cuts the coordinator off must not fail the stage.
    An HTTP error (a stale epoch's 409, say) is final."""
    data = await asyncio.to_thread(path.read_bytes)
    for delay in (*UPLOAD_RETRY_DELAYS_S, None):
        try:
            await asyncio.to_thread(http.put_bytes, url, data, params)
            return
        except httpx.TransportError as e:
            if delay is None:
                raise
            log.warning("checkpoint upload failed (%s); retrying in %.0fs", e, delay)
            await asyncio.sleep(delay)


async def run_stage(ctx: WorkerContext, emit: OnMessage) -> StageResult:
    asg = ctx.assignment
    spec = asg.spec
    prev = nxt = server = compute = None
    # Setup is inside the try so a failure still reports StageFinished(error)
    # rather than leaving the coordinator waiting on a stage that never starts.
    try:
        ckdir = ctx.job_dir / "checkpoints"
        ckdir.mkdir(parents=True, exist_ok=True)

        dataset_path = None
        if asg.dataset_url:
            dataset_path = ctx.http.get_file(asg.dataset_url, ctx.job_dir / "dataset.jsonl")
        resume_from = None
        if asg.resume_step > 0 and asg.checkpoint_url:
            resume_from = ctx.http.get_file(asg.checkpoint_url, ctx.job_dir / "resume.safetensors")

        compute = build_compute(spec, asg.layer_start, asg.layer_end, asg.num_layers,
                                ring_size=asg.verify_ring_size,
                                keep_path=lambda step: bundle_path(ctx.job_dir, step),
                                keep_limits=keep_limits())
        if resume_from is not None:
            compute.load_checkpoint(resume_from)

        profile = profile_model(spec.model)
        recorder = UsageRecorder(profile, asg.layer_start, asg.layer_end)
        examples = _load_dataset(dataset_path, spec) if dataset_path else None

        prev, nxt, server = await _peer_links(ctx)
        await emit(StageReady(job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx))

        async def on_step(s: StepStats) -> None:
            await emit(StepMetrics(
                job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx, step=s.step,
                loss=s.loss, in_digest=s.in_digest, out_digest=s.out_digest,
                usage=recorder.sample(s),
            ))

        async def on_checkpoint(step: int, path: Path) -> None:
            await upload_checkpoint(ctx.http, f"/jobs/{asg.job_id}/checkpoints/{step}", path,
                                    {"epoch": asg.epoch, "stage": asg.stage_idx})

        runner = StageRunner(
            compute=compute, total_steps=spec.steps, microbatches=spec.microbatches,
            microbatch_size=spec.microbatch_size, checkpoint_every=asg.checkpoint_every,
            checkpoint_dir=ckdir, prev=prev, next=nxt,
            examples=examples, batch_size=spec.batch_size, seed=spec.seed,
            start_step=asg.resume_step, on_step=on_step, on_checkpoint=on_checkpoint,
            pace=make_pace(ctx.gpu_percent), peer_timeout=asg.peer_timeout_s,
        )
        ctx_session = getattr(ctx, "session", None)
        if ctx_session is not None:
            ctx_session.runner = runner
            ctx_session.compute = compute
        result = await runner.run()
        await emit(StageFinished(
            job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx,
            reason=result.reason, last_step=result.last_step,
        ))
        return result
    except asyncio.CancelledError:
        await emit(StageFinished(
            job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx,
            reason="cancelled", last_step=asg.resume_step,
        ))
        raise
    except Exception as e:
        log.exception("stage failed")
        await emit(StageFinished(
            job_id=asg.job_id, epoch=asg.epoch, stage_idx=asg.stage_idx,
            reason="error", last_step=asg.resume_step, detail=str(e),
            fatal=isinstance(e, DatasetError),
        ))
        raise
    finally:
        if compute is not None:
            compute.release_ring()
        for link in (prev, nxt):
            if link is not None:
                try:
                    await link.close()
                except Exception:
                    pass
        if server is not None:
            await server.close()


# --------------------------------------------------------------------------- subprocess CLI


def _export_bundle(ctx: WorkerContext, msg: dict) -> dict:
    """Save what this stage holds for a sampled step, for the daemon to upload; the answer
    echoes the request with ``ok``. Only this stage's own job and epoch and a plain step
    number are served, and the file goes to this stage's job directory (the one place the
    sandbox lets it write that the daemon reads), never to a path taken from the request."""
    asg = ctx.assignment
    job_id, epoch, step = msg.get("job_id"), msg.get("epoch"), msg.get("step")
    ok = False
    if job_id == asg.job_id and type(epoch) is int and epoch == asg.epoch and type(step) is int:
        try:
            ok = bool(ctx.session.save_bundle(step, bundle_path(ctx.job_dir, step)))
        except Exception:  # answer anyway: the daemon is waiting, and the stage must go on
            log.exception("could not save the bundle of step %d", step)
    return {"type": "bundle", "job_id": job_id, "epoch": epoch, "step": step, "ok": ok}


def _serve_stdin(ctx: WorkerContext, lines: Iterable[bytes], answer: Callable[[dict], None],
                 on_loop: Callable[..., object]) -> None:
    """What the daemon asks of or tells a sandboxed worker, one JSON line each on stdin:
    ``{"type":"drain"}``, ``{"type":"bundle","job_id":…,"epoch":…,"step":…}`` for a sampled
    step, which is answered on stdout (see ``_export_bundle``),
    ``{"type":"settled","step":…}`` once the coordinator has had the reports up to a step, and
    ``{"type":"release"}`` just before the worker is stopped.

    It runs in a thread of its own. A compute call holds the stage's event loop, a minute or
    more on a big model, and the steps held must not wait for it: a sampled step was reported
    as no longer held while the worker still had it, and a worker stopped in the middle of a
    call was killed with its unreported steps in memory. So what touches them is done here
    (StageCompute keeps them behind a lock and writes them without MLX, and a settle wakes a
    stage holding a step back for room through its loop); a drain is the event loop's, and
    ``on_loop`` hands it over."""
    for line in lines:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        try:
            if msg.get("type") == "drain":
                on_loop(ctx.session.request_drain)
            elif msg.get("type") == "bundle":
                answer(_export_bundle(ctx, msg))
            elif msg.get("type") == "settled" and type(msg.get("step")) is int:
                ctx.session.settle(msg["step"])
            elif msg.get("type") == "release":
                ctx.session.keep_unsettled()
        except Exception:        # one request that failed must not end the thread
            log.exception("handling %s from the daemon failed", msg.get("type"))


def _lines(fd: int) -> Iterator[bytes]:
    """The lines read from ``fd``, straight from the file descriptor (see ``write_line``)."""
    rest = b""
    while chunk := os.read(fd, 65536):
        *lines, rest = (rest + chunk).split(b"\n")
        yield from lines
    if rest:
        yield rest


def _stdin_is_pipe() -> bool:
    try:
        mode = os.fstat(sys.stdin.fileno()).st_mode
    except (OSError, ValueError):
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)


def _stdio_app() -> None:
    """Read assignment JSON from argv and emit protocol messages as JSON lines."""
    import argparse

    from slashcompute.agent.http import CoordHTTP
    from slashcompute.common.logging import setup_logging
    from slashcompute.common.protocol import dump, parse_coordinator_message

    p = argparse.ArgumentParser(description="/compute sandboxed worker")
    p.add_argument("--assignment", type=Path, required=True)
    args = p.parse_args()
    setup_logging("worker")
    blob = json.loads(args.assignment.read_text())
    asg = parse_coordinator_message(blob["assignment"])
    assert isinstance(asg, StageAssignment)

    ctx = WorkerContext(
        assignment=asg, http=CoordHTTP(blob["coordinator_url"], session_token=blob.get("session_token")),
        job_dir=Path(blob["job_dir"]), data_bind=blob["data_bind"],
        data_port=int(blob["data_port"]), gpu_percent=int(blob["gpu_percent"]),
        node_id=blob["node_id"], session=StageSession(),
    )

    out = threading.Lock()           # whole lines only: the stdin thread answers on stdout too

    def write_line(text: str) -> None:
        # Straight to the file descriptor, as stdin is read: a thread left inside sys.stdout's
        # (or sys.stdin's) buffered stream holds its lock, and the interpreter aborts on exit.
        data = (text + "\n").encode()
        with out:
            while data:
                data = data[os.write(sys.stdout.fileno(), data):]

    async def emit(msg) -> None:
        write_line(dump(msg))

    def answer(reply: dict) -> None:
        write_line(json.dumps(reply))

    async def main() -> None:
        loop = asyncio.get_running_loop()
        # The daemon stops a worker with SIGTERM. That ends the stage as a cancel ends an
        # in-process one, so the steps it holds whose reports the coordinator has not
        # acknowledged are left on disk (release_ring), where they can still be handed over.
        loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)

        def on_loop(fn, *args) -> None:
            with contextlib.suppress(RuntimeError):      # the loop has closed: we are exiting
                loop.call_soon_threadsafe(fn, *args)

        if _stdin_is_pipe():
            threading.Thread(target=_serve_stdin,
                             args=(ctx, _lines(sys.stdin.fileno()), answer, on_loop),
                             name="stdin", daemon=True).start()
        else:
            log.warning("stdin is not a pipe; this worker cannot be drained or asked for "
                        "sampled steps")
        await run_stage(ctx, emit)

    with contextlib.suppress(asyncio.CancelledError):    # stopped (SIGTERM)
        asyncio.run(main())


if __name__ == "__main__":
    _stdio_app()
