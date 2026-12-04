"""GPipe-style pipeline training loop for one stage.

Per step, stage 0 pushes all microbatches forward, then gradients flow back.
The last stage computes the loss and sends grads back as each microbatch
arrives. Every stage applies its optimizer once per step after summing the
microbatch grads.

Stage 0 drives the pipeline. Between steps it may emit ``stop`` (drain) or
``done`` instead of the next step's activations; each stage checkpoints at
that step boundary, forwards the frame, and exits. Because stage 0 finishes a
step's backward last, every downstream stage has already applied that step
when the frame arrives, so all checkpoints land on the same step.

Links deliver each frame once, in order (a ``ResilientLink`` retransmits after
a reconnect), so a frame from an earlier step or a repeated microbatch is a
harmless leftover and is dropped. Only a frame no step can explain raises
``PipelineDesync``, which restarts the epoch from its last checkpoint.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

import mlx.core as mx

from slashcompute.pipeline.data import Batch, Example, make_batch
from slashcompute.pipeline.stage import RingEntry, StageCompute
from slashcompute.transport import Frame, Link, digest

log = logging.getLogger(__name__)


class PipelineDesync(RuntimeError):
    """A neighbour sent a frame this stage can't place in its schedule."""


@dataclass
class StepStats:
    step: int
    loss: Optional[float]
    tokens_processed: int  # positions run through this stage (incl. padding)
    loss_tokens: int
    seq_len: int
    wall_s: float
    busy_s: float
    peak_mem_bytes: int
    resident_mem_bytes: int
    in_digest: str
    out_digest: str


@dataclass
class StageResult:
    reason: str  # done | drained
    last_step: int


@dataclass
class StageRunner:
    compute: StageCompute
    total_steps: int
    microbatches: int
    microbatch_size: int
    checkpoint_every: int
    checkpoint_dir: Path
    prev: Optional[Link] = None  # upstream (None on stage 0)
    next: Optional[Link] = None  # downstream (None on last stage)
    examples: Optional[list[Example]] = None  # stage 0 only
    batch_size: int = 0
    seed: int = 0
    start_step: int = 0
    on_step: Optional[Callable[[StepStats], Awaitable[None]]] = None
    on_checkpoint: Optional[Callable[[int, Path], Awaitable[None]]] = None
    pace: Optional[Callable[[float], Awaitable[None]]] = None
    executor: Optional[ThreadPoolExecutor] = None
    # Longest a neighbour may stay silent before this stage gives up on it (None: no limit).
    peer_timeout: Optional[float] = None
    drain: asyncio.Event = field(default_factory=asyncio.Event)
    paused: bool = False  # holding a step back until there is room to keep it (_wait_for_room)

    _busy: float = 0.0
    _checkpointed: set = field(default_factory=set)
    _room: asyncio.Event = field(default_factory=asyncio.Event)   # settle may have made room
    _loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------ helpers

    async def _run(self, fn, *args):
        """Run MLX work on the stage's compute thread, then apply throttling."""
        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()
        if self.executor is None:
            out = fn(*args)
        else:
            out = await loop.run_in_executor(self.executor, fn, *args)
        dt = time.perf_counter() - t0
        self._busy += dt
        if self.pace is not None:
            await self.pace(dt)
        return out

    async def _checkpoint(self, step: int) -> None:
        if step in self._checkpointed or step <= 0:
            return
        self._checkpointed.add(step)
        path = self.checkpoint_dir / f"step_{step:06d}.safetensors"
        await self._run(self.compute.save_checkpoint, path, step)
        if self.on_checkpoint is not None:
            await self.on_checkpoint(step, path)

    async def _end_of_step(self, step: int, loss, t0: float, tokens: int, loss_tokens: int,
                           seq_len: int, in_d: str, out_d: str) -> None:
        await self._run(self.compute.apply_update)
        if self.on_step is not None:
            await self.on_step(StepStats(
                step=step, loss=loss, tokens_processed=tokens, loss_tokens=loss_tokens,
                seq_len=seq_len, wall_s=time.perf_counter() - t0, busy_s=self._busy,
                peak_mem_bytes=mx.get_peak_memory(), resident_mem_bytes=mx.get_active_memory(),
                in_digest=in_d, out_digest=out_d,
            ))
        if step % self.checkpoint_every == 0 or step == self.total_steps:
            await self._checkpoint(step)

    def _begin_step(self) -> float:
        self._busy = 0.0
        mx.reset_peak_memory()
        return time.perf_counter()

    def _settled(self) -> None:
        """The compute was told of acknowledged steps, from whichever thread (a sandboxed
        worker's stdin thread among them): a step held back for room looks again."""
        loop = self._loop
        if loop is None:
            return                       # not running yet: it looks before it waits
        with contextlib.suppress(RuntimeError):      # the loop has closed: we are exiting
            loop.call_soon_threadsafe(self._room.set)

    async def _wait_for_room(self, step: int) -> None:
        """Hold ``step`` back while computing it would keep more of the steps the coordinator
        has not acknowledged than the stage may (StageCompute.has_room), until acknowledgements
        (settle) make room: nothing kept is let go for it, and the Mac's disk and memory do not
        fill. A cancel ends the wait, as it ends the stage. So does a drain, and a draining
        stage does not wait again: the first stage stops at its next step boundary, and a later
        one must run the step the first one is in for that stop to reach it (the agent ends a
        drain that overruns grace_period_s).

        Neighbours are not told: to them this stage is a silent peer, given up on after
        peer_timeout. It takes acknowledgements minutes behind with the default limits, which a
        coordinator reading this agent's reports never lets happen."""
        c, since = self.compute, None
        try:
            while True:
                self._room.clear()               # before looking: a settle from now on wakes us
                if self.drain.is_set() or c.has_room():
                    return
                if since is None:
                    since, self.paused = time.monotonic(), True
                    disk, memory = c.kept_bytes()
                    log.warning("holding step %d back: %.0f MB on disk and %.0f MB in memory are "
                                "kept for steps the coordinator has not acknowledged, as much as "
                                "this Mac allows (SLASHCOMPUTE_VERIFY_KEEP_*); going on once it "
                                "does", step, disk / 1e6, memory / 1e6)
                waits = [asyncio.ensure_future(self._room.wait()),
                         asyncio.ensure_future(self.drain.wait())]
                try:
                    await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for w in waits:
                        w.cancel()
        finally:
            if since is not None:
                self.paused = False
                log.info("step %d held back for %.0fs", step, time.monotonic() - since)

    # ------------------------------------------------------------ main loop

    async def run(self) -> StageResult:
        self._loop = asyncio.get_running_loop()
        self.compute.on_settle = self._settled
        if self.compute.is_first:
            return await self._run_first()
        return await self._run_downstream()

    async def _run_first(self) -> StageResult:
        step = self.start_step
        c = self.compute
        while True:
            if step >= self.total_steps or self.drain.is_set():
                kind = "done" if step >= self.total_steps else "stop"
                if kind == "stop":
                    await self._checkpoint(step)
                if self.next is not None:
                    await self.next.send(Frame(kind, {"step": step}))
                return StageResult("done" if kind == "done" else "drained", step)

            await self._wait_for_room(step + 1)
            if self.drain.is_set():
                continue                     # drained while it waited: it stops instead
            step += 1
            t0 = self._begin_step()
            batch: Batch = make_batch(self.examples, step, self.batch_size, self.seed)
            mbs = [batch.microbatch(j, self.microbatch_size) for j in range(self.microbatches)]
            seq_len = batch.inputs.shape[1]
            tokens = batch.inputs.size
            loss_total = None

            if c.is_last:  # single-stage pipeline
                loss_total = 0.0
                for j, mb in enumerate(mbs):
                    loss, tl, _ = await self._run(c.forward_backward_loss, mb.inputs, mb.targets,
                                                  mb.mask, batch.ntoks)
                    loss_total += loss
                    if j == 0:
                        entry = RingEntry(mb.inputs, tl, c.current_adapters(), mb.targets, mb.mask)
                in_d, out_d = digest(entry.x_in), digest(entry.out)
                c.remember(step, entry)
            else:
                adapters = c.current_adapters()
                for j, mb in enumerate(mbs):
                    h = await self._run(c.forward, mb.inputs)
                    if j == 0:
                        entry = RingEntry(mb.inputs, h, adapters)
                    await self.next.send(Frame("fwd", {"step": step, "mb": j, "ntoks": batch.ntoks},
                                               {"h": h, "targets": mb.targets, "mask": mb.mask}))
                seen: set[int] = set()
                for _ in range(self.microbatches):
                    g = await self._recv_mb(self.next, "bwd", step, seen)
                    j = g.meta["mb"]
                    await self._run(c.backward, mbs[j].inputs, g.tensors["g"])
                in_d, out_d = digest(entry.x_in), digest(entry.out)
                c.remember(step, entry)

            await self._end_of_step(step, loss_total, t0, tokens, batch.ntoks, seq_len, in_d, out_d)

    async def _run_downstream(self) -> StageResult:
        c = self.compute
        last_step = self.start_step
        while True:
            first = await self._recv_first(last_step)
            if first.kind in ("stop", "done"):
                step = first.meta["step"]
                if first.kind == "stop":
                    await self._checkpoint(step)
                if self.next is not None:
                    await self.next.send(Frame(first.kind, {"step": step}))
                return StageResult("done" if first.kind == "done" else "drained", step)

            step = first.meta["step"]
            # Here, not before the frame is read: a stop or done gets through whatever is kept.
            await self._wait_for_room(step)
            seen = {first.meta["mb"]}
            t0 = self._begin_step()
            adapters = c.current_adapters()
            inputs: dict[int, mx.array] = {}
            loss_total = 0.0 if c.is_last else None
            entry = None
            frame = first
            tokens = 0
            for k in range(self.microbatches):
                if k > 0:
                    frame = await self._recv_mb(self.prev, "fwd", step, seen)
                j = frame.meta["mb"]
                x = frame.tensors["h"]
                tokens += x.shape[0] * x.shape[1]
                inputs[j] = x
                if c.is_last:
                    loss, tl, gx = await self._run(c.forward_backward_loss, x, frame.tensors["targets"],
                                                   frame.tensors["mask"], frame.meta["ntoks"])
                    loss_total += loss
                    await self.prev.send(Frame("bwd", {"step": step, "mb": j}, {"g": gx}))
                    if j == 0:
                        entry = RingEntry(x, tl, adapters, frame.tensors["targets"], frame.tensors["mask"])
                else:
                    h = await self._run(c.forward, x)
                    await self.next.send(Frame("fwd", {**frame.meta}, {**frame.tensors, "h": h}))
                    if j == 0:
                        entry = RingEntry(x, h, adapters)

            if not c.is_last:
                seen = set()
                for _ in range(self.microbatches):
                    g = await self._recv_mb(self.next, "bwd", step, seen)
                    j = g.meta["mb"]
                    gx = await self._run(c.backward, inputs[j], g.tensors["g"])
                    await self.prev.send(Frame("bwd", {"step": step, "mb": j}, {"g": gx}))

            in_d, out_d = digest(entry.x_in), digest(entry.out)
            c.remember(step, entry)
            seq_len = first.tensors["h"].shape[1]
            await self._end_of_step(step, loss_total, t0, tokens, first.meta["ntoks"], seq_len,
                                    in_d, out_d)
            last_step = step

    # ------------------------------------------------------------ receiving

    def _valid_mb(self, frame: Frame) -> bool:
        mb = frame.meta.get("mb")
        return isinstance(mb, int) and 0 <= mb < self.microbatches

    async def _recv_first(self, last_step: int) -> Frame:
        """Downstream: the first ``fwd`` of the step after ``last_step``, or stop/done."""
        while True:
            f = await self.prev.recv(self.peer_timeout)
            fstep = f.meta.get("step")
            if f.kind in ("stop", "done"):
                return f
            if f.kind == "fwd" and isinstance(fstep, int) and fstep <= last_step:
                log.warning("dropping stale fwd for step %s (at step %d)", fstep, last_step)
                continue
            if f.kind == "fwd" and fstep == last_step + 1 and self._valid_mb(f):
                return f
            raise PipelineDesync(f"expected fwd@{last_step + 1} or stop/done, got {f.kind}@{f.meta}")

    async def _recv_mb(self, link: Link, kind: str, step: int, seen: set[int]) -> Frame:
        """The next ``kind`` frame of ``step`` for a microbatch not yet in ``seen``."""
        while True:
            f = await link.recv(self.peer_timeout)
            fstep = f.meta.get("step")
            if f.kind == kind and fstep == step and self._valid_mb(f):
                if f.meta["mb"] in seen:  # applying it twice would double its gradients
                    log.warning("dropping repeated %s for step %d microbatch %s", kind, step,
                                f.meta["mb"])
                    continue
                seen.add(f.meta["mb"])
                return f
            if f.kind == kind and isinstance(fstep, int) and fstep < step:
                log.warning("dropping stale %s for step %s (at step %d)", kind, fstep, step)
                continue
            raise PipelineDesync(f"expected {kind}@{step}, got {f.kind}@{f.meta}")
