"""Coordinator state and message routing. All mutation happens on the event
loop thread, so no locking is needed. Blocking work (checkpoint merges, adapter
exports, verification checks, model profiling) runs off the loop and only
returns results; state changes after it re-check what may have moved meanwhile.

Recovery, verification and scheduling tick in separate loops, so a slow
scheduler pass can't hold up liveness checks and one failing part doesn't skip
the others."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional, TypeVar

import numpy as np
from pydantic import BaseModel
from sqlmodel import select

from slashcompute.common.config import EngineConfig
from slashcompute.common.protocol import (
    Ack, CancelStage, DrainNotice, Heartbeat, Register, StageFinished, StageReady, StepMetrics,
    VerifyBundleReady, VerifyResult, Welcome,
)
from slashcompute.common.reliable import is_sequenced
from slashcompute.community.auth import Auth
from slashcompute.community.credits import Credits
from slashcompute.coordinator.checkpoints import BadCheckpoint, CheckpointNotStored, CheckpointStore
from slashcompute.coordinator.db import Checkpoint, Database, Job, Node, Rewind, StageRun, now
from slashcompute.coordinator.ledger import Ledger
from slashcompute.coordinator.recovery import Recovery
from slashcompute.coordinator.registry import Assignment, CloseFn, NodeState, Registry, SendFn
from slashcompute.coordinator.scheduler import (
    ACTIVE, TERMINAL, WAITING, EpochState, JobRuntime, Scheduler,
)
from slashcompute.coordinator.verification import VerificationManager
from slashcompute.common.config import allowed_model
from slashcompute.jobs import LoraFinetuneSpec, parse_spec
from slashcompute.metering.flops import max_stage_step_flops
from slashcompute.pipeline.data import batch_seq_len, check_dataset, row_lengths

log = logging.getLogger(__name__)
T = TypeVar("T")

MAX_DATASET_BYTES = 32 * 1024 * 1024
# How long after a failed read of a job's rows (see read_rows) they are read again, when a step
# needs them: an error that has passed costs the job no more than this at the most a step can
# cost, and a dataset that can never be read is not read again with every step.
ROWS_RETRY_S = 60.0


def safe_dataset_source(raw: str, *, max_bytes: int = MAX_DATASET_BYTES) -> Path:
    """Host path the coordinator may copy into a job. Rejects traversal, links, and non-JSONL."""
    if not (raw or "").strip():
        raise ValueError("dataset path is required.")
    if ".." in raw.replace("\\", "/"):
        raise ValueError("dataset path is not allowed.")
    src = Path(raw).expanduser()
    if src.is_symlink():
        raise ValueError("dataset path must not be a symlink.")
    if not src.is_file():
        raise FileNotFoundError(f"dataset not found on coordinator: {src}")
    resolved = src.resolve()
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError("dataset path is not allowed.")
    if resolved.suffix.lower() != ".jsonl":
        raise ValueError("dataset must be a .jsonl file.")
    if resolved.stat().st_size > max_bytes:
        raise ValueError("dataset is too large.")
    return resolved


def _suspect_checkpoints(rows: list[Checkpoint], epoch: int, step: int) -> set[int]:
    """The ids of the checkpoints resting on what ``epoch`` computed at ``step``: that epoch's
    own from ``step`` on, and those of every epoch that resumed from one of them. One with no
    epoch on record (from before checkpoints had one) may rest on anything, so it is suspect
    from ``step`` on, as every checkpoint was then."""
    known, suspect = {c.id for c in rows}, set()
    for c in sorted(rows, key=lambda c: (c.step, c.id)):    # what it is built on comes first
        if c.step >= step and (c.epoch is None or c.epoch == epoch or _rests_on(
                c.parent_id, c.parent_step or 0, step, known, suspect)):
            suspect.add(c.id)
    return suspect


def _rests_on(resume_id: Optional[int], resume_step: int, step: int, known: set[int],
              suspect: set[int]) -> bool:
    """Does an epoch that resumed from checkpoint ``resume_id`` (of ``resume_step``) rest on the
    rejected ``step``? Not if it resumed from before that step. Otherwise it does, unless that
    checkpoint is on record and not suspect."""
    if resume_step < step:
        return False
    return resume_id is None or resume_id not in known or resume_id in suspect


class Coordinator:
    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        cfg.coordinator_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(cfg.coordinator_dir / "coordinator.db")
        self.registry = Registry()
        self.ledger = Ledger(self.db)
        self.auth = Auth(self.db)
        self.credits = Credits(self.db)
        self.checkpoints = CheckpointStore(cfg.coordinator_dir / "jobs")
        self.scheduler = Scheduler(self)
        self.recovery = Recovery(self)
        self.verification = VerificationManager(self)
        self.jobs: dict[str, JobRuntime] = {}
        self._checkpoint_locks: dict[str, asyncio.Lock] = {}
        # job id -> how many tokens each row of its dataset has, the reads under way, and when
        # the last read failed. See read_rows.
        self._rows: dict[str, np.ndarray] = {}
        self._row_reads: dict[str, asyncio.Task] = {}
        self._row_read_failed: dict[str, float] = {}
        self._tasks: list[asyncio.Task] = []
        # MLX must not be driven from several threads at once, so all of the coordinator's
        # tensor and file work shares one thread.
        self._mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coordinator-mlx")
        self._load_jobs()
        self.verification.recover()

    def _load_jobs(self) -> None:
        """Unfinished jobs survive a coordinator restart and resume from their
        last checkpoint once nodes reconnect. No epoch survives one: the stages that were
        running are recorded as ended now, so the replays still queued for them stop waiting
        for a stage end nobody would ever report (and with them the earnings they hold up)."""
        with self.db.session() as s:
            rows = s.exec(select(Job)).all()
            for run in s.exec(select(StageRun).where(StageRun.ended_at == None)).all():  # noqa: E711
                run.ended_at, run.end_reason = now(), "coordinator restarted"
                s.add(run)
            s.commit()
        for row in rows:
            spec = parse_spec(json.loads(row.spec_json))
            if row.status in ACTIVE:
                row.status = "recovering"
                self.db.save(row)
            elif row.status in TERMINAL:
                # FLOPs returned to a finished job just before a stop (a forfeited hold) are
                # still in its reserve: hand them to the requester. A no-op otherwise.
                self.credits.settle_job(row.id)
            self.jobs[row.id] = JobRuntime(row=row, spec=spec)

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._every(name, tick)) for name, tick in (
            ("recovery", self.recovery.tick), ("verification", self.verification.tick),
            ("scheduler", self.scheduler.tick))]
        for job in self.jobs.values():
            if job.row.status not in TERMINAL:
                self.read_rows(job)     # before its stages report steps again

    async def stop(self) -> None:
        reads = [t for t in self._row_reads.values() if not t.done()]
        for task in self._tasks + reads:
            task.cancel()
        await asyncio.gather(*self._tasks, *reads, return_exceptions=True)
        self._tasks = []
        self._mlx.shutdown(wait=False, cancel_futures=True)

    async def _every(self, name: str, tick: Callable) -> None:
        while True:
            try:
                await tick()
            except Exception:
                log.exception("%s tick failed", name)
            await asyncio.sleep(self.cfg.scheduler_tick_s)

    async def off_loop(self, fn: Callable[..., T], *args) -> T:
        """Run MLX / file work on the coordinator's worker thread."""
        return await asyncio.get_running_loop().run_in_executor(self._mlx, fn, *args)

    async def tick(self) -> None:
        """One pass of every loop, in order (tests)."""
        await self.recovery.tick()
        await self.verification.tick()
        await self.scheduler.tick()

    async def send(self, node_id: str, msg: BaseModel) -> bool:
        """Send to a node; False if it is gone. A reliable node keeps the message until
        it is acknowledged, so one that is briefly disconnected gets it on reconnect."""
        node = self.registry.get(node_id)
        if node is None:
            return False
        if node.reliable and is_sequenced(msg):
            msg = node.outbox.stamp(msg)
        if node.connected:
            try:
                await node.send(msg)
            except Exception as e:
                log.warning("send to %s failed: %s", node_id[:8], e)
        return True

    # ------------------------------------------------------------ jobs

    def submit(self, spec: LoraFinetuneSpec) -> JobRuntime:
        if self.cfg.public_pool:
            spec = spec.model_copy(update={"min_stages": 1, "max_stages": 1})
        if not allowed_model(spec.model):
            raise ValueError(f"model {spec.model!r} is not allowed.")
        src = safe_dataset_source(spec.dataset_path)
        check_dataset(src)
        job_id = uuid.uuid4().hex[:12]
        dest = self.checkpoints.job_dir(job_id) / "dataset.jsonl"
        shutil.copyfile(src, dest)
        row = Job(id=job_id, kind=spec.kind, spec_json=spec.model_dump_json())
        self.db.add(row)
        job = JobRuntime(row=row, spec=spec)
        self.jobs[job_id] = job
        self.read_rows(job)             # long done when its first step is reported
        log.info("job %s submitted: %s steps=%d", job_id, spec.model, spec.steps)
        return job

    def abandon_job(self, job: JobRuntime, reason: str) -> None:
        """Drop a job that never reserved credits (failed Take). It was never
        accepted, so nothing of it may survive a restart."""
        log.info("job %s abandoned: %s", job.id, reason)
        self.jobs.pop(job.id, None)
        with self.db.session() as s:
            row = s.get(Job, job.id)
            if row is not None:
                s.delete(row)
                s.commit()
        shutil.rmtree(self.checkpoints.root / job.id, ignore_errors=True)

    def dataset_path(self, job_id: str) -> Path:
        return self.checkpoints.job_dir(job_id) / "dataset.jsonl"

    async def cancel_job(self, job: JobRuntime) -> None:
        if job.row.status in TERMINAL:
            return
        cur = job.current
        if cur and not cur.closed:
            cur.closed = True
            told = 0
            for p in cur.plans:
                node = self.registry.get(p.node_id)
                if p.stage_idx in cur.finished:
                    if node and node.assignment == Assignment(job.id, cur.epoch, p.stage_idx):
                        node.assignment = None
                    continue
                if node and node.assignment == Assignment(job.id, cur.epoch, p.stage_idx):
                    # Not free yet: its agent may still be downloading this job's model. A new
                    # job sent now would queue behind that download and never start.
                    self.registry.release(node, job.id, cur.epoch)
                await self.send(p.node_id, CancelStage(job_id=job.id, epoch=cur.epoch))
                self.recovery._close_stage_run(job.id, cur.epoch, p.stage_idx, "cancelled")
                told += 1
            log.info("job %s cancelled (epoch %d: %d stage(s) told to stop)", job.id, cur.epoch, told)
        else:
            log.info("job %s cancelled", job.id)
        job.row.status, job.row.finished_at = "cancelled", now()
        self.db.save(job.row)
        self.credits.settle_job(job.id)

    async def fail_job(self, job: JobRuntime, reason: str) -> None:
        log.error("job %s failed: %s", job.id, reason)
        job.row.status, job.row.error, job.row.finished_at = "failed", reason, now()
        self.db.save(job.row)
        self.credits.settle_job(job.id)

    async def complete_job(self, job: JobRuntime) -> None:
        row = job.row
        try:
            async with self.checkpoint_lock(job.id):
                await self.off_loop(self.checkpoints.export_adapter, job.id, job.spec.steps,
                                    job.spec, job.profile.num_layers)
        except Exception as e:
            log.exception("adapter export failed")
            row.error = f"adapter export failed: {e}"
        else:
            row.error = None  # an earlier epoch's abort reason no longer applies
        if row.status in TERMINAL:
            return  # cancelled while the adapter was being written
        row.status, row.finished_at = "completed", now()
        self.db.save(row)
        self.credits.settle_job(job.id)
        log.info("job %s completed (%d steps, last loss %s)", job.id, row.progress_step, row.last_loss)

    def checkpoint_lock(self, job_id: str) -> asyncio.Lock:
        """Serializes a job's checkpoint writes, merges and exports."""
        return self._checkpoint_locks.setdefault(job_id, asyncio.Lock())

    async def on_checkpoint_upload(self, job_id: str, epoch: int, stage_idx: int, step: int,
                                   data: bytes) -> None:
        job = self.jobs.get(job_id)
        cur = job.current if job else None
        if cur is None or cur.epoch != epoch or cur.closed:
            raise ValueError("unknown or stale job epoch")
        if not 0 <= stage_idx < len(cur.plans):
            raise ValueError(f"epoch {epoch} has no stage {stage_idx}")
        async with self.checkpoint_lock(job_id):
            if job.current is not cur or cur.closed:
                # Ended while this upload waited its turn (a failed check, say, which may also
                # have dropped the checkpoints this one builds on): it must not be recorded.
                raise ValueError("unknown or stale job epoch")
            # A recorded step is never merged again: it may be the file a resuming stage is
            # downloading right now (every stage re-uploads it on a drain just after a resume).
            fresh = step > job.row.last_checkpoint_step
            try:
                merged = await self.off_loop(self.checkpoints.store_stage, job_id, epoch, step,
                                             stage_idx, data, len(cur.plans), fresh)
            except BadCheckpoint:
                raise   # its own file: refused to the stage that sent it, whose failure it is
            except Exception as e:
                raise await self._checkpoint_not_stored(job, cur, step, e) from e
            if job.current is not cur or cur.closed:
                # Ended while it merged. A node that ended it itself has already lost its steps
                # after the job's last checkpoint (Recovery._lost_steps, which cannot wait for
                # this lock: distrust_from holds it when it ends an epoch), and a retry may
                # already run from that checkpoint. So the job keeps that one: this merge is
                # dropped, file and all (the step has no record, so nobody can be reading it),
                # and a later epoch's upload of the step merges its own.
                if merged is not None:
                    merged.unlink(missing_ok=True)
                raise ValueError("unknown or stale job epoch")
            if merged is not None and step > job.row.last_checkpoint_step:
                kept, job.row.last_checkpoint_step = job.row.last_checkpoint_step, step
                # With what it is built on, and in one write with the job's resume point, which
                # so always names a checkpoint on record.
                try:
                    self.db.save_all(job.row, Checkpoint(
                        job_id=job_id, step=step, path=str(merged), epoch=epoch,
                        parent_id=cur.resume_id, parent_step=cur.resume_step))
                except Exception as e:
                    # Neither was written: the job resumes from the checkpoint it had.
                    job.row.last_checkpoint_step = kept
                    merged.unlink(missing_ok=True)
                    raise await self._checkpoint_not_stored(job, cur, step, e) from e

    async def _checkpoint_not_stored(self, job: JobRuntime, cur: EpochState, step: int,
                                     error: Exception) -> CheckpointNotStored:
        """The coordinator could not store, merge or record the checkpoint of ``step``: its disk
        or its database failed, since every part was read as it came (check_part). No stage did
        this, so the coordinator ends the epoch itself, blaming nobody, before the stage hears
        of it: the stage's report that its upload failed then finds the epoch over and costs it
        nothing. It counts as one of the job's recoveries, so a coordinator that can never store
        a checkpoint still ends the job. Returns the error to answer the upload with."""
        log.error("job %s epoch %d: could not store the checkpoint of step %d", job.id, cur.epoch,
                  step, exc_info=error)
        if job.current is cur and not cur.closed:
            await self.recovery.abort_epoch(
                job, f"the coordinator could not store the checkpoint of step {step}: {error}")
        return CheckpointNotStored(f"could not store the checkpoint of step {step}")

    def checkpoint_on_record(self, job_id: str, step: int) -> Optional[int]:
        """The id of the checkpoint recorded for ``step``: what an epoch resuming from that step
        is built on. None for step 0, or for a step with no record (a database from before the
        job's resume point and its record were written together)."""
        if step <= 0:
            return None
        with self.db.session() as s:
            return s.exec(select(Checkpoint.id).where(
                Checkpoint.job_id == job_id, Checkpoint.step == step,
            ).order_by(Checkpoint.id.desc())).first()

    async def distrust_from(self, job: JobRuntime, epoch: int, step: int, reason: str) -> None:
        """A check rejected what ``epoch`` computed at ``step``, so every checkpoint resting on
        it is suspect: that epoch's own from ``step`` on, and those of any epoch that resumed
        from one of them. Drop those and go back to the newest checkpoint left (or to the start):
        the next epoch must not inherit the rejected adapter. A retry that resumed from before
        ``step`` and trained it again keeps its checkpoints and runs on. An epoch running from a
        dropped checkpoint (or ``epoch`` itself, if still running) is restarted. A job that had
        finished is not reopened; its record says so if its adapter rests on the rejected step.

        It works from the database and the job's record alone, so it can be applied again after
        a restart: with the same arguments it drops nothing more, and it removes what files an
        interrupted call left behind."""
        row = job.row
        async with self.checkpoint_lock(job.id):     # after any merge or export under way
            with self.db.session() as s:
                rows = s.exec(select(Checkpoint).where(Checkpoint.job_id == job.id)).all()
            suspect = _suspect_checkpoints(rows, epoch, step)
            if row.status in TERMINAL:
                # Its adapter was made from the checkpoint of the last step. With no record of
                # that one, it is taken to hold the rejected step, as it always was.
                final = max((c for c in rows if c.step == job.spec.steps), key=lambda c: c.id,
                            default=None)
                holds_it = (final.id in suspect) if final else row.last_checkpoint_step >= step
                if row.status == "completed" and holds_it:
                    row.error = (f"{reason}: the adapter includes training from step {step} on "
                                 "that was not redone")
                    self.db.save(row)
                return
            dropped = [c for c in rows if c.id in suspect]
            kept = [c for c in rows if c.id not in suspect]
            old = row.last_checkpoint_step
            # The newest checkpoint left. A resume point with no record (a database from before
            # they had one) is kept if it comes before the rejected step.
            back = old if old < step else max((c.step for c in kept if c.step <= old), default=0)
            if dropped or back != old:
                if back != old:
                    row.last_checkpoint_step, row.progress_step = back, min(row.progress_step, back)
                with self.db.session() as s:     # one write: the job never names a dropped one
                    for c in dropped:
                        s.delete(c)
                    s.merge(row)
                    s.commit()
                log.warning("job %s goes back to step %d: %s (dropped checkpoint(s) at step %s)",
                            job.id, back, reason,
                            ", ".join(str(c.step) for c in dropped) or "none")
            else:
                log.info("job %s keeps its checkpoints: none rests on step %d of epoch %d",
                         job.id, step, epoch)
            # Files keyed by step alone: no checkpoint left is after ``back``, and a file there is
            # a dropped one's (left by a call interrupted after its write, too). A later epoch
            # writes its own file of such a step anew.
            stale = {c.step for c in dropped}
            stale.update(n for n in self.checkpoints.merged_steps(job.id) if n > back)
            for n in stale - {c.step for c in kept}:
                self.checkpoints.merged_path(job.id, n).unlink(missing_ok=True)
            cur = job.current
            if cur is None or cur.closed:
                return
            if cur.epoch == epoch:
                why = reason
            elif _rests_on(cur.resume_id, cur.resume_step, step, {c.id for c in rows}, suspect):
                # It started from one of those checkpoints (replays often run after the next
                # epoch has begun). Its uploads are refused from here on: see on_checkpoint_upload.
                why = (f"{reason}: it resumed from step {cur.resume_step}, which rests on the "
                       f"rejected step {step}")
            else:
                return
            await self.recovery.abort_epoch(job, why, count=False)

    async def apply_rewinds(self) -> set[str]:
        """Apply every rewind still on record (Rewind): a failed check wrote it with its verdict,
        and a stop came before the job had gone back, or before that was crossed off. Applying
        one again changes nothing already done (distrust_from). Each is then removed, never to
        be applied at a later start: checkpoints from before they recorded what they rest on would
        be taken each time. Returns the jobs one could not be applied to: none may start."""
        with self.db.session() as s:
            owed = s.exec(select(Rewind).order_by(Rewind.created_at)).all()
        blocked: set[str] = set()
        for r in owed:
            job = self.jobs.get(r.job_id)
            try:
                if job is not None:
                    await self.distrust_from(job, r.epoch, r.step, r.reason)
            except Exception:
                log.exception("job %s could not go back before step %d of epoch %d", r.job_id,
                              r.step, r.epoch)
                blocked.add(r.job_id)
                continue
            self.rewind_done(r.verify_id)
        return blocked

    def rewind_done(self, verify_id: str) -> None:
        """Cross off the rewind a verdict recorded, once distrust_from has returned for it."""
        with self.db.session() as s:
            row = s.get(Rewind, verify_id)
            if row is not None:
                s.delete(row)
                s.commit()

    # ------------------------------------------------------------ agent sessions

    async def on_register(self, msg: Register, send: SendFn, close: Optional[CloseFn] = None) -> None:
        user = self.auth.session_user(msg.session_token) if msg.session_token else None
        if self.cfg.public_pool and user is None:
            raise PermissionError("sign in")
        if user is not None and user.banned:
            raise PermissionError("banned")
        if user is not None and user.accepted_terms_at is None:
            if self.cfg.public_pool:
                raise PermissionError("accept terms")
            log.warning("node %s session has not accepted terms — compute only", msg.node_id[:8])
            user = None
        elif msg.session_token and user is None:
            log.warning("node %s presented a bad session token", msg.node_id[:8])
        self._check_claim(msg.node_id, user.id if user else None)
        old = self.registry.get(msg.node_id)
        if (old is not None and msg.session_id is not None and old.session_id == msg.session_id
                and old.user_id == (user.id if user else None)):
            await self._resume(old, msg, send, close)
            return
        if old is not None:
            await self.recovery.on_node_lost(msg.node_id, "re-registered")
        state = self.registry.register(msg, send, close)
        if user is not None:
            state.user_id = user.id
            self.credits.bind_node(msg.node_id, user.id, take_over=True)
        d = msg.device
        row = self.db.get(Node, msg.node_id) or Node(
            id=msg.node_id, name=msg.name, chip=d.chip, memory_contrib_bytes=d.memory_contrib_bytes,
            matmul_tflops=d.matmul_tflops, mem_bandwidth_gbps=d.mem_bandwidth_gbps)
        row.name, row.chip, row.memory_contrib_bytes = msg.name, d.chip, d.memory_contrib_bytes
        row.matmul_tflops, row.mem_bandwidth_gbps = d.matmul_tflops, d.mem_bandwidth_gbps
        row.online, row.last_seen = True, now()
        self.db.save(row)
        log.info("node %s registered: %s (%s, lends %.1f GB, %.1f TFLOPS, gpu %d%%)",
                 msg.node_id[:8], msg.name, d.chip, d.memory_contrib_bytes / 1e9, d.matmul_tflops,
                 msg.gpu_percent)
        await send(Welcome(node_id=msg.node_id, heartbeat_interval_s=self.cfg.heartbeat_interval_s,
                           session=state.reliable,
                           reconnect_grace_s=self.cfg.reconnect_grace_s if state.reliable else 0.0))

    async def _resume(self, node: NodeState, msg: Register, send: SendFn,
                      close: Optional[CloseFn]) -> None:
        """The same agent process reconnected while we held its place: it keeps its stage,
        and gets what it hasn't acknowledged replayed (no awaits in between yield to
        other senders, since sends only enqueue)."""
        stale_close = node.close if node.connected else None
        node.send, node.close = send, close
        node.connected, node.disconnected_at = True, None
        node.last_heartbeat = time.monotonic()
        node.data_host, node.data_port, node.gpu_percent = msg.data_host, msg.data_port, msg.gpu_percent
        node.outbox.ack(msg.last_seq)
        replay = node.outbox.pending()
        await send(Welcome(node_id=msg.node_id, heartbeat_interval_s=self.cfg.heartbeat_interval_s,
                           session=True, resumed=True, last_seq=node.inbox.last,
                           reconnect_grace_s=self.cfg.reconnect_grace_s))
        for m in replay:
            await send(m)
        if stale_close is not None:
            await stale_close()  # its old socket was still open on our side
        row = self.db.get(Node, msg.node_id)
        if row is not None:
            row.online, row.last_seen = True, now()
            self.db.save(row)
        log.info("node %s reconnected and resumed its session (%d message(s) replayed)",
                 msg.node_id[:8], len(replay))

    def _check_claim(self, node_id: str, claimant: Optional[str]) -> None:
        """Node ids are public (GET /nodes), so a stranger must not evict a live node or rebind
        its earnings: a live node answers only to its owner. An offline training node may be taken
        over by any signed-in account (a Mac that switched accounts; the old owner keeps what it
        earned), but not anonymously. Inference nodes share the owner table yet never appear in
        the training node table, so they stay out of reach here."""
        live = self.registry.get(node_id)
        owner = (live.user_id if live else None) or self.credits.owner_of(node_id)
        if owner is None or owner == claimant:
            return
        if claimant is None and live is None and not self.cfg.public_pool:
            # LAN: a Mac whose session lapsed (or that carries another pool's token) keeps
            # contributing; owner_of still pays its owner, so nothing is taken.
            return
        if claimant is None:
            raise PermissionError("node id belongs to an account: sign in and accept the terms")
        if live is not None or self.db.get(Node, node_id) is None:
            raise PermissionError("node id belongs to another account")

    async def on_disconnect(self, node_id: str) -> None:
        node = self.registry.get(node_id)
        if node is not None and node.reliable and not node.draining:
            # Hold its place: a reconnect within the grace window resumes the session.
            if node.connected:
                node.connected, node.disconnected_at = False, time.monotonic()
                log.info("node %s disconnected; holding its place for %.0fs", node_id[:8],
                         self.cfg.reconnect_grace_s)
            return
        await self.recovery.on_node_lost(node_id, "disconnected")

    async def handle(self, node_id: str, msg: BaseModel) -> None:
        node = self.registry.get(node_id)
        if isinstance(msg, Ack):
            if node is not None:
                node.outbox.ack(msg.upto)
            return
        seq = msg.seq if node is not None and node.reliable else None
        if seq is not None and not node.inbox.accept(seq):
            await node.send(Ack(upto=node.inbox.last))  # a replay of something already handled
            return
        try:
            await self._dispatch(node_id, msg)
        except Exception:
            # Logged, not fatal: ending the session would only make a reliable agent
            # replay the same message.
            log.exception("handling %s from %s failed", type(msg).__name__, node_id[:8])
        if seq is not None and node.connected:
            await node.send(Ack(upto=seq))

    async def _dispatch(self, node_id: str, msg: BaseModel) -> None:
        # A node we told to stop says it did: it may take new work again. This touches only
        # its own release record, so it is safe before the ownership check below.
        released = isinstance(msg, StageFinished) and self.registry.confirm_release(
            node_id, msg.job_id, msg.epoch)
        if isinstance(msg, Heartbeat):
            if self.registry.heartbeat(node_id, msg.status, msg.job_id, msg.epoch, phase=msg.phase,
                                       fetch_done=msg.fetch_done_bytes,
                                       fetch_total=msg.fetch_total_bytes,
                                       confirm_after=self.cfg.heartbeat_interval_s):
                self._fetch_progressed(node_id, msg.job_id, msg.epoch)
        elif isinstance(msg, DrainNotice):
            await self.recovery.on_drain(node_id)
        elif isinstance(msg, (StageReady, StepMetrics, StageFinished)) \
                and not self._holds_stage(node_id, msg.job_id, msg.epoch, msg.stage_idx):
            # Only the node planned for a stage may report on it; otherwise any
            # node could bill a stranger's budget or end their job.
            if not released:
                log.warning("dropping %s from %s: not assigned to job %s epoch %d stage %d",
                            type(msg).__name__, node_id[:8], msg.job_id, msg.epoch, msg.stage_idx)
        elif isinstance(msg, StageReady):
            await self.scheduler.on_stage_ready(self.jobs[msg.job_id], msg.epoch, msg.stage_idx)
        elif isinstance(msg, StepMetrics):
            await self._on_step(node_id, msg)
        elif isinstance(msg, StageFinished):
            await self.recovery.on_stage_finished(node_id, msg)
        elif isinstance(msg, VerifyBundleReady):
            await self.verification.on_bundle_ready(node_id, msg)
        elif isinstance(msg, VerifyResult):
            await self.verification.on_result(node_id, msg)
        else:
            log.warning("unexpected message from %s: %s", node_id[:8], type(msg).__name__)

    def _fetch_progressed(self, node_id: str, job_id: Optional[str], epoch: Optional[int]) -> None:
        """A starting epoch whose model is still downloading is making progress: its start
        timeout counts from the last byte, not from the assignment."""
        job = self.jobs.get(job_id) if job_id else None
        cur = job.current if job else None
        if cur is not None and cur.epoch == epoch and not cur.closed and cur.stage_of(node_id):
            cur.last_progress = time.monotonic()

    def _holds_stage(self, node_id: str, job_id: str, epoch: int, stage_idx: int) -> bool:
        job = self.jobs.get(job_id)
        cur = job.current if job else None
        return cur is not None and cur.epoch == epoch and any(
            p.stage_idx == stage_idx and p.node_id == node_id for p in cur.plans)

    def read_rows(self, job: JobRuntime) -> Optional[asyncio.Task]:
        """Start reading how many tokens each row of the job's dataset has (what its steps are
        billed by, see _step_flops), or join the read under way. Off the loop: text rows are
        tokenized, and the first look at a model may fetch its tokenizer from the Hub. The task's
        result is the lengths, or None if they cannot be read. A failed read is tried again once
        ROWS_RETRY_S have passed, by the first step that needs the rows then: one error must not
        bill the job's steps at the most a step can cost for good. None outside an event loop
        (the read then starts with the job's first step)."""
        task = self._row_reads.get(job.id)
        failed = self._row_read_failed.get(job.id)
        if job.id in self._rows or (task is not None and not task.done()) or (
                failed is not None and time.monotonic() - failed < ROWS_RETRY_S):
            return task
        try:
            task = asyncio.get_running_loop().create_task(self._read_rows(job))
        except RuntimeError:
            return None
        self._row_reads[job.id] = task
        # Finished jobs bill nothing more: their rows need not be kept.
        for job_id in [j for j in {*self._rows, *self._row_read_failed} if j not in self.jobs
                       or self.jobs[j].row.status in TERMINAL]:
            self._rows.pop(job_id, None)
            self._row_reads.pop(job_id, None)
            self._row_read_failed.pop(job_id, None)
        return task

    async def _read_rows(self, job: JobRuntime) -> Optional[np.ndarray]:
        if self.jobs.get(job.id) is not job:
            return None                 # abandoned before the read began: its folder is gone
        try:
            lengths = await asyncio.to_thread(row_lengths, self.checkpoints.root / job.id /
                                              "dataset.jsonl", job.spec.model, job.spec.max_seq_len)
        except Exception as e:
            log.warning("job %s: could not read the rows of its dataset (%s); its steps are billed "
                        "up to the most a step can cost until they can be read (tried again in "
                        "%.0fs)", job.id, e, ROWS_RETRY_S)
            self._row_read_failed[job.id] = time.monotonic()
            return None
        self._row_read_failed.pop(job.id, None)
        self._rows[job.id] = lengths
        try:
            self._charge_held_steps(job, lengths)
        except Exception:
            log.exception("job %s: could not charge its held steps what their rows cost", job.id)
        return lengths

    def _charge_held_steps(self, job: JobRuntime, lengths: np.ndarray) -> None:
        """The rows of ``job`` have just been read. Its steps billed before then (up to the most
        a step can cost) and still held for their nodes are charged what their rows cost; the
        rest goes back to the job, and once it is over to its requester. Steps already paid stay
        paid. An honest stage reports what its rows cost, so only a claim above that changes, and
        the step's record keeps the claim: a replay of it still shows it was billed above its
        cost."""
        if job.profile is None:
            return              # its stages cannot be sized (after a restart, until it runs again)
        spec, profile = job.spec, job.profile
        with self.db.session() as s:
            runs = {(r.epoch, r.stage_idx): r for r in s.exec(
                select(StageRun).where(StageRun.job_id == job.id)).all()}

        def cost(epoch: int, stage_idx: int, step: int) -> Optional[float]:
            run = runs.get((epoch, stage_idx))
            if run is None:
                return None
            seq_len = batch_seq_len(lengths, step, spec.batch_size, spec.seed)
            return max_stage_step_flops(profile, run.layer_start, run.layer_end, spec.batch_size,
                                        seq_len or spec.max_seq_len)

        back = self.credits.lower_held_steps(job.id, cost)
        if back:
            log.info("job %s: %.3e FLOPs its held steps were billed above what their rows cost "
                     "went back to it", job.id, back)
            if job.row.status in TERMINAL:
                self.credits.settle_job(job.id)

    def _rows_now(self, job: JobRuntime) -> Optional[np.ndarray]:
        """The job's row lengths if they have been read (see read_rows, which this starts)."""
        if job.id not in self._rows:
            self.read_rows(job)
        return self._rows.get(job.id)

    def _max_step_flops(self, job: JobRuntime, cur: EpochState, stage_idx: int,
                        seq_len: Optional[int] = None) -> float:
        """The most one step of this stage can cost, from what the coordinator itself knows:
        the model's shape, the layers it planned for the stage and the job's batch size, with
        every row ``seq_len`` long (by default as long as the job allows). Zero for a stage it
        cannot size, so a step is never billed on the stage's word alone."""
        plan = next((p for p in cur.plans if p.stage_idx == stage_idx), None)
        if plan is None or job.profile is None:
            return 0.0
        return max_stage_step_flops(job.profile, plan.layer_start, plan.layer_end,
                                    job.spec.batch_size, seq_len or job.spec.max_seq_len)

    def _step_flops(self, job: JobRuntime, cur: EpochState, stage_idx: int, step: int) -> float:
        """What ``step`` of this stage costs: its own rows, drawn from the job's dataset as its
        first stage draws them (data.batch_rows) and padded to the longest of them as it pads
        them. A step's rows depend only on the job's seed and the step, so the coordinator does
        not need the stage's word for how long they were. Until it has read the dataset's rows
        (or while it cannot), the most any step of the stage can cost; what a step still held then
        was billed above its rows' cost goes back to the job once they are read
        (_charge_held_steps)."""
        lengths = self._rows_now(job)
        if lengths is None:
            return self._max_step_flops(job, cur, stage_idx)
        seq_len = batch_seq_len(lengths, step, job.spec.batch_size, job.spec.seed)
        return self._max_step_flops(job, cur, stage_idx, seq_len)

    async def _on_step(self, node_id: str, msg: StepMetrics) -> None:
        job = self.jobs.get(msg.job_id)
        cur = job.current if job else None
        if cur is None or cur.epoch != msg.epoch or cur.closed:
            return  # a stage still running in an aborted epoch is not billed
        if not cur.resume_step < msg.step <= job.spec.steps:
            # With each step billed once (below), this caps what a stage can bill in an epoch
            # at the steps the epoch has left; any other step number would be free money.
            log.warning("dropping step %d from job %s stage %d: epoch %d runs steps %d..%d",
                        msg.step, job.id, msg.stage_idx, cur.epoch, cur.resume_step + 1,
                        job.spec.steps)
            return
        if (msg.stage_idx, msg.step) in cur.steps_seen:
            log.warning("dropping repeated step %d from job %s stage %d", msg.step, job.id,
                        msg.stage_idx)
            return
        cur.steps_seen.add((msg.stage_idx, msg.step))
        cur.last_progress = time.monotonic()
        # The reported FLOPs are the stage's own figure, so they are billed only up to what the
        # step's rows cost. A claim that is not a positive number (NaN included) bills nothing.
        claimed = float(msg.usage.flops)
        cost = self._step_flops(job, cur, msg.stage_idx, msg.step)
        flops = min(claimed, cost) if claimed > 0 else 0.0
        if claimed > cost:
            log.warning("job %s stage %d step %d: node %s reported %.3e FLOPs, but the step "
                        "costs %.3e; billing that", job.id, msg.stage_idx, msg.step,
                        node_id[:8], claimed, cost)
        job.last_step_flops = flops
        acct = self.credits.job_account(job.id)
        node = self.registry.get(node_id)
        owner_id = (node.user_id if node and node.user_id else self.credits.owner_of(node_id))
        # Charged to the job now, paid to the node later: the figure is still only its own word
        # until the epoch's sampled steps have been replayed (VerificationManager.settle_holds).
        take = (self.credits.hold_step(job.id, cur.epoch, node_id, owner_id, flops,
                                       stage_idx=msg.stage_idx, step=msg.step)
                if acct is not None else 0.0)
        self.ledger.record_step(node_id, msg, billed_flops=take)
        spent = acct is not None and self.credits.job_exhausted(job.id)
        if msg.loss is not None and not spent:
            job.row.progress_step = msg.step
            job.row.last_loss = msg.loss
            self.db.save(job.row)
            if msg.step % 10 == 0 or msg.step == job.spec.steps:
                log.info("job %s step %d/%d loss %.4f", job.id, msg.step, job.spec.steps, msg.loss)
        # Before the budget check: the step that spends the last of the budget is paid like any
        # other, so it is checked like any other, and its bundle is asked for while the stage
        # still runs (a cancelled stage no longer holds it). It is the node's last billed step
        # of the epoch, so if none of its steps has been sampled yet, this one is.
        await self.verification.on_step(job, node_id, msg, billed=take, last=spent)
        if spent and job.row.status not in TERMINAL:  # the await above may have ended it
            await self.cancel_job(job)
            job.row.error = "FLOP budget spent"
            self.db.save(job.row)

    # ------------------------------------------------------------ waitlist

    def waiting_jobs(self) -> list[JobRuntime]:
        return sorted(
            (j for j in self.jobs.values() if j.row.status in WAITING),
            key=lambda j: j.row.submitted_at,
        )

    def pool_tflops(self) -> float:
        return float(sum(n.device.matmul_tflops for n in self.registry.nodes.values()))

    def last_step_flops(self, job: JobRuntime) -> Optional[float]:
        if job.last_step_flops is not None:
            return float(job.last_step_flops)
        recs = [r for r in self.ledger.job_records(job.id) if r.kind == "train"]
        if not recs:
            return None
        job.last_step_flops = float(recs[-1].flops)
        return job.last_step_flops

    def remaining_flops(self, job: JobRuntime) -> Optional[float]:
        acct = self.credits.job_account(job.id)
        if acct is not None:
            return max(0.0, acct.reserved_flops - acct.spent_flops)
        last = self.last_step_flops(job)
        if last is None:
            return None
        leftover = max(0, int(job.spec.steps) - int(job.row.progress_step))
        return leftover * last

    def queue_position(self, job: JobRuntime) -> Optional[int]:
        if job.row.status not in WAITING:
            return None
        for i, other in enumerate(self.waiting_jobs(), 1):
            if other.id == job.id:
                return i
        return None

    def wait_seconds(self, job: JobRuntime) -> Optional[float]:
        if job.row.status not in WAITING:
            return None
        ahead = [
            other for other in self.jobs.values()
            if other.id != job.id and (
                other.row.status in ACTIVE
                or (other.row.status in WAITING and other.row.submitted_at < job.row.submitted_at)
            )
        ]
        remaining = 0.0
        for other in ahead:
            rem = self.remaining_flops(other)
            if rem is None:
                return None
            remaining += rem
        tflops = self.pool_tflops()
        if tflops <= 0:
            return None
        return remaining / (tflops * 1e12)

    def waitlist(self) -> list[dict]:
        return [self.job_view(j) for j in self.waiting_jobs()]

    # ------------------------------------------------------------ views

    def job_view(self, job: JobRuntime) -> dict:
        row = job.row
        cur = job.current
        return {
            "id": row.id, "kind": row.kind, "status": row.status, "model": job.spec.model,
            "steps": job.spec.steps, "progress_step": row.progress_step, "last_loss": row.last_loss,
            "epoch": row.epoch, "recoveries": row.recoveries,
            "last_checkpoint_step": row.last_checkpoint_step, "error": row.error,
            "wait_reason": job.wait_reason if row.status in WAITING else None,
            "queue_position": self.queue_position(job),
            "wait_s": self.wait_seconds(job),
            "submitted_at": row.submitted_at, "started_at": row.started_at,
            "finished_at": row.finished_at,
            "stages": [self._stage_view(job, cur, p) for p in cur.plans] if cur and not cur.closed else [],
            "starting_s": time.monotonic() - cur.started
            if cur and not cur.closed and row.status == "starting" else None,
            "adapter_dir": str(self.checkpoints.job_dir(row.id) / "adapter")
            if row.status == "completed" else None,
            **self._job_account_view(job.id),
        }

    def _stage_view(self, job: JobRuntime, cur, p) -> dict:
        node = self.registry.get(p.node_id)
        fetch = node.fetch if node is not None else None
        fetching = fetch is not None and (fetch.job_id, fetch.epoch) == (job.id, cur.epoch)
        ready = p.stage_idx in cur.ready
        return {
            "stage_idx": p.stage_idx, "node_id": p.node_id, "node_name": node.name if node else None,
            "layers": [p.layer_start, p.layer_end], "est_bytes": p.est_bytes, "ready": ready,
            "finished": cur.finished.get(p.stage_idx),
            "phase": "ready" if ready else "fetching" if fetching else "loading",
            "fetch_done_bytes": fetch.done_bytes if fetching else None,
            "fetch_total_bytes": fetch.total_bytes if fetching else None,
        }

    def _job_account_view(self, job_id: str) -> dict:
        acct = self.credits.job_account(job_id)
        if acct is None:
            return {"user_id": None, "reserved_flops": None, "spent_flops": None}
        return {"user_id": acct.user_id, "reserved_flops": acct.reserved_flops,
                "spent_flops": acct.spent_flops}

    def node_view(self) -> list[dict]:
        out = []
        for n in self.registry.nodes.values():
            out.append({
                "node_id": n.node_id, "name": n.name, "chip": n.device.chip,
                "memory_contrib_bytes": n.device.memory_contrib_bytes,
                "matmul_tflops": n.device.matmul_tflops, "gpu_percent": n.gpu_percent,
                "status": n.status, "draining": n.draining, "canary_passed": n.canary_passed,
                "assignment": n.assignment.__dict__ if n.assignment else None,
                "releasing": {"job_id": n.releasing.job_id, "epoch": n.releasing.epoch}
                if n.releasing else None,
                "fetch": n.fetch.__dict__ if n.fetch else None,
                "data_addr": f"{n.data_host}:{n.data_port}",
                "user_id": n.user_id,
            })
        return out
