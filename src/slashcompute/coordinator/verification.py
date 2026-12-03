"""Checking that contributed compute is real and correct.

Three mechanisms:

* Chain check (every step, free): stage k's committed output digest must
  equal stage k+1's committed input digest.
* Sampled replay (~verify_rate of steps): the stage uploads the microbatch-0
  input, output and adapters it used. The upload must match the digests it
  committed at step time, then a *different* idle node recomputes the output
  and the two are compared within a tolerance. If no other node is idle the
  replay waits (for example until the job finishes and frees its nodes).
  Where another Mac could replay a node's steps, one of each node's steps in each
  epoch it bills in is sampled too (``_drawn``): which one is drawn among its first
  billed steps, up to the epoch's next checkpoint or the last step the job's budget is
  sure to pay for (a job whose budget runs out is cancelled there). The step that
  spends the budget is sampled if none of its node's steps in the epoch has been.
* Canary: on join (and periodically when idle) a node runs a seeded matmul
  whose statistics the coordinator computes independently. Nodes that fail
  are excluded from scheduling.

Failures mark the affected usage records ``disputed``, and they cost money: a training step
is charged to its job at once, at no more than what its rows cost (Coordinator._step_flops;
until the coordinator has read them, the most a step can cost, and what a step still held
then was billed above its rows' cost goes back to the job once they are read), but only
*held* for the node that ran it (Credits.hold_step). A sampled step is paid only if its
replay passed:

* The hold is paid once its epoch has ended and no replay of it is still open.
* A failed replay forfeits the node's whole hold for that epoch back to the job, ends the
  epoch, takes the node out of scheduling, and drops the checkpoints made from the rejected
  step on, so the job resumes from work that came before it.
* A node that does not hand over a sampled step (``refused``) forfeits what it is held for in
  that epoch so far, whether its stage is still running or has stopped, and whatever reason it
  gives. A step is sampled when its report is read, and an agent keeps every step's bundle from
  its report on until the coordinator has acknowledged that report, and a sampled one until it
  is handed over: however many there are, across reconnects and a new session, on disk or, if
  the disk will not take it, in memory. When keeping one more would pass the agent's limits
  (``verify_keep_*``), its stage holds its next step back until acknowledgements free room,
  rather than let one go or fill the Mac. So there is nothing honest about not having it once
  the report was read, and a step that could be dodged by stopping first would never be
  checked. An agent that loses a bundle before that (its worker crashed, say) takes the step's
  report back unread: that step is neither paid nor sampled, which is decided before sampling
  and so can only cost the node. ``verify_max_target_errors`` refusals in one job count as a
  failed replay, and a node whose replay failed in an earlier epoch of the job has none to
  spare (``_strikes``).
* The node has ``verify_fetch_timeout_s`` to upload the bundle from when its agent has the
  request (has acknowledged it), not from the sampling: a request waiting for the node to
  reconnect is not its time. An upload that could not reach the coordinator, or met a server
  error on the way, is retried within it. A bundle the coordinator was sent and could not store
  (its own disk failed) is its own fault, whatever the node then reports: the step stays asked
  for, and if no retry gets it stored in time, it ends as an ``error`` (``store_bundle``). A
  node that leaves the pool is waited for and asked again if it comes back, until the
  most an honest node can need (``_fetch_due``); if the bundle does not come, or the node is
  back without it, it costs what is held so far without a strike, as leaving always did
  (``LEFT_DETAIL``).
* An ``error`` is nobody's fault (no verifier, a verifier that broke, a coordinator restart).
  Nobody is blamed, but the sampled step went unchecked, so it alone is not paid.
* A node that ends its own epoch (its stage stops with an error, it leaves, its drain overruns)
  is not paid for the steps it billed after the job's last checkpoint: the next epoch runs them
  again (Recovery._lost_steps). A stage stopped by the coordinator failing to store its
  checkpoint has not ended it: the coordinator ends it first, blaming nobody
  (Coordinator._checkpoint_not_stored).

Where no other Mac could replay a node's steps (``can_check``: not on a pool of one Mac, nor on
a public pool whose other Macs share its account), it is paid as it always was: its steps are
sampled at ``verify_rate`` only, ending its own epoch costs it nothing, and only what it keeps
back in one epoch counts towards catching it.

A verdict and what it costs are written in one transaction (``_finish``), and a hold is never
paid while a failed replay of it is on record (``settle_holds``). A hold is kept step by step,
so each step is paid or returned once, whatever order its checks end in: a step a refusal has
already returned is not taken again out of steps earned since.
"""

from __future__ import annotations

import logging
import math
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import mlx.core as mx
import numpy as np
from sqlmodel import select

from slashcompute.common.canary import compare_stats, expected_stats
from slashcompute.common.protocol import (
    StepMetrics, UsageSample, VerifyBundleReady, VerifyFetch, VerifyRequest, VerifyResult,
)
from slashcompute.coordinator.db import Node, Rewind, StageRun, UsageRecord, Verification, now
from slashcompute.coordinator.scheduler import TERMINAL
from slashcompute.metering.flops import replay_flops, stage_step_flops
from slashcompute.transport.serialization import digest

if TYPE_CHECKING:
    from slashcompute.coordinator.core import Coordinator
    from slashcompute.coordinator.registry import NodeState
    from slashcompute.coordinator.scheduler import JobRuntime

log = logging.getLogger(__name__)

OPEN = ("fetching", "queued", "running")
# Rounding room when a billed step is compared with what its replayed shape costs.
COST_SLACK = 1e-6
# How on_node_lost records a sampled step its node could not hand over because it left.
LEFT_DETAIL = "target node left before uploading bundle"


@dataclass
class _Fetch:
    """Where a sampled step's request went, and since when its node has had it: the wait for
    the bundle counts from then (``_fetch_due``)."""

    node: Optional["NodeState"]     # the registration it was sent to; None once that one left
    since: Optional[float] = None   # when the node had it (its agent acknowledged it)
    left: bool = False              # its node left the pool after it was asked
    # Why the coordinator could not store the bundle it was last sent (store_bundle); None
    # until then, and again once one is stored.
    unstored: Optional[str] = None


class BundleNotStored(RuntimeError):
    """The coordinator could not store a bundle it was sent: its own fault, not the node's."""


def relative_error(claimed: np.ndarray, replay: np.ndarray) -> float:
    a, b = claimed.astype(np.float64), replay.astype(np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))


class VerificationManager:
    def __init__(self, core: "Coordinator") -> None:
        self.core = core
        self.rng = random.Random()
        self._canary_expected: dict[str, tuple[int, int]] = {}
        # job id -> (epoch, {node id: billed steps to go until the one drawn to be checked, 0
        # once one of its steps has been sampled}). See _drawn.
        self._draws: dict[str, tuple[int, dict[str, int]]] = {}
        self._fetches: dict[str, _Fetch] = {}   # open fetches, by verification id

    def recover(self) -> None:
        """What a previous run of the coordinator left half done (called once the jobs are
        loaded). No node is connected yet and none remembers being asked, so a fetch or a canary
        cannot finish and nobody is to blame; a replay whose bundle is already here only needs a
        new verifier."""
        unfetched = []
        with self.core.db.session() as s:
            for v in s.exec(select(Verification).where(
                    Verification.status.in_(["fetching", "running"]))).all():
                if v.kind != "replay":
                    v.status, v.detail, v.finished_at = "error", "coordinator restarted", now()
                elif v.status == "running":
                    v.status, v.verifier_node_id = "queued", None
                else:
                    unfetched.append(v)
                    continue
                s.add(v)
            s.commit()
        for v in unfetched:
            self._no_verdict(v, "coordinator restarted")

    def dir(self, vid: str) -> Path:
        d = self.core.cfg.coordinator_dir / "verify" / vid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def bundle_path(self, vid: str) -> Path:
        return self.dir(vid) / "bundle.safetensors"

    def result_path(self, vid: str) -> Path:
        return self.dir(vid) / "replay.safetensors"

    def _get(self, vid: str) -> Optional[Verification]:
        return self.core.db.get(Verification, vid)

    def _finish(self, v: Verification, status: str, detail: str | None = None,
                rel_error: float | None = None, *, take: str | None = None,
                distrust: bool | None = None) -> float:
        """Record how a check ended and, in the same transaction, what that costs the node it
        was a check of. ``take`` is what the node loses of its hold for the epoch: ``"step"``
        the sampled step if it is still held, ``"so_far"`` every step held up to now,
        ``"all"`` the same with the hold closed, so it earns nothing more in that epoch. Each
        step goes back at most once, so a step already taken is never taken again out of what
        was earned since. Returns the FLOPs taken back.

        ``distrust`` (by default, a failed replay) says the verdict also puts in doubt what the
        node computed, so the job must go back before the first step of the epoch it failed or
        kept back. That is recorded here too (a Rewind) and crossed off once _caught has done it.

        One transaction, because a failed verdict written on its own and followed by a crash
        left a hold that looked payable after the restart, and a job that resumed from the
        rejected step."""
        core = self.core
        v.status, v.detail, v.rel_error, v.finished_at = status, detail, rel_error, now()
        blamed = status in ("failed", "refused")
        if distrust is None:
            distrust = status == "failed" and v.kind == "replay"
        rewind = blamed and distrust and None not in (v.job_id, v.epoch, v.step)

        def record(s) -> None:
            s.merge(v)
            if blamed and v.job_id is not None and v.step is not None:
                for r in s.exec(select(UsageRecord).where(
                        UsageRecord.job_id == v.job_id, UsageRecord.epoch == v.epoch,
                        UsageRecord.stage_idx == v.stage_idx, UsageRecord.step == v.step)).all():
                    r.disputed = True
                    s.add(r)
            if take == "all":
                row = s.get(Node, v.target_node_id)
                if row is not None:
                    row.canary_passed = False
                    s.add(row)
            if rewind:
                rejected = s.exec(select(Verification.step).where(
                    Verification.kind == "replay", Verification.job_id == v.job_id,
                    Verification.epoch == v.epoch, Verification.target_node_id == v.target_node_id,
                    Verification.status.in_(["failed", "refused"]),
                    Verification.step != None)).all()  # noqa: E711
                s.merge(Rewind(verify_id=v.id, job_id=v.job_id, epoch=v.epoch,
                               step=min([*rejected, v.step]),
                               reason=f"node {v.target_node_id[:8]} failed verification: {detail}"))

        amount = 0.0
        if take is not None and v.job_id is not None:
            if take == "step":
                amount = core.credits.forfeit_step(v.job_id, v.epoch, v.target_node_id,
                                                   v.stage_idx, v.step, also=record)
            else:
                amount = core.credits.forfeit_hold(v.job_id, v.epoch, v.target_node_id,
                                                   close=take == "all", also=record)
            self._refund_if_over(v.job_id, amount)
        else:
            with core.db.session() as s:
                record(s)
                s.commit()
        log.log(logging.WARNING if blamed else logging.INFO,
                "verification %s (%s job=%s step=%s stage=%s node=%s): %s %s", v.id[:8], v.kind,
                v.job_id, v.step, v.stage_idx, v.target_node_id[:8], status, detail or "")
        return amount

    # ------------------------------------------------------------ consequences

    def _refund_if_over(self, job_id: str, amount: float) -> None:
        """FLOPs taken back from a node return to the job's reserve; once the job is over the
        requester gets them now."""
        job = self.core.jobs.get(job_id)
        if amount and (job is None or job.row.status in TERMINAL):
            self.core.credits.settle_job(job_id)

    def _epoch_live(self, job_id: Optional[str], epoch: Optional[int]) -> bool:
        job = self.core.jobs.get(job_id) if job_id else None
        cur = job.current if job else None
        return cur is not None and cur.epoch == epoch and not cur.closed

    def _replays(self, job_id: str, epoch: int, node_id: str) -> list[Verification]:
        """Every replay of this node's steps in this epoch."""
        with self.core.db.session() as s:
            return list(s.exec(select(Verification).where(
                Verification.kind == "replay", Verification.job_id == job_id,
                Verification.epoch == epoch, Verification.target_node_id == node_id)).all())

    def _no_verdict(self, v: Verification, detail: str) -> None:
        """The check could not be made and it is nobody's fault. Nobody is blamed, but a sampled
        step that was never checked is not paid: if it were, making a check impossible would be
        the cheapest way never to be checked."""
        self._finish(v, "error", detail, take="step" if v.kind == "replay" else None)

    async def _not_delivered(self, v: Verification, detail: str, *, strike: bool = True) -> None:
        """The target did not hand over a step it was sampled for, so nothing it is held for in
        this epoch so far is paid: unchecked work is not, and one step would be a small price
        for hiding what a replay would show. Whether its stage still runs makes no difference:
        a stage can stop whenever it likes, and an agent keeps a step's bundle until the
        coordinator has had its report (also after its stage ended)."""
        limit = self.core.cfg.verify_max_target_errors
        # Known before the verdict is written, so that its rewind goes with it. This step is
        # not on record as kept back yet, so it is counted in here.
        caught = strike and self._strikes(v) + 1 >= limit
        self._finish(v, "refused", detail, take="so_far", distrust=caught)
        if caught:
            await self._caught(v, f"kept back {limit} sampled steps")

    def _strikes(self, v: Verification) -> int:
        """What counts towards catching ``v``'s node for keeping sampled steps back: each step it
        kept back in this epoch and, where its work can be checked, each one it kept back in the
        job's earlier epochs too (a node ends its own epoch whenever it likes, so a new one must
        not wipe the slate), and the whole allowance if a replay of it failed in one of them. A
        step it could not hand over because it left counts only in its own epoch, as before."""
        limit = self.core.cfg.verify_max_target_errors
        with self.core.db.session() as s:
            q = select(Verification).where(
                Verification.kind == "replay", Verification.job_id == v.job_id,
                Verification.target_node_id == v.target_node_id)
            if not self.can_check(v.target_node_id):
                q = q.where(Verification.epoch == v.epoch)
            rows = list(s.exec(q).all())
        strikes = 0
        for r in rows:
            if r.epoch == v.epoch:
                strikes += r.status == "refused"
            elif r.status == "failed":
                strikes += limit
            elif r.status == "refused" and not (r.detail or "").startswith(LEFT_DETAIL):
                strikes += 1
        return strikes

    async def _caught(self, v: Verification, reason: str, amount: float = 0.0, *,
                      distrust: bool = True) -> None:
        """A check showed this node's reported work cannot be trusted: nothing it was held for
        in this epoch is paid, it gets no more work, and the epoch restarts without it. With
        ``distrust`` (what it computed is in doubt, not only what it billed) the job also goes
        back to a checkpoint from before the first step it failed or kept back."""
        core = self.core
        amount += core.credits.forfeit_hold(v.job_id, v.epoch, v.target_node_id)
        self._refund_if_over(v.job_id, amount)
        node = core.registry.get(v.target_node_id)
        if node is not None:
            node.canary_passed = False
        core.db.update(Node, v.target_node_id, canary_passed=False)
        log.warning("node %s %s in job %s epoch %s: %.3e held FLOPs returned to the job",
                    v.target_node_id[:8], reason, v.job_id, v.epoch, amount)
        job = core.jobs.get(v.job_id)
        if job is None:
            return
        why = f"node {v.target_node_id[:8]} failed verification: {reason}"
        if self._epoch_live(v.job_id, v.epoch):
            await core.recovery.abort_epoch(job, why)
        if distrust:
            suspect = [r.step for r in self._replays(v.job_id, v.epoch, v.target_node_id)
                       if r.status in ("failed", "refused") and r.step is not None]
            await core.distrust_from(job, v.epoch, min(suspect, default=v.step), why)
            core.rewind_done(v.id)      # the one _finish recorded with the verdict

    def settle_holds(self) -> int:
        """Pay every hold whose epoch has ended with no replay of it still open. Returns how
        many were paid. Holds live in the database, so this also settles what a restart found:
        a hold with a failed replay on record is returned to its job, never paid, whatever
        became of the forfeit that should have followed the verdict."""
        core, paid = self.core, 0
        for hold in core.credits.open_holds():
            if self._epoch_live(hold.job_id, hold.epoch):
                continue
            statuses = {r.status for r in self._replays(hold.job_id, hold.epoch, hold.node_id)}
            if statuses & set(OPEN):
                continue
            if "failed" in statuses:
                amount = core.credits.forfeit_hold(hold.job_id, hold.epoch, hold.node_id)
                self._refund_if_over(hold.job_id, amount)
                log.warning("hold of node %s for job %s epoch %d had a failed replay on record: "
                            "%.3e FLOPs returned to the job", hold.node_id[:8], hold.job_id,
                            hold.epoch, amount)
                continue
            core.credits.release_hold(hold.id)
            paid += 1
        return paid

    async def _expire(self) -> None:
        """Replays nobody will finish: a bundle that never came, or no Mac free to replay it."""
        cfg = self.core.cfg
        with self.core.db.session() as s:
            waiting = list(s.exec(select(Verification).where(
                Verification.kind == "replay",
                Verification.status.in_(["fetching", "queued"]))).all())
            if not waiting:
                self._fetches.clear()
                return
            ended = {(r.job_id, r.epoch, r.stage_idx): r.ended_at for r in s.exec(
                select(StageRun).where(
                    StageRun.job_id.in_(sorted({v.job_id for v in waiting})))).all()}
        asked = {v.id for v in waiting if v.status == "fetching"}
        for vid in [vid for vid in self._fetches if vid not in asked]:
            del self._fetches[vid]                  # handed over, or settled otherwise
        for v in waiting:
            if v.status == "fetching":
                await self._chase(v)
                continue
            # Queued: the job's own Macs are busy while it runs, so the wait only counts from
            # the end of its stage. After a restart a replay cannot be sent before its job's
            # model shape has been read again (_dispatch_replays): the time that takes is no
            # time spent waiting for a Mac either.
            job = self.core.jobs.get(v.job_id)
            if job is not None and job.reading_profile:
                continue
            key = (v.job_id, v.epoch, v.stage_idx)
            stopped = ended.get(key, v.created_at)
            if stopped is None and not self._epoch_live(v.job_id, v.epoch):
                # Its epoch is over and nothing recorded when the stage stopped. Without an end
                # the wait never ran out, and the earnings it holds up were never settled.
                self.core.recovery._close_stage_run(v.job_id, v.epoch, v.stage_idx, "epoch ended")
                stopped = now()
            if stopped is None:
                continue
            known = job.profile_at if job is not None and job.profile_at else 0.0
            if now() - max(stopped, v.created_at, known) > cfg.verify_queue_timeout_s:
                self._no_verdict(v, "no other Mac became free to replay it")

    async def _chase(self, v: Verification) -> None:
        """A sampled step's bundle has not come yet. The node has ``verify_fetch_timeout_s``
        from when it has the request: once its agent has acknowledged it (an agent without a
        reliable session, from when it was sent). Time the request spent waiting for the node
        to reconnect is not the node's.

        A node that left took the request with its session. It may come back, and is then asked
        again with the wait that remains; it is waited for until the longest an honest node can
        need (``_fetch_due``). Not handing the step over by then costs what it always did: the
        hold so far, and a strike unless the node left, whether or not it came back."""
        core = self.core
        fetch = self._fetches.get(v.id)
        node = core.registry.get(v.target_node_id)
        if fetch is None:            # asked before this coordinator kept track: as it was then
            fetch = self._fetches[v.id] = _Fetch(node, since=v.created_at)
        if node is not None and node is not fetch.node and node.connected:
            # Back under a new registration: the request went with the old one.
            fetch.node, fetch.since, fetch.left = node, None, True
            await core.send(node.node_id, VerifyFetch(
                verify_id=v.id, job_id=v.job_id, epoch=v.epoch, stage_idx=v.stage_idx,
                step=v.step, wait_s=max(self._fetch_due(v, fetch) - now(), 0.0)))
            if not node.reliable:
                fetch.since = now()
        elif fetch.since is None and node is not None and node is fetch.node \
                and not self._unread(node, v.id):
            fetch.since = now()
        if now() <= self._fetch_due(v, fetch):
            return
        v = self._get(v.id)          # re-read: it may have moved on while we sent
        if v is None or v.status != "fetching":
            return
        if fetch.unstored:
            # We could not store the bundle it sent, and no retry got one stored: our fault.
            self._no_verdict(v, f"the coordinator could not store its bundle: {fetch.unstored}")
            return
        await self._not_delivered(v, LEFT_DETAIL if fetch.left else "bundle not uploaded in time",
                                  strike=not fetch.left)

    def _fetch_due(self, v: Verification, fetch: _Fetch) -> float:
        """When the wait for ``v``'s bundle is over. The full wait from when the node had the
        request, but never later than the most an honest node can need from the sampling on:
        its missed heartbeats noticed, the reconnect window, then the full wait. A node that
        withholds its acknowledgement, or comes and goes, gets no more than that, and one that
        left gets all of it to come back."""
        cfg = self.core.cfg
        latest = (v.created_at + cfg.heartbeat_timeout_s + cfg.reconnect_grace_s
                  + cfg.verify_fetch_timeout_s)
        if fetch.left or fetch.since is None:
            return latest
        return min(fetch.since + cfg.verify_fetch_timeout_s, latest)

    @staticmethod
    def _unread(node: "NodeState", vid: str) -> bool:
        """Its agent has not acknowledged the request for ``vid`` yet (it waits to be replayed)."""
        return any(isinstance(m, VerifyFetch) and m.verify_id == vid
                   for m in node.outbox.pending())

    def _left(self, vid: str) -> bool:
        fetch = self._fetches.get(vid)
        return fetch is not None and fetch.left

    def _owner(self, node_id: str) -> Optional[str]:
        node = self.core.registry.get(node_id)
        return (node.user_id if node and node.user_id else None) or self.core.credits.owner_of(node_id)

    def _verifiers(self, target_node_id: str) -> list:
        """Idle nodes that may replay ``target_node_id``'s step, best first. A node of the same
        account is a last resort on a LAN (it still catches a faulty Mac) and never used on a
        public pool, where it would let an account vouch for its own work."""
        core = self.core
        owner = self._owner(target_node_id)

        def same_account(n) -> bool:
            return owner is not None and self._owner(n.node_id) == owner

        idle = [n for n in core.registry.schedulable()
                if n.node_id != target_node_id and n.canary_passed]
        if core.cfg.public_pool:
            return [n for n in idle if not same_account(n)]
        return sorted(idle, key=same_account)

    def can_check(self, target_node_id: str) -> bool:
        """Is there a Mac in the pool that may replay this node's steps, now or once it is free
        (the rule of _verifiers, busy Macs included)? Not on a pool of one Mac, nor on a public
        pool whose other Macs all belong to the node's account. Where there is none, a node is
        paid on its word as it always was: nothing that needs a check applies to it."""
        core = self.core
        owner = self._owner(target_node_id)
        for n in core.registry.nodes.values():
            if n.node_id == target_node_id or not n.in_pool or not n.canary_passed:
                continue
            if core.cfg.public_pool and owner is not None and self._owner(n.node_id) == owner:
                continue
            return True
        return False

    # ------------------------------------------------------------ per step

    async def on_step(self, job: "JobRuntime", node_id: str, msg: StepMetrics,
                      billed: float = 0.0, last: bool = False) -> None:
        self._chain_check(job, node_id, msg)
        sampled = self.rng.random() < self.core.cfg.verify_rate
        if self._drawn(job, node_id, msg, billed, sampled, last) or sampled:
            await self.request_replay(job, node_id, msg.epoch, msg.stage_idx, msg.step)

    def _drawn(self, job: "JobRuntime", node_id: str, msg: StepMetrics, billed: float,
               sampled: bool, last: bool = False) -> bool:
        """Is this the step drawn to be checked in the node's epoch? Each step is sampled at
        ``verify_rate`` on its own, so a short epoch often had none and was paid on the node's
        word. Now, where its work can be checked, a node that bills a step in an epoch has one of
        its first billed steps drawn as it bills the first: if no other step of it has been
        sampled by then, that one is. Which one is a secret until its report has been read (the
        decision is made then, as the agent keeps a step's bundle only until its report is
        acknowledged), and it comes no later than the epoch's last step, its next checkpoint or
        the last step the job's budget is sure to pay for, whichever is first (see _window).
        ``last``: this step spent what was left of the budget, so the node bills no later step in
        the epoch; if none of its steps has been sampled, this one is (steps reported out of
        order can spend the budget sooner than _window reckons)."""
        rate = self.core.cfg.verify_rate
        if billed <= 0 or rate <= 0:
            return False
        epoch, draws = self._draws.get(job.id, (None, {}))
        if epoch != msg.epoch:
            draws = {}
            self._draws[job.id] = (msg.epoch, draws)
        left = draws.get(node_id)
        if left == 0 or sampled:
            draws[node_id] = 0
            return False
        if left is None:
            if not self.can_check(node_id):
                return False                    # sampled as it always was
            left = self.rng.randint(1, self._window(job, msg.stage_idx, msg.step))
        if last:
            left = 1
        draws[node_id] = left - 1
        return left == 1

    def _window(self, job: "JobRuntime", stage_idx: int, step: int) -> int:
        """How many billed steps, from ``step`` on, the one drawn to be checked is chosen among:
        no more than lie between two samples at ``verify_rate``, than the epoch has left, than
        come up to its next checkpoint, or than the job's budget is sure to pay for. The
        checkpoint, because a node that ends its own epoch is paid only up to the checkpoint
        (Recovery.abort_epoch): whatever it is paid has been sampled. The budget, because a job
        whose budget runs out is cancelled there, and its nodes are paid for what they billed:
        a step drawn after that would never come (_paid_for)."""
        cfg = self.core.cfg
        every = job.spec.checkpoint_every or cfg.checkpoint_every
        most = max(1, min(math.ceil(1 / cfg.verify_rate), job.spec.steps - step + 1,
                          every - (step - 1) % every))
        return self._paid_for(job, stage_idx, step, most)

    def _paid_for(self, job: "JobRuntime", stage_idx: int, step: int, most: int) -> int:
        """How many of a stage's steps from ``step`` on (``step`` itself, billed already, and at
        most ``most``) it reports before the job's budget can run out, its steps being reported
        in order: before its step ``s``, the other stages may bill theirs up to ``s`` and it its
        own before ``s``, each at what its rows cost (Coordinator._step_flops, the most a step is
        billed). Steps already billed are in the budget left."""
        core, cur = self.core, job.current
        acct = core.credits.job_account(job.id)
        if acct is None or cur is None:
            return most
        left = acct.reserved_flops - acct.spent_flops

        def cost(idx: int, s: int) -> float:
            return 0.0 if (idx, s) in cur.steps_seen else core._step_flops(job, cur, idx, s)

        others = [p.stage_idx for p in cur.plans if p.stage_idx != stage_idx]
        ahead, paid = sum(cost(idx, step) for idx in others), 1
        for s in range(step + 1, step + most):
            ahead += sum(cost(idx, s) for idx in others)
            if ahead >= left:
                break
            paid += 1
            ahead += cost(stage_idx, s)
        return paid

    def _chain_check(self, job: "JobRuntime", node_id: str, msg: StepMetrics) -> None:
        key = (msg.epoch, msg.step)
        per_stage = job.digests.setdefault(key, {})
        per_stage[msg.stage_idx] = (msg.in_digest, msg.out_digest, node_id)
        for a, b in ((msg.stage_idx - 1, msg.stage_idx), (msg.stage_idx, msg.stage_idx + 1)):
            if a in per_stage and b in per_stage and per_stage[a][1] != per_stage[b][0]:
                for idx in (a, b):
                    v = Verification(id=uuid.uuid4().hex, kind="chain", job_id=job.id,
                                     epoch=msg.epoch, step=msg.step, stage_idx=idx,
                                     target_node_id=per_stage[idx][2])
                    self._finish(v, "failed", f"stage {a} output != stage {b} input")
        # keep memory bounded
        for old in [k for k in job.digests if k[0] == msg.epoch and k[1] < msg.step - 50]:
            job.digests.pop(old, None)

    async def request_replay(self, job: "JobRuntime", node_id: str, epoch: int, stage_idx: int,
                             step: int) -> str:
        v = Verification(id=uuid.uuid4().hex, kind="replay", job_id=job.id, epoch=epoch, step=step,
                         stage_idx=stage_idx, target_node_id=node_id, status="fetching")
        self.core.db.add(v)
        node = self.core.registry.get(node_id)
        fetch = self._fetches[v.id] = _Fetch(node, left=node is None)
        # Saying how long we wait lets an agent that cannot reach us keep trying for all of it.
        # The wait starts when its agent has the request (_chase), so it is the whole of it.
        await self.core.send(node_id, VerifyFetch(verify_id=v.id, job_id=job.id, epoch=epoch,
                                                  stage_idx=stage_idx, step=step,
                                                  wait_s=self.core.cfg.verify_fetch_timeout_s))
        if node is not None and not node.reliable:
            fetch.since = now()      # no acknowledgements: sent is all we will know
        return v.id

    # ------------------------------------------------------------ bundle

    def store_bundle(self, vid: str, data: bytes) -> None:
        """Keep the bundle uploaded for ``vid`` (``KeyError`` if no check waits for one), whole or
        not at all. Failing to store it is the coordinator's own disk failing, not the node: it is
        logged and remembered with the request (``_Fetch.unstored``), so that nothing the node
        then reports about its upload counts as keeping the step back (on_bundle_ready, _chase),
        and ``BundleNotStored`` asks its agent to try again."""
        v = self._get(vid)
        if v is None or v.kind != "replay" or v.status != "fetching":
            raise KeyError(vid)
        fetch = self._fetches.get(vid)
        if fetch is None:            # as _chase would keep it
            fetch = self._fetches[vid] = _Fetch(self.core.registry.get(v.target_node_id),
                                                since=v.created_at)
        try:
            path = self.bundle_path(vid)
            tmp = path.with_name(f".{uuid.uuid4().hex}.{path.name}")
            try:
                tmp.write_bytes(data)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        except Exception as e:
            log.error("verification %s: could not store the bundle node %s sent", vid[:8],
                      v.target_node_id[:8], exc_info=e)
            fetch.unstored = str(e) or type(e).__name__
            raise BundleNotStored(f"could not store the bundle of verification {vid}") from e
        fetch.unstored = None

    async def on_bundle_ready(self, node_id: str, msg: VerifyBundleReady) -> None:
        v = self._get(msg.verify_id)
        if v is None or v.status != "fetching" or v.target_node_id != node_id:
            return
        if msg.error_kind == "unreachable":
            # The node has the bundle, but its upload could not reach us, retries included. No
            # refusal, and no excuse either: the step stays asked for, so the bundle can still
            # come, and if it has not by ``verify_fetch_timeout_s`` it costs what a step not
            # handed over costs (``_expire``).
            log.warning("verification %s: node %s could not upload its bundle yet: %s",
                        v.id[:8], node_id[:8], msg.error)
            return
        fetch = self._fetches.get(v.id)
        if fetch is not None and fetch.unstored:
            # It sent the bundle and we could not store it (store_bundle), so what it reports
            # now is no refusal (an older agent reports our 503 as a plain error). The step stays
            # asked for in case a retry gets through; if none does, nobody is blamed (_chase).
            log.warning("verification %s: node %s reports %r after its bundle could not be "
                        "stored; still waiting for it", v.id[:8], node_id[:8], msg.error)
            return
        if msg.error or not self.bundle_path(v.id).exists():
            # Whatever reason it gives: an agent keeps a step's bundle until it is handed over,
            # and one it lost before we read the step's report it takes back with the report.
            # Asked again after leaving, it costs what leaving costs, and is on record as that
            # (a later epoch does not count it against the node, see _strikes).
            left, detail = self._left(v.id), msg.error or "bundle missing"
            await self._not_delivered(v, f"{LEFT_DETAIL} ({detail})" if left else detail,
                                      strike=not left)
            return
        record = self.core.ledger.find_step(v.job_id, v.epoch, v.stage_idx, v.step)
        matches = record is not None and await self.core.off_loop(
            _bundle_matches, self.bundle_path(v.id), record.in_digest, record.out_digest)
        v = self._get(msg.verify_id)  # re-read: it may have moved on while we hashed
        if v is None or v.status != "fetching":
            return
        if not matches:
            amount = self._finish(v, "failed", "uploaded bundle does not match digests committed "
                                               "at step time", take="all")
            await self._caught(v, "uploaded a bundle that is not what it committed to", amount)
            return
        v.status = "queued"
        self.core.db.save(v)

    # ------------------------------------------------------------ dispatch

    async def tick(self) -> None:
        await self._expire()
        await self._dispatch_replays()
        await self._dispatch_canaries()
        self.settle_holds()

    async def _dispatch_replays(self) -> None:
        core = self.core
        with core.db.session() as s:
            queued = list(s.exec(select(Verification).where(
                Verification.kind == "replay", Verification.status == "queued",
            ).order_by(Verification.created_at)).all())
        for v in queued:
            idle = self._verifiers(v.target_node_id)
            if not idle:
                continue
            verifier = idle[0]
            job = core.jobs.get(v.job_id)
            with core.db.session() as s:
                run = s.exec(select(StageRun).where(
                    StageRun.job_id == v.job_id, StageRun.epoch == v.epoch,
                    StageRun.stage_idx == v.stage_idx)).first()
            if job is None or run is None:
                self._no_verdict(v, "job or stage metadata missing")
                continue
            if job.profile is None:
                # A restart forgets every job's model shape (and the scheduler reads it only for
                # the job it is about to start). Read it again; the replay stays queued meanwhile.
                read = core.scheduler.read_profile(job)
                if not read.done():
                    continue
                self._no_verdict(v, f"could not read model {job.spec.model!r}: {read.result()}")
                continue
            verifier.verifying = v.id
            v.status, v.verifier_node_id = "running", verifier.node_id
            core.db.save(v)
            spec = job.spec
            await core.send(verifier.node_id, VerifyRequest(
                verify_id=v.id, kind="replay", model=spec.model, layer_start=run.layer_start,
                layer_end=run.layer_end, num_layers=job.profile.num_layers,
                lora_rank=spec.lora_rank, lora_scale=spec.lora_scale, lora_targets=spec.lora_targets,
                bundle_url=f"/verify/{v.id}/bundle",
            ))

    async def _dispatch_canaries(self) -> None:
        core = self.core
        for node in list(core.registry.nodes.values()):
            due = node.canary_passed is None or (
                node.canary_passed and time.monotonic() - node.last_canary > core.cfg.canary_interval_s)
            if not due or node.draining or node.assignment or node.releasing or node.verifying:
                continue
            seed, size = self.rng.randrange(2**31), core.cfg.canary_size
            v = Verification(id=uuid.uuid4().hex, kind="canary", target_node_id=node.node_id,
                             verifier_node_id=node.node_id, status="running")
            core.db.add(v)
            self._canary_expected[v.id] = (seed, size)
            node.verifying = v.id
            node.last_canary = time.monotonic()
            await core.send(node.node_id, VerifyRequest(verify_id=v.id, kind="canary",
                                                        seed=seed, size=size))

    # ------------------------------------------------------------ results

    def store_result(self, vid: str, data: bytes) -> None:
        v = self._get(vid)
        if v is None or v.kind != "replay" or v.status != "running":
            raise KeyError(vid)
        self.result_path(vid).write_bytes(data)

    async def on_result(self, node_id: str, msg: VerifyResult) -> None:
        core = self.core
        node = core.registry.get(node_id)
        if node is not None and node.verifying == msg.verify_id:
            node.verifying = None
        v = self._get(msg.verify_id)
        if v is None or v.status != "running" or v.verifier_node_id != node_id:
            return
        if msg.kind == "canary":
            seed, size = self._canary_expected.pop(v.id)
            if msg.error:
                passed, worst, detail = False, None, msg.error
            else:
                passed, worst = compare_stats(msg.stats, expected_stats(seed, size),
                                              core.cfg.canary_rel_tolerance)
                detail = None
            self._finish(v, "passed" if passed else "failed", detail, worst)
            if node is not None:
                node.canary_passed = passed
            row = core.db.get(Node, v.target_node_id)
            if row is not None:
                row.canary_passed = passed
                core.db.save(row)
            return

        if msg.error or not self.result_path(v.id).exists():
            self._no_verdict(v, msg.error or "replay output missing")
            return
        err, (batch, seq) = await core.off_loop(_replay_error, self.bundle_path(v.id),
                                                self.result_path(v.id))
        v = self._get(msg.verify_id)  # re-read: it may have moved on while we compared
        if v is None or v.status != "running" or v.verifier_node_id != node_id:
            return
        job = core.jobs.get(v.job_id)
        run = None
        if job is not None and job.profile is not None:
            with core.db.session() as s:
                run = s.exec(select(StageRun).where(
                    StageRun.job_id == v.job_id, StageRun.epoch == v.epoch,
                    StageRun.stage_idx == v.stage_idx)).first()
        detail = None if err <= core.cfg.verify_rel_tolerance else "replay mismatch"
        overbilled = False
        if detail is None and run is not None:
            # The output is right; so must the bill be. The bundle shows how long the step's
            # rows really were, and the job fixes how many there are.
            record = core.ledger.find_step(v.job_id, v.epoch, v.stage_idx, v.step)
            cost = stage_step_flops(job.profile, run.layer_start, run.layer_end,
                                    job.spec.batch_size * seq, seq,
                                    run.layer_end == job.profile.num_layers)
            if record is not None and record.billed_flops > cost * (1 + COST_SLACK):
                overbilled = True
                detail = (f"billed {record.billed_flops:.3e} FLOPs for a step that cost "
                          f"{cost:.3e}")
        amount = self._finish(v, "failed" if detail else "passed", detail, err,
                              take="all" if detail else None, distrust=not overbilled)
        if detail:
            # A step billed above its cost was still computed right: nothing to redo.
            await self._caught(v, detail, amount, distrust=not overbilled)
        if run is not None:
            flops = replay_flops(job.profile, run.layer_start, run.layer_end, batch * seq,
                                 seq, run.layer_end == job.profile.num_layers)
            core.ledger.record_verify(node_id, v.job_id, UsageSample(
                flops=flops, tokens=batch * seq, peak_mem_bytes=0,
                resident_mem_bytes=0, mem_byte_seconds=0.0,
                wall_s=msg.stats.get("wall_s", 0.0), busy_s=msg.stats.get("busy_s", 0.0)))

    async def on_node_lost(self, node_id: str) -> None:
        core = self.core
        with core.db.session() as s:
            open_vs = list(s.exec(select(Verification).where(
                Verification.status.in_(["fetching", "running"]))).all())
        for v in open_vs:
            if v.status == "fetching" and v.target_node_id == node_id:
                # Not refused yet: its agent keeps the bundle, and a node back a little late is
                # asked again (_chase). If the bundle does not come, what it is held for is not
                # paid; leaving is not counted towards being caught.
                fetch = self._fetches.setdefault(v.id, _Fetch(None, since=v.created_at))
                fetch.node, fetch.left = None, True
            elif v.status == "running" and v.verifier_node_id == node_id:
                if v.kind == "canary":
                    self._finish(v, "error", "node left during canary")
                else:  # hand it to another verifier
                    v.status, v.verifier_node_id = "queued", None
                    core.db.save(v)


# ------------------------------------------------------------ off-loop checks


def _bundle_matches(path: Path, in_digest: str, out_digest: str) -> bool:
    tensors = mx.load(str(path))
    return digest(tensors["x_in"]) == in_digest and digest(tensors["out"]) == out_digest


def _replay_error(bundle_path: Path, result_path: Path) -> tuple[float, tuple[int, int]]:
    """Relative error of the replayed output against the claimed one, and the (batch,
    seq) shape of the replayed input."""
    claimed = mx.load(str(bundle_path))
    replay = mx.load(str(result_path))["out"]
    err = relative_error(np.asarray(claimed["out"].astype(mx.float32)),
                         np.asarray(replay.astype(mx.float32)))
    x = claimed["x_in"]
    return err, (int(x.shape[0]), int(x.shape[1]))
