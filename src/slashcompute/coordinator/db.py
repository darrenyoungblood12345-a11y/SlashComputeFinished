"""Persistent coordinator state (SQLite via SQLModel)."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Optional

from sqlalchemy import UniqueConstraint, event
from sqlmodel import Field, Session, SQLModel, create_engine

from slashcompute.common.config import google_client_id

log = logging.getLogger(__name__)


def now() -> float:
    return time.time()


class Node(SQLModel, table=True):
    __tablename__ = "nodes"
    id: str = Field(primary_key=True)
    name: str
    chip: str
    memory_contrib_bytes: int
    matmul_tflops: float
    mem_bandwidth_gbps: float
    first_seen: float = Field(default_factory=now)
    last_seen: float = Field(default_factory=now)
    online: bool = True
    canary_passed: Optional[bool] = None


class Job(SQLModel, table=True):
    __tablename__ = "jobs"
    id: str = Field(primary_key=True)
    kind: str
    spec_json: str
    status: str = "queued"  # queued|starting|running|recovering|completed|failed|cancelled
    submitted_at: float = Field(default_factory=now)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    epoch: int = 0
    recoveries: int = 0
    last_checkpoint_step: int = 0
    progress_step: int = 0
    last_loss: Optional[float] = None
    error: Optional[str] = None


class StageRun(SQLModel, table=True):
    __tablename__ = "stage_runs"
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True)
    epoch: int
    stage_idx: int
    node_id: str = Field(index=True)
    layer_start: int
    layer_end: int
    started_at: float = Field(default_factory=now)
    ended_at: Optional[float] = None
    end_reason: Optional[str] = None


class UsageRecord(SQLModel, table=True):
    __tablename__ = "usage_records"
    id: Optional[int] = Field(default=None, primary_key=True)
    kind: str = "train"  # train | verify
    job_id: Optional[str] = Field(default=None, index=True)
    epoch: Optional[int] = None
    stage_idx: Optional[int] = None
    node_id: str = Field(index=True)
    step: Optional[int] = None
    flops: float
    # What the job was really charged for this step: the node's own figure, capped by what the
    # coordinator knows the step can cost and by what the budget still held.
    billed_flops: float = 0.0
    tokens: int = 0
    peak_mem_bytes: int = 0
    resident_mem_bytes: int = 0
    mem_byte_seconds: float = 0.0
    wall_s: float = 0.0
    busy_s: float = 0.0
    loss: Optional[float] = None
    in_digest: Optional[str] = None
    out_digest: Optional[str] = None
    disputed: bool = False
    created_at: float = Field(default_factory=now)


class Verification(SQLModel, table=True):
    __tablename__ = "verifications"
    id: str = Field(primary_key=True)
    kind: str  # replay | canary | chain
    job_id: Optional[str] = Field(default=None, index=True)
    epoch: Optional[int] = None
    step: Optional[int] = None
    stage_idx: Optional[int] = None
    target_node_id: str
    verifier_node_id: Optional[str] = None
    # fetching -> queued -> running -> passed|failed ; or error (nobody's fault, no penalty),
    # or refused (the target kept back a sampled step while its stage was still running)
    status: str = "fetching"
    rel_error: Optional[float] = None
    detail: Optional[str] = None
    created_at: float = Field(default_factory=now)
    finished_at: Optional[float] = None


class Checkpoint(SQLModel, table=True):
    __tablename__ = "checkpoints"
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True)
    step: int
    path: str
    created_at: float = Field(default_factory=now)
    # What it is built on, so that a rejected step takes back only the checkpoints resting on
    # it: the epoch whose stages uploaded it, and the checkpoint that epoch resumed from (its id,
    # None from step 0 or when that step had no record, and its step). All three are None on
    # checkpoints recorded before this was kept.
    epoch: Optional[int] = None
    parent_id: Optional[int] = None
    parent_step: Optional[int] = None


class Rewind(SQLModel, table=True):
    """A job that must go back before a step a check rejected (Coordinator.distrust_from),
    written with the verdict that rejected it and removed once that has been applied. One still
    here was cut short by a stop, and is applied again before any epoch of the job starts."""

    __tablename__ = "rewinds"
    verify_id: str = Field(primary_key=True)    # the verdict
    job_id: str = Field(index=True)
    epoch: int
    step: int
    reason: str
    created_at: float = Field(default_factory=now)


class User(SQLModel, table=True):
    __tablename__ = "users"
    id: str = Field(primary_key=True)
    email: str = Field(index=True, unique=True)
    # Unused: accounts are Google accounts (google_sub). The column stays because databases
    # from before that have it as NOT NULL.
    password_hash: str = ""
    name: str
    admin: bool = False
    banned: bool = False
    flagged: bool = False
    # Unused: earnings are no longer split with a community pot. The column stays because
    # databases from before that have it as NOT NULL.
    grant_split: int = 0
    google_sub: Optional[str] = Field(default=None, index=True)
    bio: Optional[str] = None
    accepted_terms_at: Optional[float] = None
    created_at: float = Field(default_factory=now)


class SessionRow(SQLModel, table=True):
    __tablename__ = "sessions"
    token_hash: str = Field(primary_key=True)
    user_id: str = Field(index=True)
    created_at: float = Field(default_factory=now)
    expires_at: float


class CreditTxn(SQLModel, table=True):
    __tablename__ = "credit_txns"
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: str = Field(index=True)
    kind: str
    amount: float
    job_id: Optional[str] = Field(default=None, index=True)
    node_id: Optional[str] = None
    note: Optional[str] = None
    created_at: float = Field(default_factory=now)


class NodeOwner(SQLModel, table=True):
    __tablename__ = "node_owners"
    node_id: str = Field(primary_key=True)
    user_id: str = Field(index=True)


class JobAccount(SQLModel, table=True):
    __tablename__ = "job_accounts"
    job_id: str = Field(primary_key=True)
    user_id: str = Field(index=True)
    reserved_flops: float = 0.0
    spent_flops: float = 0.0


class EarningHold(SQLModel, table=True):
    """What one node has been charged to a job in one epoch, kept back until the epoch's sampled
    checks are in. Not a balance: it becomes one when released, or goes back to the job when
    forfeited. Its totals are the sums of its steps (HeldStep)."""

    __tablename__ = "earning_holds"
    __table_args__ = (UniqueConstraint("job_id", "epoch", "node_id"),)
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True)
    epoch: int
    node_id: str
    # Who is paid, fixed when the first step is held: a node can change hands later.
    owner_id: Optional[str] = Field(default=None, index=True)
    flops: float = 0.0             # its steps not forfeited: held, or paid once released
    forfeited_flops: float = 0.0   # its steps returned to the job
    status: str = Field(default="held", index=True)  # held | released | forfeited
    created_at: float = Field(default_factory=now)
    resolved_at: Optional[float] = None


class HeldStep(SQLModel, table=True):
    """One training step of an EarningHold: what the job was charged for it, and whether that is
    still held, paid or returned. A check acts on the steps it is about, so each step is paid or
    returned once, whatever order the epoch's checks end in."""

    __tablename__ = "held_steps"
    __table_args__ = (UniqueConstraint("hold_id", "stage_idx", "step"),)
    id: Optional[int] = Field(default=None, primary_key=True)
    hold_id: int = Field(index=True)
    # None only on a hold from before steps were kept whose steps did not add up to its totals
    # (Database._split_open_holds): no check of a single step can reach that amount.
    stage_idx: Optional[int] = None
    step: Optional[int] = None
    flops: float = 0.0
    status: str = "held"  # held | released | forfeited
    created_at: float = Field(default_factory=now)
    resolved_at: Optional[float] = None


class UserFlag(SQLModel, table=True):
    __tablename__ = "user_flags"
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: str = Field(index=True)
    admin_id: str
    reason: str
    created_at: float = Field(default_factory=now)


def _sqlite_pragmas(dbapi_conn, _record) -> None:
    # WAL: readers (HTTP handlers on the threadpool) no longer block the event loop's writes
    # for up to the busy timeout, which stalled every heartbeat and socket behind them.
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA busy_timeout=5000")
    cur.close()


class Database:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
        event.listen(self.engine, "connect", _sqlite_pragmas)
        SQLModel.metadata.create_all(self.engine)
        self._migrate()

    def _migrate(self) -> None:
        with self.engine.connect() as conn:
            user_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(users)").fetchall()}
            if "google_sub" not in user_cols:
                conn.exec_driver_sql("ALTER TABLE users ADD COLUMN google_sub VARCHAR")
            if "bio" not in user_cols:
                conn.exec_driver_sql("ALTER TABLE users ADD COLUMN bio VARCHAR")
            self._retire_passwords(conn)
            usage_cols = {row[1] for row in
                          conn.exec_driver_sql("PRAGMA table_info(usage_records)").fetchall()}
            if "billed_flops" not in usage_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE usage_records ADD COLUMN billed_flops FLOAT NOT NULL DEFAULT 0")
            # At most one welcome credit per user, even under concurrent sign-ins.
            conn.exec_driver_sql(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_credit_txns_welcome "
                "ON credit_txns (user_id) WHERE kind = 'welcome'"
            )
            # replay-refunds-already-forfeited-step-e8c2: an open hold from before held_steps
            # is one total; give it its steps.
            self._split_open_holds(conn)
            # late-replay-drops-independent-checkpoints-3f90: what each checkpoint is built on.
            # Older rows keep NULL there and are distrusted from a rejected step on, as before.
            ckpt_cols = {row[1] for row in
                         conn.exec_driver_sql("PRAGMA table_info(checkpoints)").fetchall()}
            for col in ("epoch", "parent_id", "parent_step"):
                if col not in ckpt_cols:
                    conn.exec_driver_sql(f"ALTER TABLE checkpoints ADD COLUMN {col} INTEGER")
            conn.commit()

    @staticmethod
    def _retire_passwords(conn) -> None:
        """Accounts used to be opened with an email and a password nobody verified. Whoever holds
        a session issued that way may not own the address, so once Google can vouch for who does,
        those sessions end and the stored passwords become inert. The account, its credits and
        its nodes stay, and go to whoever Google says holds the email at their next sign-in.

        Only once Google sign-in is set up: it is the one way back in. A pool upgraded before
        that would lose every member and its admin with nothing to sign in through, so until
        then its members stay signed in as they were. What is retired is kept aside
        (``retired_passwords``, ``retired_sessions``), so the cutover can be undone by hand."""
        legacy = "password_hash != '' AND password_hash NOT LIKE 'google$%'"
        count = conn.exec_driver_sql(f"SELECT COUNT(*) FROM users WHERE {legacy}").scalar() or 0
        if not count:
            return
        if not google_client_id():
            log.warning(
                "%d account(s) from before Google sign-in keep their sessions: this pool has no "
                "Google client ID, so nobody could sign back in. Set SLASHCOMPUTE_GOOGLE_CLIENT_ID "
                "to finish the move (their sessions end then, and each account goes to whoever "
                "Google says holds its email).", count)
            return
        conn.exec_driver_sql(
            "CREATE TABLE IF NOT EXISTS retired_passwords (user_id VARCHAR PRIMARY KEY, "
            "password_hash VARCHAR NOT NULL, retired_at FLOAT NOT NULL)")
        conn.exec_driver_sql(
            "CREATE TABLE IF NOT EXISTS retired_sessions (token_hash VARCHAR PRIMARY KEY, "
            "user_id VARCHAR NOT NULL, created_at FLOAT NOT NULL, expires_at FLOAT NOT NULL, "
            "retired_at FLOAT NOT NULL)")
        stamp = (now(),)
        conn.exec_driver_sql(
            "INSERT OR REPLACE INTO retired_passwords (user_id, password_hash, retired_at) "
            f"SELECT id, password_hash, ? FROM users WHERE {legacy}", stamp)
        conn.exec_driver_sql(
            "INSERT OR REPLACE INTO retired_sessions "
            "(token_hash, user_id, created_at, expires_at, retired_at) "
            "SELECT token_hash, user_id, created_at, expires_at, ? FROM sessions "
            f"WHERE user_id IN (SELECT id FROM users WHERE {legacy})", stamp)
        conn.exec_driver_sql(
            f"DELETE FROM sessions WHERE user_id IN (SELECT id FROM users WHERE {legacy})")
        conn.exec_driver_sql(f"UPDATE users SET password_hash = '' WHERE {legacy}")
        log.warning("retired the passwords and sessions of %d account(s) from before Google "
                    "sign-in; each is taken over by the first Google sign-in with its email",
                    count)

    @staticmethod
    def _split_open_holds(conn) -> None:
        """A hold used to be one total per job, epoch and node, so a check that ended late could
        take its step back out of steps earned since. Each hold still open from then gets its
        steps, rebuilt from what each was billed (``usage_records.billed_flops``) and the checks
        of the node's steps that ended, in the order it happened: a refusal returned every step
        held at that moment, a check without a verdict its own step, if still held.

        That is kept only where it adds up to both of the hold's totals. Where it does not (steps
        billed before ``billed_flops`` was kept, or a step already taken back twice), each total
        becomes one row with no step: settling, a refusal and a failed check act on it as they
        did, a check of one step finds nothing of it to take. So nothing is paid or returned
        twice and nothing is lost; the price is that a step from before the upgrade whose check
        then ends without a verdict is paid with the rest. Holds already settled are history and
        stay as they are."""
        holds = conn.exec_driver_sql(
            "SELECT id, job_id, epoch, node_id, flops, forfeited_flops FROM earning_holds h "
            "WHERE status = 'held' AND NOT EXISTS (SELECT 1 FROM held_steps WHERE hold_id = h.id)"
        ).fetchall()
        whole = 0
        for hold_id, job_id, epoch, node_id, held, forfeited in holds:
            steps = Database._rebuild_steps(conn, job_id, epoch, node_id, held, forfeited)
            if steps is None:
                whole += 1
                steps = [(None, None, flops, status) for flops, status in
                         ((held, "held"), (forfeited, "forfeited")) if flops > 0]
            stamp = now()
            for stage_idx, step, flops, status in steps:
                conn.exec_driver_sql(
                    "INSERT INTO held_steps (hold_id, stage_idx, step, flops, status, created_at, "
                    "resolved_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (hold_id, stage_idx, step, flops, status, stamp,
                     None if status == "held" else stamp))
        if len(holds) > whole:
            log.info("gave %d open earning hold(s) their steps", len(holds) - whole)
        if whole:
            log.warning("%d open earning hold(s) did not add up to the steps billed to them and "
                        "were kept whole: a check of one of their steps that ends without a "
                        "verdict takes nothing back", whole)

    @staticmethod
    def _rebuild_steps(conn, job_id: str, epoch: int, node_id: str, held: float,
                       forfeited: float) -> Optional[list[tuple]]:
        """An open hold's steps as (stage_idx, step, flops, status), replayed from when its steps
        were billed and its checks ended; None if that does not add up to its totals."""
        key = (job_id, epoch, node_id)
        billed = conn.exec_driver_sql(
            "SELECT created_at, stage_idx, step, billed_flops FROM usage_records WHERE kind = "
            "'train' AND job_id = ? AND epoch = ? AND node_id = ? AND billed_flops > 0", key
        ).fetchall()
        ended = conn.exec_driver_sql(
            "SELECT finished_at, stage_idx, step, status FROM verifications WHERE kind = 'replay' "
            "AND job_id = ? AND epoch = ? AND target_node_id = ? AND finished_at IS NOT NULL "
            "AND status IN ('refused', 'error')", key
        ).fetchall()
        if len({(stage_idx, step) for _, stage_idx, step, _ in billed}) != len(billed):
            return None
        # A step was billed and recorded in one go, as was a verdict with what it cost, so their
        # times give the order. A tie that guesses wrong does not add up below.
        events = sorted(
            [(at, 0, (stage_idx, step), flops) for at, stage_idx, step, flops in billed]
            + [(at, 1 if status == "refused" else 2, (stage_idx, step), 0.0)
               for at, stage_idx, step, status in ended],
            key=lambda e: e[:2])
        on_hold, taken = {}, {}
        for _, kind, which, flops in events:
            if kind == 0:
                on_hold[which] = flops
            elif kind == 1:                     # a refusal took everything held so far
                taken.update(on_hold)
                on_hold.clear()
            elif which in on_hold:              # no verdict: the sampled step was not paid
                taken[which] = on_hold.pop(which)
        if not (math.isclose(sum(on_hold.values()), held, rel_tol=1e-9, abs_tol=1e-6)
                and math.isclose(sum(taken.values()), forfeited, rel_tol=1e-9, abs_tol=1e-6)):
            return None
        return ([(*which, flops, "held") for which, flops in on_hold.items()]
                + [(*which, flops, "forfeited") for which, flops in taken.items()])

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def add(self, *rows) -> None:
        with self.session() as s:
            for r in rows:
                s.add(r)
            s.commit()

    def get(self, model, key):
        with self.session() as s:
            return s.get(model, key)

    def update(self, model, key, **fields):
        """Set these columns on the row as it is in the database now, and return it (None if it
        is gone). Unlike save(), it never writes back a copy read earlier, so it cannot undo a
        change another request made to the other columns in between."""
        with self.session() as s:
            row = s.get(model, key)
            if row is None:
                return None
            for name, value in fields.items():
                setattr(row, name, value)
            s.add(row)
            s.commit()
            return row

    def save(self, row) -> None:
        with self.session() as s:
            s.merge(row)
            s.commit()

    def save_all(self, *rows) -> None:
        """Insert or update every row in one transaction: all are written or none is."""
        with self.session() as s:
            for row in rows:
                s.merge(row)
            s.commit()
