"""Synchronous MLX compute for one pipeline stage.

Backward recomputes the stage forward (activation recomputation): only the
stage *input* is kept per microbatch, never the intermediate activations.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import struct
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from slashcompute.pipeline.lora import adapter_weights, filter_layers, load_adapter_weights
from slashcompute.pipeline.shard import ShardModule
from slashcompute.transport.serialization import dtype_name, to_numpy

log = logging.getLogger(__name__)

# The safetensors names of the dtypes a held step can have (by their MLX names). Not float64:
# MLX does not read it back, so such a step is not written, as it was not before.
_SAFETENSORS_DTYPES = {
    "bool": "BOOL", "uint8": "U8", "int8": "I8", "uint16": "U16", "int16": "I16",
    "uint32": "U32", "int32": "I32", "uint64": "U64", "int64": "I64",
    "float16": "F16", "bfloat16": "BF16", "float32": "F32",
}


def token_losses(logits: mx.array, targets: mx.array, mask: mx.array) -> mx.array:
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")
    return ce * mask


@dataclass
class RingEntry:
    """What a stage consumed and produced for microbatch 0 of a step, plus the
    adapters it used. Kept so a sampled step can be replayed elsewhere."""

    x_in: mx.array
    out: mx.array  # hidden states, or per-token losses on the last stage
    adapters: dict[str, mx.array]
    targets: Optional[mx.array] = None
    mask: Optional[mx.array] = None

    def bundle(self) -> dict[str, mx.array]:
        """The tensors of a verification bundle, by their names in the file."""
        tensors = {"x_in": self.x_in, "out": self.out}
        tensors |= {f"adapter/{k}": v for k, v in self.adapters.items()}
        if self.targets is not None:
            tensors |= {"targets": self.targets, "mask": self.mask}
        return tensors


# A ring entry held in host memory: bundle name -> (bytes as numpy, MLX dtype name).
HeldEntry = dict[str, tuple[np.ndarray, str]]


@dataclass(frozen=True)
class KeepLimits:
    """The most a stage keeps of the steps that have left its ring before the coordinator
    acknowledged their reports (see ``StageCompute.has_room``). No limit by default, as outside
    an agent; an agent takes them from its settings (``EngineConfig.verify_keep_*``)."""

    disk_bytes: float = math.inf      # their bundles on disk
    memory_bytes: float = math.inf    # those the disk would not take, held in memory
    free_disk_bytes: float = 0        # left free on that disk, for the stage's checkpoints


def _nbytes(held: HeldEntry) -> int:
    """The bytes of a held step's tensors (its bundle file adds a header of a few hundred)."""
    return sum(a.nbytes for a, _ in held.values())


def _free_bytes(folder: Path) -> float:
    """Free bytes on the disk ``folder`` is on (it may not exist yet); unknown counts as
    plenty: a write that fails is still held in memory, which has its own limit."""
    for p in (folder, *folder.parents):
        try:
            return shutil.disk_usage(p).free
        except OSError:
            continue
    return math.inf


def _to_host(a: mx.array) -> tuple[np.ndarray, str]:
    # A copy, not a view: a view would keep the Metal buffer alive. bfloat16 goes
    # through its uint16 bytes, so the bundle stays byte-identical to the digest.
    return np.array(to_numpy(a), copy=True), dtype_name(a)


def _write_bundle(path: Path, held: HeldEntry, step: int) -> None:
    """Write a held step as a bundle file, complete or not at all: the agent may be looking
    for it. The safetensors layout is written from the host copies with numpy alone, no MLX: a
    sandboxed worker saves a sampled step from its stdin thread while a compute call holds its
    event loop (``worker._serve_stdin``), and MLX must not be driven from two threads."""
    header: dict = {"__metadata__": {"step": str(step)}}
    arrays, offset = [], 0
    for name, (a, dtype) in held.items():   # tobytes() is in C order whatever the layout
        header[name] = {"dtype": _SAFETENSORS_DTYPES[dtype], "shape": list(a.shape),
                        "data_offsets": [offset, offset + a.nbytes]}
        arrays.append(a)
        offset += a.nbytes
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)          # the tensors start 8-byte aligned
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid.uuid4().hex}.{path.name}")
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head)
            for a in arrays:
                f.write(a.tobytes())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class StageCompute:
    def __init__(self, shard: ShardModule, learning_rate: float, ring_size: int = 8,
                 keep_path: Optional[Callable[[int], Path]] = None,
                 keep_limits: Optional[KeepLimits] = None) -> None:
        self.shard = shard
        self.optimizer = optim.Adam(learning_rate=learning_rate)
        self.optimizer.init(shard.trainable_parameters())
        self._grads = None
        self.ring: OrderedDict[int, HeldEntry] = OrderedDict()
        self.ring_size = ring_size
        # Where a step's bundle waits (by step) when it leaves the ring before the coordinator
        # has had its report. None: such steps are dropped, as a stage outside an agent does.
        self.keep_path = keep_path
        self.keep_limits = keep_limits or KeepLimits()
        self.settled = 0                # the coordinator has had every report up to this step
        self._kept: OrderedDict[int, Path] = OrderedDict()
        self._kept_nbytes: dict[int, int] = {}   # the bytes of each step in _kept
        # Steps that were to be kept on disk, but the disk would not take them: held here.
        self._unwritten: OrderedDict[int, HeldEntry] = OrderedDict()
        self._asked: set[int] = set()   # steps a bundle was asked for: their files stay
        self._newest = (0, 0)           # the last step remembered, and its bytes
        # The steps held (ring, _kept, _unwritten, _asked, settled) are also used from a
        # sandboxed worker's stdin thread (save_bundle, settle, keep_unsettled).
        self._lock = threading.Lock()
        # Called after settle, from whichever thread settled: a stage waiting for room (see
        # has_room) looks again. Set by the StageRunner that runs this stage.
        self.on_settle: Optional[Callable[[], None]] = None

    @property
    def is_first(self) -> bool:
        return self.shard.is_first

    @property
    def is_last(self) -> bool:
        return self.shard.is_last

    # ------------------------------------------------------------ compute

    def _apply(self, params, x):
        self.shard.update(params)
        return self.shard(x)

    def forward(self, x: mx.array) -> mx.array:
        h = self.shard(x)
        mx.eval(h)
        return h

    def backward(self, x: mx.array, grad_out: mx.array) -> Optional[mx.array]:
        """Accumulate param grads for one microbatch; return grad wrt ``x``
        (None on stage 0, whose input is token ids)."""
        params = self.shard.trainable_parameters()

        def surrogate(p, xin):
            return (self._apply(p, xin).astype(mx.float32) * grad_out.astype(mx.float32)).sum()

        if self.is_first:
            _, gp = mx.value_and_grad(surrogate, argnums=0)(params, x)
            gx = None
        else:
            _, (gp, gx) = mx.value_and_grad(surrogate, argnums=(0, 1))(params, x)
        self.shard.update(params)
        self._accumulate(gp)
        mx.eval(self._grads, *( [gx] if gx is not None else []))
        return gx

    def forward_backward_loss(self, x: mx.array, targets: mx.array, mask: mx.array,
                              ntoks_total: int) -> tuple[float, mx.array, Optional[mx.array]]:
        """Last stage: loss (normalised by tokens in the whole batch), param
        grads accumulated, and grad wrt ``x``. Returns (loss, per-token
        losses, grad_x)."""
        params = self.shard.trainable_parameters()
        denom = max(ntoks_total, 1)

        def loss_fn(p, xin):
            tl = token_losses(self._apply(p, xin), targets, mask)
            return tl.sum() / denom, tl

        if self.is_first:
            (loss, tl), gp = mx.value_and_grad(loss_fn, argnums=0)(params, x)
            gx = None
        else:
            (loss, tl), (gp, gx) = mx.value_and_grad(loss_fn, argnums=(0, 1))(params, x)
        self.shard.update(params)
        self._accumulate(gp)
        mx.eval(loss, tl, self._grads, *([gx] if gx is not None else []))
        return loss.item(), tl, gx

    def _accumulate(self, gp) -> None:
        self._grads = gp if self._grads is None else tree_map(mx.add, self._grads, gp)

    def apply_update(self) -> None:
        if self._grads is None:
            return
        self.optimizer.update(self.shard, self._grads)
        mx.eval(self.shard.trainable_parameters(), self.optimizer.state)
        self._grads = None

    def discard_grads(self) -> None:
        self._grads = None

    # ------------------------------------------------------------ verification ring

    def remember(self, step: int, entry: RingEntry) -> None:
        """Keep what a replay of ``step`` needs, copied to host memory. Holding the
        arrays themselves would pin ``ring_size`` steps of activations and adapter
        snapshots in GPU (unified) memory for the whole job.

        The ring holds the last ``ring_size`` steps. A step pushed out of it before the
        coordinator has had its report (``settle``) goes to disk instead of being dropped:
        the coordinator picks the steps it samples when their reports arrive, and reports
        wait while the agent is reconnecting. A step dropped in that time was one an honest
        node could not hand over, so none is. What bounds them is ``keep_limits``: the
        StageRunner holds its next step back while ``has_room`` says it would keep more, until
        acknowledgements free room; and the agent stops its stage once the coordinator would no
        longer pick its session up again. A step the disk will not take (full, or failing) is
        held in memory instead."""
        held = {k: _to_host(v) for k, v in entry.bundle().items()}
        with self._lock:
            self.ring[step] = held
            self._newest = (step, _nbytes(held))
            while len(self.ring) > self.ring_size:
                self._push_out(*self.ring.popitem(last=False))

    def _push_out(self, step: int, held: HeldEntry) -> None:
        """Keep a step that leaves memory on disk until it is settled (the lock is held)."""
        if step <= self.settled or self.keep_path is None:
            return
        path = self.keep_path(step)
        try:
            _write_bundle(path, held, step)
        except Exception:        # the stage goes on, and the step stays in memory
            log.exception("could not keep the bundle of step %d on disk; holding it in memory",
                          step)
            self._unwritten[step] = held
            return
        self._unwritten.pop(step, None)
        self._kept[step] = path
        self._kept_nbytes[step] = _nbytes(held)

    def _drop_kept(self, step: int) -> None:
        path = self._kept.pop(step)
        self._kept_nbytes.pop(step, None)
        if step not in self._asked:
            path.unlink(missing_ok=True)

    def kept_bytes(self) -> tuple[int, int]:
        """The bytes kept of the steps that left the ring unsettled: (on disk, in memory)."""
        with self._lock:
            return self._kept_size()

    def _kept_size(self) -> tuple[int, int]:
        return (sum(self._kept_nbytes.values()),
                sum(_nbytes(held) for held in self._unwritten.values()))

    def has_room(self) -> bool:
        """Whether the next step can be computed without keeping more than ``keep_limits``.
        Its ``remember`` pushes the oldest step out of the ring, and that step is kept if the
        coordinator has not acknowledged its report yet: on disk, or in memory if the write
        fails. So it needs room in both, and the disk must keep ``free_disk_bytes`` free after
        it. Nothing kept is ever let go to make room: only ``settle`` frees it. A step already
        acknowledged needs none, so a stage whose acknowledgements keep up never waits."""
        with self._lock:
            if self.keep_path is None:
                return True
            if self.ring_size > 0:
                if len(self.ring) < self.ring_size:
                    return True
                step, held = next(iter(self.ring.items()))
                if step <= self.settled:
                    return True
                need = _nbytes(held)
            else:
                # No ring: the next step goes out itself, before its report can be acknowledged,
                # so only what is kept already can be waited for (a step past the limits at most).
                if not self._kept and not self._unwritten:
                    return True
                step, need = self._newest[0] + 1, self._newest[1]
            disk, memory = self._kept_size()
            limits = self.keep_limits
            if disk + need > limits.disk_bytes or memory + need > limits.memory_bytes:
                return False
            return _free_bytes(self.keep_path(step).parent) - need >= limits.free_disk_bytes

    def keep_unsettled(self) -> None:
        """The stage is about to be stopped: put the steps in the ring whose reports the
        coordinator has not acknowledged on disk now, as release_ring would, in case the stage
        does not get that far. They stay in the ring as well. No MLX, like save_bundle."""
        with self._lock:
            for step, held in list(self.ring.items()):
                if step not in self._kept:
                    self._push_out(step, held)

    def settle(self, step: int) -> None:
        """The coordinator has had the report of every step up to ``step``: any of them it
        samples has been asked for by now, so the others need not be kept past the ring."""
        with self._lock:
            self.settled = max(self.settled, step)
            for old in [k for k in self._kept if k <= self.settled]:
                self._drop_kept(old)
            for old in [k for k in self._unwritten if k <= self.settled]:
                del self._unwritten[old]
        if self.on_settle is not None:
            self.on_settle()

    def release_ring(self) -> None:
        """The stage is over. Steps the coordinator has not had the report of may still be
        sampled: they go to disk, where the agent can hand them over (those the disk would not
        take before are tried again). The rest is dropped."""
        with self._lock:
            held = sorted({**self._unwritten, **self.ring}.items())
            self.ring.clear()
            for step, entry in held:
                if step not in self._kept:       # not already put there (keep_unsettled)
                    self._push_out(step, entry)
        mx.clear_cache()

    def current_adapters(self) -> dict[str, mx.array]:
        # mx arrays are immutable; the optimizer swaps in new arrays, so these
        # references keep the pre-update values alive.
        return adapter_weights(self.shard)

    def save_bundle(self, step: int, path: Path) -> bool:
        """Write what a replay of ``step`` needs to ``path``. False if the step is not held.
        Safe to call from another thread than the one computing (no MLX)."""
        with self._lock:
            held = self.ring.get(step)
            if held is None:
                held = self._unwritten.get(step)
            kept = self._kept.get(step) if held is None else None
            if held is None and (kept is None or not kept.is_file()):
                return False
            self._asked.add(step)     # from here on its file stays, settled or not
        if held is not None:
            _write_bundle(path, held, step)
        elif kept != path:
            shutil.copyfile(kept, path)
        return True

    # ------------------------------------------------------------ checkpoints

    def save_checkpoint(self, path: Path, step: int) -> None:
        tensors = {f"adapter/{k}": v for k, v in adapter_weights(self.shard).items()}
        for k, v in tree_flatten(self.optimizer.state):
            tensors[f"opt/{k}"] = v
        meta = {"step": str(step), "layer_start": str(self.shard.layer_start),
                "layer_end": str(self.shard.layer_end)}
        mx.save_safetensors(str(path), tensors, metadata=meta)

    def load_checkpoint(self, path: Path) -> int:
        tensors, meta = mx.load(str(path), return_metadata=True)
        adapters = {k.removeprefix("adapter/"): v for k, v in tensors.items() if k.startswith("adapter/")}
        load_adapter_weights(self.shard, adapters)
        opt = {k.removeprefix("opt/"): v for k, v in tensors.items() if k.startswith("opt/")}
        mine = filter_layers(opt, self.shard.layer_start, self.shard.layer_end)
        scalars = {k: v for k, v in opt.items() if "." not in k}
        self.optimizer.state = tree_unflatten(list((mine | scalars).items()))
        self.optimizer.init(self.shard.trainable_parameters())
        mx.eval(self.optimizer.state)
        return int(meta.get("step", 0))


def merge_checkpoints(paths: list[Path], out: Path) -> None:
    """Merge per-stage checkpoint files into one (keys are global per layer)."""
    merged: dict[str, mx.array] = {}
    meta: dict[str, str] = {}
    for p in paths:
        tensors, m = mx.load(str(p), return_metadata=True)
        for k, v in tensors.items():
            if k.startswith("opt/") and "." not in k.removeprefix("opt/") and k in merged:
                continue  # scalar optimizer state (step, lr) is identical across stages
            merged[k] = v
        meta["step"] = m.get("step", "0")
    mx.save_safetensors(str(out), merged, metadata=meta)
