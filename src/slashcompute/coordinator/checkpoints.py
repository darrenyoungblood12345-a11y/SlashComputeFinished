"""Checkpoint storage. Stages upload per-stage files; once every stage of an
epoch has uploaded a step, they are merged into one file keyed per layer, so
a resumed job can be re-partitioned freely.

Files appear atomically (written to a temp name, then renamed), so a stage
downloading a resume checkpoint never reads half of one. Callers serialize
uploads per job and never re-merge a step they have already recorded.

Each upload is read as it is stored (check_part): a file that cannot be read is
its own stage's fault, so the merge never fails on one, and whatever does go
wrong when storing or merging is this coordinator's own (its disk, say)."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Callable, Optional

import mlx.core as mx

from slashcompute.jobs import LoraFinetuneSpec
from slashcompute.pipeline.stage import merge_checkpoints

log = logging.getLogger(__name__)

_ADAPTER_KEY = re.compile(r"^adapter/layers\.L(\d+)\.(.+)$")
_MERGED_NAME = re.compile(r"^step_(\d+)\.safetensors$")


class BadCheckpoint(ValueError):
    """An upload that is not a checkpoint file: the fault of the stage that sent it."""


class CheckpointNotStored(RuntimeError):
    """The coordinator could not store or record a checkpoint it was sent: nobody else's fault."""


def check_part(data: bytes) -> None:
    """Read a stage's upload as the merge will, from memory: what fails here is the file
    itself, never this coordinator's disk. A broken part found only by the merge would fail
    the upload of whichever stage happened to send the last part."""
    try:
        mx.eval(list(mx.load(io.BytesIO(data), format="safetensors").values()))
    except (RuntimeError, ValueError) as e:
        raise BadCheckpoint(f"not a checkpoint file: {e}") from e


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    # The temp name keeps the extension: mx.save_safetensors appends one otherwise.
    tmp = path.with_name(f".{uuid.uuid4().hex}.{path.name}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class CheckpointStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def job_dir(self, job_id: str) -> Path:
        d = self.root / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage_path(self, job_id: str, epoch: int, step: int, stage_idx: int) -> Path:
        d = self.job_dir(job_id) / "ckpt" / f"epoch{epoch}" / f"step{step:06d}"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"stage{stage_idx}.safetensors"

    def merged_path(self, job_id: str, step: int) -> Path:
        return self.job_dir(job_id) / "ckpt" / f"step_{step:06d}.safetensors"

    def merged_steps(self, job_id: str) -> list[int]:
        """The steps that have a merged checkpoint file on disk."""
        return [int(m.group(1)) for p in (self.job_dir(job_id) / "ckpt").glob("step_*")
                if (m := _MERGED_NAME.match(p.name))]

    def store_stage(self, job_id: str, epoch: int, step: int, stage_idx: int, data: bytes,
                    num_stages: int, merge: bool = True) -> Optional[Path]:
        """Save one stage's upload. Returns the merged path once the step is
        complete for this epoch (and ``merge`` is set), else None. BadCheckpoint
        if the upload is not a file the merge can read; it is not stored."""
        check_part(data)
        _write_atomic(self.stage_path(job_id, epoch, step, stage_idx), lambda tmp: tmp.write_bytes(data))
        if not merge:
            return None
        parts = [self.stage_path(job_id, epoch, step, i) for i in range(num_stages)]
        if not all(p.exists() and p.stat().st_size > 0 for p in parts):
            return None
        out = self.merged_path(job_id, step)
        _write_atomic(out, lambda tmp: merge_checkpoints(parts, tmp))
        log.info("checkpoint complete job=%s step=%d", job_id, step)
        return out

    def export_adapter(self, job_id: str, step: int, spec: LoraFinetuneSpec, num_layers: int) -> Path:
        """Write an mlx-lm compatible adapter directory (usable with
        ``mlx_lm.generate --adapter-path``)."""
        tensors = mx.load(str(self.merged_path(job_id, step)))
        out = {}
        for k, v in tensors.items():
            m = _ADAPTER_KEY.match(k)
            if m:
                out[f"model.layers.{m.group(1)}.{m.group(2)}"] = v
        d = self.job_dir(job_id) / "adapter"
        d.mkdir(exist_ok=True)
        mx.save_safetensors(str(d / "adapters.safetensors"), out)
        (d / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora",
            "model": spec.model,
            "num_layers": num_layers,
            "lora_parameters": {"rank": spec.lora_rank, "scale": spec.lora_scale,
                                "dropout": 0.0, "keys": spec.lora_targets},
        }, indent=2))
        return d
