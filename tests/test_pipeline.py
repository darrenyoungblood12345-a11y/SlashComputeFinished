import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.utils import load_model

from slashcompute.jobs import LoraFinetuneSpec
from slashcompute.pipeline.data import load_examples, make_batch
from slashcompute.pipeline.local import build_compute, run_local_pipeline
from slashcompute.pipeline.model_profile import profile_model
from slashcompute.pipeline.shard import load_shard
from slashcompute.pipeline.schedule import PipelineDesync, StageRunner
from slashcompute.pipeline.stage import RingEntry, merge_checkpoints, token_losses
from slashcompute.transport import Frame, Link, LinkServer, LinkTimeout, MemoryLink, connect, digest


def _spec(model, data, **kw):
    base = dict(model=str(model), dataset_path=str(data), steps=4, batch_size=4, microbatches=2,
                learning_rate=1e-2, lora_rank=4, max_seq_len=32, seed=7)
    return LoraFinetuneSpec(**(base | kw))


def _batch_loss(compute, batch) -> float:
    tl = token_losses(compute.forward(batch.inputs), batch.targets, batch.mask)
    return (tl.sum() / batch.ntoks).item()


def test_profile(tiny_model):
    p = profile_model(str(tiny_model))
    assert p.num_layers == 6 and p.tie_word_embeddings
    assert all(b > 0 for b in p.layer_bytes)
    assert p.total_weight_bytes == sum(p.layer_bytes) + p.embed_bytes + p.head_bytes


def test_shards_compose_to_full_model(tiny_model):
    full, _ = load_model(tiny_model)
    x = mx.array([[1, 2, 3, 4, 5, 6]])
    ref = full(x)
    a, _ = load_shard(tiny_model, 0, 2)
    b, _ = load_shard(tiny_model, 2, 5)
    c, _ = load_shard(tiny_model, 5, 6)
    assert a.embed_tokens is not None and c.embed_tokens is not None  # tied head
    assert b.embed_tokens is None and b.norm is None
    out = c(b(a(x)))
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_batches_deterministic(tiny_model, tiny_dataset):
    ex = load_examples(tiny_dataset, tiny_model, 32)
    b1, b2 = make_batch(ex, 3, 4, 0), make_batch(ex, 3, 4, 0)
    assert mx.array_equal(b1.inputs, b2.inputs).item()
    other = [make_batch(ex, s, 4, 0).inputs for s in range(4, 8)]
    assert any(o.shape != b1.inputs.shape or not mx.array_equal(o, b1.inputs).item() for o in other)
    assert b1.ntoks == int(b1.mask.sum().item()) > 0


def test_examples_with_completion_truncated_away_are_dropped(tiny_model, tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"tokens": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19], "loss_start": 15}\n'
                    '{"tokens": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19], "loss_start": 5}\n')
    ex = load_examples(path, tiny_model, 8)
    assert [e.loss_start for e in ex] == [5]
    assert make_batch(ex, 0, 1, 0).mask.tolist() == [[0, 0, 0, 0, 1, 1, 1, 1]]
    path.write_text('{"tokens": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19], "loss_start": 15}\n')
    with pytest.raises(ValueError, match="no usable examples"):
        load_examples(path, tiny_model, 8)


@pytest.mark.parametrize("bad", [256, 5000, -1, 1.5, None])
def test_token_ids_outside_vocab_rejected(tiny_model, tmp_path, bad):
    data = tmp_path / "bad.jsonl"
    data.write_text('{"tokens": [1, 2, 3, 4]}\n' + json.dumps({"tokens": [1, 2, bad, 7, 8]}) + "\n")
    with pytest.raises(ValueError, match=r"line 2: token id .* outside the model vocabulary \[0, 256\)"):
        load_examples(data, tiny_model, 32)
    data.write_text('{"tokens": [0, 1, 254, 255]}\n')
    assert load_examples(data, tiny_model, 32)[0].tokens == [0, 1, 254, 255]


async def test_pipeline_matches_single_stage_reference(tiny_model, tiny_dataset, tmp_path):
    spec = _spec(tiny_model, tiny_dataset)
    ref = await run_local_pipeline(spec, [0, 6], tmp_path / "ref")
    two = await run_local_pipeline(spec, [0, 3, 6], tmp_path / "two")
    three = await run_local_pipeline(spec, [0, 1, 4, 6], tmp_path / "three")

    ref_losses = [s.loss for s in ref[0]]
    assert len(ref_losses) == 4
    # It learns: each step draws its own batch, so compare the loss on one
    # fixed batch (step 1's) before training and with the final adapters.
    batch = make_batch(load_examples(tiny_dataset, tiny_model, spec.max_seq_len), 1,
                       spec.batch_size, spec.seed)
    compute = build_compute(spec, 0, 6, 6)
    before = _batch_loss(compute, batch)
    compute.load_checkpoint(tmp_path / "ref/stage0/step_000004.safetensors")
    assert before == pytest.approx(ref_losses[0], rel=1e-4)
    assert _batch_loss(compute, batch) < before
    for got in (two, three):
        last = max(got)
        losses = [s.loss for s in got[last]]
        assert losses == pytest.approx(ref_losses, rel=1e-4, abs=1e-5)
        # chain check: each stage's output digest is the next stage's input digest
        for i in range(last):
            for a, b in zip(got[i], got[i + 1]):
                assert a.out_digest == b.in_digest


async def test_resume_from_merged_checkpoint_with_new_partition(tiny_model, tiny_dataset, tmp_path):
    spec = _spec(tiny_model, tiny_dataset, steps=4)
    full = await run_local_pipeline(spec, [0, 3, 6], tmp_path / "full", checkpoint_every=2)

    # Checkpoint at step 2 from a 2-stage run, merged, then resumed on 3 stages.
    merged = tmp_path / "merged.safetensors"
    merge_checkpoints([tmp_path / "full/stage0/step_000002.safetensors",
                       tmp_path / "full/stage1/step_000002.safetensors"], merged)
    resumed = await run_local_pipeline(spec, [0, 2, 4, 6], tmp_path / "resumed",
                                       start_step=2, resume_from=merged, checkpoint_every=2)
    assert [s.step for s in resumed[2]] == [3, 4]
    assert [s.loss for s in resumed[2]] == pytest.approx([s.loss for s in full[1][2:]], rel=1e-4)


def test_checkpoint_missing_layers_rejected(tiny_model, tiny_dataset, tmp_path):
    spec = _spec(tiny_model, tiny_dataset)
    a = build_compute(spec, 0, 3, 6)
    a.save_checkpoint(tmp_path / "a.safetensors", 1)
    b = build_compute(spec, 2, 6, 6)
    with pytest.raises(ValueError):
        b.load_checkpoint(tmp_path / "a.safetensors")


async def test_stage_gives_up_on_a_silent_upstream():
    # Before peer timeouts a stage whose neighbour went quiet waited forever.
    prev, _upstream = MemoryLink.pair()
    runner = StageRunner(
        compute=SimpleNamespace(is_first=False, is_last=True), total_steps=1, microbatches=1,
        microbatch_size=1, checkpoint_every=1, checkpoint_dir=Path("."), prev=prev,
        peer_timeout=0.05,
    )
    with pytest.raises(LinkTimeout):
        await asyncio.wait_for(runner.run(), 5)


class _Replaying(Link):
    """Delivers every frame twice and re-sends the previous step's frames, like a
    peer retransmitting after a reconnect."""

    def __init__(self, inner: MemoryLink) -> None:
        super().__init__()
        self.inner, self.sent = inner, []

    async def send(self, frame):
        stale = [f for f in self.sent if f.meta.get("step", 0) < frame.meta.get("step", 0)]
        await self.inner.send(frame)
        await self.inner.send(frame)
        if stale and frame.kind in ("fwd", "bwd"):
            await self.inner.send(stale[-1])
        self.sent.append(frame)

    async def recv(self, timeout=None):
        return await self.inner.recv(timeout)

    async def close(self):
        await self.inner.close()


def _losses(stats):
    return [s.loss for s in stats[max(stats)]]


async def test_repeated_and_stale_frames_are_dropped_not_fatal(tiny_model, tiny_dataset, tmp_path):
    spec = _spec(tiny_model, tiny_dataset)
    clean = await run_local_pipeline(spec, [0, 3, 6], tmp_path / "clean")
    links = []
    for _ in range(2):
        a, b = MemoryLink.pair()
        links.append((_Replaying(a), _Replaying(b)))
    noisy = await run_local_pipeline(spec, [0, 2, 4, 6], tmp_path / "noisy", links=links)
    ref = await run_local_pipeline(spec, [0, 2, 4, 6], tmp_path / "ref")
    # Same numbers as without the noise: no microbatch's gradients were applied twice.
    assert _losses(noisy) == pytest.approx(_losses(ref), rel=1e-6)
    assert len(_losses(clean)) == len(_losses(noisy)) == spec.steps


async def test_frame_from_an_unknown_step_is_a_desync():
    prev, upstream = MemoryLink.pair()
    runner = StageRunner(
        compute=SimpleNamespace(is_first=False, is_last=True), total_steps=4, microbatches=1,
        microbatch_size=1, checkpoint_every=1, checkpoint_dir=Path("."), prev=prev,
        peer_timeout=5,
    )
    await upstream.send(Frame("fwd", {"step": 3, "mb": 0}))  # expected step 1
    with pytest.raises(PipelineDesync, match="expected fwd@1"):
        await runner.run()


async def test_training_survives_cut_peer_connections(tiny_model, tiny_dataset, tmp_path):
    spec = _spec(tiny_model, tiny_dataset)
    ref = await run_local_pipeline(spec, [0, 3, 6], tmp_path / "ref")

    hello = {"job_id": "j", "epoch": 1}
    server = await LinkServer("127.0.0.1", 0, hello, resume_window=30).start()
    up = await connect("127.0.0.1", server.port, hello, timeout=5, resume_window=30)
    down = await server.accept(5)

    def cut_after(link, counts):
        send, n = link.send, 0

        async def cutting(frame):
            nonlocal n
            await send(frame)
            n += 1
            if n in counts:
                link._tcp.abort()  # drop the connection with this frame possibly still in flight

        link.send = cutting

    cut_after(up, {2, 5})     # forward activations
    cut_after(down, {3})      # backward gradients
    try:
        got = await asyncio.wait_for(
            run_local_pipeline(spec, [0, 3, 6], tmp_path / "tcp", links=[(up, down)]), 120)
    finally:
        await up.close()
        await down.close()
        await server.close()
    assert up.reconnects >= 1  # cuts that land mid-reconnect are noticed as one drop
    assert _losses(got) == pytest.approx(_losses(ref), rel=1e-6)  # no step lost or repeated


def test_verification_ring_does_not_pin_gpu_memory(tiny_model, tiny_dataset):
    c = build_compute(_spec(tiny_model, tiny_dataset), 0, 6, 6, ring_size=4)
    base = mx.get_active_memory()
    for step in range(1, 7):
        x = mx.random.normal((4, 1024, 1024)).astype(mx.bfloat16)  # 8 MB
        c.remember(step, RingEntry(x, x * 2, {"layers.0.lora_a": x[:1]}))
    del x
    assert list(c.ring) == [3, 4, 5, 6]
    assert all(isinstance(a, np.ndarray) for held in c.ring.values() for a, _ in held.values())
    # Holding the arrays kept ring_size x 16 MB of activations in Metal memory.
    assert mx.get_active_memory() - base < 8 * 2**20


def test_bundle_from_the_ring_matches_step_time_digests(tiny_model, tiny_dataset, tmp_path):
    c = build_compute(_spec(tiny_model, tiny_dataset), 0, 6, 6)
    x = mx.random.normal((2, 8, 64)).astype(mx.bfloat16)
    out = mx.random.normal((2, 8, 64)).astype(mx.bfloat16)
    targets, mask = mx.array([[1, 2]], dtype=mx.int32), mx.array([[1.0, 0.0]])
    entry = RingEntry(x, out, c.current_adapters(), targets, mask)
    in_d, out_d = digest(entry.x_in), digest(entry.out)
    c.remember(5, entry)

    path = tmp_path / "bundle.safetensors"
    assert c.save_bundle(5, path)
    t = mx.load(str(path))
    assert digest(t["x_in"]) == in_d and digest(t["out"]) == out_d  # byte-identical bf16
    assert mx.array_equal(t["targets"], targets).item() and mx.array_equal(t["mask"], mask).item()
    assert {k for k in t if k.startswith("adapter/")} == {f"adapter/{k}" for k in c.current_adapters()}

    c.release_ring()
    assert not c.ring and not c.save_bundle(5, path)


def _remember(c, step):
    x = mx.random.normal((2, 8, 64)).astype(mx.bfloat16)
    entry = RingEntry(x, x * 2, c.current_adapters())
    c.remember(step, entry)
    return digest(entry.x_in), digest(entry.out)


def _kept(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_a_step_leaving_the_ring_unreported_can_still_be_handed_over(tiny_model, tiny_dataset, tmp_path):
    """The coordinator samples a step when its report arrives, and reports wait while the
    agent reconnects. The ring dropped its oldest step regardless: an honest stage asked for a
    step from before the drop had nothing to hand over, which counts as keeping it back."""
    kept = tmp_path / "job"
    c = build_compute(_spec(tiny_model, tiny_dataset), 0, 6, 6, ring_size=2,
                      keep_path=lambda step: kept / f"bundle_{step}.safetensors")
    digests = {}
    for step in range(1, 7):
        digests[step] = _remember(c, step)
        if step == 2:
            c.settle(2)                                     # the coordinator has had 1 and 2
    assert list(c.ring) == [5, 6]
    assert _kept(kept) == ["bundle_3.safetensors", "bundle_4.safetensors"]   # 1 and 2 were let go

    dest = kept / "bundle_3.safetensors"
    assert c.save_bundle(3, dest)
    t = mx.load(str(dest))
    assert (digest(t["x_in"]), digest(t["out"])) == digests[3]
    assert not c.save_bundle(1, tmp_path / "gone.safetensors")

    c.settle(4)                                             # 3 was asked for: its file stays
    assert _kept(kept) == ["bundle_3.safetensors"]

    c.release_ring()                                        # the stage ends with 5 and 6 unreported
    assert not c.ring
    assert _kept(kept) == ["bundle_3.safetensors", "bundle_5.safetensors", "bundle_6.safetensors"]
    assert c.save_bundle(6, kept / "bundle_6.safetensors")
    assert digest(mx.load(str(kept / "bundle_6.safetensors"))["out"]) == digests[6][1]


def test_no_unreported_step_is_let_go_however_many_wait(tiny_model, tiny_dataset, tmp_path):
    """Kept steps were capped at 64 (and 8 in the ring): an agent cut off for more steps than
    that dropped the oldest, which the coordinator was reading next and could sample, and an
    honest Mac lost the epoch for a step it had computed. What bounds them now is how long
    reports can go unacknowledged; they go when they are settled."""
    c = build_compute(_spec(tiny_model, tiny_dataset), 0, 6, 6, ring_size=1,
                      keep_path=lambda step: tmp_path / f"bundle_{step}.safetensors")
    digests = {step: _remember(c, step) for step in range(1, 101)}   # cut off: nothing settled
    assert len(_kept(tmp_path)) == 99                       # all but the one still in the ring
    dest = tmp_path / "asked" / "bundle_1.safetensors"
    dest.parent.mkdir()
    assert c.save_bundle(1, dest)                           # the oldest, read first after it
    assert digest(mx.load(str(dest))["out"]) == digests[1][1]
    c.settle(100)
    assert _kept(tmp_path) == ["asked", "bundle_1.safetensors"]    # 1 was asked for: it stays


def test_a_kept_step_loads_as_the_arrays_it_held_whatever_their_type(tmp_path):
    """Held steps are written as safetensors by hand, without MLX (a worker writes them from its
    stdin thread during a compute call). The checker reads them with MLX: every type a step can
    hold has to come back as the same array, the step number with it."""
    from slashcompute.pipeline.stage import _SAFETENSORS_DTYPES, _to_host, _write_bundle
    from slashcompute.transport.serialization import dtype_name

    held = {name: mx.array([[0, 1, 2], [3, 4, 5]]).astype(
                mx.bool_ if name == "bool" else getattr(mx, name), stream=mx.cpu)
            for name in _SAFETENSORS_DTYPES}
    held["a_number"] = mx.array(1.5)
    held["nothing"] = mx.zeros((0, 4))
    path = tmp_path / "bundle_7.safetensors"
    _write_bundle(path, {name: _to_host(a) for name, a in held.items()}, 7)
    loaded, meta = mx.load(str(path), return_metadata=True)
    assert meta == {"step": "7"} and set(loaded) == set(held)
    for name, a in held.items():
        assert (dtype_name(loaded[name]), loaded[name].shape) == (dtype_name(a), a.shape), name
        assert digest(loaded[name]) == digest(a), name


def test_a_stage_about_to_be_stopped_puts_its_unreported_steps_on_disk_first(
        tiny_model, tiny_dataset, tmp_path):
    """A sandboxed worker in a long compute call is killed before it can let go of its ring in
    order; it is asked to put the unreported steps on disk first, from another thread."""
    import threading

    c = build_compute(_spec(tiny_model, tiny_dataset), 0, 6, 6, ring_size=4,
                      keep_path=lambda step: tmp_path / f"bundle_{step}.safetensors")
    digests = {step: _remember(c, step) for step in range(1, 5)}
    c.settle(2)                                             # 1 and 2 need not be kept
    thread = threading.Thread(target=c.keep_unsettled)
    thread.start()
    thread.join()
    assert _kept(tmp_path) == ["bundle_3.safetensors", "bundle_4.safetensors"]
    assert digest(mx.load(str(tmp_path / "bundle_4.safetensors"))["out"]) == digests[4][1]
    assert list(c.ring) == [1, 2, 3, 4]                     # the stage goes on until it stops


def test_a_step_the_disk_would_not_take_is_still_handed_over(tiny_model, tiny_dataset, tmp_path,
                                                             monkeypatch):
    """A failed write dropped the step: a full disk during a reconnect cost an honest Mac the
    epoch if that step was sampled. It is held in memory instead, written out if the disk takes
    it at the end of the stage, and let go of once settled."""
    from slashcompute.pipeline import stage

    real = stage._write_bundle
    full = {"disk": True}

    def write(path, held, step):
        if full["disk"] and path.parent == tmp_path:
            raise OSError(28, "No space left on device")
        real(path, held, step)

    monkeypatch.setattr(stage, "_write_bundle", write)
    c = build_compute(_spec(tiny_model, tiny_dataset), 0, 6, 6, ring_size=1,
                      keep_path=lambda step: tmp_path / f"bundle_{step}.safetensors")
    digests = {step: _remember(c, step) for step in range(1, 6)}
    assert _kept(tmp_path) == []                            # nothing went to disk
    full["disk"] = False                                    # it has room again when asked
    dest = tmp_path / "asked" / "bundle_2.safetensors"
    dest.parent.mkdir()
    assert c.save_bundle(2, dest)
    t = mx.load(str(dest))
    assert (digest(t["x_in"]), digest(t["out"])) == digests[2]

    c.settle(3)                                             # 1 and 3 need not be kept any more
    c.release_ring()                                        # the stage ends: 4 and 5 go to disk
    assert _kept(tmp_path) == ["asked", "bundle_4.safetensors", "bundle_5.safetensors"]
    assert not c.save_bundle(3, tmp_path / "three.safetensors")
