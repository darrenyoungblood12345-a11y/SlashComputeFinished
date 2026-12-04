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


# unbounded-replay-retention-exhausts-worker-resources-51ec


def _even_dataset(folder):
    """Rows of one length, so every step of a stage keeps a bundle of the same weight."""
    from slashcompute.pipeline.tiny import make_tiny_dataset

    return make_tiny_dataset(folder / "even.jsonl", min_len=32, max_len=32)


def _keeping_pipeline(spec, boundaries, workdir, limits, acknowledged, ring_size=2):
    """The stages of one pipeline over in-memory links, each keeping the steps that leave its
    ring unacknowledged in ``workdir/keep<i>``, within ``limits[i]``, as an agent's stage
    does. Each step of stage i is settled once reported while ``acknowledged[i]`` is true, as a
    coordinator that keeps up does. Returns the computes, the runners and the stats by stage."""
    from slashcompute.pipeline.stage import KeepLimits

    n = len(boundaries) - 1
    examples = load_examples(spec.dataset_path, spec.model, spec.max_seq_len)
    links = [MemoryLink.pair() for _ in range(n - 1)]
    computes, runners, stats = [], [], {i: [] for i in range(n)}
    for i in range(n):
        keep = workdir / f"keep{i}"
        c = build_compute(spec, boundaries[i], boundaries[i + 1], boundaries[-1],
                          ring_size=ring_size,
                          keep_path=lambda step, keep=keep: keep / f"bundle_{step}.safetensors",
                          keep_limits=limits[i] if limits else KeepLimits())
        ckdir = workdir / f"stage{i}"
        ckdir.mkdir(parents=True, exist_ok=True)

        async def on_step(s, i=i, c=c):
            stats[i].append(s)
            if acknowledged[i]:
                c.settle(s.step)

        computes.append(c)
        runners.append(StageRunner(
            compute=c, total_steps=spec.steps, microbatches=spec.microbatches,
            microbatch_size=spec.microbatch_size, checkpoint_every=spec.steps, checkpoint_dir=ckdir,
            prev=links[i - 1][1] if i > 0 else None, next=links[i][0] if i < n - 1 else None,
            examples=examples if i == 0 else None, batch_size=spec.batch_size, seed=spec.seed,
            on_step=on_step,
        ))
    return computes, runners, stats


async def _bundle_weights(spec, boundaries, workdir):
    """What one step's bundle weighs in host memory, by stage, measured on a real step."""
    from slashcompute.pipeline.stage import _nbytes

    computes, runners, _ = _keeping_pipeline(spec.model_copy(update={"steps": 1}), boundaries,
                                             workdir, None, [False] * (len(boundaries) - 1))
    await asyncio.gather(*(r.run() for r in runners))
    return [_nbytes(c.ring[1]) for c in computes]


async def _soon(cond, timeout=30.0):
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


def _handed_over(c, stats, folder):
    """Every step reported can still be handed over, as it was computed."""
    for s in stats:
        dest = folder / f"bundle_{s.step}.safetensors"
        dest.parent.mkdir(parents=True, exist_ok=True)
        assert c.save_bundle(s.step, dest), s.step
        t = mx.load(str(dest))
        assert (digest(t["x_in"]), digest(t["out"])) == (s.in_digest, s.out_digest), s.step


def _bundles(*steps):
    return [f"bundle_{s}.safetensors" for s in sorted(steps)]


@pytest.mark.parametrize("held", [0, 1, 2], ids=["first", "middle", "last"])
async def test_a_stage_whose_steps_go_unacknowledged_holds_its_next_step_back_at_its_limit(
        tiny_model, tmp_path, held):
    """A stage kept every step that left its ring before the coordinator acknowledged it, on disk
    with no limit: with acknowledgements far behind the backlog grew until the disk was full,
    and the stage was lost. Now it holds its next step back once that step would pass the
    limit, lets go of nothing, and goes on when they are acknowledged. In any place in the
    pipeline: the others wait for it."""
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=10)
    boundaries = [0, 2, 4, 6]
    ref = await run_local_pipeline(spec, boundaries, tmp_path / "ref")
    weight = (await _bundle_weights(spec, boundaries, tmp_path / "weigh"))[held]
    limits = [KeepLimits()] * 3
    limits[held] = KeepLimits(disk_bytes=3 * weight)
    acknowledged = [True, True, True]
    acknowledged[held] = False
    computes, runners, stats = _keeping_pipeline(spec, boundaries, tmp_path, limits, acknowledged)
    c, runner = computes[held], runners[held]
    run = asyncio.gather(*(r.run() for r in runners))
    try:
        await _soon(lambda: runner.paused)
        # Steps 1 and 2 filled the ring, 3 to 5 pushed 1 to 3 out: a sixth would pass the limit.
        assert _kept(tmp_path / f"keep{held}") == _bundles(1, 2, 3)
        assert c.kept_bytes() == (3 * weight, 0) and list(c.ring) == [4, 5]
        assert [s.step for s in stats[held]] == [1, 2, 3, 4, 5]
        assert {i: len(stats[i]) for i in range(3)} == {0: 5, 1: 5, 2: 5}
        _handed_over(c, stats[held], tmp_path / "asked")
        assert runner.paused and not run.done()

        acknowledged[held] = True                       # the coordinator catches up
        c.settle(5)
        results = await asyncio.wait_for(run, 60)
    finally:
        run.cancel()
    assert [r.reason for r in results] == ["done"] * 3 and not runner.paused
    assert [s.step for s in stats[held]] == list(range(1, 11))
    assert _losses(stats) == pytest.approx(_losses(ref), rel=1e-6)    # no step lost or repeated
    assert c.kept_bytes() == (0, 0)
    assert _kept(tmp_path / f"keep{held}") == _bundles(1, 2, 3)        # asked for: they stay


async def test_steps_the_disk_will_not_take_are_held_in_memory_only_up_to_its_limit(
        tiny_model, tmp_path, monkeypatch):
    """A step the disk would not take was held in memory instead, with no limit either: a disk
    that kept failing while acknowledgements were behind filled the Mac's memory. That memory
    has its own limit, and the stage waits as it does for the disk."""
    from slashcompute.pipeline import stage
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=7)
    [weight] = await _bundle_weights(spec, [0, 6], tmp_path / "weigh")
    real = stage._write_bundle

    def write(path, held, step):
        if path.parent.name == "keep0":
            raise OSError(5, "Input/output error")
        real(path, held, step)

    monkeypatch.setattr(stage, "_write_bundle", write)
    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path,
                                             [KeepLimits(memory_bytes=3 * weight)], [False])
    task = asyncio.ensure_future(runner.run())
    try:
        await _soon(lambda: runner.paused)
        assert c.kept_bytes() == (0, 3 * weight) and _kept(tmp_path / "keep0") == []
        assert list(c.ring) == [4, 5] and [s.step for s in stats[0]] == [1, 2, 3, 4, 5]
        _handed_over(c, stats[0], tmp_path / "asked")
        c.settle(5)
        result = await asyncio.wait_for(task, 60)
    finally:
        task.cancel()
    assert (result.reason, result.last_step) == ("done", 7)
    assert c.kept_bytes() == (0, 0)                      # 6 and 7 are in the ring


async def test_a_stage_leaves_its_disk_room_for_its_checkpoints(tiny_model, tmp_path, monkeypatch,
                                                                  caplog):
    """The steps kept may not take the disk the stage's checkpoints are written to: it holds
    its next step back rather than leave less than ``free_disk_bytes`` free. A stage whose
    acknowledgements keep up keeps nothing past its ring, so a nearly full disk never holds it
    back."""
    from slashcompute.pipeline import stage
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=6)
    [weight] = await _bundle_weights(spec, [0, 6], tmp_path / "weigh")
    reserve = 10**9

    def free(folder):                    # room for two and a half bundles above the reserve
        used = sum(p.stat().st_size for p in folder.glob("bundle_*")) if folder.is_dir() else 0
        return reserve + 2.5 * weight - used

    monkeypatch.setattr(stage, "_free_bytes", free)
    limits = [KeepLimits(free_disk_bytes=reserve)]
    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path / "keeping-up", limits, [True])
    assert (await asyncio.wait_for(runner.run(), 60)).reason == "done"
    assert "holding step" not in caplog.text and _kept(tmp_path / "keeping-up" / "keep0") == []

    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path / "behind", limits, [False])
    task = asyncio.ensure_future(runner.run())
    try:
        await _soon(lambda: runner.paused)
        keep = tmp_path / "behind" / "keep0"
        assert _kept(keep) == _bundles(1, 2) and list(c.ring) == [3, 4]
        assert free(keep) - weight < reserve <= free(keep)
        assert "holding step 5 back" in caplog.text
        c.settle(4)
        assert (await asyncio.wait_for(task, 60)).reason == "done"
    finally:
        task.cancel()


async def test_a_drain_ends_the_wait_and_the_stage_stops_with_every_step_it_kept(
        tiny_model, tmp_path):
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=10)
    [weight] = await _bundle_weights(spec, [0, 6], tmp_path / "weigh")
    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path,
                                             [KeepLimits(disk_bytes=3 * weight)], [False])
    task = asyncio.ensure_future(runner.run())
    try:
        await _soon(lambda: runner.paused)
        runner.drain.set()
        result = await asyncio.wait_for(task, 30)
    finally:
        task.cancel()
    assert (result.reason, result.last_step) == ("drained", 5) and not runner.paused
    assert (tmp_path / "stage0" / "step_000005.safetensors").is_file()
    c.release_ring()                                     # what the agent does when it stops
    assert _kept(tmp_path / "keep0") == _bundles(1, 2, 3, 4, 5)
    _handed_over(c, stats[0], tmp_path / "asked")


async def test_a_drain_lets_a_later_stage_that_waits_finish_the_step_the_first_one_is_in(
        tiny_model, tmp_path):
    """A stage after the first cannot stop by itself: the first one does, at a step boundary,
    and it is in the middle of the step the waiting stage holds back. A drain ends the wait so
    the pipeline stops where it stands, every stage on the same checkpoint."""
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=10)
    boundaries = [0, 2, 4, 6]
    weight = (await _bundle_weights(spec, boundaries, tmp_path / "weigh"))[1]
    limits = [KeepLimits(), KeepLimits(disk_bytes=3 * weight), KeepLimits()]
    computes, runners, stats = _keeping_pipeline(spec, boundaries, tmp_path, limits,
                                                 [True, False, True])
    run = asyncio.gather(*(r.run() for r in runners))
    try:
        await _soon(lambda: runners[1].paused)
        runners[0].drain.set()          # the coordinator drains the first stage of a Mac's job
        runners[1].drain.set()          # when that Mac stops, and the Mac drains its own stage
        results = await asyncio.wait_for(run, 60)
    finally:
        run.cancel()
    assert [(r.reason, r.last_step) for r in results] == [("drained", 6)] * 3
    assert all((tmp_path / f"stage{i}" / "step_000006.safetensors").is_file() for i in range(3))
    assert _kept(tmp_path / "keep1") == _bundles(1, 2, 3, 4)    # one past the limit, to stop
    computes[1].release_ring()
    assert _kept(tmp_path / "keep1") == _bundles(1, 2, 3, 4, 5, 6)


async def test_cancelling_a_stage_that_holds_a_step_back_stops_it_at_once(tiny_model, tmp_path):
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=10)
    [weight] = await _bundle_weights(spec, [0, 6], tmp_path / "weigh")
    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path,
                                             [KeepLimits(disk_bytes=3 * weight)], [False])
    task = asyncio.ensure_future(runner.run())
    await _soon(lambda: runner.paused)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert not runner.paused
    c.release_ring()
    assert _kept(tmp_path / "keep0") == _bundles(1, 2, 3, 4, 5)


async def test_a_stage_that_never_reaches_its_limits_runs_and_keeps_as_before(tiny_model, tmp_path):
    """Limits that are not reached change nothing: the same steps, the same numbers, the same
    bundles kept, byte for byte. And a stage whose acknowledgements keep up keeps nothing past
    its ring, so it never waits, whatever its limits."""
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=8)
    boundaries = [0, 3, 6]
    weights = await _bundle_weights(spec, boundaries, tmp_path / "weigh")
    runs = {
        "unlimited": (None, [False, False]),
        "roomy": ([KeepLimits(20 * w, 20 * w, 0) for w in weights], [False, False]),
        "none at all": ([KeepLimits(0, 0, float("inf"))] * 2, [True, True]),
    }
    got = {}
    for name, (limits, acknowledged) in runs.items():
        computes, runners, stats = _keeping_pipeline(spec, boundaries, tmp_path / name, limits,
                                                     acknowledged)
        results = await asyncio.wait_for(asyncio.gather(*(r.run() for r in runners)), 60)
        assert [r.reason for r in results] == ["done", "done"]
        got[name] = stats
        assert [len(stats[i]) for i in range(2)] == [8, 8]
    assert _losses(got["roomy"]) == _losses(got["unlimited"])
    assert _losses(got["none at all"]) == pytest.approx(_losses(got["unlimited"]), rel=1e-6)
    for i in range(2):
        kept = tmp_path / "unlimited" / f"keep{i}"
        assert _kept(kept) == _kept(tmp_path / "roomy" / f"keep{i}") == _bundles(*range(1, 7))
        for name in _kept(kept):
            assert (kept / name).read_bytes() == (tmp_path / "roomy" / f"keep{i}" / name).read_bytes()
        assert _kept(tmp_path / "none at all" / f"keep{i}") == []


def _bundle_weight(hidden, kv_width, layers, place, rows=2, seq=512, rank=8, act=2):
    """What a step of a stage of ``layers`` layers keeps, at the default spec unless told
    otherwise: the input and output of its first microbatch (hidden states of ``act`` bytes a
    value; token ids and per-token losses of 4 bytes a position), its rank-``rank`` float32
    adapters on q_proj and v_proj, and on the last stage the targets and mask."""
    positions = rows * seq
    hidden_states = positions * hidden * act
    adapters = layers * rank * 4 * ((hidden + hidden) + (hidden + kv_width))
    x_in = positions * 4 if place in ("first", "only") else hidden_states
    out = positions * 4 if place in ("last", "only") else hidden_states
    labels = 2 * positions * 4 if place in ("last", "only") else 0
    return x_in + out + adapters + labels


async def test_the_default_limits_hold_minutes_of_steps_of_every_catalog_model(tiny_model, tmp_path):
    """What a step weighs, measured on the tiny model in every place in a pipeline, and scaled to
    the catalog's models at the default spec. Their heaviest stage (a 32B model's middle one)
    keeps 53 MB a step, and a step of it takes tens of seconds on any Mac: the defaults hold 80
    of those on disk and 10 in memory, many minutes of acknowledgements falling behind (a 0.5B
    model's middle stage keeps 5.7 MB a step, 759 of them). A coordinator that keeps up holds
    none past the ring."""
    from slashcompute.common.config import EngineConfig

    spec = _spec(tiny_model, _even_dataset(tmp_path))          # rows of 31 positions
    tiny = dict(hidden=64, kv_width=32, rows=spec.microbatch_size, seq=31, rank=spec.lora_rank,
                act=4)
    assert await _bundle_weights(spec, [0, 2, 4, 6], tmp_path / "three") == [
        _bundle_weight(layers=2, place=place, **tiny) for place in ("first", "middle", "last")]
    assert await _bundle_weights(spec, [0, 6], tmp_path / "one") == [
        _bundle_weight(layers=6, place="only", **tiny)]

    catalog = {"0.5B": (896, 128, 24), "7B": (3584, 512, 28), "14B": (5120, 1024, 48),
               "32B": (5120, 1024, 64)}             # Qwen2.5: hidden size, k/v width, layers
    heaviest = {name: max(_bundle_weight(hidden, kv, layers - 2, "middle"),
                          _bundle_weight(hidden, kv, layers, "only"))
                for name, (hidden, kv, layers) in catalog.items()}
    assert heaviest["32B"] == max(heaviest.values()) == pytest.approx(53.5e6, rel=1e-3)
    cfg = EngineConfig()
    assert cfg.verify_keep_disk_bytes // heaviest["32B"] == 80
    assert cfg.verify_keep_memory_bytes // heaviest["32B"] == 10
    assert cfg.verify_keep_disk_bytes // heaviest["0.5B"] == 759


async def test_a_stage_without_a_ring_waits_only_for_the_steps_it_has_kept(
        tiny_model, tmp_path, monkeypatch):
    """With no ring (verify_ring_size 0) a step goes to disk before its report is even sent, so
    its own acknowledgement cannot be waited for, only those of the steps kept already: a disk
    with less free than the stage leaves would otherwise hold it back for good."""
    from slashcompute.pipeline import stage
    from slashcompute.pipeline.stage import KeepLimits

    spec = _spec(tiny_model, _even_dataset(tmp_path), steps=4)
    monkeypatch.setattr(stage, "_free_bytes", lambda folder: 0)       # a full disk
    limits = [KeepLimits(free_disk_bytes=1)]
    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path / "keeping-up", limits, [True],
                                             ring_size=0)
    assert (await asyncio.wait_for(runner.run(), 60)).reason == "done"
    assert _kept(tmp_path / "keeping-up" / "keep0") == []

    acknowledged = [False]
    [c], [runner], stats = _keeping_pipeline(spec, [0, 6], tmp_path / "behind", limits,
                                             acknowledged, ring_size=0)
    task = asyncio.ensure_future(runner.run())
    try:
        await _soon(lambda: runner.paused)
        assert _kept(tmp_path / "behind" / "keep0") == _bundles(1) and len(stats[0]) == 1
        c.settle(1)
        await _soon(lambda: len(stats[0]) == 2 and runner.paused)
        assert _kept(tmp_path / "behind" / "keep0") == _bundles(2)
        acknowledged[0] = True
        c.settle(2)
        assert (await asyncio.wait_for(task, 60)).reason == "done"
    finally:
        task.cancel()
    assert _kept(tmp_path / "behind" / "keep0") == []
