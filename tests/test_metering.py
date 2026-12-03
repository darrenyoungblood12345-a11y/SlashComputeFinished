import json
import random

import pytest

from slashcompute.metering import (
    UsageRecorder, forward_flops, max_stage_step_flops, stage_step_flops,
)
from slashcompute.pipeline.data import batch_seq_len, load_examples, make_batch, row_lengths
from slashcompute.pipeline.model_profile import ModelProfile, profile_model
from slashcompute.pipeline.schedule import StepStats
from slashcompute.pipeline.tiny import make_tiny_model


def _profile(n=4):
    return ModelProfile(model="m", num_layers=n, hidden_size=8, vocab_size=10,
                        tie_word_embeddings=True, layer_bytes=(100,) * n, embed_bytes=40,
                        head_bytes=50, layer_params=1000, head_params=80)


def test_forward_flops_formula():
    p = _profile()
    # 2 layers * (2*1000 + 2*seq(5)*hidden(8)) per token, 3 tokens
    assert forward_flops(p, 2, tokens=3, seq_len=5, include_head=False) == 2 * (2000 + 80) * 3
    assert forward_flops(p, 1, 1, 5, include_head=True) == (2000 + 80) + 160


def test_stage_flops_sum_is_partition_independent_except_recompute():
    p = _profile()
    whole = stage_step_flops(p, 0, 4, 10, 10, is_last=True)
    assert whole == pytest.approx(2 * forward_flops(p, 4, 10, 10, True))
    split = stage_step_flops(p, 0, 2, 10, 10, False) + stage_step_flops(p, 2, 4, 10, 10, True)
    # non-last stages pay one extra forward for recomputation
    assert split == pytest.approx(whole + forward_flops(p, 2, 10, 10, False))


def test_recorder_accumulates():
    p = _profile()
    r = UsageRecorder(p, 2, 4)
    s = StepStats(step=1, loss=1.0, tokens_processed=10, loss_tokens=8, seq_len=10, wall_s=2.0,
                  busy_s=1.5, peak_mem_bytes=500, resident_mem_bytes=300, in_digest="a",
                  out_digest="b")
    u = r.sample(s)
    assert u.mem_byte_seconds == 600.0 and u.busy_s == 1.5
    assert u.flops == stage_step_flops(p, 2, 4, 10, 10, True)
    r.sample(s)
    assert r.steps == 2 and r.total_flops == 2 * u.flops


@pytest.mark.parametrize("layers", [(0, 4), (0, 2), (2, 4)])
def test_no_honest_step_reports_more_than_the_stage_ceiling(layers):
    """The coordinator bills a step up to this ceiling, so what a stage meters for any batch
    the job allows (rows padded to at most max_seq_len) must fit under it, with no slack."""
    p, batch_size, max_seq_len = _profile(), 4, 32
    ceiling = max_stage_step_flops(p, *layers, batch_size, max_seq_len)
    reported = [
        UsageRecorder(p, *layers).sample(StepStats(
            step=1, loss=None, tokens_processed=batch_size * seq, loss_tokens=0, seq_len=seq,
            wall_s=1.0, busy_s=1.0, peak_mem_bytes=1, resident_mem_bytes=1, in_digest="a",
            out_digest="b")).flops
        for seq in range(1, max_seq_len + 1)]
    assert max(reported) == reported[-1] == ceiling
    assert reported == sorted(reported)


def _byte_tokenizer(model_dir):
    """A tokenizer for the tiny model that needs nothing from the Hub: one id per byte."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))},
                               merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(model_dir / "tokenizer.json"))
    (model_dir / "tokenizer_config.json").write_text("{}")


@pytest.fixture(scope="module")
def text_job(tmp_path_factory):
    """The tiny model with a tokenizer, and a dataset of text and prompt/completion rows."""
    root = tmp_path_factory.mktemp("text_job")
    model = make_tiny_model(root / "model")
    _byte_tokenizer(model)
    rng = random.Random(0)
    words = ["pool", "mac", "step", "flop", "lora", "train", "check"]
    rows = []
    for i in range(40):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 12)))
        rows.append({"text": text} if i % 2 else {"prompt": text, "completion": " ok"})
    data = root / "train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return model, data


@pytest.mark.parametrize("rows", ["tokens", "text"])
@pytest.mark.parametrize("layers", [(0, 6), (0, 3), (3, 6)])
@pytest.mark.parametrize("batch_size,max_seq_len,seed", [(2, 512, 0), (4, 24, 7), (3, 16, 1)])
def test_an_honest_step_is_billed_exactly_what_it_reports(tiny_model, tiny_dataset, text_job,
                                                          rows, layers, batch_size, max_seq_len,
                                                          seed):
    """The coordinator bills a step up to what its own rows cost, worked out from the job's
    dataset without the stage's word: for every step it is what an honest stage meters for the
    batch it really trained on, to the last FLOP, and never above the stage ceiling."""
    model, data = (tiny_model, tiny_dataset) if rows == "tokens" else text_job
    p = profile_model(str(model))
    examples = load_examples(data, model, max_seq_len)             # as the first stage reads it
    lengths = row_lengths(data, str(model), max_seq_len)          # as the coordinator does
    assert lengths.tolist() == [len(e.tokens) for e in examples]
    ceiling = max_stage_step_flops(p, *layers, batch_size, max_seq_len)
    for step in range(1, 61):
        batch = make_batch(examples, step, batch_size, seed)
        reported = UsageRecorder(p, *layers).sample(StepStats(
            step=step, loss=None, tokens_processed=batch.inputs.size, loss_tokens=batch.ntoks,
            seq_len=batch.inputs.shape[1], wall_s=1.0, busy_s=1.0, peak_mem_bytes=1,
            resident_mem_bytes=1, in_digest="a", out_digest="b")).flops
        billed = max_stage_step_flops(p, *layers, batch_size,
                                      batch_seq_len(lengths, step, batch_size, seed))
        assert billed == reported <= ceiling, step
