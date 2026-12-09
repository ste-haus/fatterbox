from types import SimpleNamespace

import torch

from fatterbox.t3_prefill_graphs import GraphedPrefill, padded_length

BATCH = 2
HIDDEN = 4
HEADS = 1
CACHE_LENGTH = 16
LAYERS = 2


def test_padded_length_rounds_up_to_step():
    assert padded_length(1, 32) == 32
    assert padded_length(32, 32) == 32
    assert padded_length(33, 32) == 64


def test_padded_embeds_keeps_real_positions_and_zeros_the_rest():
    embeds = torch.arange(BATCH * 10 * HIDDEN, dtype=torch.float32).reshape(BATCH, 10, HIDDEN) + 1
    padded = GraphedPrefill._padded_embeds(embeds, seq_len=6, length=8)

    assert padded.shape == (BATCH, 8, HIDDEN)
    assert torch.equal(padded[:, :6], embeds[:, :6])
    assert not padded[:, 6:].any()


class FakeModel:
    """Writes every input position into the cache, as the transformer does, and returns the input as logits."""

    def __call__(self, inputs_embeds, past_key_values, cache_position):
        for cache in (*past_key_values.key_cache, *past_key_values.value_cache):
            cache[:, :, cache_position] = inputs_embeds.unsqueeze(1) + 1
        return inputs_embeds


def fake_cache():
    shape = (BATCH, HEADS, CACHE_LENGTH, HIDDEN)
    return SimpleNamespace(
        key_cache=[torch.zeros(shape) for _ in range(LAYERS)],
        value_cache=[torch.zeros(shape) for _ in range(LAYERS)],
    )


def test_graphed_pass_reads_the_last_real_position_and_clears_the_padding():
    seq_len, length = 5, 8
    embeds = GraphedPrefill._padded_embeds(torch.rand(BATCH, seq_len, HIDDEN), seq_len, length)
    cache = fake_cache()

    logits = GraphedPrefill._graphed_pass(embeds, torch.tensor(seq_len), cache, FakeModel())

    assert torch.equal(logits, embeds[:, seq_len - 1 : seq_len])
    for layer in (*cache.key_cache, *cache.value_cache):
        assert layer[:, :, :seq_len].all()
        assert not layer[:, :, seq_len:].any()
