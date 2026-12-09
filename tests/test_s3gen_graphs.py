import pytest
import torch
from chatterbox.models.s3gen.utils.mask import add_optional_chunk_mask

from fatterbox.s3gen_graphs import pad_time, step_frames_for, sync_free_chunk_mask

STEP = 64


@pytest.mark.parametrize(
    ("frames", "padded"),
    [
        (1, STEP),
        (STEP - 1, STEP),
        (STEP, STEP),
        (STEP + 1, 2 * STEP),
        (785, 832),
    ],
)
def test_step_frames_rounds_up_to_the_next_step(frames, padded):
    assert step_frames_for(frames, STEP) == padded


def test_pad_time_zero_pads_only_the_end_of_the_time_axis():
    tensor = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3) + 1
    padded = pad_time(tensor, 5)

    assert padded.shape == (1, 2, 5)
    assert torch.equal(padded[:, :, :3], tensor)
    assert not padded[:, :, 3:].any()


def test_pad_time_returns_a_tensor_already_at_length_unchanged():
    tensor = torch.ones(1, 2, 3)
    assert pad_time(tensor, 3) is tensor


UNCHUNKED = (False, False, 0, 0, -1)


def unchunked_inputs(rows):
    # (batch, 1, time) masks, the shape the decoder passes
    masks = torch.tensor(rows).unsqueeze(1)
    xs = torch.zeros(masks.shape[0], masks.shape[-1], 1)
    return xs, masks


@pytest.mark.parametrize(
    "rows",
    [
        [[True, True, False, False]],
        [[True, True, True, True], [True, False, False, False]],
    ],
)
def test_sync_free_chunk_mask_matches_the_original_without_chunking(rows):
    xs, masks = unchunked_inputs(rows)

    expected = add_optional_chunk_mask(xs, masks.clone(), *UNCHUNKED)
    actual = sync_free_chunk_mask(add_optional_chunk_mask)(xs, masks.clone(), *UNCHUNKED)

    assert torch.equal(actual, expected)


def test_sync_free_chunk_mask_sets_an_entirely_masked_row_true():
    # The original means to do this too, but its warning path raises a NameError
    xs, masks = unchunked_inputs([[True, False, False], [False, False, False]])

    actual = sync_free_chunk_mask(add_optional_chunk_mask)(xs, masks, *UNCHUNKED)

    assert torch.equal(actual, torch.tensor([[[True, False, False]], [[True, True, True]]]))


def test_sync_free_chunk_mask_passes_chunked_calls_to_the_original():
    calls = []

    def original(*args, **kwargs):
        calls.append(args)
        return "original"

    static_chunk_size = 25
    result = sync_free_chunk_mask(original)(None, None, False, False, 0, static_chunk_size, -1)

    assert result == "original"
    assert len(calls) == 1
