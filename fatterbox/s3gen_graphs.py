"""Replay S3Gen's flow-matching estimator from CUDA graphs captured at fixed lengths.

Each decoder pass launches roughly 1,800 kernels, and on a slow CPU issuing
them takes longer than the GPU needs to run them. A CUDA graph records the
launches once and replays them as a single operation, so only GPU time is left.

A graph is fixed to the tensor sizes it was captured at. Inputs are padded along
the time axis up to the next multiple of the step, so every length up to the
largest step reuses one of a handful of graphs, all captured at startup. An
input longer than the largest step runs eagerly, unpadded.

The padded frames are masked out, but they still reach the real frames through
the decoder's convolutions, so output differs slightly from the eager path for
some lengths. Lengths that land exactly on a step are bit-identical.
"""
import logging
import time

import torch
import chatterbox.models.s3gen.decoder as s3gen_decoder

_LOGGER = logging.getLogger(__name__)

TIME_AXIS = 2
WARMUP_RUNS = 3

# The estimator's inputs, in call order: x, mask, mu, t, spks, cond
FEATURE_CHANNELS = 80
MASK_CHANNELS = 1
CFG_BATCH = 2


def step_frames_for(frames: int, step: int) -> int:
    """Round frames up to the next multiple of step."""
    return -(-frames // step) * step


def pad_time(tensor: torch.Tensor, frames: int) -> torch.Tensor:
    """Zero-pad a (batch, channels, time) tensor at the end of its time axis."""
    extra = frames - tensor.shape[TIME_AXIS]
    return torch.nn.functional.pad(tensor, (0, extra)) if extra else tensor


def sync_free_chunk_mask(original):
    """Wrap add_optional_chunk_mask so the decoder's unchunked path never syncs the CPU.

    Without chunking the original returns the masks, with any row that is
    entirely False set to True, but it checks for such rows with .item(), which
    is not allowed while a CUDA graph is being captured. The same result is
    computed here on the GPU. Chunked calls go to the original unchanged.
    """

    def chunk_mask(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk, decoding_chunk_size,
                   static_chunk_size, num_decoding_left_chunks, *args, **kwargs):
        if use_dynamic_chunk or static_chunk_size > 0:
            return original(xs, masks, use_dynamic_chunk, use_dynamic_left_chunk, decoding_chunk_size,
                            static_chunk_size, num_decoding_left_chunks, *args, **kwargs)
        return masks | (masks.sum(dim=-1, keepdim=True) == 0)

    return chunk_mask


class GraphedEstimator:
    """Stands in for the estimator's forward, replaying a captured graph per step."""

    def __init__(self, estimator: torch.nn.Module, step_frames: int, max_frames: int, device: str):
        self.eager_forward = estimator.forward
        self.step_frames = step_frames
        self.max_frames = step_frames_for(max_frames, step_frames)
        self.device = device
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}

    def __call__(self, x, mask, mu, t, spks, cond):
        frames = x.shape[TIME_AXIS]
        padded = step_frames_for(frames, self.step_frames)
        if padded > self.max_frames:
            return self.eager_forward(x, mask, mu, t, spks, cond)

        inputs = (pad_time(x, padded), pad_time(mask, padded), pad_time(mu, padded), t, spks, pad_time(cond, padded))
        if padded not in self.graphs:
            self._capture(padded, inputs)

        graph, static_inputs, static_output = self.graphs[padded]
        for static, value in zip(static_inputs, inputs):
            static.copy_(value)
        graph.replay()
        return static_output[:, :, :frames].clone()

    @torch.inference_mode()
    def warm(self) -> None:
        """Capture a graph for every step up to max_frames."""
        started = time.perf_counter()
        for frames in range(self.step_frames, self.max_frames + 1, self.step_frames):
            if frames not in self.graphs:
                self._capture(frames, self._placeholder_inputs(frames))
        _LOGGER.info(
            f"Captured {len(self.graphs)} S3Gen decoder graphs, {self.step_frames} to {self.max_frames} frames "
            f"in steps of {self.step_frames}, in {time.perf_counter() - started:.1f}s; "
            f"{torch.cuda.memory_reserved() // (1024 * 1024)} MiB reserved"
        )

    def _placeholder_inputs(self, frames: int):
        features = (CFG_BATCH, FEATURE_CHANNELS, frames)
        return (
            torch.zeros(features, device=self.device),
            torch.ones((CFG_BATCH, MASK_CHANNELS, frames), device=self.device),
            torch.zeros(features, device=self.device),
            torch.zeros(CFG_BATCH, device=self.device),
            torch.zeros((CFG_BATCH, FEATURE_CHANNELS), device=self.device),
            torch.zeros(features, device=self.device),
        )

    def _capture(self, frames: int, inputs) -> None:
        static_inputs = [tensor.clone() for tensor in inputs]

        # Warm up on a side stream, as capture requires, so lazy initialisation
        # and algorithm selection happen outside the recording
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(WARMUP_RUNS):
                self.eager_forward(*static_inputs)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            static_output = self.eager_forward(*static_inputs)
        torch.cuda.synchronize()
        self.graphs[frames] = (graph, static_inputs, static_output)


def enable(model, step_frames: int, max_frames: int, device: str) -> None:
    """Replay the model's S3Gen estimator from graphs captured now, in steps of step_frames."""
    s3gen_decoder.add_optional_chunk_mask = sync_free_chunk_mask(s3gen_decoder.add_optional_chunk_mask)

    estimator = model.s3gen.flow.decoder.estimator
    graphed = GraphedEstimator(estimator, step_frames, max_frames, device)
    graphed.warm()
    estimator.forward = graphed
