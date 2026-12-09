"""Replay T3's prefill from CUDA graphs captured at fixed prompt lengths.

Before generating any speech tokens, T3 runs its whole prompt through the
transformer once to fill the KV cache: the voice conditioning, the sentence's
text tokens and the start-of-speech token, twice over for classifier-free
guidance. That pass launches several hundred kernels, and on a slow CPU issuing
them costs more than the GPU needs to run them. A CUDA graph records the
launches once and replays them as one operation.

A graph is fixed to the prompt length it was captured at, so prompts are padded
with zero embeddings up to the next multiple of the step, and a graph is
captured at startup for every step up to the largest. A longer prompt runs
eagerly, unpadded.

T3 is causal, so padding after the prompt cannot change any real position's
result, but it leaves two things to undo inside the graph. The first token's
logits are read at the last real position rather than the last padded one, and
the KV cache entries the padding wrote are zeroed, so the cache holds exactly
what an unpadded pass leaves: the token loop finds its starting position by
counting filled cache slots.

Matrix multiplies over a padded length can pick different kernels than over
the exact length, so results can differ from the eager pass by bf16 rounding.
"""
import logging
import time

import torch
import chatterbox.models.t3.t3 as t3_module

_LOGGER = logging.getLogger(__name__)

EAGER_BACKEND = "eager"
SEQUENCE_AXIS = 1
CACHE_SEQUENCE_AXIS = 2
WARMUP_RUNS = 3
MIB = 1024 * 1024


def padded_length(seq_len: int, step: int) -> int:
    """Round seq_len up to the next multiple of step."""
    return -(-seq_len // step) * step


class GraphedPrefill:
    """Stands in for Chatterbox's eager initial forward pass, replaying a graph per prompt step."""

    def __init__(self, eager_prefill, step: int, max_length: int):
        self.eager_prefill = eager_prefill
        self.step = step
        self.max_length = padded_length(max_length, step)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self.kv_cache = None

    def __call__(self, inputs_embeds, kv_cache, patched_model, seq_len: int = 1):
        length = padded_length(seq_len, self.step)
        if length > self.max_length or (self.kv_cache is not None and kv_cache is not self.kv_cache):
            return self.eager_prefill(
                inputs_embeds=inputs_embeds, kv_cache=kv_cache, patched_model=patched_model, seq_len=seq_len
            )

        if length not in self.graphs:
            self._capture(length, inputs_embeds, kv_cache, patched_model)

        graph, static_embeds, static_seq_len, static_logits = self.graphs[length]
        static_embeds.copy_(self._padded_embeds(inputs_embeds, seq_len, length))
        static_seq_len.fill_(seq_len)
        graph.replay()
        return static_logits

    @torch.inference_mode()
    def warm(self, embeds_shape, dtype, device, kv_cache, patched_model) -> None:
        """Capture a graph for every step up to max_length."""
        started = time.perf_counter()
        batch, _, hidden = embeds_shape
        for length in range(self.step, self.max_length + 1, self.step):
            if length not in self.graphs:
                placeholder = torch.zeros((batch, length, hidden), dtype=dtype, device=device)
                self._capture(length, placeholder, kv_cache, patched_model)
        kv_cache.reset()
        _LOGGER.info(
            f"Captured {len(self.graphs)} T3 prefill graphs, {self.step} to {self.max_length} tokens "
            f"in steps of {self.step}, in {time.perf_counter() - started:.1f}s; "
            f"{torch.cuda.memory_reserved() // MIB} MiB reserved"
        )

    @staticmethod
    def _padded_embeds(inputs_embeds, seq_len: int, length: int):
        """The prompt's real positions followed by zeros, length positions in all."""
        real = inputs_embeds[:, :seq_len]
        return torch.nn.functional.pad(real, (0, 0, 0, length - seq_len))

    @staticmethod
    def _graphed_pass(static_embeds, static_seq_len, kv_cache, patched_model):
        """One prefill over the padded prompt, undoing what the padding wrote to the cache."""
        length = static_embeds.shape[SEQUENCE_AXIS]
        positions = torch.arange(length, device=static_embeds.device)
        logits = patched_model(inputs_embeds=static_embeds, past_key_values=kv_cache, cache_position=positions)

        last_real = (static_seq_len - 1).reshape(1)
        first_logits = logits.index_select(SEQUENCE_AXIS, last_real)

        real = (positions < static_seq_len).to(static_embeds.dtype).reshape(1, 1, length, 1)
        for cache in (*kv_cache.key_cache, *kv_cache.value_cache):
            cache.narrow(CACHE_SEQUENCE_AXIS, 0, length).mul_(real)
        return first_logits

    @torch.inference_mode()
    def _capture(self, length: int, inputs_embeds, kv_cache, patched_model) -> None:
        seq_len = min(inputs_embeds.shape[SEQUENCE_AXIS], length)
        static_embeds = self._padded_embeds(inputs_embeds, seq_len, length).clone()
        static_seq_len = torch.tensor(seq_len, device=static_embeds.device)

        # Warm up on a side stream, as capture requires, so lazy initialisation
        # and algorithm selection happen outside the recording
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(WARMUP_RUNS):
                kv_cache.reset()
                self._graphed_pass(static_embeds, static_seq_len, kv_cache, patched_model)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            static_logits = self._graphed_pass(static_embeds, static_seq_len, kv_cache, patched_model)
        torch.cuda.synchronize()

        self.kv_cache = kv_cache
        self.graphs[length] = (graph, static_embeds, static_seq_len, static_logits)


def enable(model, step: int, max_length: int) -> None:
    """Replay T3's prefill from graphs captured now, in steps of step tokens up to max_length.

    Must run after a generation, which creates T3's patched model and KV cache.
    """
    t3 = model.t3
    variants = t3_module._initial_forward_pass_variants
    graphed = GraphedPrefill(variants[EAGER_BACKEND], step, max_length)
    graphed.warm(
        (t3.backend_cache_params["max_batch_size"], None, t3.cfg.hidden_size),
        t3.patched_model.dtype,
        t3.patched_model.device,
        t3.backend_cache,
        t3.patched_model,
    )
    variants[EAGER_BACKEND] = graphed
