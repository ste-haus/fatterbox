"""Fuse T3's per-token step with torch.compile and replay the fused kernels from CUDA graphs.

Chatterbox's cudagraphs-manual backend already records each token step as one
CUDA graph, so the CPU has nothing left to remove; the step is GPU-bound. Of
its roughly 1,500 kernels, about 1,150 are small elementwise and reduction ops
(norms, rotary embeddings, activations, residual adds, sampling), each short
enough that per-kernel overhead dominates. Inductor fuses them into a few
Triton kernels per layer, and the graph then records those instead.

The manual backend captures one graph per sequence-length bucket. Inductor
compiles each bucket separately, which takes tens of seconds, so every bucket
is compiled and captured at startup rather than on the first request to reach
it. The graphs share one memory pool, since only one replays at a time.

Fused bf16 arithmetic rounds differently and inductor samples with its own
random generator, so the speech differs from the eager kernels the way two
runs of the same text already differ.
"""
import logging
import time

import torch
import chatterbox.models.t3.t3 as t3_module
from chatterbox.models.t3.t3_cuda_graphs import TOKEN_LIMIT, T3StepCUDAGraphWrapper, get_next_bucket

_LOGGER = logging.getLogger(__name__)

WARMUP_RUNS = 2
MIB = 1024 * 1024


def bucket_keys() -> list:
    """Every bucket the cudagraphs-manual loop can ask for, smallest first."""
    return sorted({get_next_bucket(position) for position in range(1, TOKEN_LIMIT + 1)})


class CompiledStepGraphs(T3StepCUDAGraphWrapper):
    """Captures the compiled token step, compiling it before each capture, into one shared pool."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = torch.cuda.graph_pool_handle()

    def _step_args(self, static, generated_ids, bucket_key):
        return (
            static["speech_embedding_cache"],
            static["output_logits"],
            static["i_tensor"],
            static["batch_idx"],
            static["speech_pos_embedding_cache"],
            generated_ids,
            static["cfg_weight"],
            static["temperature"],
            self.repetition_penalty_processor,
            self.min_p_warper,
            self.top_p_warper,
            self.patched_model,
            self.kv_cache,
            static["stride_length"],
            bucket_key,
            self.alignment_stream_analyzer,
        )

    # Every tensor the step sees must be an inference tensor, as during a
    # generation, or the compiled step's guards fail and it recompiles mid-capture
    @torch.inference_mode()
    def _capture_graph_for_bucket(
        self,
        bucket_key,
        speech_embedding_cache,
        output_logits,
        i_tensor,
        batch_idx,
        speech_pos_embedding_cache,
        generated_ids,
        cfg_weight,
        temperature,
        stride_length,
        max_position=None,
    ) -> None:
        static = {
            "speech_embedding_cache": speech_embedding_cache.clone(),
            "output_logits": output_logits.clone(),
            "i_tensor": i_tensor.clone(),
            "batch_idx": batch_idx.clone(),
            "speech_pos_embedding_cache": speech_pos_embedding_cache.clone(),
            "generated_ids": generated_ids,
            "cfg_weight": cfg_weight,
            "temperature": temperature,
            "stride_length": stride_length,
            "max_position": bucket_key,
        }

        # Compile and warm up on a side stream, as capture requires. The warmup
        # writes one KV slot past the prompt, which the next generation's cache
        # reset clears
        started = time.perf_counter()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(WARMUP_RUNS):
                self.generate_token(*self._step_args(static, generated_ids.clone(), bucket_key))
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        compiled = time.perf_counter()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            static["out_1"], static["out_2"] = self.generate_token(
                *self._step_args(static, static["generated_ids"], bucket_key)
            )
        torch.cuda.synchronize()

        self._bucket_graphs[bucket_key] = graph
        self._bucket_static_tensors[bucket_key] = static
        self._captured_buckets.add(bucket_key)
        _LOGGER.info(
            f"T3 bucket {bucket_key}: compiled in {compiled - started:.1f}s, "
            f"captured in {time.perf_counter() - compiled:.1f}s"
        )


def enable() -> None:
    """Make the cudagraphs-manual backend capture a compiled token step.

    Must run before the first generation, which creates the graph wrapper.
    """
    t3_module.generate_t3_token = torch.compile(
        t3_module.generate_t3_token,
        backend="inductor",
        fullgraph=True,
        options={"triton.cudagraphs": False},
    )
    t3_module.T3StepCUDAGraphWrapper = CompiledStepGraphs
    _LOGGER.info("T3 token step will be compiled with inductor")


@torch.inference_mode()
def capture_all_buckets(model) -> None:
    """Capture every bucket not captured yet, reusing a captured bucket's inputs.

    Must run after a generation has captured the first bucket.
    """
    wrapper = model.t3.cudagraph_wrapper
    started = time.perf_counter()
    template = wrapper._bucket_static_tensors[min(wrapper._captured_buckets)]

    for bucket_key in bucket_keys():
        if bucket_key in wrapper._captured_buckets:
            continue
        wrapper._capture_graph_for_bucket(
            bucket_key,
            template["speech_embedding_cache"],
            template["output_logits"],
            template["i_tensor"],
            template["batch_idx"],
            template["speech_pos_embedding_cache"],
            template["generated_ids"].clone(),
            template["cfg_weight"],
            template["temperature"],
            template["stride_length"],
            bucket_key,
        )

    _LOGGER.info(
        f"Captured {len(wrapper._captured_buckets)} compiled T3 buckets in {time.perf_counter() - started:.1f}s; "
        f"{torch.cuda.memory_reserved() // MIB} MiB reserved"
    )
