"""Model loading and initialization for Chatterbox TTS."""
import logging
import os
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import perth
import torch
from chatterbox.tts import ChatterboxTTS, REPO_ID
from huggingface_hub import hf_hub_download

from . import s3gen_graphs, t3_compile, t3_prefill_graphs

_LOGGER = logging.getLogger(__name__)

# The files ChatterboxTTS.from_pretrained fetches; from_local expects all of them
MODEL_FILES = (
    "ve.safetensors",
    "t3_cfg.safetensors",
    "s3gen.safetensors",
    "tokenizer.json",
    "conds.pt",
)


@lru_cache(maxsize=1)
def load_model(
    model_dir: Path,
    device: str = "cuda",
    dtype: str = "float32",
    s3gen_graph_step_frames: int = 0,
    s3gen_graph_max_frames: int = 0,
    t3_compile_step: bool = False,
    t3_prefill_graph_step: int = 0,
    t3_prefill_graph_max_length: int = 0,
):
    """Load Chatterbox TTS model (cached).

    A positive s3gen_graph_step_frames replays S3Gen's decoder from CUDA graphs
    captured here, one per step up to s3gen_graph_max_frames.

    t3_compile_step compiles T3's token step with inductor and captures it for
    every sequence-length bucket here, so no request waits on a compile.

    A positive t3_prefill_graph_step replays T3's prefill from CUDA graphs
    captured here, one per step up to t3_prefill_graph_max_length tokens.
    """
    _LOGGER.info(f"Loading Chatterbox TTS model on {device} with dtype {dtype}...")

    _disable_watermarker()

    # Load model
    model = ChatterboxTTS.from_local(ensure_weights(model_dir), device)
    
    # Convert to specified dtype if not float32
    if dtype.lower() not in ["float32", "fp32"]:
        _convert_model_dtype(model, dtype)
    
    if device == "cuda" and s3gen_graph_step_frames > 0:
        s3gen_graphs.enable(model, s3gen_graph_step_frames, s3gen_graph_max_frames, device)

    compile_t3 = device == "cuda" and t3_compile_step
    if compile_t3:
        t3_compile.enable()

    # Warmup for cudagraphs (recommended by Chatterbox docs)
    if device == "cuda":
        _warmup_model(model)

    if compile_t3:
        t3_compile.capture_all_buckets(model)

    if device == "cuda" and t3_prefill_graph_step > 0:
        t3_prefill_graphs.enable(model, t3_prefill_graph_step, t3_prefill_graph_max_length)
    
    _LOGGER.info("Model loaded successfully")
    return model


def ensure_weights(model_dir: Path) -> Path:
    """Download any model files missing from model_dir and return it.

    Files already present are used as-is and never re-checked against the hub,
    so a populated directory loads with no network access.
    """
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.ismount(model_dir):
        _LOGGER.warning(
            f"{model_dir} is not a mounted volume; model weights will be "
            f"re-downloaded whenever the container is recreated"
        )

    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if not missing:
        _LOGGER.info(f"Using model weights from {model_dir}")
        return model_dir

    # hf_hub_download stages each file under model_dir/.cache and moves it into
    # place when complete, so an interrupted download never leaves a partial file
    # that the is_file() check above would accept
    for name in missing:
        _LOGGER.info(f"Downloading {name} from {REPO_ID} into {model_dir}...")
        hf_hub_download(repo_id=REPO_ID, filename=name, local_dir=model_dir)

    return model_dir


class _PassThroughWatermarker:
    """Stands in for Perth's watermarker and returns audio unchanged."""

    def apply_watermark(self, audio, *args, **kwargs):
        return audio


def _disable_watermarker():
    """Make ChatterboxTTS construct a pass-through instead of Perth's watermarker.

    ChatterboxTTS.__init__ looks up perth.PerthImplicitWatermarker when it is
    called, so this must run before the model is constructed. It also keeps
    Perth's own network from being loaded at all.
    """
    perth.PerthImplicitWatermarker = _PassThroughWatermarker
    _LOGGER.info("Audio watermarking disabled")


def _convert_model_dtype(model, dtype: str):
    """Convert model to specified dtype."""
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype.lower())
    
    if torch_dtype:
        _LOGGER.info(f"Converting model to {torch_dtype}...")
        # Use the recommended t3_to pattern from Chatterbox docs
        model.t3.to(dtype=torch_dtype)
        model.conds.t3.to(dtype=torch_dtype)
        torch.cuda.empty_cache()
        _LOGGER.info(f"Model converted to {torch_dtype}")


def _warmup_model(model):
    """Warmup model with cudagraphs optimization."""
    _LOGGER.info("Warming up model with cudagraphs optimization...")
    # First warmup call sets up the cudagraph
    model.generate(
        "Warmup for cudagraphs optimization.", 
        t3_params={"generate_token_backend": "cudagraphs-manual"}
    )
    # Second call runs at full speed
    model.generate(
        "Second warmup for full cudagraphs speed.",
        t3_params={"generate_token_backend": "cudagraphs-manual"}
    )
    _LOGGER.info("Warmup complete - cudagraphs ready")


# Serialises every mutation of model.conds. Both conditioning and generation
# assign it, and on-demand conditioning runs while requests are in flight.
MODEL_LOCK = threading.RLock()

MIB = 1024 * 1024
FULL_DEVICE = 1.0


def apply_vram_limit(limit_mib: int) -> None:
    """Cap PyTorch's caching allocator at limit_mib on the current CUDA device.

    The cap covers everything the caching allocator owns: tensors, the CUDA
    graph pools, and the cuBLAS and cuDNN workspaces. The CUDA context, library
    handles and loaded kernel images sit outside it, and with lazy module
    loading that outside share grows as kernels first run, so nvidia-smi shows
    the process a few hundred MiB above the cap and the gap is not fixed. An
    allocation past the cap raises torch.OutOfMemoryError in this process
    rather than taking memory other tenants of a shared GPU are using.
    """
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    fraction = min(limit_mib * MIB / total, FULL_DEVICE)
    torch.cuda.set_per_process_memory_fraction(fraction)
    _LOGGER.info(
        f"VRAM limit: {limit_mib} MiB for the caching allocator "
        f"({fraction:.1%} of {total // MIB} MiB)"
    )


@contextmanager
def gpu_memory_report(label: str):
    """Log this process's peak GPU memory for the enclosed generation.

    Must be entered while holding MODEL_LOCK, since the peak counters are
    process-wide and would otherwise mix concurrent generations. The report is
    written on failure too, so an out-of-memory error logs how far it got.

    The enclosed block is expected to release CUDA memory before it exits, so
    the at-rest figures are what this process and the device hold between
    generations, and the swing is how far the peak rose above them.
    """
    if not torch.cuda.is_available():
        yield
        return

    torch.cuda.reset_peak_memory_stats()
    try:
        yield
    finally:
        # After a sticky CUDA error these calls fail too, and raising here
        # would replace the generation's own exception
        try:
            peak_allocated = torch.cuda.max_memory_allocated() // MIB
            peak_reserved = torch.cuda.max_memory_reserved() // MIB
            rest_reserved = torch.cuda.memory_reserved() // MIB
            free, total = torch.cuda.mem_get_info()
            _LOGGER.info(
                f"{label} GPU peak: {peak_allocated} MiB allocated, {peak_reserved} MiB reserved "
                f"(+{peak_reserved - rest_reserved} MiB over rest); at rest: {rest_reserved} MiB reserved, "
                f"device {(total - free) // MIB}/{total // MIB} MiB in use"
            )
        except Exception as e:
            _LOGGER.warning(f"{label} GPU memory report unavailable: {e}")


def release_cuda_memory() -> None:
    """Wait for queued GPU work and return cached blocks to the device.

    Must be called with MODEL_LOCK held: synchronizing or emptying the cache
    from one thread while another is capturing a CUDA graph invalidates the
    capture. Never raises, so it is safe in a finally block.
    """
    if not torch.cuda.is_available():
        return

    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as e:
        _LOGGER.warning(f"Could not release CUDA memory: {e}")
