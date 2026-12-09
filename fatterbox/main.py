#!/usr/bin/env python3
"""
Wyoming Protocol wrapper for Chatterbox TTS
Entry point and CLI setup.
"""
import argparse
import asyncio
import logging
from functools import partial
from pathlib import Path

import uvicorn
from wyoming.server import AsyncServer

from .openapi import create_api
from .handler import ChatterboxEventHandler
from .model import apply_vram_limit, load_model
from .voices import VoiceRegistry, precondition_voices, load_voices, create_wyoming_info
from .utils import get_env_str, get_env_float, get_env_int, get_env_bool

_LOGGER = logging.getLogger(__name__)

MANUAL_GRAPHS_BACKEND = "cudagraphs-manual"

async def run_wyoming_server(args, model, voices, wyoming_info_factory):
    """Run Wyoming protocol server."""
    _LOGGER.info(f"Starting Wyoming server on tcp://{args.wyoming_host}:{args.wyoming_port}")
    uri = f"tcp://{args.wyoming_host}:{args.wyoming_port}"
    server = AsyncServer.from_uri(uri)
    
    await server.run(
        partial(
            ChatterboxEventHandler,
            wyoming_info_factory,
            model,
            voices
        )
    )


async def run_fastapi_server(args, model, voices):
    """Run FastAPI REST API server."""
    app = create_api(model, voices, args.voices_dir, args.precondition_on_start)
    
    host = args.openapi_host
    port = args.openapi_port
    
    _LOGGER.info(f"Starting OpenAPI server on {host}:{port}")
    _LOGGER.info(f"OpenAPI endpoints:")
    _LOGGER.info(f"  - POST http://{host}:{port}/v1/audio/speech (streaming)")
    _LOGGER.info(f"  - GET  http://{host}:{port}/v1/voices")
    _LOGGER.info(f"  - GET  http://{host}:{port}/v1/info")
    _LOGGER.info(f"API documentation: http://{host}:{port}/docs")
    
    # Run uvicorn server
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info" if not args.debug else "debug"
    )
    server = uvicorn.Server(config)
    await server.serve()


async def main():
    """Main entry point - runs both Wyoming and OpenAPI servers by default."""
    parser = argparse.ArgumentParser(description="Fatterbox: Wyoming + OpenAPI Chatterbox TTS Server")
    
    # Wyoming server options
    parser.add_argument("--wyoming-host", 
                       default=get_env_str("FATTERBOX_WYOMING_HOST", "0.0.0.0"),
                       help="Wyoming server host (default: 0.0.0.0, env: FATTERBOX_WYOMING_HOST)")
    parser.add_argument("--wyoming-port", type=int, 
                       default=get_env_int("FATTERBOX_WYOMING_PORT", 10200),
                       help="Wyoming server port (default: 10200, env: FATTERBOX_WYOMING_PORT)")
    
    # OpenAPI server options
    parser.add_argument("--openapi-host", 
                       default=get_env_str("FATTERBOX_OPENAPI_HOST", "0.0.0.0"),
                       help="OpenAPI server host (default: 0.0.0.0, env: FATTERBOX_OPENAPI_HOST)")
    parser.add_argument("--openapi-port", type=int, 
                       default=get_env_int("FATTERBOX_OPENAPI_PORT", 8000),
                       help="OpenAPI server port (default: 8000, env: FATTERBOX_OPENAPI_PORT)")
    
    # Common options
    parser.add_argument("--voices-dir", type=Path, 
                       default=Path(get_env_str("FATTERBOX_VOICES_DIR", "./voices")),
                       help="Directory containing voice reference .wav files (default: ./voices, env: FATTERBOX_VOICES_DIR)")
    parser.add_argument("--model-dir", type=Path,
                       default=Path(get_env_str("FATTERBOX_MODEL_DIR", "./models")),
                       help="Directory holding the model weights; missing files are downloaded into it (default: ./models, env: FATTERBOX_MODEL_DIR)")
    parser.add_argument("--device",
                       default=get_env_str("FATTERBOX_DEVICE", "cuda"),
                       choices=["cuda", "cpu"],
                       help="Device to run model on (default: cuda, env: FATTERBOX_DEVICE)")
    parser.add_argument("--dtype", 
                       default=get_env_str("FATTERBOX_DTYPE", "float32"),
                       choices=["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"],
                       help="Model precision (bf16 recommended for RTX 30xx/40xx) (default: float32, env: FATTERBOX_DTYPE)")
    parser.add_argument("--backend", 
                       default=get_env_str("FATTERBOX_BACKEND", MANUAL_GRAPHS_BACKEND),
                       choices=["cudagraphs-manual", "cudagraphs", "eager", "inductor"],
                       help="Generation backend (cudagraphs-manual is fastest) (default: cudagraphs-manual, env: FATTERBOX_BACKEND)")
    parser.add_argument("--vram-limit-mib", type=int,
                       default=get_env_int("FATTERBOX_VRAM_LIMIT_MIB", 0),
                       help="Cap PyTorch's GPU allocator at this many MiB; 0 means no cap (default: 0, env: FATTERBOX_VRAM_LIMIT_MIB)")
    parser.add_argument("--s3gen-graph-step-frames", type=int,
                       default=get_env_int("FATTERBOX_S3GEN_GRAPH_STEP_FRAMES", 0),
                       help="Replay S3Gen's decoder from CUDA graphs, padding inputs up to multiples of this many mel frames; 0 disables (default: 0, env: FATTERBOX_S3GEN_GRAPH_STEP_FRAMES)")
    parser.add_argument("--s3gen-graph-max-frames", type=int,
                       default=get_env_int("FATTERBOX_S3GEN_GRAPH_MAX_FRAMES", 1600),
                       help="Longest S3Gen decoder input given a graph; longer inputs run unpadded without one (default: 1600, env: FATTERBOX_S3GEN_GRAPH_MAX_FRAMES)")
    parser.add_argument("--t3-compile",
                       dest="t3_compile",
                       action="store_true",
                       default=get_env_bool("FATTERBOX_T3_COMPILE", False),
                       help="Compile T3's token step with inductor and capture every bucket at startup; cudagraphs-manual only (default: false, env: FATTERBOX_T3_COMPILE)")
    parser.add_argument("--t3-prefill-graph-step", type=int,
                       default=get_env_int("FATTERBOX_T3_PREFILL_GRAPH_STEP", 0),
                       help="Replay T3's prefill from CUDA graphs, padding prompts up to multiples of this many tokens; 0 disables (default: 0, env: FATTERBOX_T3_PREFILL_GRAPH_STEP)")
    parser.add_argument("--t3-prefill-graph-max-length", type=int,
                       default=get_env_int("FATTERBOX_T3_PREFILL_GRAPH_MAX_LENGTH", 320),
                       help="Longest T3 prompt given a prefill graph; longer prompts run unpadded without one (default: 320, env: FATTERBOX_T3_PREFILL_GRAPH_MAX_LENGTH)")
    
    # TTS Generation Parameters
    parser.add_argument("--exaggeration", type=float, 
                       default=get_env_float("FATTERBOX_EXAGGERATION", 0.5),
                       help="Emotional expressiveness (0.0=flat, 0.5=normal, 2.0=exaggerated) (default: 0.5, env: FATTERBOX_EXAGGERATION)")
    parser.add_argument("--cfg-weight", type=float, 
                       default=get_env_float("FATTERBOX_CFG_WEIGHT", 0.5),
                       help="Voice adherence/pacing control (0.0-1.0, lower=expressive, higher=literal) (default: 0.5, env: FATTERBOX_CFG_WEIGHT)")
    parser.add_argument("--temperature", type=float, 
                       default=get_env_float("FATTERBOX_TEMPERATURE", 0.8),
                       help="Randomness/creativity (0.05-5.0, higher=more varied) (default: 0.8, env: FATTERBOX_TEMPERATURE)")
    parser.add_argument("--seed", type=int, 
                       default=get_env_int("FATTERBOX_SEED", 0),
                       help="Random seed for reproducibility (0=random) (default: 0, env: FATTERBOX_SEED)")
    parser.add_argument("--top-p", type=float, 
                       default=get_env_float("FATTERBOX_TOP_P", 1.0),
                       help="Nucleus sampling top-p (0.0-1.0) (default: 1.0, env: FATTERBOX_TOP_P)")
    parser.add_argument("--min-p", type=float, 
                       default=get_env_float("FATTERBOX_MIN_P", 0.0),
                       help="Nucleus sampling min-p (0.0-1.0) (default: 0.0, env: FATTERBOX_MIN_P)")
    parser.add_argument("--max-new-tokens", type=int, 
                       default=get_env_int("FATTERBOX_MAX_NEW_TOKENS", 4096),
                       help="Max audio tokens (25≈1sec, max 4096) (default: 4096, env: FATTERBOX_MAX_NEW_TOKENS)")
    parser.add_argument("--n-timesteps", type=int, 
                       default=get_env_int("FATTERBOX_N_TIMESTEPS", 10),
                       help="Diffusion steps for flow matching (default: 10, env: FATTERBOX_N_TIMESTEPS)")
    parser.add_argument("--flow-cfg-scale", type=float, 
                       default=get_env_float("FATTERBOX_FLOW_CFG_SCALE", 1.0),
                       help="CFG scale for mel decoder (default: 1.0, env: FATTERBOX_FLOW_CFG_SCALE)")
    
    parser.add_argument("--precondition-on-start",
                       dest="precondition_on_start",
                       action="store_true",
                       default=get_env_bool("FATTERBOX_PRECONDITION_ON_START", False),
                       help="At startup, transcode .mp3 sources to .wav and generate missing or outdated .pt files (default: false, env: FATTERBOX_PRECONDITION_ON_START)")

    parser.add_argument("--debug", 
                       action="store_true",
                       default=get_env_bool("FATTERBOX_DEBUG", False),
                       help="Enable debug logging (env: FATTERBOX_DEBUG)")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    
    _LOGGER.info("="*60)
    _LOGGER.info("Fatterbox TTS Server - Wyoming + OpenAPI")
    _LOGGER.info("="*60)
    
    # Log generation parameters
    _LOGGER.info(f"Generation parameters:")
    _LOGGER.info(f"  exaggeration: {args.exaggeration}")
    _LOGGER.info(f"  cfg_weight: {args.cfg_weight}")
    _LOGGER.info(f"  temperature: {args.temperature}")
    _LOGGER.info(f"  seed: {args.seed}")
    _LOGGER.info(f"  top_p: {args.top_p}")
    _LOGGER.info(f"  min_p: {args.min_p}")
    
    # The cap has to be in place before the model allocates anything
    if args.vram_limit_mib > 0 and args.device == "cuda":
        apply_vram_limit(args.vram_limit_mib)

    t3_compile_step = args.t3_compile and args.backend == MANUAL_GRAPHS_BACKEND
    if args.t3_compile and not t3_compile_step:
        _LOGGER.warning(f"--t3-compile only applies to the {MANUAL_GRAPHS_BACKEND} backend; ignoring it")

    # Load model
    model = load_model(
        args.model_dir,
        args.device,
        args.dtype,
        args.s3gen_graph_step_frames,
        args.s3gen_graph_max_frames,
        t3_compile_step,
        args.t3_prefill_graph_step,
        args.t3_prefill_graph_max_length,
    )
    
    # Store backend preference and generation params on model
    model._wyoming_backend = args.backend
    model._wyoming_gen_params = {
        "exaggeration": args.exaggeration,
        "cfg_weight": args.cfg_weight,
        "temperature": args.temperature,
        "seed": args.seed if args.seed > 0 else None,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "max_new_tokens": args.max_new_tokens,
        "n_timesteps": args.n_timesteps,
        "flow_cfg_scale": args.flow_cfg_scale,
    }
    
    # Create voices directory if it doesn't exist
    args.voices_dir.mkdir(parents=True, exist_ok=True)
    
    # Backfill derived voice files before discovery, so anything written here is picked up
    if args.precondition_on_start:
        precondition_voices(args.voices_dir, model, args.exaggeration)
    else:
        _LOGGER.info("Startup preconditioning disabled (set FATTERBOX_PRECONDITION_ON_START=true to enable)")

    # Load voices into a registry so a reload can swap the whole snapshot
    voices = VoiceRegistry(load_voices(args.voices_dir))

    # Rebuilt per Describe rather than baked once, so reloads are visible
    wyoming_info_factory = lambda: create_wyoming_info(voices)
    
    # Run both servers concurrently
    _LOGGER.info("="*60)
    await asyncio.gather(
        run_wyoming_server(args, model, voices, wyoming_info_factory),
        run_fastapi_server(args, model, voices)
    )


if __name__ == "__main__":
    asyncio.run(main())
