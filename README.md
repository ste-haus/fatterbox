# Fatterbox

Self-hosted text-to-speech with voice cloning, speaking both the **Wyoming protocol** (for Home Assistant) and an **OpenAI-compatible HTTP API** — from a single process, on one GPU.

Built on [rsxdalv's optimized Chatterbox implementation](https://github.com/rsxdalv/chatterbox/tree/faster).

- **Streaming by default** — text is split into sentences and synthesized progressively, so playback starts before the full passage is rendered. Minimal time-to-first-word.
- **Clone a voice from a single audio file** — drop a `.wav` or `.mp3` in a directory and it becomes a named voice.
- **Precondition for speed** — cache the expensive part of cloning to disk, so it isn't recomputed on every request.

---

## Contents

- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Voices](#voices)
- [Configuration](#configuration)
- [Text Normalization](#text-normalization)
- [API Reference](#api-reference)
- [Home Assistant](#home-assistant)
- [Performance](#performance)

---

## Requirements

- An NVIDIA GPU with CUDA capability, and [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed
- Docker
- At least one voice file (see [Voices](#voices))

**VRAM**

| Precision | Minimum |
|---|---|
| FP32 | ~4.5 GB |
| FP16 / BF16 | ~3.5 GB *(recommended)* |

Measured on an RTX 3090. Expect spikes when generating long sentences without punctuation, since chunking has nothing to split on.

---

## Quick Start

**1. Add a voice.** Any clear speech sample works — a few seconds is enough.

```bash
mkdir -p voices
cp ~/somewhere/Jake.wav voices/
```

**2. Run it.**

```bash
docker run --gpus all \
  -v ./voices:/chatter/voices \
  -v ./models:/chatter/models \
  -p 10200:10200 \
  -p 8000:8000 \
  docker.io/justinlime/fatterbox:v0.1.0
```

The first start downloads about 3 GB of model weights into `./models`; later starts load them from there with no network access. Without the `models` mount the container still works, but downloads the weights again every time it is recreated.

**3. Say something.**

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello, this is a test.", "voice": "Jake"}' \
  --output speech.wav
```

That's it — `Jake.wav` became the voice `"Jake"`. Two servers are now listening:

| Server | Address | For |
|---|---|---|
| Wyoming | `tcp://0.0.0.0:10200` | Home Assistant |
| HTTP | `http://0.0.0.0:8000` | OpenAI-compatible clients, plus `/docs` |

To build the image yourself instead: `docker build -t fatterbox .`, then use `fatterbox` in place of the image above.

---

## Voices

Every file in the voices directory becomes a voice **named after its stem** — `Jake.wav` → `"Jake"`.

### File types

| Extension | What it is | Notes |
|---|---|---|
| `.mp3` | Source audio | Must be transcoded to `.wav` before use — see [Preconditioning](#preconditioning) |
| `.wav` | Reference audio | Usable directly. Conditioning is re-extracted on **every** generation call |
| `.pt` | Preconditioned voice | A serialized Chatterbox `Conditionals`. Conditioning already done — the fast path |

When both `Jake.wav` and `Jake.pt` exist, the `.pt` wins and the `.wav` is kept so the `.pt` can be regenerated from it.

```
voices/
  Jake.wav          reference audio
  Jake.pt           conditioned — used for generation
  archived/         superseded files, ignored by discovery
```

> **Why preconditioning is worth it.** `.wav` generation re-extracts the speaker conditioning on every call — and because streaming synthesizes sentence by sentence, a five-sentence request conditions five times. A `.pt` does it zero times.

### One `.pt` covers every exaggeration

Conditioning derives the speaker embedding and prompt tokens from the audio; none of that depends on exaggeration. Exaggeration is stored separately as a single `emotion_adv` scalar, which Chatterbox swaps per request.

So a voice never needs more than one `.pt`, and the value it was conditioned at is **informational only** — it's logged at startup and reported by `/v1/voices`, but it doesn't limit what a request can ask for.

### Preconditioning

Set `FATTERBOX_PRECONDITION_ON_START=true` to bring the voices directory up to date at startup, before either server accepts traffic. **Off by default.**

The pipeline is `.mp3` → `.wav` → `.pt`:

1. Every `.mp3` without a current `.wav` is transcoded with `ffmpeg` to **mono 16-bit PCM at 24 kHz** — the model's native rate and the rate Chatterbox reads reference audio at, so nothing is resampled twice.
2. Every `.wav` without a matching `.pt` is conditioned in place.
3. Any derived file older than its source is regenerated, and the file it replaces is moved to `voices/archived/` with a date stamp. Touching a `.mp3` cascades through both stages.

It reuses the already-loaded model, so it costs no extra VRAM and is a handful of forward passes over a short clip — not another model load. Elapsed time is logged per voice.

Each stage writes to a `.partial` file and renames on success, so an interrupted run never leaves a truncated `.wav` or `.pt`, and a voice always keeps its last working file. Failures are logged and skipped; they never block startup.

> `ffmpeg` must be on `PATH` for `.mp3` transcoding. The Docker image includes it.

### Adding voices without a restart

Voices are discovered once at startup. To pick up files added since:

```bash
curl -X POST http://localhost:8000/v1/voices/reload
```

Call it **after the file finishes copying.** Fatterbox deliberately does not watch the directory: a partially copied `.wav` is indistinguishable from a complete one, and conditioning it would write a corrupt `.pt` that then takes precedence over the `.wav`. Your calling the endpoint *is* the signal that the file is whole.

### Conditioning by hand

`scripts/condition_voice.py` produces a `.pt` out-of-band. Dependencies are declared inline, so `uv` handles the rest:

```bash
uv run --no-project scripts/condition_voice.py voices/Jake.wav
uv run --no-project scripts/condition_voice.py voices/Jake.wav -o voices/alt-Jake.pt
```

> `-e/--exaggeration` sets the `emotion_adv` value stored in the file, but Chatterbox overrides it per request, so it has no effect on output. It exists for parity with the on-disk format.

---

## Configuration

Everything is an environment variable prefixed with `FATTERBOX_`. Each also has a matching `--kebab-case` CLI flag.

### Servers

| Variable | Default | Description |
|---|---|---|
| `FATTERBOX_WYOMING_HOST` | `0.0.0.0` | Wyoming bind address |
| `FATTERBOX_WYOMING_PORT` | `10200` | Wyoming port |
| `FATTERBOX_OPENAPI_HOST` | `0.0.0.0` | HTTP bind address |
| `FATTERBOX_OPENAPI_PORT` | `8000` | HTTP port |
| `FATTERBOX_VOICES_DIR` | `./voices` | Where voice files live |
| `FATTERBOX_MODEL_DIR` | `./models` | Where model weights live; any missing files are downloaded here at startup |
| `FATTERBOX_PRECONDITION_ON_START` | `false` | Transcode `.mp3` and generate missing `.pt` at startup |
| `FATTERBOX_DEBUG` | `false` | Debug logging |

### Model

| Variable | Default | Description |
|---|---|---|
| `FATTERBOX_DEVICE` | `cuda` | `cuda` or `cpu` |
| `FATTERBOX_DTYPE` | `float32` | `float32`, `fp16`, `bf16` — **`bf16` recommended** |
| `FATTERBOX_BACKEND` | `cudagraphs-manual` | Generation backend; the default is fastest |
| `FATTERBOX_VRAM_LIMIT_MIB` | `0` | Cap PyTorch's GPU allocator at this many MiB; `0` means no cap |
| `FATTERBOX_S3GEN_GRAPH_STEP_FRAMES` | `0` | Replay S3Gen's decoder from CUDA graphs, padding inputs up to multiples of this many mel frames; `0` disables. See [S3Gen decoder graphs](#s3gen-decoder-graphs) |
| `FATTERBOX_S3GEN_GRAPH_MAX_FRAMES` | `1600` | Longest decoder input given a graph; longer inputs run unpadded without one |
| `FATTERBOX_T3_COMPILE` | `false` | Compile T3's token step with inductor and capture every sequence-length bucket at startup; `cudagraphs-manual` only. See [Compiled T3 step](#compiled-t3-step) |
| `FATTERBOX_T3_PREFILL_GRAPH_STEP` | `0` | Replay T3's prefill from CUDA graphs, padding prompts up to multiples of this many tokens; `0` disables. See [T3 prefill graphs](#t3-prefill-graphs) |
| `FATTERBOX_T3_PREFILL_GRAPH_MAX_LENGTH` | `320` | Longest T3 prompt given a prefill graph; longer prompts run unpadded without one |

### S3Gen decoder graphs

S3Gen turns T3's speech tokens into a mel spectrogram with 10 flow-matching passes, and each pass launches roughly 1,800 kernels. On a slow CPU issuing those launches takes longer than the GPU needs to run them: on a 3090 behind a 2.2 GHz Broadwell, the decoder took about 950 ms whatever the sentence's length, of which the GPU was busy for 300 to 480 ms. A CUDA graph records the launches once and replays them as one operation, which leaves only the GPU time.

A graph is fixed to the tensor sizes it was captured at. With `FATTERBOX_S3GEN_GRAPH_STEP_FRAMES` set, the decoder's input is padded along its time axis up to the next multiple of the step, and a graph is captured at startup for every step up to `FATTERBOX_S3GEN_GRAPH_MAX_FRAMES`. The input is the voice's reference (up to 10 s, 500 frames) plus 2 frames per speech token, so 1600 frames covers about 22 s of speech in a single chunk. A longer input runs eagerly, unpadded.

The step trades waste against setup. Every padded frame costs the decoder about 0.8 ms, so a reply wastes half a step on average, about 25 ms at a step of 64. A smaller step means more graphs: on the 3090, 25 graphs at a step of 64 took about 30 s to capture at startup and added about 450 MiB of reserved VRAM. The graphs share one memory pool, sized by the largest, so VRAM grows little with their number.

Padding changes the output slightly. The padded frames are masked, but they reach the real frames through the decoder's convolutions, so audio differs from the eager path for some lengths and is bit-identical for others. Listen before enabling it.

S3Gen's mask helper checks for fully masked rows with `.item()`, which a graph capture cannot contain, so enabling the graphs also replaces it with an equivalent that stays on the GPU.

### Compiled T3 step

T3 generates speech tokens one at a time, and the `cudagraphs-manual` backend already replays each step from a CUDA graph, so the step is bound by the GPU, not the CPU. On a 3090 a step ran about 1,500 kernels in 4.8 ms of GPU time. About 1,150 of those are small elementwise and reduction ops (norms, rotary embeddings, activations, residual adds, sampling) that each finish in a couple of microseconds, so per-kernel overhead is most of their cost. With `FATTERBOX_T3_COMPILE` set, the step is compiled with inductor, which fuses them into a few Triton kernels per layer, and the manual backend's graphs record those instead. On the 3090 a token went from 5.4 ms to 3.8–4.0 ms, about 150 ms off a 100-token reply and 350 ms off a 240-token one.

The manual backend keeps one graph per 250-position bucket, six in all, and inductor compiles each bucket it has not seen. That takes up to a minute, so every bucket is compiled and captured at startup instead of on the first request to reach it, and they share one memory pool since only one replays at a time. On the 3090 that added about 95 s to startup with an empty compile cache and about 45 s with a warm one. Inductor caches compiled kernels under `TORCHINDUCTOR_CACHE_DIR`, `/tmp/torchinductor_<user>` by default, so point it at a volume that outlives the container to keep restarts on the warm path.

Compiling also uses host memory while it runs. On the 3090 the process's anonymous memory peaked at about 3.0 GiB during a cold start; the container's total also counts page cache from the weights and the compile cache, which can be reclaimed.

The audio is not bit-identical to the uncompiled step. Fused bf16 arithmetic rounds differently, and inductor samples with its own random generator, so the same text comes out the way two runs of it already differ. Listen before enabling it.

### T3 prefill graphs

Before T3 generates its first speech token, it runs the whole prompt through the transformer once to fill the KV cache: the voice conditioning (34 positions for every voice), the sentence's text tokens and the start-of-speech token, twice over for classifier-free guidance. That pass launches several hundred kernels and is bound by the CPU issuing them: on a 3090 behind a 2.2 GHz Broadwell it took about 53 ms for any prompt from 70 to 250 positions. With `FATTERBOX_T3_PREFILL_GRAPH_STEP` set, prompts are padded with zero embeddings up to the next multiple of the step and replayed from a CUDA graph captured at startup, which took the pass to 11–20 ms. A prompt longer than `FATTERBOX_T3_PREFILL_GRAPH_MAX_LENGTH` runs eagerly, unpadded. Text is synthesized a sentence at a time, and a 350-character sentence came to 249 positions, so the default of 320 covers all but unusually long sentences, which run eagerly as before.

The graphs serve every voice, since a voice only changes the values in the prompt, never its length. They share one memory pool, sized by the longest.

T3 is causal, so the padding after the prompt cannot change any real position, but it would still leave two things behind, and the graph undoes both. The first token's logits are read at the last real position, and the KV cache entries the padding wrote are zeroed, so the cache ends up exactly as an unpadded pass leaves it. That matters because the token loop finds where to write next by counting filled cache slots.

Results match the eager pass to bf16 rounding. Matrix multiplies over a padded length can pick different kernels than over the exact length, so some prompt lengths come out bit-identical and others differ in the last bits.

### Sharing a GPU

Every generation logs its peak GPU memory at INFO: what PyTorch allocated and reserved during that chunk, how far the reserved peak rose above what the process holds at rest, and, once its cached blocks were released, what this process still reserves and how much of the whole device is in use. The device figure is taken at rest, not at the peak: the device's own peak is roughly that figure plus the swing. The peaks are absolute levels, so they include the weights and every CUDA graph captured so far. Size `FATTERBOX_VRAM_LIMIT_MIB` from those lines rather than guessing, and leave headroom above the largest reserved peak.

Read the peaks only after a maximum-length request has run. The generation backend captures one CUDA graph per sequence-length bucket, the first time a request reaches that bucket, and each capture keeps a private memory pool for the life of the process. `FATTERBOX_T3_COMPILE` captures every bucket at startup into one shared pool instead, so with it set the peaks are complete once the server is up. Short prompts never reach the larger buckets, so peaks taken from them undersize the cap. A request that needs a bucket the cap has no room for fails each time it is tried, with the error described below. A cap below what loading and warmup need fails at startup, so the container exits and restarts instead of serving.

The cap applies to PyTorch's caching allocator, which owns the model's tensors, the CUDA graph pools, and the cuBLAS and cuDNN workspaces. The CUDA context, library handles and loaded kernel images are outside it. Kernels load lazily, so that outside share grows when a new graph is captured, and `nvidia-smi` shows the process a few hundred MiB above the cap by an amount that is not fixed. An allocation past the cap fails in fatterbox instead of taking memory another process on the same GPU is using.

When a Wyoming synthesis fails, out of memory or otherwise, fatterbox sends a Wyoming `Error` event and no audio. Home Assistant turns that into a failed TTS request, so an engine-level fallback (Chime TTS's fallback platform, for example) can take over. Audio already streamed for earlier sentences is not retracted: a failure after the first chunk still ends in `Error`, and the client decides what to do with the partial clip.

### Generation

| Variable | Default | Range | Description |
|---|---|---|---|
| `FATTERBOX_EXAGGERATION` | `0.5` | 0.0–2.0 | Emotional expressiveness |
| `FATTERBOX_CFG_WEIGHT` | `0.5` | 0.0–1.0 | Voice adherence and pacing |
| `FATTERBOX_TEMPERATURE` | `0.8` | 0.05–5.0 | Randomness |
| `FATTERBOX_SEED` | `0` | | Random seed; `0` means random |
| `FATTERBOX_TOP_P` | `1.0` | 0.0–1.0 | Nucleus sampling |
| `FATTERBOX_MIN_P` | `0.0` | 0.0–1.0 | Minimum probability |
| `FATTERBOX_MAX_NEW_TOKENS` | `4096` | | Max audio tokens (~25 per second) |
| `FATTERBOX_N_TIMESTEPS` | `10` | | Diffusion steps for flow matching |
| `FATTERBOX_FLOW_CFG_SCALE` | `1.0` | | Mel decoder CFG scale |

### Example

```bash
docker run --gpus all \
  -v ./voices:/chatter/voices \
  -v ./models:/chatter/models \
  -p 10200:10200 \
  -p 8000:8000 \
  -e FATTERBOX_DTYPE=bf16 \
  -e FATTERBOX_EXAGGERATION=0.7 \
  -e FATTERBOX_CFG_WEIGHT=0.4 \
  -e FATTERBOX_PRECONDITION_ON_START=true \
  docker.io/justinlime/fatterbox:v0.1.0
```

---

## Text Normalization

Chatterbox reads some text wrongly: "10:24" comes out as "ten thousand twenty four". Both the Wyoming server and the HTTP API rewrite each request's text before it reaches the model (`fatterbox/normalize.py`):

- **Clock times are spoken as 24-hour time.** A twelve-hour time is converted first, so "10:24 PM" and "22:24" both become "22 24 hours". A leading zero is read "oh" ("09:05" → "oh 9 oh 5 hours"), midnight's hour "zero", and a time on the hour "hundred" ("19 hundred hours").
- **Seconds are dropped**, and so is a zone abbreviation right after a time ("10:21:55 AM PST" → "10 21 hours").

Digits stay digits: Chatterbox reads small numbers separated by spaces correctly. Everything else passes through unchanged, including hour-only times ("7 PM"), which read correctly already.

Add a rule only for something the model is heard getting wrong, with tests:

```bash
uv sync
uv run --with pytest python -m pytest tests
```

---

## API Reference

Interactive docs are served at `http://localhost:8000/docs`.

### `POST /v1/audio/speech`

Compatible with OpenAI's endpoint. Responds with streaming WAV via chunked transfer encoding.

| Field | Type | Default | Description |
|---|---|---|---|
| `input` | string | *required* | Text to synthesize. Also accepted as `text` |
| `voice` | string | first voice | Voice name |
| `exaggeration` | float | `FATTERBOX_EXAGGERATION` | Per-request expressiveness |
| `response_format` | string | `wav` | Only `wav` is supported |
| `model`, `speed` | | | Accepted for compatibility; ignored |

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello there.", "voice": "Jake", "exaggeration": 0.9}' \
  --output speech.wav
```

Any voice serves any exaggeration, `.pt` or `.wav`. Wyoming has no per-request exaggeration field, so Wyoming requests always use `FATTERBOX_EXAGGERATION`.

### `GET /v1/voices`

```json
{
  "voices": [
    {"name": "Jake", "exaggeration": 0.5},
    {"name": "Solo", "exaggeration": null}
  ]
}
```

`exaggeration` is what the `.pt` was conditioned at, or `null` for a `.wav`-only voice. Informational — see [One `.pt` covers every exaggeration](#one-pt-covers-every-exaggeration).

### `GET /v1/info`

Sample rate, every voice with its backing file path, and synthesis failures since the process started:

```json
"synthesis": {
  "started_at": "2026-12-05T20:40:00+00:00",
  "failures": 1,
  "last_failure": {
    "at": "2026-12-05T21:02:13+00:00",
    "protocol": "wyoming",
    "error_type": "OutOfMemoryError",
    "error": "CUDA out of memory. Tried to allocate 2.00 MiB. ..."
  }
}
```

A failure is a synthesis that raised, on either server: the Wyoming client got an `Error`, or the HTTP stream was cut off. A client hanging up is not counted. The counters reset on restart, which `started_at` shows, so a poller should alert on an increase rather than on a non-zero value.

### `POST /v1/voices/reload`

Rescans the voices directory. See [Adding voices without a restart](#adding-voices-without-a-restart).

```json
{
  "voices": ["Jake", "Jess"],
  "added": ["Jess"],
  "removed": [],
  "conditioned": 1,
  "elapsed": 3.4
}
```

New files are conditioned only when `FATTERBOX_PRECONDITION_ON_START` is enabled; with it off, a dropped-in `.wav` still becomes a usable voice immediately, just without a `.pt`. Conditioning runs in a worker thread, so in-flight streams keep playing. Both servers pick up the result — Wyoming rebuilds its voice list per `Describe`, so no reconnect is needed.

> **Not part of the OpenAI spec:** `/v1/voices`, `/v1/voices/reload`, and `/v1/info` are Fatterbox conveniences — OpenAI has no voice-discovery endpoint. So are the `exaggeration` field and the `text` alias for `input`. Clients written against them won't port to other OpenAI-compatible servers.

---

## Home Assistant

Add the Wyoming integration and point it at Fatterbox:

- **Host:** your Docker host's IP
- **Port:** `10200`

Voices appear by name, and streaming is advertised so playback starts early.

When Home Assistant streams a reply as the conversation agent writes it, Fatterbox starts speaking each sentence as soon as it is complete rather than waiting for the whole reply. A sentence is released once any text follows it, and the text is normalized and split exactly as a complete reply would be, so a clock time that arrives in two pieces is still read as one. Sentences are generated one at a time in order, so later ones play after earlier ones even while the agent is still writing.

---

## Performance

- **Use `bf16`.** Best balance of speed and VRAM on RTX 30xx/40xx, which have native BF16 support.
- **Keep `cudagraphs-manual`** (the default backend) — it's the fastest.
- **Precondition your voices.** The single biggest win for repeat requests; see [Preconditioning](#preconditioning).
- **Punctuate long text.** Chunking splits on sentence boundaries; without punctuation there's nothing to split on, which delays first audio and spikes VRAM.
- **Lower `EXAGGERATION` and `CFG_WEIGHT`** for more expressive, less literal delivery.
