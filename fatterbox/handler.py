"""Wyoming event handler for Chatterbox TTS."""
import asyncio
import logging
import time

import torch
from chatterbox.tts import Conditionals
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.info import Describe
from wyoming.server import AsyncEventHandler
from wyoming.tts import (Synthesize, SynthesizeChunk, SynthesizeStart,
                         SynthesizeStop, SynthesizeStopped)

from .model import MODEL_LOCK, gpu_memory_report, release_cuda_memory
from .normalize import normalize_text
from .sentence_stream import SentenceBuffer
from .stats import SYNTHESIS_STATS
from .utils import Colors, split_text

_LOGGER = logging.getLogger(__name__)


class ChatterboxEventHandler(AsyncEventHandler):
    """Wyoming event handler for Chatterbox TTS."""
    
    def __init__(self, wyoming_info_factory, model, voices, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wyoming_info_factory = wyoming_info_factory
        self.model = model
        self.voices = voices
        self.sample_rate = model.sr  # Use model's native sample rate
        self.client_id = id(self)
        
        # Streaming input: text arrives in pieces and each complete sentence
        # is queued for a speaker task that runs while more text arrives
        self._stream_buffer = None
        self._stream_queue = None
        self._stream_task = None

    @property
    def is_streaming(self) -> bool:
        return self._stream_task is not None
    
    async def handle_event(self, event) -> bool:
        """Handle Wyoming protocol events."""
        # Send info on Describe event
        if Describe.is_type(event.type):
            # Rebuilt per Describe so a reload is reflected without reconnecting
            await self.write_event(self.wyoming_info_factory().event())
            return True

        # Handle streaming TTS (new protocol)
        if SynthesizeStart.is_type(event.type):
            synth_start = SynthesizeStart.from_event(event)
            self._cancel_stream()
            _LOGGER.info(f"{Colors.CYAN}[Client {self.client_id}] Mode: STREAMING{Colors.RESET}")
            self._stream_buffer = SentenceBuffer()
            self._stream_queue = asyncio.Queue()
            self._stream_task = asyncio.create_task(self._speak(self._stream_queue, synth_start.voice))
            return True

        if SynthesizeChunk.is_type(event.type):
            if self.is_streaming:
                synth_chunk = SynthesizeChunk.from_event(event)
                _LOGGER.debug(f"[Client {self.client_id}] SynthesizeChunk received: '{synth_chunk.text}'")
                for chunk in self._stream_buffer.add(synth_chunk.text):
                    self._stream_queue.put_nowait(chunk)
            return True

        if SynthesizeStop.is_type(event.type):
            if self.is_streaming:
                _LOGGER.info(f"[Client {self.client_id}] SynthesizeStop received")
                for chunk in self._stream_buffer.finish():
                    self._stream_queue.put_nowait(chunk)
                self._stream_queue.put_nowait(None)

                task = self._stream_task
                self._stream_buffer = None
                self._stream_queue = None
                self._stream_task = None

                if await task:
                    await self.write_event(SynthesizeStopped().event())
            return True

        # Handle non-streaming TTS (old protocol - for backwards compatibility)
        if Synthesize.is_type(event.type):
            if self.is_streaming:
                # Ignore since this is only sent for compatibility reasons
                _LOGGER.debug(f"[Client {self.client_id}] Ignoring Synthesize event (streaming mode active)")
                return True

            synthesize = Synthesize.from_event(event)
            _LOGGER.info(f"{Colors.MAGENTA}[Client {self.client_id}] Mode: STANDARD{Colors.RESET}")
            await self._synthesize_text(synthesize.text, synthesize.voice)
            return True

        return True

    async def disconnect(self) -> None:
        self._cancel_stream()

    def _cancel_stream(self) -> None:
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()

        self._stream_buffer = None
        self._stream_queue = None
        self._stream_task = None

    async def _synthesize_text(self, text: str, voice_spec) -> bool:
        """Generate and stream speech for complete text; return whether the client got all of it."""
        _LOGGER.info(f"[Client {self.client_id}] Synthesizing: '{text[:50]}...'")

        queue = asyncio.Queue()
        for chunk in split_text(normalize_text(text)):
            if chunk.strip():
                queue.put_nowait(chunk)
        queue.put_nowait(None)

        return await self._speak(queue, voice_spec)

    async def _speak(self, queue: asyncio.Queue, voice_spec) -> bool:
        """Generate and stream each chunk taken from queue until None; return whether the client got all of it.

        Chunks are spoken in order, one at a time, and may still be arriving
        while earlier ones play. AudioStart goes out with the first chunk
        rather than up front, so a failure before any audio exists reaches the
        client as a Wyoming Error alone. A client that sees Error knows to use
        another engine; one that sees AudioStart then AudioStop receives an
        empty clip as a success.
        """
        voice_name = voice_spec.name if voice_spec else None
        voice = self.voices.get(voice_name) if voice_name else None
        voice_path = voice.path if voice else None

        if voice_name and not voice:
            _LOGGER.warning(f"Voice '{voice_name}' not found, using default")

        _LOGGER.info(f"[Client {self.client_id}] Speaking with voice: {voice_name}")

        # Track timing
        synthesis_start = time.time()
        audio_started = False
        chunk_number = 0

        try:
            # Generate and stream each chunk as it becomes available
            while (chunk := await queue.get()) is not None:
                chunk_number += 1

                # Check if connection is still alive before expensive generation
                if self.writer.is_closing():
                    _LOGGER.info(f"[Client {self.client_id}] Connection closed, aborting synthesis at chunk {chunk_number}")
                    return False

                # Time this chunk's synthesis
                chunk_start = time.time()

                # Generate audio for this chunk (runs in thread pool to avoid blocking)
                audio = await asyncio.get_event_loop().run_in_executor(
                    None,
                    self._generate_audio,
                    chunk,
                    voice_path,
                    f"[Client {self.client_id}] Chunk {chunk_number}",
                )

                chunk_synth_time = time.time() - chunk_start

                # Check again after generation in case client disconnected during generation
                if self.writer.is_closing():
                    _LOGGER.info(f"[Client {self.client_id}] Connection closed during generation of chunk {chunk_number}")
                    return False

                if not audio_started:
                    await self._write_audio_start()
                    audio_started = True
                    ttfa = time.time() - synthesis_start
                    _LOGGER.info(f"{Colors.GREEN}[Client {self.client_id}] First chunk sent (TTFA: {ttfa:.2f}s){Colors.RESET}")

                # Convert to bytes and send
                audio_bytes = (audio * 32767).numpy().astype("int16").tobytes()

                # Send audio chunk WITHOUT TIMESTAMP for immediate streaming
                await self.write_event(
                    AudioChunk(
                        rate=self.sample_rate,
                        width=2,
                        channels=1,
                        audio=audio_bytes
                    ).event()
                )

                # Log chunk timing
                _LOGGER.info(f"{Colors.YELLOW}[Client {self.client_id}] Chunk {chunk_number}: {chunk_synth_time:.2f}s{Colors.RESET}")

            # Text with nothing to speak still gets a well-formed, empty stream
            if not audio_started:
                await self._write_audio_start()

            # Send audio stop event WITHOUT TIMESTAMP
            await self.write_event(AudioStop().event())

            # Log completion with total time
            total_time = time.time() - synthesis_start
            _LOGGER.info(f"{Colors.GREEN}[Client {self.client_id}] Complete - Total time: {total_time:.2f}s{Colors.RESET}")
            return True

        except ConnectionResetError:
            _LOGGER.info(f"[Client {self.client_id}] Client disconnected during synthesis (normal - user likely interrupted)")
            return False
        except BrokenPipeError:
            _LOGGER.info(f"[Client {self.client_id}] Connection broken during synthesis (normal - client closed connection)")
            return False
        except Exception as e:
            _LOGGER.error(f"[Client {self.client_id}] Unexpected error during synthesis: {e}", exc_info=True)
            SYNTHESIS_STATS.record_failure("wyoming", e)
            try:
                if not self.writer.is_closing():
                    await self.write_event(Error(text=f"Synthesis failed: {e}", code=type(e).__name__).event())
            except Exception:
                pass  # Connection already dead, ignore
            return False

    async def _write_audio_start(self):
        await self.write_event(
            AudioStart(
                rate=self.sample_rate,
                width=2,  # 16-bit audio
                channels=1
            ).event()
        )

    def _generate_audio(self, text: str, voice_path: str = None, label: str = "Generation") -> torch.Tensor:
        """Generate audio using Chatterbox (synchronous)."""
        if not voice_path:
            default_voice = next(iter(self.voices.values()), None)
            voice_path = default_voice.path if default_voice else None

        with MODEL_LOCK, torch.no_grad(), gpu_memory_report(label):
            try:
                return self._generate_locked(text, voice_path)
            finally:
                release_cuda_memory()

    def _generate_locked(self, text: str, voice_path: str = None) -> torch.Tensor:
        """Run one generation; the caller holds MODEL_LOCK."""
        backend = getattr(self.model, '_wyoming_backend', 'cudagraphs-manual')
        gen_params = getattr(self.model, '_wyoming_gen_params', {})

        t3_params = {
            "benchmark_t3": True,
            "generate_token_backend": backend,
            "skip_when_1": True,
        }

        if gen_params.get("seed"):
            t3_params["seed"] = gen_params["seed"]

        if voice_path and voice_path.endswith(".pt"):
            device = next(self.model.t3.parameters()).device
            self.model.conds = Conditionals.load(voice_path, map_location=device)
            _LOGGER.debug("Using conditioned voice")
            wav = self.model.generate(
                text,
                exaggeration=gen_params.get("exaggeration", 0.5),
                cfg_weight=gen_params.get("cfg_weight", 0.5),
                t3_params=t3_params,
            )
        elif voice_path:
            wav = self.model.generate(
                text,
                audio_prompt_path=voice_path,
                exaggeration=gen_params.get("exaggeration", 0.5),
                cfg_weight=gen_params.get("cfg_weight", 0.5),
                t3_params=t3_params,
            )
        else:
            wav = self.model.generate(
                text,
                exaggeration=gen_params.get("exaggeration", 0.5),
                cfg_weight=gen_params.get("cfg_weight", 0.5),
                t3_params=t3_params,
            )

        return wav.squeeze().cpu()
