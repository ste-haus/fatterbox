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

from .model import MODEL_LOCK, gpu_memory_report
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
        
        # Streaming state
        self.is_streaming = False  # Boolean flag to track streaming mode
        self._streaming_text = None
        self._streaming_voice = None
    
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
            self.is_streaming = True  # Set streaming flag
            self._streaming_text = ""  # Initialize empty, text comes in chunks
            self._streaming_voice = synth_start.voice
            _LOGGER.info(f"{Colors.CYAN}[Client {self.client_id}] Mode: STREAMING{Colors.RESET}")
            return True

        if SynthesizeChunk.is_type(event.type):
            if self.is_streaming:
                synth_chunk = SynthesizeChunk.from_event(event)
                self._streaming_text += synth_chunk.text
                _LOGGER.debug(f"[Client {self.client_id}] SynthesizeChunk received: '{synth_chunk.text}'")
            return True

        if SynthesizeStop.is_type(event.type):
            if self.is_streaming:
                _LOGGER.info(f"[Client {self.client_id}] SynthesizeStop received, synthesizing accumulated text: '{self._streaming_text[:50]}...'")
                if await self._synthesize_text(self._streaming_text, self._streaming_voice):
                    await self.write_event(SynthesizeStopped().event())

                # Reset streaming state
                self.is_streaming = False
                self._streaming_text = None
                self._streaming_voice = None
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

    async def _synthesize_text(self, text: str, voice_spec) -> bool:
        """Generate and stream speech; return whether the client got all of it.

        AudioStart goes out with the first chunk rather than up front, so a
        failure before any audio exists reaches the client as a Wyoming Error
        alone. A client that sees Error knows to use another engine; one that
        sees AudioStart then AudioStop receives an empty clip as a success.
        """
        voice_name = voice_spec.name if voice_spec else None

        _LOGGER.info(f"[Client {self.client_id}] Synthesizing: '{text[:50]}...' with voice: {voice_name}")

        voice = self.voices.get(voice_name) if voice_name else None
        voice_path = voice.path if voice else None

        if voice_name and not voice:
            _LOGGER.warning(f"Voice '{voice_name}' not found, using default")

        # Split on sentence boundaries for streaming
        chunks = split_text(text)

        # Track timing
        synthesis_start = time.time()
        audio_started = False

        try:
            # Generate and stream each chunk
            for i, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue

                # Check if connection is still alive before expensive generation
                if self.writer.is_closing():
                    _LOGGER.info(f"[Client {self.client_id}] Connection closed, aborting synthesis at chunk {i+1}/{len(chunks)}")
                    self._release_cuda_cache()
                    return False

                # Time this chunk's synthesis
                chunk_start = time.time()

                # Generate audio for this chunk (runs in thread pool to avoid blocking)
                audio = await asyncio.get_event_loop().run_in_executor(
                    None,
                    self._generate_audio,
                    chunk,
                    voice_path,
                    f"[Client {self.client_id}] Chunk {i+1}/{len(chunks)}",
                )

                chunk_synth_time = time.time() - chunk_start

                # Check again after generation in case client disconnected during generation
                if self.writer.is_closing():
                    _LOGGER.info(f"[Client {self.client_id}] Connection closed during generation of chunk {i+1}/{len(chunks)}")
                    self._release_cuda_cache()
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
                _LOGGER.info(f"{Colors.YELLOW}[Client {self.client_id}] Chunk {i+1}/{len(chunks)}: {chunk_synth_time:.2f}s{Colors.RESET}")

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
            self._release_cuda_cache()
            return False
        except BrokenPipeError:
            _LOGGER.info(f"[Client {self.client_id}] Connection broken during synthesis (normal - client closed connection)")
            self._release_cuda_cache()
            return False
        except Exception as e:
            _LOGGER.error(f"[Client {self.client_id}] Unexpected error during synthesis: {e}", exc_info=True)
            self._release_cuda_cache()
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

    @staticmethod
    def _release_cuda_cache():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _generate_audio(self, text: str, voice_path: str = None, label: str = "Generation") -> torch.Tensor:
        """Generate audio using Chatterbox (synchronous)."""
        if not voice_path:
            default_voice = next(iter(self.voices.values()), None)
            voice_path = default_voice.path if default_voice else None

        with MODEL_LOCK, torch.no_grad(), gpu_memory_report(label):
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

            result = wav.squeeze().cpu()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        return result
