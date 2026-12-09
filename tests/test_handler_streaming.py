import asyncio
import threading
from types import SimpleNamespace

import torch
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.tts import SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeStopped

from fatterbox.handler import ChatterboxEventHandler

SAMPLE_RATE = 24000
SAMPLES_PER_CHUNK = 240
WAIT_SECONDS = 5


class FakeWriter:
    def is_closing(self):
        return False


def make_handler():
    model = SimpleNamespace(sr=SAMPLE_RATE)
    handler = ChatterboxEventHandler(lambda: None, model, {}, None, FakeWriter())
    handler.written = []
    handler.generated = []
    handler.generated_event = threading.Event()

    async def write_event(event):
        handler.written.append(event.type)

    def generate_audio(text, voice_path=None, label=""):
        handler.generated.append(text)
        handler.generated_event.set()
        return torch.zeros(1, SAMPLES_PER_CHUNK)

    handler.write_event = write_event
    handler._generate_audio = generate_audio
    return handler


async def wait_for_generation(handler):
    await asyncio.wait_for(asyncio.to_thread(handler.generated_event.wait), WAIT_SECONDS)


def test_a_complete_sentence_is_spoken_before_the_stream_ends():
    async def run():
        handler = make_handler()

        await handler.handle_event(SynthesizeStart().event())
        await handler.handle_event(SynthesizeChunk(text="The office is warm.").event())
        await handler.handle_event(SynthesizeChunk(text=" The thermostat").event())
        await wait_for_generation(handler)

        assert handler.generated == ["The office is warm."]

        await handler.handle_event(SynthesizeChunk(text=" is set to 70.").event())
        await handler.handle_event(SynthesizeStop().event())
        return handler

    handler = asyncio.run(run())

    assert handler.generated == ["The office is warm.", "The thermostat is set to 70."]
    expected = [AudioStart, AudioChunk, AudioChunk, AudioStop, SynthesizeStopped]
    assert len(handler.written) == len(expected)
    assert all(kind.is_type(written) for kind, written in zip(expected, handler.written))
    assert not handler.is_streaming


def test_disconnecting_mid_stream_stops_the_speaker():
    async def run():
        handler = make_handler()

        await handler.handle_event(SynthesizeStart().event())
        task = handler._stream_task
        await handler.disconnect()
        await asyncio.gather(task, return_exceptions=True)
        return handler, task

    handler, task = asyncio.run(run())

    assert task.cancelled()
    assert not handler.is_streaming
    assert handler.written == []
