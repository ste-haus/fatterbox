import random

import pytest

from fatterbox.normalize import normalize_text
from fatterbox.sentence_stream import SentenceBuffer
from fatterbox.utils import split_text

REPLIES = [
    "The office is at 68 degrees. The thermostat is set to heat to 70, so it should warm up shortly.",
    "Attention please! The time is 10:24 p. m. and the garage door is still open. Close it?",
    "Fine, I turned on every light in the hallway, because apparently walking in the dark was too much of an adventure for you tonight.",
    "Done.",
]

SPLIT_SEEDS = range(20)
MAX_PIECE_LENGTH = 12


def stream(pieces: list[str]) -> list[tuple[int, str]]:
    """Feed pieces through a buffer; return each released chunk with the piece index that released it."""
    buffer = SentenceBuffer()
    released = []

    for index, piece in enumerate(pieces):
        released.extend((index, chunk) for chunk in buffer.add(piece))

    released.extend((len(pieces), chunk) for chunk in buffer.finish())
    return released


def random_pieces(text: str, seed: int) -> list[str]:
    rng = random.Random(seed)
    pieces = []
    position = 0

    while position < len(text):
        length = rng.randint(1, MAX_PIECE_LENGTH)
        pieces.append(text[position:position + length])
        position += length

    return pieces


@pytest.mark.parametrize("text", REPLIES)
@pytest.mark.parametrize("seed", SPLIT_SEEDS)
def test_released_chunks_match_splitting_the_whole_text(text, seed):
    released = [chunk for _, chunk in stream(random_pieces(text, seed))]

    assert released == split_text(normalize_text(text))


def test_a_sentence_is_released_once_the_next_one_starts():
    pieces = ["The office ", "is warm.", " The ", "thermostat is set to 70."]

    released = stream(pieces)

    assert released == [(2, "The office is warm."), (4, "The thermostat is set to 70.")]


def test_a_clock_time_split_across_pieces_is_read_whole():
    pieces = ["It is 10:24 p.", " m.", " Bedtime."]

    released = [chunk for _, chunk in stream(pieces)]

    assert released == split_text(normalize_text("It is 10:24 p. m. Bedtime."))


def test_an_empty_stream_releases_nothing():
    assert stream(["", "  "]) == []
