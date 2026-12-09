"""Turn text that arrives in pieces into speakable chunks as soon as each is complete."""
from .normalize import normalize_text
from .utils import split_text


class SentenceBuffer:
    """Collect streamed text and release each chunk once text follows it.

    Every addition re-normalizes and re-splits the whole buffer, so a clock
    time or an abbreviation that arrives across two pieces is read as one. The
    last chunk is held back until more text or the end of the stream arrives,
    because the next piece may still extend it: "p." can turn out to be the
    start of "p. m.". Released chunks are exactly what split_text would give
    for the whole text, in the same order.
    """

    def __init__(self):
        self._text = ""
        self._released = 0

    def add(self, text: str) -> list[str]:
        """Append a piece of text; return the chunks it completed."""
        self._text += text
        chunks = self._chunks()
        ready = chunks[self._released:-1]
        self._released += len(ready)
        return ready

    def finish(self) -> list[str]:
        """Return every chunk not yet released, now that no more text is coming."""
        chunks = self._chunks()
        rest = chunks[self._released:]
        self._released = len(chunks)
        return rest

    def _chunks(self) -> list[str]:
        return [chunk for chunk in split_text(normalize_text(self._text)) if chunk.strip()]
