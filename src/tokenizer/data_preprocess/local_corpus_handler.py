from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

from .utilities import END_OF_TEXT


class LocalCorpusStream:
    def __init__(self, path: Path, max_document_chars: int) -> None:
        self.path = path
        self.max_document_chars = max_document_chars
        self.offset = 0

    def __iter__(self) -> Iterator[dict[str, str]]:
        with self.path.open("r", encoding="utf-8") as file:
            file.seek(self.offset)
            lines: list[str] = []
            character_count = 0
            while True:
                line = file.readline()
                if not line:
                    break
                next_offset = file.tell()
                if line.strip() == END_OF_TEXT:
                    self.offset = next_offset
                    if lines:
                        text = "".join(lines)
                        lines = []
                        character_count = 0
                        yield {"text": text}
                    continue
                character_count += len(line)
                if character_count > self.max_document_chars:
                    raise ValueError(
                        f"A document in {self.path} exceeds "
                        f"--max-document-chars={self.max_document_chars}; "
                        "split the source into smaller documents."
                    )
                lines.append(line)
                self.offset = next_offset

            if lines:
                yield {"text": "".join(lines)}

    def state_dict(self) -> dict[str, int]:
        return {"offset": self.offset}

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        self.offset = int(state["offset"])
