from __future__ import annotations

import array
import json
import os
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import tiktoken

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "data" / "token-shards"
DEFAULT_SHARD_TOKENS = 10_000_000
ENCODE_CHUNK_CHARS = 64_000
END_OF_TEXT = "<|endoftext|>"


def field_value(record: Mapping[str, Any], field_path: str) -> Any:
    value: Any = record
    for key in field_path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def text_from_record(record: Mapping[str, Any], field_path: str) -> str | None:
    value = field_value(record, field_path)
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "\n".join(value)
    return None


def contains_keyword(text: str, keywords: list[str]) -> bool:
    if not keywords:
        return False
    overlap = max(len(keyword) for keyword in keywords)
    for start in range(0, len(text), ENCODE_CHUNK_CHARS):
        chunk = text[start : start + ENCODE_CHUNK_CHARS + overlap].casefold()
        if any(keyword in chunk for keyword in keywords):
            return True
    return False


def dataset_state(dataset: Any) -> dict[str, Any] | None:
    state_method = getattr(dataset, "state_dict", None)
    if state_method is None:
        return None
    try:
        state = state_method()
        json.dumps(state)
        return state
    except (TypeError, ValueError, NotImplementedError):
        return None


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(payload, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class TokenShardWriter:
    def __init__(
        self,
        output_dir: Path,
        split: str,
        shard_tokens: int,
        completed_shards: list[dict[str, Any]],
    ) -> None:
        self.output_dir = output_dir
        self.split = split
        self.shard_tokens = shard_tokens
        self.completed_shards = completed_shards
        self.next_shard_index = len(completed_shards)
        self.token_count = sum(int(shard["tokens"]) for shard in completed_shards)
        self._file: Any = None
        self._temporary_path: Path | None = None
        self._tokens_in_shard = 0

    def write(self, token_ids: Iterable[int]) -> None:
        ids = array.array("H", token_ids)
        if not ids:
            return
        if ids.itemsize != 2:
            raise RuntimeError("This platform does not support 16-bit unsigned token IDs")
        if sys.byteorder != "little":
            ids.byteswap()

        offset = 0
        while offset < len(ids):
            if self._file is None:
                self._open_shard()
            available = self.shard_tokens - self._tokens_in_shard
            end = min(offset + available, len(ids))
            self._file.write(ids[offset:end].tobytes())
            written = end - offset
            self._tokens_in_shard += written
            self.token_count += written
            offset = end
            if self._tokens_in_shard >= self.shard_tokens:
                self._close_shard()

    def checkpoint(self) -> None:
        if self._file is not None:
            self._close_shard()

    def _open_shard(self) -> None:
        name = f"{self.split}-{self.next_shard_index:05d}.bin"
        self._temporary_path = self.output_dir / f".{name}.tmp"
        self._file = self._temporary_path.open("wb")
        self._tokens_in_shard = 0

    def _close_shard(self) -> None:
        if self._file is None or self._temporary_path is None:
            return

        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        self._file = None

        name = f"{self.split}-{self.next_shard_index:05d}.bin"
        final_path = self.output_dir / name
        os.replace(self._temporary_path, final_path)
        self.completed_shards.append(
            {"file": name, "tokens": self._tokens_in_shard}
        )
        self.next_shard_index += 1
        self._temporary_path = None
        self._tokens_in_shard = 0

    def abort(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._temporary_path is not None:
            self._temporary_path.unlink(missing_ok=True)
            self._temporary_path = None


def remove_uncommitted_files(
    output_dir: Path, manifest: Mapping[str, Any] | None
) -> None:
    expected = {
        str(shard["file"])
        for split_shards in (manifest or {}).get("shards", {}).values()
        for shard in split_shards
    }
    for path in output_dir.glob(".train-*.bin.tmp"):
        path.unlink()
    for path in output_dir.glob(".validation-*.bin.tmp"):
        path.unlink()
    for path in output_dir.glob("train-*.bin"):
        if path.name not in expected:
            path.unlink()
    for path in output_dir.glob("validation-*.bin"):
        if path.name not in expected:
            path.unlink()


def manifest_config(args: Any) -> dict[str, Any]:
    local_text_file = getattr(args, "local_text_file", None)
    return {
        "dataset": args.dataset,
        "local_text_file": str(local_text_file.resolve()) if local_text_file else None,
        "config": args.config,
        "split": args.split,
        "revision": args.revision,
        "text_field": args.text_field,
        "include_keywords": sorted(args.include_keyword),
        "exclude_keywords": sorted(args.exclude_keyword),
        "validation_fraction": args.validation_fraction,
        "shard_tokens": args.shard_tokens,
        "tokenizer": args.tokenizer,
        "tokenizer_vocab_size": tiktoken.get_encoding(args.tokenizer).n_vocab,
        "max_document_chars": args.max_document_chars,
    }


def write_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    atomic_write_json(output_dir / "manifest.json", manifest)


def show_schema(dataset: Any) -> None:
    record = next(iter(dataset), None)
    if record is None:
        print("The selected split is empty.")
        return
    print("First record fields:")
    for key, value in record.items():
        description = type(value).__name__
        if isinstance(value, str):
            description += f" ({len(value):,} characters)"
        elif isinstance(value, list):
            description += f" ({len(value):,} items)"
        print(f"  {key}: {description}")


def commit_checkpoint(
    dataset: Any,
    manifest: dict[str, Any],
    writers: Mapping[str, TokenShardWriter],
    records_seen: int,
    documents_written: int,
    documents_filtered: int,
    documents_missing_text: int,
    tokens_written: int,
    complete: bool,
) -> None:
    for writer in writers.values():
        writer.checkpoint()
    manifest.update(
        {
            "records_seen": records_seen,
            "documents_written": documents_written,
            "documents_filtered": documents_filtered,
            "documents_missing_text": documents_missing_text,
            "tokens_written": tokens_written,
            "stream_state": dataset_state(dataset),
            "complete": complete,
        }
    )
    write_manifest(writers["train"].output_dir, manifest)
