from __future__ import annotations

import argparse
import array
import json
import random
import sys
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

BYTES_PER_TOKEN = 2


class TokenShardDataset(Dataset[tuple[Tensor, Tensor]]):
    """Read next-token training examples lazily from uint16 token shards."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        context_length: int = 256,
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        self.data_dir = data_dir
        self.split = split
        self.context_length = context_length
        manifest_path = data_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Shard manifest not found: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        shard_entries = manifest.get("shards", {}).get(split)
        if not isinstance(shard_entries, list) or not shard_entries:
            raise ValueError(f"No {split!r} shards listed in {manifest_path}")

        self._shards: list[tuple[Path, int]] = []
        self._cumulative_ends: list[int] = []
        total_tokens = 0
        for entry in shard_entries:
            shard_path = data_dir / entry["file"]
            token_count = int(entry["tokens"])
            if token_count <= 0:
                raise ValueError(f"Shard has invalid token count: {shard_path}")
            expected_bytes = token_count * BYTES_PER_TOKEN
            actual_bytes = shard_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"Shard size mismatch for {shard_path}: manifest says "
                    f"{expected_bytes} bytes, file has {actual_bytes}"
                )
            self._shards.append((shard_path, token_count))
            total_tokens += token_count
            self._cumulative_ends.append(total_tokens)

        self.total_tokens = total_tokens
        self._sample_count = total_tokens - context_length
        if self._sample_count <= 0:
            raise ValueError(
                f"Need at least {context_length + 1} tokens for context_length="
                f"{context_length}; found {total_tokens}"
            )

    def __len__(self) -> int:
        return self._sample_count

    def _read_token_range(self, start: int, count: int) -> list[int]:
        tokens: list[int] = []
        shard_index = bisect_right(self._cumulative_ends, start)
        previous_end = (
            self._cumulative_ends[shard_index - 1] if shard_index > 0 else 0
        )
        remaining = count
        while remaining:
            shard_path, shard_tokens = self._shards[shard_index]
            local_start = start - previous_end
            tokens_to_read = min(remaining, shard_tokens - local_start)
            with shard_path.open("rb") as shard_file:
                shard_file.seek(local_start * BYTES_PER_TOKEN)
                raw_tokens = shard_file.read(tokens_to_read * BYTES_PER_TOKEN)
            expected_bytes = tokens_to_read * BYTES_PER_TOKEN
            if len(raw_tokens) != expected_bytes:
                raise OSError(
                    f"Could not read the expected token range from {shard_path}"
                )

            chunk = array.array("H")
            chunk.frombytes(raw_tokens)
            if sys.byteorder != "little":
                chunk.byteswap()
            tokens.extend(chunk)
            remaining -= tokens_to_read
            start += tokens_to_read
            previous_end += shard_tokens
            shard_index += 1
        return tokens

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index < 0 or index >= self._sample_count:
            raise IndexError(index)
        window = self._read_token_range(index, self.context_length + 1)
        inputs = torch.tensor(window[:-1], dtype=torch.long)
        targets = torch.tensor(window[1:], dtype=torch.long)
        return inputs, targets


class BufferedShuffleSampler(Sampler[int]):
    """Shuffle sample indexes using bounded memory rather than a full permutation."""

    def __init__(
        self,
        data_source: Dataset[tuple[Tensor, Tensor]],
        buffer_size: int = 100_000,
        seed: int = 42,
    ) -> None:
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        self.data_source = data_source
        self.buffer_size = buffer_size
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.data_source)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        sample_count = len(self.data_source)
        if sample_count == 0:
            return
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        buffer = list(range(min(self.buffer_size, sample_count)))
        for next_index in range(len(buffer), sample_count):
            selected = rng.randrange(len(buffer))
            yield buffer[selected]
            buffer[selected] = next_index
        rng.shuffle(buffer)
        yield from buffer


def make_dataloader(
    data_dir: Path,
    split: str = "train",
    context_length: int = 256,
    batch_size: int = 4,
    shuffle: bool = True,
    shuffle_buffer_size: int = 100_000,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Create batches of (input_ids, next_token_targets) from a shard directory."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must not be negative")

    dataset = TokenShardDataset(data_dir, split, context_length)
    sampler = (
        BufferedShuffleSampler(dataset, shuffle_buffer_size, seed)
        if shuffle
        else None
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preview next-token input and target tensors from token shards."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--shuffle-buffer-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.batches <= 0:
        raise SystemExit("--batches must be positive")
    loader = make_dataloader(
        args.data_dir,
        split=args.split,
        context_length=args.context_length,
        batch_size=args.batch_size,
        shuffle=not args.no_shuffle,
        shuffle_buffer_size=args.shuffle_buffer_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    for batch_index, (inputs, targets) in enumerate(loader):
        print(f"input shape:  {tuple(inputs.shape)}")
        print(f"target shape: {tuple(targets.shape)}")
        print(f"input dtype:  {inputs.dtype}")
        print(f"target dtype: {targets.dtype}")
        print(f"first input:  {inputs[0].tolist()}")
        print(f"first target: {targets[0].tolist()}")
        if batch_index + 1 >= args.batches:
            break
