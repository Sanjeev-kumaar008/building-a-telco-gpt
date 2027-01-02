from __future__ import annotations

import array
import json
import tempfile
import unittest
from pathlib import Path

from tokenizer.data_preprocess.training_data_prep import (
    BufferedShuffleSampler,
    TokenShardDataset,
    make_dataloader,
)


class TrainingDataPrepTests(unittest.TestCase):
    def _write_shards(self, directory: Path) -> None:
        first = array.array("H", [10, 11])
        second = array.array("H", [12, 13, 14, 15])
        (directory / "train-00000.bin").write_bytes(first.tobytes())
        (directory / "train-00001.bin").write_bytes(second.tobytes())
        manifest = {
            "shards": {
                "train": [
                    {"file": "train-00000.bin", "tokens": 2},
                    {"file": "train-00001.bin", "tokens": 4},
                ],
                "validation": [],
            }
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def test_dataset_makes_shifted_targets_across_shard_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            self._write_shards(data_dir)
            dataset = TokenShardDataset(data_dir, context_length=3)

            inputs, targets = dataset[0]
            self.assertEqual(inputs.tolist(), [10, 11, 12])
            self.assertEqual(targets.tolist(), [11, 12, 13])

            inputs, targets = dataset[2]
            self.assertEqual(inputs.tolist(), [12, 13, 14])
            self.assertEqual(targets.tolist(), [13, 14, 15])

    def test_dataloader_batches_inputs_and_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            self._write_shards(data_dir)
            loader = make_dataloader(
                data_dir,
                context_length=3,
                batch_size=2,
                shuffle=False,
                drop_last=False,
            )

            inputs, targets = next(iter(loader))
            self.assertEqual(tuple(inputs.shape), (2, 3))
            self.assertEqual(tuple(targets.shape), (2, 3))
            self.assertEqual(inputs.dtype, targets.dtype)
            self.assertEqual(inputs.tolist(), [[10, 11, 12], [11, 12, 13]])
            self.assertEqual(targets.tolist(), [[11, 12, 13], [12, 13, 14]])

    def test_buffered_sampler_returns_each_index_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            self._write_shards(data_dir)
            dataset = TokenShardDataset(data_dir, context_length=3)
            indexes = list(BufferedShuffleSampler(dataset, buffer_size=2, seed=7))
            self.assertEqual(sorted(indexes), list(range(len(dataset))))


if __name__ == "__main__":
    unittest.main()
