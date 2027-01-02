from __future__ import annotations

import array
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizer import ingest


class DummyEncoding:
    n_vocab = 8

    def encode(self, text: str, allowed_special: set[str] | None = None) -> list[int]:
        return [1] * len(text)

    def encode_single_token(self, token: str) -> int:
        return 2


class StatefulDataset:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records
        self.index = 0

    def __iter__(self):
        while self.index < len(self.records):
            record = self.records[self.index]
            self.index += 1
            yield record

    def state_dict(self) -> dict[str, int]:
        return {"index": self.index}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.index = state["index"]


class IngestTests(unittest.TestCase):
    def test_text_field_supports_nested_strings_and_string_lists(self) -> None:
        self.assertEqual(
            ingest._text_from_record({"article": {"body": "content"}}, "article.body"),
            "content",
        )
        self.assertEqual(
            ingest._text_from_record({"text": ["a", "b"]}, "text"),
            "a\nb",
        )
        self.assertIsNone(ingest._text_from_record({"text": 12}, "text"))

    def test_keyword_match_is_case_insensitive_across_chunk_boundary(self) -> None:
        text = "x" * (ingest.ENCODE_CHUNK_CHARS - 2) + "WiReLeSs"
        self.assertTrue(ingest._contains_keyword(text, ["wireless"]))
        self.assertFalse(ingest._contains_keyword(text, ["satellite"]))

    def test_writer_creates_little_endian_uint16_shards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            shards: list[dict[str, object]] = []
            writer = ingest.TokenShardWriter(output_dir, "train", 3, shards)
            writer.write([1, 256, 3, 4])
            writer.checkpoint()

            self.assertEqual(
                shards,
                [
                    {"file": "train-00000.bin", "tokens": 3},
                    {"file": "train-00001.bin", "tokens": 1},
                ],
            )
            first = array.array("H")
            first.frombytes((output_dir / "train-00000.bin").read_bytes())
            self.assertEqual(first.tolist(), [1, 256, 3])
            self.assertEqual(
                (output_dir / "train-00000.bin").stat().st_size,
                3 * 2,
            )

    def test_stream_ingestion_checkpoints_and_resumes(self) -> None:
        records = [
            {"text": "telecom"},
            {"text": "not relevant"},
            {"text": None},
            {"text": "wireless"},
        ]
        dataset = StatefulDataset(records)
        datasets_module = types.ModuleType("datasets")
        datasets_module.load_dataset = lambda **kwargs: dataset

        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)

            def make_args(**overrides: object):
                values = {
                    "dataset": "example/telecom",
                    "local_text_file": None,
                    "config": None,
                    "split": "train",
                    "revision": "abc123",
                    "text_field": "text",
                    "include_keyword": ["telecom", "wireless"],
                    "exclude_keyword": [],
                    "validation_fraction": 0.0,
                    "shard_tokens": 4,
                    "checkpoint_records": 2,
                    "max_document_chars": 10_000_000,
                    "tokenizer": "gpt2",
                    "output_root": output_root,
                    "inspect": False,
                    "confirm_rights": True,
                    "resume": False,
                    "max_documents": 2,
                    "max_tokens": None,
                }
                values.update(overrides)
                return types.SimpleNamespace(**values)

            with (
                patch.dict("sys.modules", {"datasets": datasets_module}),
                patch.object(ingest.tiktoken, "get_encoding", return_value=DummyEncoding()),
            ):
                output_dir = ingest.ingest_dataset(make_args())
                manifest = json.loads(
                    (output_dir / "manifest.json").read_text(encoding="utf-8")
                )
                self.assertFalse(manifest["complete"])
                self.assertEqual(manifest["records_seen"], 2)
                self.assertEqual(manifest["documents_written"], 1)

                output_dir = ingest.ingest_dataset(
                    make_args(resume=True, max_documents=None)
                )
                manifest = json.loads(
                    (output_dir / "manifest.json").read_text(encoding="utf-8")
                )

            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["records_seen"], 4)
            self.assertEqual(manifest["documents_written"], 2)
            self.assertEqual(manifest["documents_filtered"], 1)
            self.assertEqual(manifest["documents_missing_text"], 1)
            self.assertEqual(manifest["tokens_written"], 17)
            self.assertEqual(
                [shard["file"] for shard in manifest["shards"]["train"]],
                [
                    "train-00000.bin",
                    "train-00001.bin",
                    "train-00002.bin",
                    "train-00003.bin",
                    "train-00004.bin",
                ],
            )

    def test_local_corpus_is_sharded_and_resumes_by_file_offset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "# SOURCE: book one\nalpha\n<|endoftext|>\n"
                "# SOURCE: book two\nbeta\n<|endoftext|>\n",
                encoding="utf-8",
            )

            args = types.SimpleNamespace(
                dataset=None,
                local_text_file=corpus,
                config=None,
                split="train",
                revision=None,
                text_field="text",
                include_keyword=[],
                exclude_keyword=[],
                validation_fraction=0.0,
                shard_tokens=100,
                checkpoint_records=1,
                max_document_chars=1000,
                tokenizer="gpt2",
                output_root=root / "shards",
                inspect=False,
                confirm_rights=True,
                resume=False,
                max_documents=1,
                max_tokens=None,
            )
            with patch.object(
                ingest.tiktoken, "get_encoding", return_value=DummyEncoding()
            ):
                output_dir = ingest.ingest_dataset(args)
                first_manifest = json.loads(
                    (output_dir / "manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(first_manifest["records_seen"], 1)
                self.assertFalse(first_manifest["complete"])

                args.resume = True
                args.max_documents = None
                output_dir = ingest.ingest_dataset(args)
                manifest = json.loads(
                    (output_dir / "manifest.json").read_text(encoding="utf-8")
                )

            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["records_seen"], 2)
            self.assertEqual(manifest["documents_written"], 2)
            self.assertEqual(manifest["tokens_written"], 51)
            self.assertEqual(manifest["config"]["local_text_file"], str(corpus.resolve()))


if __name__ == "__main__":
    unittest.main()
