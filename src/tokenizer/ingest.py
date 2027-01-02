from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import tiktoken

from .data_preprocess.huggingface_dataset_handler import load_huggingface_dataset
from .data_preprocess.local_corpus_handler import LocalCorpusStream
from .data_preprocess.utilities import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SHARD_TOKENS,
    ENCODE_CHUNK_CHARS,
    END_OF_TEXT,
    TokenShardWriter,
    commit_checkpoint,
    contains_keyword,
    dataset_state,
    field_value,
    manifest_config,
    remove_uncommitted_files,
    show_schema,
    text_from_record,
)

# Retain the earlier helper names for users importing tokenizer.ingest directly.
_contains_keyword = contains_keyword
_dataset_state = dataset_state
_manifest_config = manifest_config
_remove_uncommitted_files = remove_uncommitted_files
_show_schema = show_schema
_text_from_record = text_from_record
_field_value = field_value


def _iter_text_chunks(
    text: str, chars_per_chunk: int = ENCODE_CHUNK_CHARS
) -> Iterator[str]:
    for start in range(0, len(text), chars_per_chunk):
        yield text[start : start + chars_per_chunk]


def ingest_dataset(args: argparse.Namespace) -> Path:
    if args.shard_tokens <= 0:
        raise ValueError("--shard-tokens must be positive")
    if not 0 <= args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be in [0, 1)")
    if args.checkpoint_records <= 0:
        raise ValueError("--checkpoint-records must be positive")
    if args.max_document_chars <= 0:
        raise ValueError("--max-document-chars must be positive")

    if not args.inspect and not args.confirm_rights:
        raise ValueError(
            "Before downloading data, review its license/access terms and pass "
            "--confirm-rights only when your intended use is allowed."
        )

    if args.local_text_file is not None:
        source_path = args.local_text_file.resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Text corpus not found: {source_path}")
        args.dataset = f"local/{source_path.stem}"
        with source_path.open("rb") as source_file:
            content_hash = hashlib.file_digest(source_file, "sha256").hexdigest()
        if args.revision not in (None, content_hash):
            raise ValueError("--revision is for Hugging Face datasets, not local files")
        args.revision = content_hash
        dataset: Any = LocalCorpusStream(source_path, args.max_document_chars)
    else:
        dataset = load_huggingface_dataset(args)

    if args.inspect:
        show_schema(dataset)
        return args.output_root
    encoding = tiktoken.get_encoding(args.tokenizer)
    output_dir = args.output_root / re.sub(r"[^A-Za-z0-9_.-]+", "__", args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, Any] | None = None

    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"{manifest_path} already exists. Use --resume to continue or "
                "choose another --output-root; existing shards are not overwritten."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_config = manifest_config(args)
        if manifest.get("config") != expected_config:
            raise ValueError(
                "Resume settings differ from the existing manifest. Use the "
                "same dataset, revision, fields, filters, tokenizer, split, and "
                "shard size, or choose a new output directory."
            )
        if manifest.get("complete"):
            print(f"Ingestion is already complete: {manifest_path}")
            return output_dir
    elif any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} contains files but no manifest; choose a new output root "
            "rather than risk overwriting data."
        )

    remove_uncommitted_files(output_dir, manifest)
    if manifest is None:
        manifest = {
            "format_version": 1,
            "config": manifest_config(args),
            "records_seen": 0,
            "documents_written": 0,
            "documents_filtered": 0,
            "documents_missing_text": 0,
            "tokens_written": 0,
            "shards": {"train": [], "validation": []},
            "complete": False,
            "stream_state": None,
        }

    if manifest.get("stream_state") is not None:
        load_state = getattr(dataset, "load_state_dict", None)
        if load_state is not None:
            load_state(manifest["stream_state"])
            skip_records = 0
        else:
            skip_records = int(manifest["records_seen"])
    else:
        skip_records = int(manifest["records_seen"])

    writers = {
        name: TokenShardWriter(
            output_dir,
            name,
            args.shard_tokens,
            manifest["shards"][name],
        )
        for name in ("train", "validation")
    }
    records_seen = int(manifest["records_seen"])
    documents_written = int(manifest["documents_written"])
    documents_filtered = int(manifest["documents_filtered"])
    documents_missing_text = int(manifest["documents_missing_text"])
    tokens_written = int(manifest["tokens_written"])
    records_this_run = 0
    token_limit_reached = False
    checkpoint_shard_counts = {
        split: len(shards) for split, shards in manifest["shards"].items()
    }

    try:
        iterator: Iterator[Mapping[str, Any]] = iter(dataset)
        for _ in range(skip_records):
            next(iterator, None)

        while True:
            try:
                record = next(iterator)
            except StopIteration:
                break

            records_seen += 1
            records_this_run += 1
            text = text_from_record(record, args.text_field)
            if text is None or not text.strip():
                documents_missing_text += 1
            elif (
                args.include_keyword
                and not contains_keyword(text, args.include_keyword)
            ) or (
                args.exclude_keyword
                and contains_keyword(text, args.exclude_keyword)
            ):
                documents_filtered += 1
            else:
                digest = hashlib.sha256(
                    f"{args.dataset}@{args.revision or 'default'}:{records_seen}".encode()
                ).digest()
                is_validation = (
                    int.from_bytes(digest[:8], "big") / (1 << 64)
                    < args.validation_fraction
                )
                split_name = "validation" if is_validation else "train"
                writer = writers[split_name]
                document_token_count = 0
                for text_chunk in _iter_text_chunks(text):
                    token_ids = encoding.encode(
                        text_chunk,
                        allowed_special={END_OF_TEXT},
                    )
                    writer.write(token_ids)
                    document_token_count += len(token_ids)
                writer.write([encoding.encode_single_token(END_OF_TEXT)])
                document_token_count += 1
                documents_written += 1
                tokens_written += document_token_count

            checkpoint_due = (
                records_this_run % args.checkpoint_records == 0
                or any(
                    len(writer.completed_shards) > checkpoint_shard_counts[split]
                    for split, writer in writers.items()
                )
            )
            token_limit_reached = (
                args.max_tokens is not None and tokens_written >= args.max_tokens
            )
            document_limit_reached = (
                args.max_documents is not None
                and records_this_run >= args.max_documents
            )
            if checkpoint_due or token_limit_reached or document_limit_reached:
                commit_checkpoint(
                    dataset,
                    manifest,
                    writers,
                    records_seen,
                    documents_written,
                    documents_filtered,
                    documents_missing_text,
                    tokens_written,
                    complete=False,
                )
                checkpoint_shard_counts = {
                    split: len(shards)
                    for split, shards in manifest["shards"].items()
                }
            if token_limit_reached or document_limit_reached:
                break

        commit_checkpoint(
            dataset,
            manifest,
            writers,
            records_seen,
            documents_written,
            documents_filtered,
            documents_missing_text,
            tokens_written,
            complete=not token_limit_reached
            and not (
                args.max_documents is not None
                and records_this_run >= args.max_documents
            ),
        )
    except BaseException:
        for writer in writers.values():
            writer.abort()
        raise

    print(f"Saved token shards and manifest under {output_dir}")
    print(
        f"records={records_seen:,}, documents={documents_written:,}, "
        f"filtered={documents_filtered:,}, missing_text={documents_missing_text:,}, "
        f"tokens={tokens_written:,}"
    )
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream a Hugging Face dataset or local corpus into uint16 token shards."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Hugging Face dataset repository ID")
    source.add_argument(
        "--local-text-file",
        type=Path,
        help="Local text corpus separated into documents by standalone <|endoftext|> lines",
    )
    parser.add_argument("--config", help="Optional dataset configuration/subset")
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", help="Pin a dataset commit/tag for reproducibility")
    parser.add_argument("--text-field", default="text", help="Text field path, e.g. text or article.body")
    parser.add_argument("--tokenizer", default="gpt2", help="tiktoken encoding name")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for dataset-specific shards",
    )
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument(
        "--checkpoint-records",
        type=int,
        default=1_000_000,
        help="Persist a resumable checkpoint after this many stream records",
    )
    parser.add_argument(
        "--max-document-chars",
        type=int,
        default=10_000_000,
        help="Refuse a local document larger than this to bound RAM use",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.005)
    parser.add_argument("--include-keyword", action="append", default=[])
    parser.add_argument("--exclude-keyword", action="append", default=[])
    parser.add_argument("--max-documents", type=int, help="Limit records for a smoke test")
    parser.add_argument("--max-tokens", type=int, help="Stop after at least this many output tokens")
    parser.add_argument("--inspect", action="store_true", help="Print first-record fields without writing")
    parser.add_argument("--resume", action="store_true", help="Resume from the manifest checkpoint")
    parser.add_argument(
        "--confirm-rights",
        action="store_true",
        help="Confirm that you reviewed the dataset terms and may use it as intended",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.include_keyword = [keyword.casefold() for keyword in args.include_keyword]
    args.exclude_keyword = [keyword.casefold() for keyword in args.exclude_keyword]
    if args.max_documents is not None and args.max_documents <= 0:
        raise SystemExit("--max-documents must be positive")
    if args.max_tokens is not None and args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")
    try:
        ingest_dataset(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Ingestion failed: {error}") from error


if __name__ == "__main__":
    main()
