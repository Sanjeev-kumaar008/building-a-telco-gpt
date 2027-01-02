from __future__ import annotations

from typing import Any


def load_huggingface_dataset(args: Any) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install the project dependencies first with `uv sync --inexact`; "
            "dataset streaming requires the `datasets` package."
        ) from error

    dataset_options: dict[str, Any] = {
        "path": args.dataset,
        "split": args.split,
        "streaming": True,
        "revision": args.revision,
    }
    if args.config:
        dataset_options["name"] = args.config
    return load_dataset(**dataset_options)
