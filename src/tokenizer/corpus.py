from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pymupdf4llm

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_corpus(
    books_dir: Path = PROJECT_ROOT / "telecom_books",
    output_path: Path = PROJECT_ROOT / "telco-corpus.txt",
) -> Path:
    books_dir = books_dir.resolve()
    output_path = output_path.resolve()
    if not books_dir.is_dir():
        raise FileNotFoundError(f"Books folder not found: {books_dir}")

    pdf_files = sorted(
        (path for path in books_dir.rglob("*") if path.is_file() and path.suffix.casefold() == ".pdf"),
        key=lambda path: path.relative_to(books_dir).as_posix().casefold(),
    )
    if not pdf_files:
        raise FileNotFoundError(f"No PDF books found under: {books_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as corpus_file:
            temp_path = Path(corpus_file.name)
            for index, pdf_path in enumerate(pdf_files):
                relative_path = pdf_path.relative_to(books_dir).as_posix()
                print(f"Extracting {relative_path}...")
                text = pymupdf4llm.to_markdown(
                    str(pdf_path),
                    force_text=False,
                    use_ocr=False,
                )
                if not text.strip():
                    print(f"  No selectable text; retrying {relative_path} with OCR...")
                    text = pymupdf4llm.to_markdown(
                        str(pdf_path),
                        force_text=False,
                        use_ocr=True,
                        force_ocr=True,
                    )
                if not text.strip():
                    raise ValueError(f"No extractable text found in {relative_path}")

                if index:
                    corpus_file.write("\n\n<|endoftext|>\n\n")
                corpus_file.write(f"# SOURCE: {relative_path}\n\n{text}")
                print(f"  Extracted {len(text):,} characters")

        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    print(f"Saved {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)")
    return output_path


def main() -> None:
    build_corpus()
