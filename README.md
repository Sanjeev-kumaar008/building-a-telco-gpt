# Building a Telco GPT

This project builds a Markdown-formatted training corpus from locally supplied
PDFs, then uses a GPT-2 BPE tokenizer and PyTorch to create training windows
and token embeddings in `Tokenizer_Transfomer.ipynb`.

## Build the corpus

```powershell
uv sync
uv run build-telco-corpus
```

Place source PDFs in `telecom_books/` (nested folders are supported). The
corpus builder writes `telco-corpus.txt` with a source label and
`<|endoftext|>` separator between books. Text inside detected picture and
formula regions is omitted. The builder processes local PDFs only; it does not
download or clone sources.

Open `Tokenizer_Transfomer.ipynb` after building the corpus. The tokenizer
vocabulary size comes from GPT-2 (`tokenizer.n_vocab`); corpus token counts and
the number of training windows are different quantities.

PDF source material, the extracted corpus, and local virtual environments are
excluded from version control. Add only material you have the right to publish.