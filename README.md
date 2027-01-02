# Building a Telco GPT

This project builds a Markdown-formatted training corpus from locally supplied
PDFs and can stream Hugging Face datasets into disk-backed GPT-2 token shards.
`Tokenizer_Transfomer.ipynb` is a learning notebook; use a lazy shard reader for
large training runs rather than constructing every overlapping sequence in RAM.

## Build the corpus

```powershell
uv sync --inexact
uv run --no-sync build-telco-corpus
```

Place source PDFs in `telecom_books/` (nested folders are supported). The
corpus builder writes `telco-corpus.txt` with a source label and
`<|endoftext|>` separator between books. Text inside detected picture and
formula regions is omitted. The builder processes local PDFs only; it does not
download or clone sources.

Open `Tokenizer_Transfomer.ipynb` after building the corpus. The tokenizer
vocabulary size comes from GPT-2 (`tokenizer.n_vocab`); corpus token counts and
the number of training windows are different quantities.

## Stream a Hugging Face dataset into token shards

Install dependencies. `--inexact` preserves locally installed packages that
are not declared by this project (for example, a separately installed
PyTorch build):

```powershell
uv sync --inexact
```

Review the dataset card, license, and any gated-repository conditions first.
For gated repositories, accept the terms on Hugging Face and authenticate with
`hf auth login`; never put an access token in a command checked into Git.

Inspect a dataset's first record before choosing its text field:

```powershell
uv run --no-sync ingest-telco-dataset --dataset AliMaatouk/Tele-Data --inspect
uv run --no-sync ingest-telco-dataset --dataset GSMA/3GPP --inspect
```

The locally extracted PDF corpus can be converted to the same token-shard
format without loading PyTorch or the model:

```powershell
uv run --no-sync ingest-telco-dataset `
  --local-text-file telco-corpus.txt `
  --validation-fraction 0.1 `
  --confirm-rights
```

For a local corpus, documents are separated by standalone
`<|endoftext|>` lines. The source file is hashed for resume validation, and
`--max-document-chars` (10 million by default) bounds the in-memory document
buffer. The local file should be the output of the corpus builder or follow
that separator format.

Then supply the actual text field shown by inspection. Start with a small,
filtered smoke test:

```powershell
uv run --no-sync ingest-telco-dataset `
  --dataset AliMaatouk/Tele-Data `
  --text-field text `
  --include-keyword wireless `
  --include-keyword telecom `
  --max-documents 100 `
  --shard-tokens 1000000 `
  --confirm-rights
```

Remove `--max-documents` for a full stream. The default output is
`data/token-shards/<dataset-id>/`; each dataset gets its own directory,
`train-*.bin` and `validation-*.bin` shards, plus a `manifest.json`. Token IDs
are little-endian unsigned 16-bit integers (GPT-2 has 50,257 IDs). Default
shards hold up to 10 million tokens, and validation is assigned by whole
document using a deterministic hash. Repeated `--include-keyword` options use
OR matching; exclude keywords are applied afterward. Keyword filtering happens before
tokenization. The ingest process does not load PyTorch or the model.

The manifest is checkpointed every 1,000,000 stream records and when a shard
fills. If the source supports Hugging Face streaming state, that cursor is
saved; otherwise resume replays and skips the already committed records, which
is safe but can take time. Resume with the same options plus `--resume`:

```powershell
uv run ingest-telco-dataset `
  --dataset AliMaatouk/Tele-Data `
  --text-field text `
  --include-keyword wireless `
  --include-keyword telecom `
  --confirm-rights `
  --resume
```

Inspect every dataset independently: field names, split names, formats, and
access requirements vary. Do not assume `text` is the right field. Each
source's shards stay separate so the training run can explicitly choose or
weight sources; this first version does not perform cross-dataset deduplication
or combine records with different schemas.

## Prepare training input and target tensors

Ingestion writes token IDs to shards; it does not train the model. Once
ingestion has stopped, `training_data_prep.py` reads those shards lazily and
builds next-token examples. For example, with token IDs `[10, 11, 12, 13]`
and a context length of 3:

```text
input_ids: [10, 11, 12]
targets:   [11, 12, 13]
```

The target is the input shifted one place to the right: at each position the
model learns to predict the following token. With batch size 2 and context
length 3, the DataLoader returns input and target tensors shaped `[2, 3]`.
The loader can read a sample across adjacent shard-file boundaries. Since
ingestion adds an end-of-text token after each document, the model can learn
where a document ends.

Example: preview one batch from the local corpus shards:

```powershell
uv run --no-sync python -m tokenizer.data_preprocess.training_data_prep `
  --data-dir data/token-shards/local__telco-corpus `
  --split train `
  --context-length 128 `
  --batch-size 2 `
  --batches 1
```

This prints tensor shapes, data types, and the first input/target pair. It does
not perform an optimizer step or train the model. The dataset reads only the
requested token window from disk; it does not load every shard into RAM. By
default, sample indexes are shuffled with a bounded 100,000-index buffer rather
than constructing a full random permutation of a huge dataset. Use
`--no-shuffle` for sequential reading, or `--shuffle-buffer-size` to change
the memory-versus-shuffle tradeoff. PyTorch must be installed in the selected
environment for this loader.

## Compute-aware training roadmap

Keep ingestion and training as separate jobs. On a laptop with limited RAM,
stream records and write shards to disk, then stop ingestion before training.
For the least resource contention, prepare/upload shards from the laptop and
train in Kaggle. Do not load `telco-corpus.txt` or all token shards into a
single Python list/tensor.

Before a long run:

1. Verify the actual Kaggle accelerator with `nvidia-smi`, GPU count and VRAM;
   assigned hardware and session quotas can vary.
2. Use the lazy shard-backed `TokenShardDataset` and `make_dataloader` in
   `training_data_prep.py` to yield `(input_ids, next_token_targets)` batches.
   Keep train and validation splits separate and avoid materializing all
   overlapping windows in RAM.
3. Run a tiny smoke test (one GPU, short context, microbatch 1-2, tens of
   training steps). Confirm loss/gradients, checkpoint save/load, and a clean
   restart before scaling.
4. Scale one variable at a time: sequence length, microbatch, then model
   width/depth. Measure peak allocated/reserved CUDA memory and tokens/second.
   Use gradient accumulation to increase effective batch without increasing
   activation memory; mixed precision and activation checkpointing are further
   trade-offs, not free extra capacity.
5. Only then try multi-GPU. DDP replicates the model and optimizer on every
   GPU and synchronizes gradients; it improves throughput but does not pool
   their VRAM. FSDP/ZeRO shard parameters, gradients, and optimizer state but
   add complexity and communication. Start DDP only after the single-GPU
   baseline is correct.
6. Save resumable checkpoints (model, optimizer, scheduler, scaler, step, RNG
   state) to persistent storage regularly; Kaggle sessions are temporary.
   Track training and held-out validation loss to catch overfitting.

For a practical scale estimate, FP32 Adam training uses roughly 16 bytes per
parameter for weights, gradients, and two optimizer moments: a 500M model is
about 8 GB before activations, temporary buffers, and allocator overhead.
Mixed precision changes that budget but does not guarantee a fit. Check the
actual Kaggle GPU and VRAM for each session; CPU RAM and GPU VRAM are separate
limits. DDP's effective tokens per optimizer update are
`microbatch_per_gpu * sequence_length * GPU_count * accumulation_steps`, but
each DDP GPU still needs memory for a full model replica and its optimizer.

Study in this order: PyTorch tensors/autograd and `Dataset`/`DataLoader`;
causal language-model targets and cross-entropy; parameter/activation memory
accounting and GPU utilization; FP16 autocast and gradient scaling; gradient
accumulation/checkpointing; checkpointing and reproducibility; then DDP
(`torchrun`, rank/local-rank, sampler, synchronization) and finally sharding
(FSDP/ZeRO). A 500M-parameter pretraining run is a scale-up goal, not the first
smoke test; data volume, GPU hours, context, architecture, and validation
quality all matter alongside parameter count.

Suggested exercises: (1) inspect Kaggle's assigned devices with `nvidia-smi`;
(2) train a tiny model for a few dozen steps from one shard and verify loss,
gradients, and checkpoint reload; (3) measure peak VRAM and tokens/second while
changing only context length or microbatch; (4) increase effective batch with
gradient accumulation; (5) run DDP only if multiple GPUs are actually
assigned, checking rank-to-device placement and throughput; (6) study FSDP or
ZeRO only after the single-GPU and DDP baselines work. Upload prepared shards
as a Kaggle input dataset and write checkpoints to persistent Kaggle output.

PDF source material, extracted corpora, token shards, and local virtual
environments are excluded from version control. Add only material you have the
right to use.