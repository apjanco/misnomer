# Evaluation data: provenance and status

Audited 2026-07-17 on branch `delta-v1.1`. Nothing in this directory is
modified by the rescoring pipeline; all derived outputs go to
`evaluation/derived/` (gitignored, regenerable).

**The IAM ground truth is not stored here.** Since 2026-12-11 the results
files hold predictions only; every script fetches the ground truth from a
pinned Hugging Face revision and joins it by row index (see "Ground truth"
below). Earlier commits of this repository still contain the embedded text.

## License

The Apache-2.0 license of the misnomer code does **not** cover this data, or
the IAM-derived files listed under "Where IAM text appears" below.

### IAM ground truth: non-commercial research only

The ground truth is text from the IAM Handwriting Database (University of
Bern, FKI group), fetched at run time from the Hugging Face dataset
[`Teklia/IAM-line`](https://huggingface.co/datasets/Teklia/IAM-line) and not
redistributed in the current tree.
The official terms, verbatim from the
[IAM database page](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database)
(read 2026-12-11 via the Internet Archive snapshot of 2026-11-21; the live site
currently serves an expired TLS certificate):

> **Terms of Use and Citation Request.** This database may be used for
> non-commercial research purpose only. If you publish material based on this
> database, we request you to include a reference to paper [4].

> [4] U. Marti and H. Bunke. The IAM-database: An English Sentence Database
> for Off-line Handwriting Recognition. *Int. Journal on Document Analysis and
> Recognition*, Volume 5, pages 39–46, 2002.
> [doi:10.1007/s100320200071](https://doi.org/10.1007/s100320200071)

Download from FKI requires registration, which accepts the same terms. The
Teklia/IAM-line card declares `license: mit` but says nothing about the
upstream terms; a repackager's license cannot relax them, so treat the IAM
terms as binding. The terms do not explicitly address redistributing the
transcriptions. Their text is itself drawn from the LOB corpus of British
English (reference [5] on the IAM page), which has its own terms.

### Everything else

- **Model transcriptions** (`predicted_text`) were produced by the systems
  named in each file name and are subject to those providers' terms of use.
  They largely reproduce the IAM text, so the IAM terms apply to them too.
- **Scores, tables, and annotations** produced by misnomer and the analysis
  scripts contain IAM words and lines, so they can be offered under
  non-commercial terms at most (e.g. CC-BY-NC-4.0). TODO(author): choose.

### Where IAM text still appears in this repository

- The model predictions in `evaluation/*_results.jsonl`, which largely
  reproduce the lines they transcribe.
- Ground-truth words in `outputs/` and `evaluation/derived/` (gitignored):
  `substitutions.csv` lists each substituted word with a few words of context.
- Outside the reproduction workflow: `tests/test_data.jsonl` and
  `tests/test_data_semerr.jsonl` (90 lines each, used only by
  `tests/eval_notebook.ipynb`), `scripts/false_positives/high_semantic_errors.csv`,
  the notebooks (`tests/eval_notebook.ipynb`, `scripts/*/analysis.ipynb`,
  `archive/evaluation/full_eval_noteboot.ipynb`), `tests/test_notes.md`, and single
  example lines quoted in a few tests and source comments.

## Source of truth: the per-system files

`<system>_results.jsonl` (ten systems), one JSON object per IAM line,
predictions only. After deduplication (below) every file covers exactly
indices 0..10372 (10,373 lines).

## Ground truth

`iam_ground_truth.py` downloads HuggingFace dataset `Teklia/IAM-line` at
pinned revision `fbdad97500ce54635c0d1ba306bf535cb40656cf` (2024-03-14),
concatenates splits train + validation + test in that order
(6,482 + 976 + 2,915 = 10,373), and checks the joined text against a
SHA-256 (`906cd47e…`) so an upstream change fails loudly instead of shifting
rows. The first call downloads ~254 MB of parquet (the files also hold the
line images) into the Hugging Face cache; it needs `pyarrow`
(`uv sync --group eval`). Run manifests record the revision and hash.

The row index is the row index of that concatenation, so line images for
human validation can be re-joined from the dataset by index. IAM ground
truth uses spaced punctuation ("Carlyle , and ,"); the aligner strips
boundary punctuation, so this convention never reaches the classifier.

**Migration record.** Until 2026-12-11 the results files embedded a
`ground_truth` field. Before it was removed, it was verified byte-identical
across all files and to the pinned revision at every index (zero
mismatches). `strip_ground_truth.py` removed it, after checking that
re-serializing each record reproduced the original line byte for byte, so
no other field changed. The reference smoke outputs in `outputs/` are
byte-identical before and after. `rescore_iam.py` still accepts older copies
of the files with the field present, and aborts if it disagrees with the
fetched text.

Schema quirks from incremental development, all handled by
`rescore_iam.py`:

- The index key is `index` (chatgpt-gpt4o, chatgpt5, claude-vision,
  gemini-portkey), `image_idx` (chandra), or `image_path`
  (Qwen3-VL-8B-Instruct, tesseract — an integer despite the name).
- `cer`/`wer` scales differ across files (fractions vs percentages). The
  rescorer recomputes both and uses neither.
- The in-loop metric columns (`semantic_error`, `kl_divergence`, `entropy`,
  `mean_gt_rank`, `top5_accuracy`, `logprobs`, `mean_logprob`, `confidence`)
  are **invalid** (computed inside the generation loop; see the July 2026
  review). Never use them. All scoring is post-hoc via misnomer.

## Deduplication: last-write-wins, and why that is provably safe here

Two files contain duplicated indices from checkpoint-resume:
chatgpt5 (38 duplicated indices) and gemini-portkey (85). In **every**
duplicated index the earlier row has an empty `predicted_text` and the later
row has text: the run retried failed lines and appended the result. Zero
cases exist in the opposite direction, so keeping the last row per index
never discards a transcription. `rescore_iam.py` re-verifies this on every
run and aborts if the pattern is ever violated.

## Known data facts (post-dedupe)

- **Empty predictions** (scored as coverage failures, no word-level stats):
  chatgpt5 **2,285** (22.0% — real run behavior, spread across the corpus,
  median 20 s inference before returning nothing), tesseract 913,
  claude-vision 9, chatgpt-gpt4o 1 (+1 row with a recorded API 500),
  gemini-portkey 1.
- **Degenerate long outputs** (`len(pred) > 2·len(gt)+20`): gemini-portkey
  74 (mostly leaked chain-of-thought, e.g. index 8600 "Final check against
  constraints:** The user requested *only* the transcribed text..."),
  chatgpt-gpt4o 12, claude-vision 3, chandra 1 (a 6,532-character repetition
  loop against an 8-character line). The rescorer stores `pred_len`,
  `gt_len`, and `insertion_ratio` per row so analyses can filter these with
  a disclosed rule; no exclusion is baked into the data.
- IAM line 1222 genuinely begins with the word "sure" — it is a
  transcription, not a refusal preamble; misnomer's refusal regex is
  anchored and does not fire on it.

## Removed files

Deleted from the tree on 2026-12-11 because they embedded IAM ground truth
and nothing in the workflow reads them; they remain in git history.

- `full_eval_results.jsonl` (141,653 rows): self-appended composite;
  `image_path` no longer identified rows for 5 of 7 models. Was quarantined.
  `archive/evaluation/full_eval_noteboot.ipynb` read it.
- `false_negatives_analysis.jsonl` (37,547 rows): derivation unclear; was
  quarantined. `archive/scripts/false_negatives/` read or wrote it.
- `gemini-portkey_checkpoint.json`: the gemini-portkey run's resume
  checkpoint, a duplicate of `gemini-portkey_results.jsonl`.

## Rescoring (misnomer v1.1, strict)

To reproduce the tables end to end, use `./reproduce.sh` at the repo root
(see the root README, "Reproducing the evaluation"). It runs the commands
below and then `analysis.py`, writing to `outputs/`. To run the stages by hand:

```bash
# smoke test: every 100th line, ~104 lines/model, ~1 min total on MPS
uv run python evaluation/rescore_iam.py --out evaluation/derived/smoke_v11 \
    --sample-every 100 --device auto --dtype float32

# full run: all 10,373 lines x 7 models, ~1-1.5 h on Apple silicon
uv run python evaluation/rescore_iam.py --out evaluation/derived/full_v11 \
    --device auto --dtype float32
```

Verified on the smoke sample: reruns are byte-identical (fp32); bfloat16
produces the same substitution sets with zero class flips and zero Δ sign
flips (Δ magnitudes drift, mean ≈0.4 — do not cite bf16 Δ to decimals), and
is ~4x slower than fp32 on MPS, so fp32 is the reference configuration.

Tables from a rescored run (prints them; `--out` also writes
`summary_table.txt` and `sensitivity_tables.txt`; `--ci` adds bootstrap
intervals):

```bash
uv run python evaluation/analysis.py evaluation/derived/full_v11 --out evaluation/derived/full_v11
```
Every run writes a `manifest.json` with config, package versions, input
file hashes, dedupe statistics, and timings.

## kraken-mccatmus baseline (added 2026-07-18)

`kraken-mccatmus_results.jsonl`: kraken 7.0.2 with McCATMuS_nfd_nofix_V1
(Zenodo 10.5281/zenodo.13788177 — the only public kraken model claiming
modern English handwriting) over the same Teklia/IAM-line images, generated
by `run_kraken_mccatmus.py` (synthetic-baseline segmentation; the blla
neural segmenter is impractically slow on these line strips — see the
script docstring). The script takes `--model` and `--lines-dir` arguments;
kraken is not a misnomer dependency, so this file is an input to the
reproduction workflow, not regenerated by it. 10,373 rows, complete, 1 empty, mean CER 34.2%.
Purpose: a second conventional-ATR control besides tesseract. Its
misnomer profile matches theory: GARBLE-dominated, and its accidental
real-word substitutions are prior-preferred only ~8% of the time
(SEMANTIC median Δ = −6.9) — the no-deep-prior baseline, now replicated
across two independent conventional systems.
