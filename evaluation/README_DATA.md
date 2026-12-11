# Evaluation data: provenance and status

Audited 2026-07-17 on branch `delta-v1.1`. Nothing in this directory is
modified by the rescoring pipeline; all derived outputs go to
`evaluation/derived/` (gitignored, regenerable).

## License

The Apache-2.0 license of the misnomer code does **not** cover this data.

- **Ground truth** (`ground_truth` field in every file, and the ground-truth
  words in `outputs/` and `evaluation/derived/`): IAM Handwriting Database
  transcriptions, obtained via the Hugging Face dataset
  [`Teklia/IAM-line`](https://huggingface.co/datasets/Teklia/IAM-line). They
  remain under the IAM database's terms and that dataset's license; consult
  both before reuse or redistribution.
- **Model transcriptions** (`predicted_text`) were produced by the systems
  named in each file name and are subject to those providers' terms of use.
- **Scores, tables, and annotations** produced by misnomer and the analysis
  scripts: TODO(author) — state a license (e.g. CC-BY-4.0) once the IAM
  redistribution terms are confirmed.

## Source of truth: the seven per-model files

`<model>_results.jsonl`, one JSON object per IAM line. After deduplication
(below) every file covers exactly indices 0..10372 (10,373 lines), and
`ground_truth` is byte-identical across all seven files at every index
(verified — no misjoins).

**Ground-truth provenance**: HuggingFace dataset `Teklia/IAM-line`,
splits train + validation + test concatenated in that order
(6,482 + 976 + 2,915 = 10,373 — exact match). The row index here is the
row index of that concatenation, so line images for human validation can
be re-joined from the dataset by index. IAM ground truth uses spaced
punctuation ("Carlyle , and ,"); the aligner strips boundary punctuation,
so this convention never reaches the classifier.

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

## Quarantined files — do not read, do not delete

- `full_eval_results.jsonl` (141,653 rows): self-appended composite;
  `image_path` no longer identifies rows for 5 of 7 models. Kept for
  history. Any analysis must use the per-model files instead.
- `false_negatives_analysis.jsonl` (37,547 rows): derivation unclear;
  treat as suspect until re-derived from the per-model files.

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
