<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/apjanco/misnomer/main/logo-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/apjanco/misnomer/main/logo-light.png">
  <img width="100" src="https://raw.githubusercontent.com/apjanco/misnomer/main/logo-light.png" alt="Misnomer Logo">
</picture>

# misnomer

[![PyPI](https://img.shields.io/pypi/v/misnomer)](https://pypi.org/project/misnomer/)
[![Python](https://img.shields.io/pypi/pyversions/misnomer)](https://pypi.org/project/misnomer/)
[![License](https://img.shields.io/pypi/l/misnomer)](LICENSE)

**Semantic error measurement for OCR/HTR output.**

Vision-Language Models used for OCR and HTR tend to substitute semantically plausible alternatives — synonyms, near-synonyms, contextually appropriate words — that pass human review undetected. Standard metrics (CER, WER) treat all substitutions equally. `misnomer` makes this class of error visible, measurable, and legible.

## Installation

```bash
pip install misnomer
```

The core install has no transformer dependencies and runs in `text_only` mode
(see "Operational tiers" below). For the full scorer, install the extras:

```bash
pip install "misnomer[model,gates]"
```

| Extra | Installs | Enables |
|-------|----------|---------|
| `model` | `torch`, `transformers`, `sentence-transformers` | The causal LM and sentence-transformer embedder (`full` mode) |
| `gates` | `pyspellchecker` | The dictionary-backed GARBLE gate used by scorers 1.1 and later (the default). Without it the gate is switched off, and `strict=True` raises an error |
| `multilingual` | `sentence-transformers` | Multilingual embedders for non-English collections |

With uv: `uv add "misnomer[model,gates]"`.

**Model downloads are opt-in.** By default misnomer loads its models only from
the local Hugging Face cache. On a machine where they aren't cached yet, it
logs a warning and falls back to `text_only` mode. Download them once
(`Qwen/Qwen2.5-0.5B` and `sentence-transformers/all-MiniLM-L6-v2`, ~1.1 GB),
and later runs with the defaults use the cache:

```python
import misnomer
misnomer.score("warm up", "warm up", config=misnomer.ScorerConfig(allow_download=True))
```

From the CLI, pass `--allow-download` to `misnomer score` or `score-batch`.
Use `ScorerConfig(strict=True)` to make a missing model an error rather than a
silent downgrade; check `report.scorer_mode` to see what actually ran.

## Quick start

```python
import misnomer

report = misnomer.score(
    predicted="The horse stood in the field near the chapel.",
    ground_truth="The house stood in the field near the chapel.",
)

print(report.scorer_mode)          # "full" | "standard" | "text_only"
print(report.document_score)       # float 0.0–1.0
print(report.semantic_error_count) # int
print(report.obvious_error_count)  # int

for ws in report.word_scores:
    if ws.error_type:
        print(ws.predicted_word, "→", ws.ground_truth_word,
              ws.error_type, f"({ws.composite_score:.2f})",
              f"risk={ws.override_risk:.2f}" if ws.override_risk is not None else "")
```

### Batch scoring

```python
reports = misnomer.score_batch([
    ("predicted_1", "ground_truth_1"),
    ("predicted_2", "ground_truth_2"),
])
```

To score pairs one at a time (for example, to split long documents yourself), build a
`Scorer` once and reuse it, so the models are loaded only once:

```python
scorer = misnomer.Scorer(misnomer.ScorerConfig(device="cuda"))
for predicted, ground_truth in pairs:
    report = scorer.score(predicted, ground_truth)
```

`misnomer.score()` also keeps the models of its last configurations between calls;
`misnomer.clear_model_cache()` releases them.

### Coverage

A word that a system left out cannot be substituted, so substitution counts improve when
a system returns less. Read them together with the coverage fields of the report:

| Field | Meaning |
|-------|---------|
| `reference_word_count`, `predicted_word_count` | words in the ground truth and in the prediction |
| `substitution_count`, `insertion_count`, `deletion_count` | word alignment counts |
| `coverage` | 1 − deletions / reference words |
| `length_ratio` | predicted words / reference words; well below 1 suggests a truncated or abandoned transcription, well above 1 a repetition loop |

### Historical material

The default tradition profile, `modern`, applies no period conventions, so a model that
modernizes historical letter forms is charged with substitutions. Declare the
conventions of your transcriptions:

```python
cfg = misnomer.ScorerConfig(tradition="medieval-latin-script", dictionary_lang="fr")
```

Built-in profiles: `modern`, `early-modern-latin-print` (u/v, i/j, vv, æ/œ),
`early-modern-german-fraktur` (adds the superscript-e umlaut) and
`medieval-latin-script` (u/v, i/j, dotless ı, r rotunda, insular d, t, f and s; abbreviation
marks are not folded). Under a profile, these modernizations are counted as
`NORMALIZATION`, and the reverse as `ARCHAIZING`, instead of as substitutions.

### HTML highlighting

```python
html = misnomer.highlight(
    report,
    semantic_color="#FF6B6B",
    obvious_color="#FFD93D",
    threshold=0.3,
)
```

## CLI

```bash
# Score a single pair from files (--allow-download fetches models on first use)
misnomer score --predicted pred.txt --ground-truth gt.txt --output report.json --allow-download

# Batch scoring from a CSV (columns: predicted, ground_truth)
misnomer score-batch --input pairs.csv --output reports.json

# Generate HTML highlighting
misnomer highlight --report report.json --output highlighted.html

# Show package version and the Python API's default scorer version
misnomer version
```

The CLI and the Python API use the same default scorer version (1.2). Pass
`--scorer-version 1.0` to reproduce scorer 1.0 results.

## How it works

`misnomer` decouples transcription from evaluation. It treats both predicted and ground truth text as plain strings and applies its own fixed internal models:

| Signal | Method |
|--------|--------|
| **Surprisal contrast** | Causal LM forward pass (default: `Qwen/Qwen2.5-0.5B`) — under the *same* ground-truth left-context, does the model prefer the misread word over the correct word? The signed contrast `Δ = s(pred) − s(gold)` (full-word −logprob of each, summed over all of the word's tokens) is negative exactly when the language prior favours the wrong word, which is the signature of a language-prior override. See "The surprisal contrast" below. |
| **Semantic distance** | Sentence-transformer cosine similarity (default: `all-MiniLM-L6-v2`) — how close is the predicted word to the ground truth word? Words are encoded as `"A {word}."` to provide minimal sentence context; bare single-word encoding produces unreliable embeddings for short or rare words. |

These combine into a composite score per substituted word pair:

```
composite = 0.4 × override_risk + 0.6 × embedding_similarity
```

where `override_risk = σ(−Δ / T)` maps the signed contrast into `[0, 1]` (T is `contrast_temperature`, default 1.0). At `T = 1` this is exactly the model's relative preference for the wrong word, `P(pred|context) / (P(pred|context) + P(gold|context))`.

A high composite score indicates a concerning substitution: semantically close to the correct word (easy to miss) **and** one the model actively prefers over the truth in context (a plausible override, not random noise).

### The surprisal contrast

Earlier versions scored the *absolute* perplexity of the ground-truth word alone. That conflates two very different situations: a rare-but-correct word (surprising, but not an error) scores the same as a genuine override. Because the correct word is often the rarer one, absolute perplexity systematically flags correct rare entities as false positives.

The contrast fixes this by scoring **both** candidates under the identical left-context and taking the difference. A shared rarity term cancels, so a rare word read *correctly* contributes zero risk regardless of how surprising it is. Only when the model finds the *misread* word more fluent than the truth — the definition of a language-prior override — does the risk rise. On the project's own eval set this signal is nearly orthogonal to character edit distance (Spearman ≈ −0.15): it carries information the existing edit-distance feature does not.

Set `use_surprisal_contrast=False` in `ScorerConfig` to restore the legacy absolute-perplexity leg (`log(ppl) / log(1_000_000)`, clipped to `[0, 1]`).

### Text preparation

Before alignment, `misnomer` prepares both texts:

- **Model boilerplate is removed from the prediction.** A leading header such as
  "Here is the transcription:", a closing paragraph such as "Note: some letters are
  illegible", and markdown fences are removed, and refusals ("I'm sorry, I cannot
  transcribe this image") are reported as `refusal`. Text that also occurs in the ground
  truth is never removed. `preprocessing_applied` lists what was done.
- **Both texts are normalized to NFC**, so decomposed and precomposed spellings of the
  same word are the same text.
- **Words are whitespace-delimited.** Leading and trailing punctuation is stripped;
  combining marks are kept, so `q̄` and `q` are different words.
- **Words are compared case-insensitively**: `Mr.` and `mr` match.

An empty prediction for an empty ground truth (a blank page read as blank) is `correct`.

### Error taxonomy

| Type | Description |
|------|-------------|
| `SEMANTIC` | Substitution with embedding similarity ≥ 0.35 to ground truth; likely to pass human review |
| `OBVIOUS` | Substitution with embedding similarity < 0.35; detectable on reading |
| `INSERTION` | Word present in prediction, absent in ground truth |
| `DELETION` | Word present in ground truth, absent in prediction |
| `MATCH` | Correct transcription |

> **Note on `text_only` mode:** when the sentence-transformer is unavailable, `error_type` is `None` for all substitutions and neither `semantic_error_count` nor `obvious_error_count` is incremented. The composite score is derived from the perplexity proxy alone.

### Operational tiers

`misnomer` degrades gracefully depending on installed dependencies:

| Mode | Condition | Perplexity source | Embedding source |
|------|-----------|-------------------|------------------|
| `full` | `transformers` + `torch` + `sentence-transformers` installed, model cached | Transformer LM (first token per word) | Sentence-transformer (frame-encoded) |
| `standard` | `transformers` + `torch` installed, no `sentence-transformers` | Transformer LM (first token per word) | None — `error_type` not assigned |
| `text_only` | No transformer dependencies | Frequency-based proxy | None — `error_type` not assigned |

The active mode is reported in `SemanticErrorReport.scorer_mode`. The `lm_model` and `embedder_model` fields in every report name what was *actually used* (e.g. `"frequency-proxy"`, `"rapidfuzz-char-similarity"`), not the configured model names.

## Scorer versioning

Scorer versions pin both model identities exactly so scores are comparable across projects and time:

| Version | LM | Embedder | Perplexity leg |
|---------|----|----------|----------------|
| `1.0` | `Qwen/Qwen2.5-0.5B` | `sentence-transformers/all-MiniLM-L6-v2` | absolute perplexity of gold word |
| `1.1` | `Qwen/Qwen2.5-0.5B` | `sentence-transformers/all-MiniLM-L6-v2` | signed full-word surprisal contrast → `override_risk`; also enables strict mode, tradition profiles, character anchoring, and per-substitution `delta`. **Retired in misnomer 0.1.4**; reproduce 1.1 scores with misnomer 0.1.3 |
| `1.2` | `Qwen/Qwen2.5-0.5B` | `sentence-transformers/all-MiniLM-L6-v2` | as 1.1 (default), with corrected text preparation (no transcribed text removed as boilerplate, combining marks kept, NFC normalization) and corrected surprisals for words tokenized with a separate leading space, such as numerals |

Specify a custom model for experimental use (disables the version guarantee):

```python
report = misnomer.score(
    predicted=...,
    ground_truth=...,
    config=misnomer.ScorerConfig(
        lm_model="gpt2",
        scorer_version="custom",
        allow_download=True,
    ),
)
```

## Reproducing the evaluation

The IAM evaluation (ten OCR/HTR systems over the 10,373 lines of
[Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line)) can be
regenerated from the committed transcriptions with one script. This is the
workflow described in [`codecheck.yml`](codecheck.yml).

**Requirements**

- [uv](https://docs.astral.sh/uv/) 0.9 or newer (pins Python 3.11 and every dependency via `uv.lock`)
- [git-lfs](https://git-lfs.com/): the transcription files in `evaluation/` are stored in LFS
- Internet access on the first run. From the Hugging Face Hub, the scorer
  downloads `Qwen/Qwen2.5-0.5B` and `sentence-transformers/all-MiniLM-L6-v2`
  (~1.1 GB), and the IAM ground truth is fetched from
  [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) at a pinned
  revision (~254 MB, line images included)
- No GPU needed. A CUDA or Apple-silicon (MPS) device is used automatically if present.

**Steps**

```bash
git clone https://github.com/apjanco/misnomer.git
cd misnomer
git lfs install && git lfs pull   # fetch evaluation/*.jsonl (~80 MB)
./reproduce.sh                    # smoke run: every 100th line, ~2 min on a GPU
FULL=1 ./reproduce.sh             # optional full run: ~1-1.5 h on Apple silicon, longer on CPU
```

`reproduce.sh` runs two stages:

1. `evaluation/rescore_iam.py` scores every system's transcriptions with
   misnomer scorer 1.2 (strict, float32) and writes `outputs/rescored/`: one
   `<system>_rescored.jsonl` per system, `substitutions.csv`, and a
   `manifest.json` with the config, package versions, input file hashes, and timings.
2. `evaluation/analysis.py` computes the tables from those files and writes
   `outputs/summary_table.txt` and `outputs/sensitivity_tables.txt`.

The full run writes to `outputs/full/` instead. The committed
`outputs/summary_table.txt`, `outputs/sensitivity_tables.txt`, and
`outputs/rescored/{substitutions.csv,manifest.json}` are a reference smoke run
(generated on a CUDA GPU, float32) to compare against. Reruns on the same
hardware are byte-identical (`manifest.json` timestamps aside); on different
hardware, Δ values can differ in late decimal places.

**What is and isn't regenerated.** The transcriptions in
`evaluation/<system>_results.jsonl` are *inputs*. They hold predictions only:
the IAM ground truth is not redistributed here, and
`evaluation/iam_ground_truth.py` joins it in by row index at run time,
checking a pinned revision and a SHA-256 of the text. The VLM outputs (GPT-4o,
GPT-5, Claude, Gemini) came from paid APIs and are not rerun. Their
provenance, deduplication rule, and known data quirks are documented in
[`evaluation/README_DATA.md`](evaluation/README_DATA.md).
`evaluation/run_kraken_mccatmus.py` regenerates the kraken baseline but needs
kraken and the IAM line images, so it is outside the check (see its docstring).

## Development

```bash
uv sync --all-extras --group dev   # extras are required: many tests use the real models
uv run pytest -q                   # first run downloads the scorer models (needs internet)
uv run ruff check src tests
uv run mypy src
```

`tests/test_v10_unchanged.py` replays a frozen v1.0 snapshot. Floats must
match to 1e-6, except raw LM `perplexity`, which is compared as `log(ppl)` to
1e-3 so that float32 differences between CPU architectures (~1e-5 relative,
observed x86_64 vs the snapshot machine) don't fail the suite.

## License

The misnomer code is licensed under the [Apache License 2.0](LICENSE).
`src/misnomer/data/confusables.txt` is Unicode data used under the Unicode
License v3; see [NOTICE](NOTICE). The evaluation data in `evaluation/` and
`outputs/`, and some test fixtures, are **not** covered by the Apache License:
they contain text from the IAM Handwriting Database, which may be used for
non-commercial research only. See
[evaluation/README_DATA.md](evaluation/README_DATA.md#license).
